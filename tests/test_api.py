import io
from collections.abc import Generator

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth.security import hash_password
from app.config import settings
from app.db.models import User
from app.db.session import Base, get_db
from app.main import app
from app.service import calculate_quantiles, ml_service

# Isolated SQLite in-memory database for testing
TEST_DATABASE_URL = "sqlite:///:memory:"
test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db() -> Generator[Session, None, None]:
    """Dependency override for test database session."""
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def init_test_database() -> Generator[None, None, None]:
    """Reset schema and re-seed default admin user before each test."""
    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    with TestSessionLocal() as db:
        admin_user = User(
            username=settings.DEFAULT_ADMIN_USERNAME,
            email=settings.DEFAULT_ADMIN_EMAIL,
            hashed_password=hash_password(settings.DEFAULT_ADMIN_PASSWORD),
            role="admin",
            is_active=True,
        )
        db.add(admin_user)
        db.commit()
    yield


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """TestClient fixture."""
    with TestClient(app) as test_client:
        yield test_client


def create_test_image_bytes(format_type: str = "JPEG", size: tuple[int, int] = (100, 100)) -> bytes:
    """Helper to generate in-memory dummy image bytes."""
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(120, 80, 60))
    img.save(buf, format=format_type)
    return buf.getvalue()


# ------------------------------------------------------------------------------
# 1. GET /info and GET /health Tests
# ------------------------------------------------------------------------------


def test_get_info(client: TestClient) -> None:
    """Validate GET /info status code and response schema."""
    resp = client.get("/info")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "title" in data
    assert "description" in data
    assert "version" in data
    assert "model_name" in data
    assert "supported_classes" in data
    assert data["supported_classes"] == ["benign", "malignant"]
    assert data["docs_url"] == "/docs"


def test_get_health(client: TestClient) -> None:
    """Validate GET /health readiness check."""
    resp = client.get("/health")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert "model_status" in data
    assert "timestamp" in data


# ------------------------------------------------------------------------------
# 2. Validation Error 422 and Bad Request 400 Tests
# ------------------------------------------------------------------------------


def test_forward_missing_file_422(client: TestClient) -> None:
    """Ensure missing file field yields HTTP 422 Unprocessable Entity."""
    resp = client.post("/forward")
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_register_invalid_payload_422(client: TestClient) -> None:
    """Ensure malformed registration payload yields HTTP 422."""
    resp = client.post("/auth/register", json={"username": "a"})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_forward_corrupted_image_400(client: TestClient) -> None:
    """Ensure corrupted file content yields HTTP 400 Bad Request."""
    files = {"file": ("corrupt.jpg", b"not-a-valid-image-content", "image/jpeg")}
    resp = client.post("/forward", files=files)
    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    assert "Image processing failed" in resp.json()["detail"]


# ------------------------------------------------------------------------------
# 3. Auth & Security Tests (401 Unauthorized / 403 Forbidden)
# ------------------------------------------------------------------------------


def test_delete_history_unauthorized_401(client: TestClient) -> None:
    """Ensure DELETE /history without token returns 401."""
    resp = client.delete("/history")
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED


def test_delete_history_invalid_token_401(client: TestClient) -> None:
    """Ensure DELETE /history with malformed token returns 401."""
    headers = {"Authorization": "Bearer invalid.token.string"}
    resp = client.delete("/history", headers=headers)
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED


def test_delete_history_non_admin_forbidden_403(client: TestClient) -> None:
    """Ensure regular user (role='user') cannot access DELETE /history (403 Forbidden)."""
    # 1. Register a regular user
    reg_resp = client.post(
        "/auth/register",
        json={
            "username": "regular_user",
            "email": "user@example.com",
            "password": "userpassword123",
            "role": "user",
        },
    )
    assert reg_resp.status_code == status.HTTP_201_CREATED

    # 2. Login as regular user
    login_resp = client.post(
        "/auth/token",
        json={"username": "regular_user", "password": "userpassword123"},
    )
    assert login_resp.status_code == status.HTTP_200_OK
    token = login_resp.json()["access_token"]

    # 3. Try to DELETE /history with regular user token
    del_resp = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
    assert del_resp.status_code == status.HTTP_403_FORBIDDEN
    assert "requires 'admin' role" in del_resp.json()["detail"]


# ------------------------------------------------------------------------------
# 4. Main Scenario Flow (Register, Login, Forward, History, Stats, Delete)
# ------------------------------------------------------------------------------


def test_main_service_scenario(client: TestClient) -> None:
    """Test full workflow:
    1. Login as admin
    2. Check initial history is empty
    3. Run POST /forward on test image
    4. Verify prediction log is stored in GET /history
    5. Verify call stats and quantiles via GET /stats
    6. Clear history via DELETE /history (as admin)
    7. Verify history is empty
    """
    # 1. Login as default admin
    login_resp = client.post(
        "/auth/token",
        json={
            "username": settings.DEFAULT_ADMIN_USERNAME,
            "password": settings.DEFAULT_ADMIN_PASSWORD,
        },
    )
    assert login_resp.status_code == status.HTTP_200_OK
    admin_token = login_resp.json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # Verify /auth/me returns admin
    me_resp = client.get("/auth/me", headers=admin_headers)
    assert me_resp.status_code == status.HTTP_200_OK
    assert me_resp.json()["username"] == settings.DEFAULT_ADMIN_USERNAME
    assert me_resp.json()["role"] == "admin"

    # 2. Check initial history
    hist_resp = client.get("/history")
    assert hist_resp.status_code == status.HTTP_200_OK
    assert hist_resp.json()["total"] == 0

    # 3. Post valid image to /forward
    img_bytes = create_test_image_bytes(format_type="JPEG")
    files = {"file": ("lesion_sample.jpg", img_bytes, "image/jpeg")}
    forward_resp = client.post("/forward", files=files, headers=admin_headers)
    assert forward_resp.status_code == status.HTTP_200_OK
    pred = forward_resp.json()
    assert pred["input_filename"] == "lesion_sample.jpg"
    assert pred["predicted_class"] in ["benign", "malignant"]
    assert 0.0 <= pred["confidence"] <= 1.0
    assert pred["latency_ms"] >= 0.0
    assert pred["status"] == "success"

    # 4. Check GET /history contains the record
    hist_after = client.get("/history")
    assert hist_after.status_code == status.HTTP_200_OK
    hist_data = hist_after.json()
    assert hist_data["total"] == 1
    assert hist_data["items"][0]["input_filename"] == "lesion_sample.jpg"
    assert hist_data["items"][0]["predicted_class"] == pred["predicted_class"]

    # 5. Check GET /stats returns call statistics and quantiles
    stats_resp = client.get("/stats")
    assert stats_resp.status_code == status.HTTP_200_OK
    stats_data = stats_resp.json()
    assert stats_data["total_requests"] == 1
    assert stats_data["successful_predictions"] == 1
    assert stats_data["failed_requests"] == 0
    assert stats_data["error_rate"] == 0.0
    quantiles = stats_data["latency_quantiles"]
    assert "p50_ms" in quantiles
    assert "p95_ms" in quantiles
    assert "p99_ms" in quantiles
    assert quantiles["p50_ms"] >= 0.0

    # 6. Delete history as admin
    del_resp = client.delete("/history", headers=admin_headers)
    assert del_resp.status_code == status.HTTP_200_OK
    assert del_resp.json()["deleted_count"] == 1

    # 7. Check history is now empty
    hist_empty = client.get("/history")
    assert hist_empty.status_code == status.HTTP_200_OK
    assert hist_empty.json()["total"] == 0


# ------------------------------------------------------------------------------
# 5. Unit Tests for ML Service and Quantile Utilities
# ------------------------------------------------------------------------------


def test_calculate_quantiles_empty() -> None:
    """Empty list returns zeroed percentiles."""
    p50, p95, p99 = calculate_quantiles([])
    assert p50 == 0.0
    assert p95 == 0.0
    assert p99 == 0.0


def test_calculate_quantiles_values() -> None:
    """Known values yield correct p50, p95, p99."""
    latencies = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    p50, p95, p99 = calculate_quantiles(latencies)
    assert p50 == 55.0
    assert p95 > p50
    assert p99 >= p95


def test_service_preprocess_invalid_image() -> None:
    """Passing non-image bytes to preprocess_image raises ValueError."""
    with pytest.raises(ValueError, match="Invalid or corrupted"):
        ml_service.preprocess_image(b"not-an-image")
