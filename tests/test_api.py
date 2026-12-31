import io
from collections.abc import Generator

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth.security import hash_password
from app.config import Settings, settings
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
    """Validate GET /info status code, response schema, and exact trained model names."""
    resp = client.get("/info")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "title" in data
    assert "description" in data
    assert "version" in data
    assert data["model_name"] == settings.MODEL_NAME
    assert "swin_t_224_lr05" in data["model_name"]
    assert "unet_256_ep40" in data["model_name"]
    assert "ONNX Runtime" in data["framework"]
    assert "swin_t_224_lr05" in data["pipeline"]
    assert "unet_256_ep40" in data["pipeline"]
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


def test_get_root_web_ui(client: TestClient) -> None:
    """Validate that GET / serves the interactive web interface without removed blocks and with JSON metadata."""
    resp = client.get("/")
    assert resp.status_code == status.HTTP_200_OK
    assert "text/html" in resp.headers.get("content-type", "")
    assert "ISIC MedVision" in resp.text

    # Removed elements (as requested by user)
    assert "+ Невус 4.2мм" not in resp.text
    assert "+ Меланома 9.5мм" not in resp.text
    assert "+ Пакет (2 снимка)" not in resp.text
    assert "Мониторинг (GET /stats)" not in resp.text
    assert "Очистить (JWT)" not in resp.text

    # Added JSON metadata features
    assert "meta-json" in resp.text
    assert "meta-file-input" in resp.text
    assert "Загрузить .json" in resp.text

    # No prefilled credentials in public HTML
    assert 'value="admin12345"' not in resp.text
    assert 'value="admin"' not in resp.text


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
        },
    )
    assert reg_resp.status_code == status.HTTP_201_CREATED
    assert reg_resp.json()["role"] == "user"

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


def test_register_privilege_escalation_prevented(client: TestClient) -> None:
    """Ensure public POST /auth/register always assigns role='user' even if role='admin' is passed."""
    reg_resp = client.post(
        "/auth/register",
        json={
            "username": "attacker",
            "email": "attacker@example.com",
            "password": "strongpassword123",
            "role": "admin",
        },
    )
    assert reg_resp.status_code == status.HTTP_201_CREATED
    assert reg_resp.json()["role"] == "user"

    login_resp = client.post(
        "/auth/token",
        json={"username": "attacker", "password": "strongpassword123"},
    )
    assert login_resp.status_code == status.HTTP_200_OK
    token = login_resp.json()["access_token"]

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
    assert "lesion_detected" in pred
    assert "lesion_area_percentage" in pred
    assert pred["annotated_image_base64"].startswith("data:image/jpeg;base64,")

    # 4. Check GET /history contains the record
    hist_after = client.get("/history")
    assert hist_after.status_code == status.HTTP_200_OK
    hist_data = hist_after.json()
    assert hist_data["total"] == 1
    assert hist_data["items"][0]["input_filename"] == "lesion_sample.jpg"
    assert hist_data["items"][0]["predicted_class"] == pred["predicted_class"]
    assert "lesion_detected" in hist_data["items"][0]
    assert "lesion_area_percentage" in hist_data["items"][0]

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


def test_forward_batch_multiple_images(client: TestClient) -> None:
    """Ensure POST /forward accepts multiple images and returns a list of predictions."""
    b1 = create_test_image_bytes(size=(80, 80))
    b2 = create_test_image_bytes(size=(90, 90))
    files = [
        ("files", ("lesion_01.jpg", b1, "image/jpeg")),
        ("files", ("lesion_02.jpg", b2, "image/jpeg")),
    ]
    resp = client.post("/forward", files=files)
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 2
    assert data[0]["input_filename"] == "lesion_01.jpg"
    assert data[1]["input_filename"] == "lesion_02.jpg"
    assert "annotated_image_base64" in data[0]
    assert "annotated_image_base64" in data[1]


def test_forward_with_isic2024_metadata(client: TestClient) -> None:
    """Ensure POST /forward accepts and fuses ISIC 2024 tabular metadata via legacy or JSON."""
    img_bytes = create_test_image_bytes(size=(100, 100))
    files = {"file": ("patient_lesion.jpg", img_bytes, "image/jpeg")}
    data = {
        "age_approx": 65,
        "sex": "male",
        "anatom_site_general": "posterior torso",
        "clin_size_long_diam_mm": 9.5,
        "tbp_lv_location": "upper back",
    }
    resp = client.post("/forward", files=files, data=data)
    assert resp.status_code == status.HTTP_200_OK
    res = resp.json()
    assert res["metadata"] is not None
    assert res["metadata"]["age_approx"] == 65
    assert res["metadata"]["sex"] == "male"
    assert res["metadata"]["anatom_site_general"] == "posterior torso"
    assert res["metadata"]["clin_size_long_diam_mm"] == 9.5


def test_forward_with_isic2024_metadata_json_string(client: TestClient) -> None:
    """Ensure POST /forward accepts raw metadata as JSON string with ISIC 2024 features."""
    import json

    img_bytes = create_test_image_bytes(size=(100, 100))
    meta_dict = {
        "age_approx": 70,
        "sex": "female",
        "anatom_site_general": "head/neck",
        "clin_size_long_diam_mm": 8.0,
        "tbp_lv_H": 46.5,
        "tbp_lv_deltaB": -1.2,
        "tbp_lv_nevi_confidence": 0.35,
    }
    files = {"file": ("patient_lesion.jpg", img_bytes, "image/jpeg")}
    data = {"metadata": json.dumps(meta_dict)}
    resp = client.post("/forward", files=files, data=data)
    assert resp.status_code == status.HTTP_200_OK
    res = resp.json()
    assert res["metadata"] is not None
    assert res["metadata"]["age_approx"] == 70
    assert res["metadata"]["sex"] == "female"
    assert res["metadata"]["tbp_lv_H"] == 46.5
    assert res["metadata"]["tbp_lv_deltaB"] == -1.2
    assert res["metadata"]["tbp_lv_nevi_confidence"] == 0.35


def test_forward_with_isic2024_metadata_file(client: TestClient) -> None:
    """Ensure POST /forward accepts uploaded .json metadata file."""
    import json

    img_bytes = create_test_image_bytes(size=(100, 100))
    meta_json_bytes = json.dumps(
        {
            "metadata": {
                "age_approx": 42,
                "sex": "male",
                "anatom_site_general": "anterior torso",
                "clin_size_long_diam_mm": 5.5,
            }
        }
    ).encode("utf-8")

    files = {
        "file": ("patient_lesion.jpg", img_bytes, "image/jpeg"),
        "metadata_file": ("metadata.json", meta_json_bytes, "application/json"),
    }
    resp = client.post("/forward", files=files)
    assert resp.status_code == status.HTTP_200_OK
    res = resp.json()
    assert res["metadata"] is not None
    assert res["metadata"]["age_approx"] == 42
    assert res["metadata"]["sex"] == "male"
    assert res["metadata"]["clin_size_long_diam_mm"] == 5.5


def test_forward_with_invalid_metadata_json_400(client: TestClient) -> None:
    """Ensure malformed JSON metadata returns 400 Bad Request."""
    img_bytes = create_test_image_bytes(size=(100, 100))
    files = {"file": ("patient_lesion.jpg", img_bytes, "image/jpeg")}
    data = {"metadata": "not-valid-json-string{"}
    resp = client.post("/forward", files=files, data=data)
    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    assert "Invalid JSON in metadata parameter" in resp.json()["detail"]


def test_forward_with_invalid_metadata_fields_422(client: TestClient) -> None:
    """Ensure invalid LesionMetadata field values return 422 instead of 500."""
    import json

    img_bytes = create_test_image_bytes(size=(100, 100))
    files = {"file": ("patient_lesion.jpg", img_bytes, "image/jpeg")}
    data = {
        "metadata": json.dumps(
            {
                "age_approx": -5,
                "clin_size_long_diam_mm": 500.0,
            }
        )
    }
    resp = client.post("/forward", files=files, data=data)
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    detail = resp.json()["detail"]
    assert isinstance(detail, list)
    invalid_fields = {err["loc"][0] for err in detail}
    assert {"age_approx", "clin_size_long_diam_mm"}.issubset(invalid_fields)


def test_forward_with_non_numeric_metadata_fields_422(client: TestClient) -> None:
    """Ensure wrong types in LesionMetadata return 422 instead of 500."""
    import json

    img_bytes = create_test_image_bytes(size=(100, 100))
    files = {"file": ("patient_lesion.jpg", img_bytes, "image/jpeg")}
    data = {"metadata": json.dumps({"age_approx": "not-an-int"})}
    resp = client.post("/forward", files=files, data=data)
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_settings_require_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure Settings rejects missing required secrets instead of falling back to hardcoded defaults."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.delenv("DEFAULT_ADMIN_PASSWORD", raising=False)

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)  # type: ignore[call-arg]

    missing_fields = {err["loc"][0] for err in exc_info.value.errors()}
    assert {"DATABASE_URL", "JWT_SECRET_KEY", "DEFAULT_ADMIN_PASSWORD"}.issubset(missing_fields)


def test_real_trained_onnx_matches_pytorch_models() -> None:
    """Ensure exported ONNX sessions match real trained PyTorch models from src/yp_med_image_analysis."""
    import numpy as np
    import torch

    from yp_med_image_analysis.export import load_isic2018_segmenter, load_isic2024_classifier

    img_bytes = create_test_image_bytes(size=(256, 256))
    _, tensor_224, tensor_256 = ml_service.engine.preprocess_image(img_bytes)

    clf_pt = load_isic2024_classifier()
    with torch.no_grad():
        pt_logit = float(clf_pt(torch.from_numpy(tensor_224)).item())
    ort_logit = float(ml_service.engine.clf_session.run(None, {"input": tensor_224})[0][0, 0])
    assert abs(pt_logit - ort_logit) < 1e-3

    seg_pt = load_isic2018_segmenter()
    with torch.no_grad():
        pt_mask = seg_pt(torch.from_numpy(tensor_256)).numpy()
    ort_mask = ml_service.engine.seg_session.run(None, {"input": tensor_256})[0]
    assert float(np.max(np.abs(pt_mask - ort_mask))) < 1e-3


def test_forward_prediction_has_no_metadata_heuristic_override(client: TestClient) -> None:
    """Ensure classification score comes strictly from the trained Swin-T image model, not metadata heuristics."""
    import json

    img_bytes = create_test_image_bytes(size=(128, 128))
    resp_plain = client.post("/forward", files={"file": ("lesion.jpg", img_bytes, "image/jpeg")})
    resp_meta = client.post(
        "/forward",
        files={"file": ("lesion.jpg", img_bytes, "image/jpeg")},
        data={
            "metadata": json.dumps(
                {
                    "age_approx": 85,
                    "sex": "male",
                    "anatom_site_general": "posterior torso",
                    "clin_size_long_diam_mm": 18.0,
                    "tbp_lv_nevi_confidence": 0.1,
                    "tbp_lv_H": 40.0,
                    "tbp_lv_deltaB": -3.0,
                }
            )
        },
    )
    assert resp_plain.status_code == status.HTTP_200_OK
    assert resp_meta.status_code == status.HTTP_200_OK
    assert resp_plain.json()["predicted_class"] == resp_meta.json()["predicted_class"]
    assert resp_plain.json()["confidence"] == resp_meta.json()["confidence"]


def test_export_rejects_missing_checkpoint(tmp_path) -> None:
    """Ensure ONNX export raises FileNotFoundError instead of silently exporting random weights."""
    from yp_med_image_analysis.export import export_classifier_to_onnx, export_segmenter_to_onnx

    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(FileNotFoundError):
        export_classifier_to_onnx(ckpt_path=missing, output_path=tmp_path / "clf.onnx")
    with pytest.raises(FileNotFoundError):
        export_segmenter_to_onnx(ckpt_path=missing, output_path=tmp_path / "seg.onnx")
