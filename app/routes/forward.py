import jwt
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import PredictionLog, User
from app.db.session import get_db
from app.schemas.forward import PredictionResponse
from app.service import ml_service

router = APIRouter(tags=["ML Inference"])
optional_bearer = HTTPBearer(auto_error=False)


def get_optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(optional_bearer),
    db: Session = Depends(get_db),
) -> User | None:
    """Optional authentication to link inference logs to registered users if logged in."""
    if credentials is None:
        return None
    try:
        payload = jwt.decode(credentials.credentials, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        username: str | None = payload.get("sub")
        if username:
            stmt = select(User).where(User.username == username)
            return db.scalar(stmt)
    except jwt.PyJWTError:
        pass
    return None


@router.post(
    "/forward",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Run ML inference on dermatoscopic image",
    description=(
        "Accepts a medical image via multipart/form-data, preprocesses it, "
        "runs the neural network model, calculates confidence, and records the prediction log."
    ),
    responses={
        200: {"description": "Successful inference result"},
        400: {"description": "Invalid or corrupted image format"},
        422: {"description": "Validation error (missing or malformed file field)"},
    },
)
async def forward(
    file: UploadFile = File(..., description="Dermatoscopic lesion image (JPEG, PNG, WebP)"),
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Run model inference and persist prediction log."""
    filename = file.filename or "uploaded_image.jpg"
    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    try:
        predicted_class, confidence, latency_ms = ml_service.predict(image_bytes)
    except ValueError as exc:
        # Record failed inference log for auditing
        error_log = PredictionLog(
            user_id=current_user.id if current_user else None,
            input_filename=filename,
            predicted_class="unknown",
            confidence=0.0,
            latency_ms=0.0,
            status="error",
        )
        db.add(error_log)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image processing failed: {exc}",
        ) from exc

    log_entry = PredictionLog(
        user_id=current_user.id if current_user else None,
        input_filename=filename,
        predicted_class=predicted_class,
        confidence=confidence,
        latency_ms=latency_ms,
        status="success",
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return PredictionResponse.model_validate(log_entry)
