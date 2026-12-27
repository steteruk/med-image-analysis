import json
from typing import Any

import jwt
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import PredictionLog, User
from app.db.session import get_db
from app.schemas.forward import LesionMetadata, PredictionResponse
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
    response_model=PredictionResponse | list[PredictionResponse],
    status_code=status.HTTP_200_OK,
    summary="Run multimodal ML inference on dermatoscopic image(s)",
    description=(
        "Accepts one or multiple medical images via multipart/form-data with optional "
        "ISIC 2024 metadata provided as JSON. "
        "Executes ISIC 2024 classification and ISIC 2018 lesion boundary contour outlining."
    ),
    responses={
        200: {"description": "Successful inference result(s)"},
        400: {"description": "Invalid or corrupted image format or malformed JSON"},
        422: {"description": "Validation error (missing or malformed file field)"},
    },
)
async def forward(
    request: Request,
    file: UploadFile | None = File(None, description="Single dermatoscopic lesion image"),
    files: list[UploadFile] | None = File(None, description="Multiple dermatoscopic lesion images"),
    metadata: str | None = Form(
        None,
        description=(
            "ISIC 2024 raw/clinical metadata as JSON string (supports any of the 39 features: "
            "age_approx, clin_size_long_diam_mm, tbp_lv_*, etc.)"
        ),
        openapi_examples={
            "melanoma_high_risk": {
                "summary": "Меланома (высокий риск: пожилой возраст, спина, 9.5 мм)",
                "value": json.dumps(
                    {
                        "age_approx": 65,
                        "sex": "male",
                        "anatom_site_general": "posterior torso",
                        "clin_size_long_diam_mm": 9.5,
                        "tbp_lv_location": "upper back",
                        "tbp_lv_H": 47.3,
                        "tbp_lv_deltaB": -0.65,
                        "tbp_lv_B": 24.0,
                        "tbp_lv_nevi_confidence": 0.49,
                    },
                    indent=2,
                ),
            },
            "benign_low_risk": {
                "summary": "Невус (низкий риск: 35 лет, голень, 4.2 мм)",
                "value": json.dumps(
                    {
                        "age_approx": 35,
                        "sex": "female",
                        "anatom_site_general": "lower extremity",
                        "clin_size_long_diam_mm": 4.2,
                        "tbp_lv_location": "left lower leg",
                        "tbp_lv_H": 55.0,
                        "tbp_lv_deltaB": 1.6,
                        "tbp_lv_nevi_confidence": 14.5,
                    },
                    indent=2,
                ),
            },
        },
    ),
    metadata_file: UploadFile | None = File(
        None, description="Optional ISIC 2024 metadata as uploaded JSON file (.json)"
    ),
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> PredictionResponse | list[PredictionResponse]:
    """Run model inference and persist prediction log(s)."""
    is_batch = files is not None and len(files) > 0
    file_list: list[UploadFile] = files if is_batch and files else ([file] if file is not None else [])

    if not file_list:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No image provided. Please upload a file in 'file' or 'files'.",
        )

    # 1. Parse JSON metadata from file or form string, with fallback to legacy form fields
    raw_meta: dict[str, Any] = {}
    if metadata_file and metadata_file.filename:
        file_bytes = await metadata_file.read()
        if file_bytes:
            try:
                parsed = json.loads(file_bytes.decode("utf-8"))
                if isinstance(parsed, list) and len(parsed) > 0 and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                if isinstance(parsed, dict):
                    raw_meta = parsed.get("metadata", parsed) if isinstance(parsed.get("metadata"), dict) else parsed
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid JSON in metadata_file: {e}",
                ) from e
    elif metadata:
        try:
            parsed = json.loads(metadata)
            if isinstance(parsed, list) and len(parsed) > 0 and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if isinstance(parsed, dict):
                raw_meta = parsed.get("metadata", parsed) if isinstance(parsed.get("metadata"), dict) else parsed
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON in metadata parameter: {e}",
            ) from e
    else:
        # Fallback to direct form parameters for backward compatibility
        form_data = await request.form()
        for key in ["age_approx", "sex", "anatom_site_general", "clin_size_long_diam_mm", "tbp_lv_location"]:
            if key in form_data and form_data[key]:
                raw_meta[key] = form_data[key]

    # Convert numeric fields if passed as strings
    if "age_approx" in raw_meta and raw_meta["age_approx"] is not None:
        try:
            raw_meta["age_approx"] = int(raw_meta["age_approx"])
        except (ValueError, TypeError):
            pass
    if "clin_size_long_diam_mm" in raw_meta and raw_meta["clin_size_long_diam_mm"] is not None:
        try:
            raw_meta["clin_size_long_diam_mm"] = float(raw_meta["clin_size_long_diam_mm"])
        except (ValueError, TypeError):
            pass

    metadata_obj: LesionMetadata | None = None
    if raw_meta:
        metadata_obj = LesionMetadata.model_validate(raw_meta)

    results: list[PredictionResponse] = []

    for item_file in file_list:
        filename = item_file.filename or "uploaded_image.jpg"
        image_bytes = await item_file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is empty",
            )

        try:
            (
                predicted_class,
                confidence,
                latency_ms,
                lesion_detected,
                lesion_area_pct,
                annotated_b64,
            ) = ml_service.predict_full(
                image_bytes,
                age_approx=raw_meta.get("age_approx"),
                sex=raw_meta.get("sex"),
                anatom_site_general=raw_meta.get("anatom_site_general"),
                clin_size_long_diam_mm=raw_meta.get("clin_size_long_diam_mm"),
                raw_metadata=raw_meta,
            )
        except ValueError as exc:
            # Record failed inference log for auditing
            error_log = PredictionLog(
                user_id=current_user.id if current_user else None,
                input_filename=filename,
                predicted_class="unknown",
                confidence=0.0,
                latency_ms=0.0,
                status="error",
                lesion_detected=False,
                lesion_area_percentage=0.0,
            )
            db.add(error_log)
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Image processing failed for '{filename}': {exc}",
            ) from exc

        log_entry = PredictionLog(
            user_id=current_user.id if current_user else None,
            input_filename=filename,
            predicted_class=predicted_class,
            confidence=confidence,
            latency_ms=latency_ms,
            status="success",
            lesion_detected=lesion_detected,
            lesion_area_percentage=lesion_area_pct,
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)

        resp = PredictionResponse(
            id=log_entry.id,
            input_filename=log_entry.input_filename,
            predicted_class=log_entry.predicted_class,
            confidence=log_entry.confidence,
            latency_ms=log_entry.latency_ms,
            status=log_entry.status,
            lesion_detected=lesion_detected,
            lesion_area_percentage=lesion_area_pct,
            annotated_image_base64=annotated_b64,
            metadata=metadata_obj,
            created_at=log_entry.created_at,
        )
        results.append(resp)

    return results if is_batch else results[0]
