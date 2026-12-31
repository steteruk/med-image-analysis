from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env file."""

    PROJECT_NAME: str = "ISIC Skin Lesion Analysis API"
    PROJECT_DESCRIPTION: str = (
        "FastAPI service for automated dermatoscopic image classification "
        "and skin pathology analysis (ISIC 2024 / ISIC 2018)"
    )
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"

    # ML Model configuration (real trained baselines from src/yp_med_image_analysis/)
    MODEL_NAME: str = "swin_t_224_lr05_fold0 + unet_256_ep40"
    CLASSIFIER_CHECKPOINT_PATH: str = "models/isic2024/baseline/image_swin_t_224_lr05_fold0_fp16.pt"
    SEGMENTER_CHECKPOINT_PATH: str = "models/isic2018/baseline/segmenter_unet_256_ep40_fp16.pt"
    CLASSIFIER_ONNX_PATH: str = "models/onnx/isic2024_swin_t_224_lr05.onnx"
    SEGMENTER_ONNX_PATH: str = "models/onnx/isic2018_unet_256_ep40.onnx"
    CLASSIFICATION_THRESHOLD: float = 0.5
    DEVICE: str = "cpu"

    # Database configuration (must be provided via environment / .env)
    DATABASE_URL: str = Field(..., min_length=1)

    # Security & JWT configuration (must be provided via environment / .env)
    JWT_SECRET_KEY: str = Field(..., min_length=1)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # Default admin credentials (password must be provided via environment / .env)
    DEFAULT_ADMIN_USERNAME: str = "admin"
    DEFAULT_ADMIN_PASSWORD: str = Field(..., min_length=1)
    DEFAULT_ADMIN_EMAIL: str = "admin@example.com"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()  # type: ignore[call-arg]
