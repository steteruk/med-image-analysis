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

    # ML Model configuration
    MODEL_NAME: str = "swin_t_224_lr05"
    MODEL_WEIGHTS_PATH: str | None = None
    DEVICE: str = "cpu"

    # Database configuration
    DATABASE_URL: str = "postgresql://postgres:postgres@db:5432/med_analysis"

    # Security & JWT configuration
    JWT_SECRET_KEY: str = "super-secret-key-for-med-image-analysis-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # Default admin credentials
    DEFAULT_ADMIN_USERNAME: str = "admin"
    DEFAULT_ADMIN_PASSWORD: str = "admin12345"
    DEFAULT_ADMIN_EMAIL: str = "admin@example.com"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
