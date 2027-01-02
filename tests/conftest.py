import os

# Provide isolated test-only configuration before app modules are imported.
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("JWT_SECRET_KEY", "test-only-jwt-secret-key-not-for-production-32b")
os.environ.setdefault("DEFAULT_ADMIN_PASSWORD", "test-only-admin-password")
