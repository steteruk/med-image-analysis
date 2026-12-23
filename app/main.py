from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.security import hash_password
from app.config import settings
from app.db.models import User
from app.db.session import Base, SessionLocal, engine
from app.routes import auth_router, forward_router, history_router, info_router, stats_router


def seed_default_admin(session_factory: Callable[[], Session] = SessionLocal) -> None:
    """Ensure the default administrator account exists upon service startup."""
    try:
        with session_factory() as db:
            stmt = select(User).where(User.username == settings.DEFAULT_ADMIN_USERNAME)
            existing = db.scalar(stmt)
            if not existing:
                admin_user = User(
                    username=settings.DEFAULT_ADMIN_USERNAME,
                    email=settings.DEFAULT_ADMIN_EMAIL,
                    hashed_password=hash_password(settings.DEFAULT_ADMIN_PASSWORD),
                    role="admin",
                    is_active=True,
                )
                db.add(admin_user)
                db.commit()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan context manager for startup and shutdown events."""
    try:
        Base.metadata.create_all(bind=engine)
        seed_default_admin()
    except Exception:
        pass
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.PROJECT_DESCRIPTION,
    version=settings.VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Mount modular route handlers
app.include_router(info_router)
app.include_router(auth_router)
app.include_router(forward_router)
app.include_router(history_router)
app.include_router(stats_router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root path to interactive Swagger documentation."""
    return RedirectResponse(url="/docs")
