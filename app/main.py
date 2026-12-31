import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth.security import hash_password
from app.config import settings
from app.db.models import User
from app.db.session import SessionLocal
from app.routes import auth_router, forward_router, history_router, info_router, stats_router

logger = logging.getLogger(__name__)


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
    except SQLAlchemyError as exc:
        logger.warning("Skipping default admin seeding: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan context manager for startup and shutdown events.

    Database schema migrations are managed exclusively via Alembic (`alembic upgrade head`).
    """
    seed_default_admin()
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

# Mount static files directory if present
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False, response_class=Response)
def root() -> Response:
    """Serve interactive web interface for lesion prediction and contouring."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    return RedirectResponse(url="/docs")
