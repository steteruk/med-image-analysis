from app.routes.auth import router as auth_router
from app.routes.forward import router as forward_router
from app.routes.history import router as history_router
from app.routes.info import router as info_router
from app.routes.stats import router as stats_router

__all__ = ["auth_router", "forward_router", "history_router", "info_router", "stats_router"]
