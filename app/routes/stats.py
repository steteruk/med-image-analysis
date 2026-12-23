from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.stats import StatsResponse
from app.service import get_call_statistics

router = APIRouter(prefix="/stats", tags=["Statistics"])


@router.get(
    "",
    response_model=StatsResponse,
    summary="Service statistics and latency quantiles",
    description=(
        "Returns basic service call statistics and latency quantiles (p50, p95, p99) "
        "computed across past prediction requests."
    ),
)
def get_service_stats(db: Session = Depends(get_db)) -> StatsResponse:
    """Return call statistics and response latency quantiles."""
    stats = get_call_statistics(db)
    return StatsResponse.model_validate(stats)
