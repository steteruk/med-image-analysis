from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.auth.security import require_role
from app.db.models import PredictionLog, User
from app.db.session import get_db
from app.schemas.history import HistoryDeleteResponse, HistoryResponse, PredictionLogItem

router = APIRouter(prefix="/history", tags=["History"])


@router.get(
    "",
    response_model=HistoryResponse,
    summary="Get prediction logs history",
    description="Returns paginated list of past ML inferences stored in the database.",
)
def get_prediction_history(
    limit: int = Query(50, ge=1, le=1000, description="Max items to retrieve"),
    offset: int = Query(0, ge=0, description="Number of items to skip"),
    db: Session = Depends(get_db),
) -> HistoryResponse:
    """Retrieve history of prediction logs with pagination."""
    total = db.scalar(select(func.count(PredictionLog.id))) or 0
    stmt = select(PredictionLog).order_by(PredictionLog.created_at.desc()).offset(offset).limit(limit)
    items = db.scalars(stmt).all()
    return HistoryResponse(
        total=total,
        items=[PredictionLogItem.model_validate(item) for item in items],
    )


@router.delete(
    "",
    response_model=HistoryDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete prediction logs history (Admin only)",
    description="Clears inference logs from the database. Protected by JWT and requires 'admin' role.",
    responses={
        200: {"description": "History successfully cleared"},
        401: {"description": "Missing or invalid JWT token"},
        403: {"description": "Insufficient permissions (requires 'admin' role)"},
    },
)
def delete_prediction_history(
    current_admin: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
) -> HistoryDeleteResponse:
    """Clear all records from prediction_logs table."""
    total_to_delete = db.scalar(select(func.count(PredictionLog.id))) or 0
    db.execute(delete(PredictionLog))
    db.commit()

    return HistoryDeleteResponse(
        message="Prediction history successfully cleared",
        deleted_count=total_to_delete,
    )
