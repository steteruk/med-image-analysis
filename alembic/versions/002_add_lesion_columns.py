"""Add lesion_detected and lesion_area_percentage to prediction_logs.

Revision ID: 002_add_lesion_columns
Revises: 001_initial_schema
Create Date: 2026-12-26 22:30:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "002_add_lesion_columns"
down_revision: Union[str, None] = "001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Use batch/direct alter column to add columns with default values
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    columns = [c["name"] for c in inspector.get_columns("prediction_logs")]

    if "lesion_detected" not in columns:
        op.add_column(
            "prediction_logs",
            sa.Column("lesion_detected", sa.Boolean(), server_default="false", nullable=False),
        )
    if "lesion_area_percentage" not in columns:
        op.add_column(
            "prediction_logs",
            sa.Column("lesion_area_percentage", sa.Float(), server_default="0.0", nullable=False),
        )


def downgrade() -> None:
    op.drop_column("prediction_logs", "lesion_area_percentage")
    op.drop_column("prediction_logs", "lesion_detected")
