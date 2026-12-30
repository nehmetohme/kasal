"""The switch that evaluates every completed run automatically.

``mlflowconfig.auto_evaluation_enabled`` is off for every existing workspace,
because each evaluation costs model calls. Runtime installs get the column from
db/self_heal/columns.py; this records the change for Alembic users.
"""

import sqlalchemy as sa
from alembic import op

revision = "20261230_mlflow_auto_evaluation"
down_revision = "20261017_schedule_timezone_and_crew"
branch_labels = None
depends_on = None


def upgrade():
    existing = {
        c["name"] for c in sa.inspect(op.get_bind()).get_columns("mlflowconfig")
    }
    if "auto_evaluation_enabled" in existing:
        return
    with op.batch_alter_table("mlflowconfig") as batch:
        batch.add_column(
            sa.Column(
                "auto_evaluation_enabled",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            )
        )


def downgrade():
    with op.batch_alter_table("mlflowconfig") as batch:
        batch.drop_column("auto_evaluation_enabled")
