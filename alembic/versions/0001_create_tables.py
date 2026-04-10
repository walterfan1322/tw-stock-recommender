from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    inspector = sa.inspect(op.get_bind())
    existing = set(inspector.get_table_names())

    if "instruments" not in existing:
        op.create_table(
            "instruments",
            sa.Column("symbol", sa.String(length=32), primary_key=True),
            sa.Column("name", sa.String(length=128), nullable=True),
            sa.Column("market", sa.String(length=16), nullable=False),
            sa.Column("type", sa.String(length=16), nullable=False),
            sa.Column("is_active", sa.Boolean(), nullable=False),
        )

    if "eod_prices" not in existing:
        op.create_table(
            "eod_prices",
            sa.Column("trade_date", sa.Date(), primary_key=True),
            sa.Column("symbol", sa.String(length=32), primary_key=True),
            sa.Column("open", sa.Float(), nullable=False),
            sa.Column("high", sa.Float(), nullable=False),
            sa.Column("low", sa.Float(), nullable=False),
            sa.Column("close", sa.Float(), nullable=False),
            sa.Column("volume", sa.Float(), nullable=False),
            sa.Column("turnover", sa.Float(), nullable=False),
            sa.Column("adj_factor", sa.Float(), nullable=True),
        )

    if "index_prices" not in existing:
        op.create_table(
            "index_prices",
            sa.Column("trade_date", sa.Date(), primary_key=True),
            sa.Column("index_code", sa.String(length=16), primary_key=True),
            sa.Column("close", sa.Float(), nullable=False),
        )

    if "fundamentals" not in existing:
        op.create_table(
            "fundamentals",
            sa.Column("symbol", sa.String(length=32), primary_key=True),
            sa.Column("report_date", sa.Date(), primary_key=True),
            sa.Column("announce_date", sa.Date(), nullable=False),
            sa.Column("roe", sa.Float(), nullable=True),
            sa.Column("eps", sa.Float(), nullable=True),
            sa.Column("revenue_yoy", sa.Float(), nullable=True),
        )


def downgrade():
    op.drop_table("fundamentals")
    op.drop_table("index_prices")
    op.drop_table("eod_prices")
    op.drop_table("instruments")
