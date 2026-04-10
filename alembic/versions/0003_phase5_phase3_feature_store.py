from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def _column_names(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    return {column["name"] for column in inspector.get_columns(table_name)}


def _table_names() -> set[str]:
    inspector = sa.inspect(op.get_bind())
    return set(inspector.get_table_names())


def upgrade():
    existing_tables = _table_names()

    if "instruments" in existing_tables:
        existing_columns = _column_names("instruments")
        if "industry" not in existing_columns:
            op.add_column("instruments", sa.Column("industry", sa.String(length=128), nullable=True))
        if "listing_board" not in existing_columns:
            op.add_column("instruments", sa.Column("listing_board", sa.String(length=32), nullable=True))
        if "market_cap" not in existing_columns:
            op.add_column("instruments", sa.Column("market_cap", sa.Float(), nullable=True))
        if "last_seen_date" not in existing_columns:
            op.add_column("instruments", sa.Column("last_seen_date", sa.Date(), nullable=True))

    if "delistings" not in existing_tables:
        op.create_table(
            "delistings",
            sa.Column("symbol", sa.String(length=32), primary_key=True),
            sa.Column("delist_date", sa.Date(), nullable=False),
            sa.Column("last_trade_date", sa.Date(), nullable=True),
            sa.Column("last_price", sa.Float(), nullable=True),
            sa.Column("reason", sa.String(length=64), nullable=False),
            sa.Column("source", sa.String(length=32), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
        )

    if "corporate_actions" not in existing_tables:
        op.create_table(
            "corporate_actions",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("symbol", sa.String(length=32), nullable=False),
            sa.Column("effective_date", sa.Date(), nullable=False),
            sa.Column("action_type", sa.String(length=32), nullable=False),
            sa.Column("ratio", sa.Float(), nullable=True),
            sa.Column("cash_amount", sa.Float(), nullable=True),
            sa.Column("notes", sa.Text(), nullable=True),
            sa.Column("source", sa.String(length=32), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
        )
        op.create_index("ix_corporate_actions_symbol_date", "corporate_actions", ["symbol", "effective_date"])

    if "daily_sentiment_features" not in existing_tables:
        op.create_table(
            "daily_sentiment_features",
            sa.Column("trade_date", sa.Date(), primary_key=True),
            sa.Column("symbol", sa.String(length=32), primary_key=True),
            sa.Column("sent_score_5d", sa.Float(), nullable=False),
            sa.Column("source_count", sa.Integer(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
        )

    if "market_sentiment_daily" not in existing_tables:
        op.create_table(
            "market_sentiment_daily",
            sa.Column("trade_date", sa.Date(), primary_key=True),
            sa.Column("market_sent_score", sa.Float(), nullable=False),
            sa.Column("article_count", sa.Integer(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
        )

    if "instrument_metadata_history" not in existing_tables:
        op.create_table(
            "instrument_metadata_history",
            sa.Column("trade_date", sa.Date(), primary_key=True),
            sa.Column("symbol", sa.String(length=32), primary_key=True),
            sa.Column("listing_market", sa.String(length=16), nullable=True),
            sa.Column("industry", sa.String(length=128), nullable=True),
            sa.Column("market_cap_bucket", sa.String(length=32), nullable=True),
            sa.Column("liquidity_tier", sa.String(length=32), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
        )


def downgrade():
    existing_tables = _table_names()

    if "instrument_metadata_history" in existing_tables:
        op.drop_table("instrument_metadata_history")
    if "market_sentiment_daily" in existing_tables:
        op.drop_table("market_sentiment_daily")
    if "daily_sentiment_features" in existing_tables:
        op.drop_table("daily_sentiment_features")
    if "corporate_actions" in existing_tables:
        op.drop_index("ix_corporate_actions_symbol_date", table_name="corporate_actions")
        op.drop_table("corporate_actions")
    if "delistings" in existing_tables:
        op.drop_table("delistings")

    if "instruments" in existing_tables:
        existing_columns = _column_names("instruments")
        for column_name in ("last_seen_date", "market_cap", "listing_board", "industry"):
            if column_name in existing_columns:
                op.drop_column("instruments", column_name)
