from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, Float, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Instrument(Base):
    __tablename__ = "instruments"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    market: Mapped[str] = mapped_column(String(16))
    type: Mapped[str] = mapped_column(String(16))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    industry: Mapped[str | None] = mapped_column(String(128), nullable=True)
    listing_board: Mapped[str | None] = mapped_column(String(32), nullable=True)
    market_cap: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_seen_date: Mapped[date | None] = mapped_column(Date, nullable=True)


class EODPrice(Base):
    __tablename__ = "eod_prices"

    trade_date: Mapped[Date] = mapped_column(Date, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)
    turnover: Mapped[float] = mapped_column(Float)
    adj_factor: Mapped[float | None] = mapped_column(Float, nullable=True)


class IndexPrice(Base):
    __tablename__ = "index_prices"

    trade_date: Mapped[Date] = mapped_column(Date, primary_key=True)
    index_code: Mapped[str] = mapped_column(String(16), primary_key=True)
    close: Mapped[float] = mapped_column(Float)


class Fundamental(Base):
    __tablename__ = "fundamentals"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    report_date: Mapped[Date] = mapped_column(Date, primary_key=True)
    announce_date: Mapped[Date] = mapped_column(Date)
    roe: Mapped[float | None] = mapped_column(Float, nullable=True)
    eps: Mapped[float | None] = mapped_column(Float, nullable=True)
    revenue_yoy: Mapped[float | None] = mapped_column(Float, nullable=True)


class WatchlistItem(Base):
    __tablename__ = "watchlist_items"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[str | None] = mapped_column(Text, nullable=True)   # JSON-encoded list[str]
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class Delisting(Base):
    __tablename__ = "delistings"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    delist_date: Mapped[date] = mapped_column(Date, nullable=False)
    last_trade_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    last_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="csv")
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class CorporateAction(Base):
    __tablename__ = "corporate_actions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    effective_date: Mapped[date] = mapped_column(Date, nullable=False)
    action_type: Mapped[str] = mapped_column(String(32), nullable=False)
    ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    cash_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="csv")
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class DailySentimentFeature(Base):
    __tablename__ = "daily_sentiment_features"

    trade_date: Mapped[date] = mapped_column(Date, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    sent_score_5d: Mapped[float] = mapped_column(Float, nullable=False)
    source_count: Mapped[int] = mapped_column(nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class MarketSentimentDaily(Base):
    __tablename__ = "market_sentiment_daily"

    trade_date: Mapped[date] = mapped_column(Date, primary_key=True)
    market_sent_score: Mapped[float] = mapped_column(Float, nullable=False)
    article_count: Mapped[int] = mapped_column(nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class InstrumentMetadataHistory(Base):
    __tablename__ = "instrument_metadata_history"

    trade_date: Mapped[date] = mapped_column(Date, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    listing_market: Mapped[str | None] = mapped_column(String(16), nullable=True)
    industry: Mapped[str | None] = mapped_column(String(128), nullable=True)
    market_cap_bucket: Mapped[str | None] = mapped_column(String(32), nullable=True)
    liquidity_tier: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
