"""Auto-generated Feast definitions. Edit app/feature_store.py instead."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.types import Float32

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PARQUET_DIR = str((_REPO_ROOT / 'data' / 'feature_cache' / 'features_daily').resolve())
_OFFLINE_TABLE = "public.feature_observations"

stock = Entity(
    name="symbol",
    description="Taiwan stock symbol",
)

try:
    from feast.infra.offline_stores.contrib.postgres_offline_store.postgres_source import PostgreSQLSource
    _feature_source = PostgreSQLSource(
        name="feature_observations",
        table=_OFFLINE_TABLE,
        timestamp_field="trade_date",
        created_timestamp_column="created_at",
        description="Point-in-time feature cache materialized into PostgreSQL",
    )
except Exception:
    # Keep the repo importable in lightweight environments without psycopg.
    _feature_source = FileSource(
        path=_PARQUET_DIR,
        timestamp_field="trade_date",
        description="Point-in-time feature cache parquet fallback",
    )

price_features = FeatureView(
    name="price_features",
    entities=[stock],
    ttl=timedelta(days=3),
    schema=[
        Field(name="ret_1d", dtype=Float32, description="1-day return"),
        Field(name="ret_20d", dtype=Float32, description="20-day return"),
        Field(name="ret_60d", dtype=Float32, description="60-day return"),
        Field(name="vol_20d", dtype=Float32, description="20-day volatility"),
        Field(name="price_to_sma20", dtype=Float32, description="Close / SMA20 - 1"),
        Field(name="price_to_sma200", dtype=Float32, description="Close / SMA200 - 1"),
        Field(name="pct_from_52w_high", dtype=Float32, description="Distance from 52-week high"),
    ],
    source=_feature_source,
    description="Price and trend features",
)

hmm_features = FeatureView(
    name="hmm_features",
    entities=[stock],
    ttl=timedelta(days=3),
    schema=[
        Field(name="hmm_bull_prob", dtype=Float32, description="HMM bull-state probability"),
        Field(name="hmm_sideways_prob", dtype=Float32, description="HMM sideways-state probability"),
        Field(name="hmm_bear_prob", dtype=Float32, description="HMM bear-state probability"),
        Field(name="hmm_exposure", dtype=Float32, description="HMM exposure weight"),
    ],
    source=_feature_source,
    description="HMM regime features",
)

institutional_features = FeatureView(
    name="institutional_features",
    entities=[stock],
    ttl=timedelta(days=3),
    schema=[
        Field(name="inst_net_5d", dtype=Float32, description="Institutional net buy over 5 days"),
        Field(name="inst_net_10d", dtype=Float32, description="Institutional net buy over 10 days"),
        Field(name="foreign_net_5d", dtype=Float32, description="Foreign investor net buy over 5 days"),
        Field(name="trust_net_5d", dtype=Float32, description="Investment trust net buy over 5 days"),
    ],
    source=_feature_source,
    description="Institutional flow features",
)

margin_features = FeatureView(
    name="margin_features",
    entities=[stock],
    ttl=timedelta(days=3),
    schema=[
        Field(name="short_long_ratio", dtype=Float32, description="Short / margin ratio"),
        Field(name="margin_chg_5d", dtype=Float32, description="Margin balance change over 5 days"),
    ],
    source=_feature_source,
    description="Margin balance features",
)

sentiment_features = FeatureView(
    name="sentiment_features",
    entities=[stock],
    ttl=timedelta(days=2),
    schema=[
        Field(name="sent_score_5d", dtype=Float32, description="5-day sentiment score"),
    ],
    source=_feature_source,
    description="Sentiment features",
)

tft_feature_service = FeatureService(
    name="tft_features",
    features=[price_features, hmm_features, institutional_features, margin_features, sentiment_features],
    description="Unified feature service for TFT and ranking models",
)

__all__ = [
    "stock",
    "price_features",
    "hmm_features",
    "institutional_features",
    "margin_features",
    "sentiment_features",
    "tft_feature_service",
]
