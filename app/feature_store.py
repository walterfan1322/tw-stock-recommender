from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sqlalchemy import text
from sqlalchemy.engine import make_url

from app.config import get_settings
from app.db import get_engine
from app.tft_dataset import (
    TFT_FEATURE_COLS,
    get_feature_cache_schema,
    load_feature_cache,
)


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    feature_group: str
    dtype: str
    source_view: str
    description: str
    online_enabled: bool = True


FEATURE_DEFINITIONS: list[FeatureDefinition] = [
    FeatureDefinition("ret_1d", "price", "float32", "price_features", "1-day return"),
    FeatureDefinition("ret_20d", "price", "float32", "price_features", "20-day return"),
    FeatureDefinition("ret_60d", "price", "float32", "price_features", "60-day return"),
    FeatureDefinition("vol_20d", "price", "float32", "price_features", "20-day volatility"),
    FeatureDefinition("price_to_sma20", "price", "float32", "price_features", "Close / SMA20 - 1"),
    FeatureDefinition("price_to_sma200", "price", "float32", "price_features", "Close / SMA200 - 1"),
    FeatureDefinition("pct_from_52w_high", "price", "float32", "price_features", "Distance from 52-week high"),
    FeatureDefinition("hmm_bull_prob", "hmm", "float32", "hmm_features", "HMM bull-state probability"),
    FeatureDefinition("hmm_sideways_prob", "hmm", "float32", "hmm_features", "HMM sideways-state probability"),
    FeatureDefinition("hmm_bear_prob", "hmm", "float32", "hmm_features", "HMM bear-state probability"),
    FeatureDefinition("hmm_exposure", "hmm", "float32", "hmm_features", "HMM exposure weight"),
    FeatureDefinition("inst_net_5d", "institutional", "float32", "institutional_features", "Institutional net buy over 5 days"),
    FeatureDefinition("inst_net_10d", "institutional", "float32", "institutional_features", "Institutional net buy over 10 days"),
    FeatureDefinition("foreign_net_5d", "institutional", "float32", "institutional_features", "Foreign investor net buy over 5 days"),
    FeatureDefinition("trust_net_5d", "institutional", "float32", "institutional_features", "Investment trust net buy over 5 days"),
    FeatureDefinition("short_long_ratio", "margin", "float32", "margin_features", "Short / margin ratio"),
    FeatureDefinition("margin_chg_5d", "margin", "float32", "margin_features", "Margin balance change over 5 days"),
    FeatureDefinition("sent_score_5d", "sentiment", "float32", "sentiment_features", "5-day sentiment score"),
]

_FEATURE_DEFINITION_MAP = {item.name: item for item in FEATURE_DEFINITIONS}

FEATURE_GROUP_LAYOUT: dict[str, dict[str, Any]] = {
    "price": {
        "view_name": "price_features",
        "description": "Price and trend features",
        "ttl_days": 3,
    },
    "hmm": {
        "view_name": "hmm_features",
        "description": "HMM regime features",
        "ttl_days": 3,
    },
    "institutional": {
        "view_name": "institutional_features",
        "description": "Institutional flow features",
        "ttl_days": 3,
    },
    "margin": {
        "view_name": "margin_features",
        "description": "Margin balance features",
        "ttl_days": 3,
    },
    "sentiment": {
        "view_name": "sentiment_features",
        "description": "Sentiment features",
        "ttl_days": 2,
    },
}
FEATURE_GROUP_ORDER = list(FEATURE_GROUP_LAYOUT.keys())
OFFLINE_FEATURE_TABLE = "feature_observations"


def _supports_jsonb(engine) -> bool:
    return getattr(engine.dialect, "name", "") in {"postgresql", "postgres"}


def _json_column_type(engine) -> str:
    return "JSONB" if _supports_jsonb(engine) else "TEXT"


def _json_param_expr(name: str, engine) -> str:
    return f"CAST(:{name} AS JSONB)" if _supports_jsonb(engine) else f":{name}"


def _json_default_expr(engine) -> str:
    return "'{}'::jsonb" if _supports_jsonb(engine) else "'{}'"


def _decode_json_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return value
    return value


def get_feature_store_repo_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    settings = get_settings()
    return (root / settings.feature_store_repo_path).resolve()


def get_feature_store_config_path() -> Path:
    return get_feature_store_repo_path() / "feature_store.yaml"


def _get_database_url() -> str:
    settings = get_settings()
    return getattr(settings, "database_url", "")


def _get_postgres_offline_store_config() -> dict[str, Any]:
    default_payload = {
        "type": "postgres",
        "host": "localhost",
        "port": 5432,
        "database": "tw_stock",
        "db_schema": "public",
        "user": os.getenv("POSTGRES_USER", "postgres"),
        "password": os.getenv("POSTGRES_PASSWORD", ""),
    }
    try:
        url = make_url(_get_database_url())
    except Exception:
        return default_payload

    if not url.drivername.startswith("postgresql"):
        return default_payload

    return {
        "type": "postgres",
        "host": url.host or "localhost",
        "port": int(url.port or 5432),
        "database": url.database or "tw_stock",
        "db_schema": os.getenv("FEAST_DB_SCHEMA", "public"),
        "user": url.username or os.getenv("POSTGRES_USER", "postgres"),
        "password": url.password or os.getenv("POSTGRES_PASSWORD", ""),
    }


def _get_offline_source_config() -> dict[str, Any]:
    offline_store = _get_postgres_offline_store_config()
    return {
        "table": f'{offline_store["db_schema"]}.{OFFLINE_FEATURE_TABLE}',
        "table_name": OFFLINE_FEATURE_TABLE,
        "schema": offline_store["db_schema"],
        "timestamp_field": "trade_date",
        "entity_key": "symbol",
        "created_timestamp_column": "created_at",
    }


def load_feature_store_config() -> dict[str, Any]:
    path = get_feature_store_config_path()
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def get_feature_store_summary() -> dict[str, Any]:
    config = load_feature_store_config()
    repo_path = get_feature_store_repo_path()
    settings = get_settings()
    offline_store = config.get("offline_store") or {}
    if offline_store.get("type") != "postgres":
        offline_store = _get_postgres_offline_store_config()
    offline_source = config.get("offline_source") or {}
    if offline_source.get("table_name") != OFFLINE_FEATURE_TABLE:
        offline_source = _get_offline_source_config()
    return {
        "project": config.get("project", settings.feature_store_name),
        "provider": config.get("provider", "local"),
        "registry": str((repo_path / str(config.get("registry", "data/feast/registry.db"))).resolve()),
        "repo_path": str(repo_path.resolve()),
        "feature_cache_dir": str(Path(settings.feature_cache_dir).resolve()),
        "offline_store": offline_store,
        "online_store": config.get("online_store") or {"type": "redis"},
        "entity_key_serialization_version": config.get("entity_key_serialization_version"),
        "offline_source": offline_source,
        "feature_count": len(FEATURE_DEFINITIONS),
        "feature_service": {
            "name": "tft_features",
            "feature_columns": list(TFT_FEATURE_COLS),
        },
    }


def _group_feature_definitions() -> dict[str, list[FeatureDefinition]]:
    grouped = {group: [] for group in FEATURE_GROUP_ORDER}
    for feature in FEATURE_DEFINITIONS:
        grouped.setdefault(feature.feature_group, []).append(feature)
    return grouped


def _feature_cache_repo_path_literal() -> str:
    root = Path(__file__).resolve().parent.parent
    configured = Path(get_settings().feature_cache_dir)
    if configured.is_absolute():
        try:
            configured = configured.relative_to(root)
        except ValueError:
            return repr(str(configured))
    parts = configured.parts + ("features_daily",)
    joined = " / ".join(repr(part) for part in parts)
    return f"(_REPO_ROOT / {joined}).resolve()"


def _render_feature_store_yaml(summary: dict[str, Any]) -> str:
    payload = {
        "project": summary["project"],
        "registry": "data/feast/registry.db",
        "provider": summary["provider"],
        "offline_store": summary["offline_store"],
        "online_store": summary["online_store"],
        "offline_source": summary["offline_source"],
        "entity_key_serialization_version": summary["entity_key_serialization_version"] or 2,
    }
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=False)


def _render_feast_features_py(summary: dict[str, Any]) -> str:
    grouped = _group_feature_definitions()
    offline_source = summary["offline_source"]
    lines = [
        '"""Auto-generated Feast definitions. Edit app/feature_store.py instead."""',
        "from __future__ import annotations",
        "",
        "from datetime import timedelta",
        "from pathlib import Path",
        "",
        "from feast import Entity, FeatureService, FeatureView, Field, FileSource",
        "from feast.types import Float32",
        "",
        "_REPO_ROOT = Path(__file__).resolve().parent.parent",
        f"_PARQUET_DIR = str({_feature_cache_repo_path_literal()})",
        f'_OFFLINE_TABLE = "{offline_source["table"]}"',
        "",
        "stock = Entity(",
        '    name="symbol",',
        '    description="Taiwan stock symbol",',
        ")",
        "",
        "try:",
        "    from feast.infra.offline_stores.contrib.postgres_offline_store.postgres_source import PostgreSQLSource",
        "    _feature_source = PostgreSQLSource(",
        '        name="feature_observations",',
        "        table=_OFFLINE_TABLE,",
        f'        timestamp_field="{offline_source["timestamp_field"]}",',
        f'        created_timestamp_column="{offline_source["created_timestamp_column"]}",',
        '        description="Point-in-time feature cache materialized into PostgreSQL",',
        "    )",
        "except Exception:",
        "    # Keep the repo importable in lightweight environments without psycopg.",
        "    _feature_source = FileSource(",
        "        path=_PARQUET_DIR,",
        f'        timestamp_field="{offline_source["timestamp_field"]}",',
        '        description="Point-in-time feature cache parquet fallback",',
        "    )",
        "",
    ]

    for group_name in FEATURE_GROUP_ORDER:
        layout = FEATURE_GROUP_LAYOUT[group_name]
        lines.extend(
            [
                f'{layout["view_name"]} = FeatureView(',
                f'    name="{layout["view_name"]}",',
                "    entities=[stock],",
                f'    ttl=timedelta(days={layout["ttl_days"]}),',
                "    schema=[",
            ]
        )
        for feature in grouped.get(group_name, []):
            lines.append(
                "        "
                f'Field(name="{feature.name}", dtype=Float32, description="{feature.description}"),'
            )
        lines.extend(
            [
                "    ],",
                "    source=_feature_source,",
                f'    description="{layout["description"]}",',
                ")",
                "",
            ]
        )

    service_views = ", ".join(
        FEATURE_GROUP_LAYOUT[group]["view_name"] for group in FEATURE_GROUP_ORDER
    )
    lines.extend(
        [
            "tft_feature_service = FeatureService(",
            '    name="tft_features",',
            f"    features=[{service_views}],",
            '    description="Unified feature service for TFT and ranking models",',
            ")",
            "",
            "__all__ = [",
            '    "stock",',
            *[f'    "{FEATURE_GROUP_LAYOUT[group]["view_name"]}",' for group in FEATURE_GROUP_ORDER],
            '    "tft_feature_service",',
            "]",
            "",
        ]
    )
    return "\n".join(lines)


def sync_feature_store_repo_files(summary: dict[str, Any] | None = None) -> dict[str, Any]:
    summary = summary or get_feature_store_summary()
    repo_path = get_feature_store_repo_path()
    repo_path.mkdir(parents=True, exist_ok=True)
    files = {
        repo_path / "feature_store.yaml": _render_feature_store_yaml(summary),
        repo_path / "features.py": _render_feast_features_py(summary),
    }
    updated_files: list[str] = []
    for path, content in files.items():
        existing = path.read_text(encoding="utf-8") if path.exists() else None
        if existing != content:
            path.write_text(content, encoding="utf-8")
            updated_files.append(str(path.resolve()))
    return {
        "repo_path": str(repo_path.resolve()),
        "updated_files": updated_files,
        "all_files": [str(path.resolve()) for path in files],
    }


def init_feature_store_metadata(engine=None) -> None:
    engine = engine or get_engine()
    json_type = _json_column_type(engine)
    json_default = _json_default_expr(engine)
    materialization_id_type = "BIGSERIAL PRIMARY KEY" if _supports_jsonb(engine) else "INTEGER PRIMARY KEY AUTOINCREMENT"
    feature_columns_sql = ",\n".join(
        f"                {feature.name} DOUBLE PRECISION"
        for feature in FEATURE_DEFINITIONS
    )
    with engine.begin() as conn:
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS feature_store_registry (
                store_name TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                offline_store {json_type} NOT NULL,
                online_store {json_type} NOT NULL,
                repo_path TEXT NOT NULL,
                registry_path TEXT NOT NULL,
                config_json {json_type} NOT NULL,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS feature_schema_manifest (
                feature_name TEXT PRIMARY KEY,
                feature_group TEXT NOT NULL,
                dtype TEXT NOT NULL,
                source_view TEXT NOT NULL,
                description TEXT NOT NULL,
                online_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS feature_materializations (
                id {materialization_id_type},
                store_name TEXT NOT NULL,
                start_date DATE,
                end_date DATE,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                dates_pushed INTEGER NOT NULL DEFAULT 0,
                symbols_pushed INTEGER NOT NULL DEFAULT 0,
                metadata_json {json_type} NOT NULL DEFAULT {json_default},
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {OFFLINE_FEATURE_TABLE} (
                trade_date DATE NOT NULL,
                symbol TEXT NOT NULL,
{feature_columns_sql},
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (trade_date, symbol)
            )
        """))
        conn.execute(text(f"""
            CREATE INDEX IF NOT EXISTS ix_{OFFLINE_FEATURE_TABLE}_trade_date
            ON {OFFLINE_FEATURE_TABLE} (trade_date)
        """))


def sync_feature_store_metadata(engine=None) -> dict[str, Any]:
    engine = engine or get_engine()
    init_feature_store_metadata(engine)
    summary = get_feature_store_summary()
    repo_sync = sync_feature_store_repo_files(summary)
    summary["repository"] = repo_sync
    store_name = summary["project"]

    with engine.begin() as conn:
        conn.execute(
            text(f"""
                INSERT INTO feature_store_registry (
                    store_name, provider, offline_store, online_store,
                    repo_path, registry_path, config_json, updated_at
                )
                VALUES (
                    :store_name, :provider, {_json_param_expr("offline_store", engine)}, {_json_param_expr("online_store", engine)},
                    :repo_path, :registry_path, {_json_param_expr("config_json", engine)}, CURRENT_TIMESTAMP
                )
                ON CONFLICT (store_name) DO UPDATE SET
                    provider = EXCLUDED.provider,
                    offline_store = EXCLUDED.offline_store,
                    online_store = EXCLUDED.online_store,
                    repo_path = EXCLUDED.repo_path,
                    registry_path = EXCLUDED.registry_path,
                    config_json = EXCLUDED.config_json,
                    updated_at = CURRENT_TIMESTAMP
            """),
            {
                "store_name": store_name,
                "provider": summary["provider"],
                "offline_store": json.dumps(summary["offline_store"], ensure_ascii=False),
                "online_store": json.dumps(summary["online_store"], ensure_ascii=False),
                "repo_path": summary["repo_path"],
                "registry_path": summary["registry"],
                "config_json": json.dumps(summary, ensure_ascii=False),
            },
        )
        for feature in FEATURE_DEFINITIONS:
            conn.execute(
                text("""
                    INSERT INTO feature_schema_manifest (
                        feature_name, feature_group, dtype, source_view,
                        description, online_enabled, updated_at
                    )
                    VALUES (
                        :feature_name, :feature_group, :dtype, :source_view,
                        :description, :online_enabled, CURRENT_TIMESTAMP
                    )
                    ON CONFLICT (feature_name) DO UPDATE SET
                        feature_group = EXCLUDED.feature_group,
                        dtype = EXCLUDED.dtype,
                        source_view = EXCLUDED.source_view,
                        description = EXCLUDED.description,
                        online_enabled = EXCLUDED.online_enabled,
                        updated_at = CURRENT_TIMESTAMP
                """),
                {
                    "feature_name": feature.name,
                    "feature_group": feature.feature_group,
                    "dtype": feature.dtype,
                    "source_view": feature.source_view,
                    "description": feature.description,
                    "online_enabled": feature.online_enabled,
                },
            )
    return summary


def sync_offline_feature_store(start_date: str, end_date: str, engine=None) -> dict[str, Any]:
    engine = engine or get_engine()
    init_feature_store_metadata(engine)
    if start_date > end_date:
        return {
            "status": "skipped",
            "reason": "invalid_date_range",
            "start_date": start_date,
            "end_date": end_date,
            "dates_synced": 0,
            "rows_synced": 0,
        }

    columns = [feature.name for feature in FEATURE_DEFINITIONS]
    try:
        df = load_feature_cache(
            get_settings().feature_cache_dir,
            start_date,
            end_date,
            columns=columns,
        )
    except FileNotFoundError:
        result = {
            "status": "skipped",
            "reason": "feature_cache_missing",
            "start_date": start_date,
            "end_date": end_date,
            "dates_synced": 0,
            "rows_synced": 0,
            "symbols_synced": 0,
        }
        record_materialization(
            start_date=start_date,
            end_date=end_date,
            source="offline_feature_store",
            status="skipped",
            dates_pushed=0,
            symbols_pushed=0,
            metadata=result,
            engine=engine,
        )
        return result
    if df.empty:
        result = {
            "status": "ok",
            "start_date": start_date,
            "end_date": end_date,
            "dates_synced": 0,
            "rows_synced": 0,
            "symbols_synced": 0,
        }
        record_materialization(
            start_date=start_date,
            end_date=end_date,
            source="offline_feature_store",
            status="ok",
            dates_pushed=0,
            symbols_pushed=0,
            metadata=result,
            engine=engine,
        )
        return result

    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.date
    df = df.dropna(subset=["trade_date", "symbol"]).copy()
    for feature in columns:
        if feature not in df.columns:
            df[feature] = 0.0
        df[feature] = pd.to_numeric(df[feature], errors="coerce").fillna(0.0).astype(float)
    df = df[["trade_date", "symbol", *columns]].drop_duplicates(subset=["trade_date", "symbol"], keep="last")

    insert_sql = f"""
        INSERT INTO {OFFLINE_FEATURE_TABLE} (
            trade_date, symbol, {", ".join(columns)}
        ) VALUES (
            :trade_date, :symbol, {", ".join(f":{col}" for col in columns)}
        )
        ON CONFLICT (trade_date, symbol) DO UPDATE SET
            {", ".join(f"{col} = EXCLUDED.{col}" for col in columns)},
            created_at = CURRENT_TIMESTAMP
    """
    with engine.begin() as conn:
        conn.execute(
            text(f"""
                DELETE FROM {OFFLINE_FEATURE_TABLE}
                WHERE trade_date >= :start_date AND trade_date <= :end_date
            """),
            {"start_date": start_date, "end_date": end_date},
        )
        conn.execute(text(insert_sql), df.to_dict(orient="records"))

    result = {
        "status": "ok",
        "start_date": start_date,
        "end_date": end_date,
        "dates_synced": int(df["trade_date"].nunique()),
        "rows_synced": int(len(df)),
        "symbols_synced": int(df["symbol"].nunique()),
        "offline_table": OFFLINE_FEATURE_TABLE,
    }
    record_materialization(
        start_date=start_date,
        end_date=end_date,
        source="offline_feature_store",
        status="ok",
        dates_pushed=result["dates_synced"],
        symbols_pushed=result["symbols_synced"],
        metadata=result,
        engine=engine,
    )
    return result


def record_materialization(
    *,
    start_date: str | None,
    end_date: str | None,
    source: str,
    status: str,
    dates_pushed: int,
    symbols_pushed: int,
    metadata: dict[str, Any] | None = None,
    engine=None,
) -> None:
    engine = engine or get_engine()
    summary = sync_feature_store_metadata(engine)
    with engine.begin() as conn:
        conn.execute(
            text(f"""
                INSERT INTO feature_materializations (
                    store_name, start_date, end_date, source, status,
                    dates_pushed, symbols_pushed, metadata_json
                )
                VALUES (
                    :store_name, :start_date, :end_date, :source, :status,
                    :dates_pushed, :symbols_pushed, {_json_param_expr("metadata_json", engine)}
                )
            """),
            {
                "store_name": summary["project"],
                "start_date": start_date,
                "end_date": end_date,
                "source": source,
                "status": status,
                "dates_pushed": dates_pushed,
                "symbols_pushed": symbols_pushed,
                "metadata_json": json.dumps(metadata or {}, ensure_ascii=False),
            },
        )


def _get_feature_cache_snapshot() -> dict[str, Any]:
    settings = get_settings()
    path = Path(settings.feature_cache_dir) / "features_daily"
    schema = get_feature_cache_schema(settings.feature_cache_dir)
    if not path.exists():
        return {"available": False, "path": str(path.resolve()), "schema": schema}

    partition_dates = sorted(
        child.name.split("=", 1)[1]
        for child in path.iterdir()
        if child.is_dir() and child.name.startswith("trade_date=")
    )
    if not partition_dates:
        return {
            "available": True,
            "path": str(path.resolve()),
            "partition_count": 0,
            "schema": schema,
        }

    latest_date = partition_dates[-1]
    latest_partition_path = path / f"trade_date={latest_date}"
    read_columns = [col for col in ("symbol",) if col in schema["columns"]]
    if "trade_date" not in schema["columns"]:
        return {
            "available": True,
            "path": str(path.resolve()),
            "schema": schema,
            "error": "missing_trade_date_column",
        }

    df = pd.read_parquet(latest_partition_path, columns=read_columns or None)
    if df.empty:
        return {
            "available": True,
            "path": str(path.resolve()),
            "row_count": 0,
            "partition_count": len(partition_dates),
            "date_range": {
                "start": partition_dates[0],
                "end": latest_date,
            },
            "schema": schema,
        }
    return {
        "available": True,
        "path": str(path.resolve()),
        "latest_date": latest_date,
        "partition_count": len(partition_dates),
        "date_range": {
            "start": partition_dates[0],
            "end": latest_date,
        },
        "latest_partition_row_count": int(len(df)),
        "latest_partition_symbol_count": int(df["symbol"].nunique()) if "symbol" in df.columns else 0,
        "schema": schema,
        "missing_online_features": [
            item.name for item in FEATURE_DEFINITIONS if item.online_enabled and item.name not in schema["columns"]
        ],
    }


def get_feature_store_status(engine=None, include_cache_snapshot: bool = True) -> dict[str, Any]:
    engine = engine or get_engine()
    summary = sync_feature_store_metadata(engine)

    with engine.begin() as conn:
        registry_row = conn.execute(text("""
            SELECT store_name, provider, repo_path, registry_path, updated_at
            FROM feature_store_registry
            WHERE store_name = :store_name
        """), {"store_name": summary["project"]}).mappings().first()
        schema_count = conn.execute(text("SELECT COUNT(*) FROM feature_schema_manifest")).scalar() or 0
        latest_materialization = conn.execute(text("""
            SELECT store_name, start_date, end_date, source, status, dates_pushed,
                   symbols_pushed, metadata_json, created_at
            FROM feature_materializations
            ORDER BY created_at DESC
            LIMIT 1
        """)).mappings().first()
        offline_counts = conn.execute(text(f"""
            SELECT COUNT(*) AS row_count, COUNT(DISTINCT trade_date) AS date_count
            FROM {OFFLINE_FEATURE_TABLE}
        """)).mappings().first()

    feature_groups: dict[str, int] = {}
    for feature in FEATURE_DEFINITIONS:
        feature_groups[feature.feature_group] = feature_groups.get(feature.feature_group, 0) + 1

    latest_materialization_payload = dict(latest_materialization) if latest_materialization else None
    if latest_materialization_payload:
        latest_materialization_payload["metadata_json"] = _decode_json_value(
            latest_materialization_payload.get("metadata_json")
        )

    return {
        "store": dict(registry_row) if registry_row else {
            "store_name": summary["project"],
            "provider": summary["provider"],
            "repo_path": summary["repo_path"],
            "registry_path": summary["registry"],
        },
        "feature_service": summary["feature_service"],
        "repository": summary.get("repository"),
        "feature_counts": {
            "schema_count": int(schema_count),
            "online_enabled_count": sum(1 for item in FEATURE_DEFINITIONS if item.online_enabled),
            "groups": feature_groups,
        },
        "offline_source": summary["offline_source"],
        "offline_snapshot": {
            "table": OFFLINE_FEATURE_TABLE,
            "row_count": int((offline_counts or {}).get("row_count", 0) or 0),
            "date_count": int((offline_counts or {}).get("date_count", 0) or 0),
        },
        "latest_materialization": latest_materialization_payload,
        "feature_cache": _get_feature_cache_snapshot() if include_cache_snapshot else None,
    }


def get_feature_schema_manifest() -> list[dict[str, Any]]:
    return [asdict(item) for item in FEATURE_DEFINITIONS]


def get_feature_definition(feature_name: str) -> FeatureDefinition | None:
    return _FEATURE_DEFINITION_MAP.get(feature_name)
