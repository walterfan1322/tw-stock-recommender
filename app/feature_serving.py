"""
app/feature_serving.py
======================
Feature Serving 層：Redis 線上快取（Fast Path）+ Parquet 離線備用（Fallback）。

架構：
  ┌─────────────────────────────────────────────────────────┐
  │  get_online_features(symbols, date_str)                 │
  │       │                                                 │
  │   Redis 可用？──Yes──→ get_features_from_redis()       │
  │       │No                                              │
  │       └────────────→ _parquet_fallback()               │
  └─────────────────────────────────────────────────────────┘

Redis key 格式：
  Hash key : tw_stock:features:{YYYY-MM-DD}
  Hash field: {symbol}
  Value    : JSON 字串（{feature_name: float, ...}）
  TTL      : 24 小時（1 個交易日）

Redis 連線設定（優先順序）：
  1. REDIS_URL 環境變數（e.g. redis://redis:6379）
  2. REDIS_HOST + REDIS_PORT 環境變數
  3. 預設 localhost:6379

依賴（選裝）：
  pip install 'tw-stock-recommender[feast]'
  → redis>=4.6, feast>=0.36

若未安裝 redis 或 Redis 不可達，所有函式 graceful degradation → 讀 parquet。
"""
from __future__ import annotations

import importlib.util
import json
import os
import threading
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from app.feature_store import get_feature_store_status, record_materialization, sync_feature_store_metadata
from app.tft_dataset import get_feature_cache_schema

# ── 可選依賴偵測 ──────────────────────────────────────────────────────
_REDIS_AVAILABLE = importlib.util.find_spec("redis") is not None
_FEAST_AVAILABLE = importlib.util.find_spec("feast") is not None

# ── Redis 連線設定 ────────────────────────────────────────────────────
_REDIS_KEY_PREFIX = "tw_stock:features"
_REDIS_TTL        = 86_400       # 24 小時（秒）
_REDIS_TIMEOUT    = 1.0          # 連線逾時（秒）

# Singleton Redis client（lazy init, 執行緒安全）
_redis_client: Optional[object] = None
_redis_lock = threading.Lock()


def _get_redis_url() -> tuple[str, int]:
    """解析 Redis 連線參數（host, port）。"""
    redis_url = os.getenv("REDIS_URL", "")
    if redis_url:
        # 支援 redis://host:port 或 host:port
        url = redis_url.removeprefix("redis://").removeprefix("rediss://")
        host, _, port_str = url.partition(":")
        return host.strip() or "localhost", int(port_str.strip() or 6379)
    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", "6379"))
    return host, port


def get_redis_client() -> Optional[object]:
    """
    取得 Redis 連線（Singleton，lazy init）。

    Returns:
        redis.Redis 實例；若 redis 未安裝或連線失敗則回傳 None。
    """
    global _redis_client
    if not _REDIS_AVAILABLE:
        return None
    with _redis_lock:
        if _redis_client is None:
            try:
                import redis
                host, port = _get_redis_url()
                client = redis.Redis(
                    host=host,
                    port=port,
                    socket_connect_timeout=_REDIS_TIMEOUT,
                    decode_responses=True,
                )
                client.ping()   # 確認連線
                _redis_client = client
                logger.info("Redis 連線成功: {}:{}", host, port)
            except Exception as exc:
                logger.debug("Redis 連線失敗（使用 parquet 備用）: {}", exc)
                return None
    return _redis_client


def is_redis_available() -> bool:
    """檢查 Redis 是否可用（嘗試 PING）。"""
    try:
        client = get_redis_client()
        return client is not None
    except Exception:
        return False


def reset_redis_client() -> None:
    """重設 Redis 連線（測試用）。"""
    global _redis_client
    with _redis_lock:
        _redis_client = None


# ── Redis 寫入 ────────────────────────────────────────────────────────

def push_features_to_redis(
    df: pd.DataFrame,
    date_str: str,
    feature_cols: Optional[list[str]] = None,
    ttl: int = _REDIS_TTL,
) -> int:
    """
    將特徵 DataFrame 推送至 Redis Hash。

    Args:
        df:           特徵 DataFrame（需含 symbol 欄位 + feature_cols）
        date_str:     交易日期（YYYY-MM-DD），用作 Hash key 的一部分
        feature_cols: 要推送的特徵欄位（省略則使用 TFT_FEATURE_COLS）
        ttl:          Hash 的 TTL（秒）

    Returns:
        成功推送的 symbol 數量；Redis 不可用時回傳 0。
    """
    if feature_cols is None:
        from app.tft_dataset import TFT_FEATURE_COLS
        feature_cols = TFT_FEATURE_COLS

    if df.empty or "symbol" not in df.columns:
        return 0

    client = get_redis_client()
    if client is None:
        return 0

    try:
        key = f"{_REDIS_KEY_PREFIX}:{date_str}"
        mapping: dict[str, str] = {}
        for _, row in df.iterrows():
            sym = str(row["symbol"])
            feat = {
                col: float(row[col]) if col in row and not pd.isna(row[col]) else 0.0
                for col in feature_cols
            }
            mapping[sym] = json.dumps(feat)

        if mapping:
            client.hset(key, mapping=mapping)
            client.expire(key, ttl)
            logger.debug("Redis push: {} symbols → key={}", len(mapping), key)
        return len(mapping)
    except Exception as exc:
        logger.warning("Redis push 失敗: {}", exc)
        return 0


# ── Redis 讀取 ────────────────────────────────────────────────────────

def get_features_from_redis(
    symbols: list[str],
    date_str: str,
    feature_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    從 Redis 取得多個 symbol 的最新特徵。

    Args:
        symbols:      股票代碼清單
        date_str:     交易日期（YYYY-MM-DD）
        feature_cols: 回傳的特徵欄位（省略則動態從 Redis 資料推斷）

    Returns:
        DataFrame，欄位：[symbol] + feature_cols；
        若 Redis 不可用或無資料則回傳空 DataFrame。
    """
    if not symbols:
        return pd.DataFrame()

    client = get_redis_client()
    if client is None:
        return pd.DataFrame()

    try:
        key  = f"{_REDIS_KEY_PREFIX}:{date_str}"
        vals = client.hmget(key, *symbols)

        records = []
        for sym, raw in zip(symbols, vals):
            if raw is None:
                continue
            feat = json.loads(raw)
            feat["symbol"] = sym
            records.append(feat)

        if not records:
            return pd.DataFrame()

        result = pd.DataFrame(records)

        # 確保 feature_cols 都存在（缺的填 0）
        if feature_cols:
            for col in feature_cols:
                if col not in result.columns:
                    result[col] = 0.0

        return result
    except Exception as exc:
        logger.warning("Redis get 失敗: {}", exc)
        return pd.DataFrame()


# ── Parquet Fallback ──────────────────────────────────────────────────

def _parquet_fallback(
    symbols: list[str],
    date_str: str,
    feature_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    從 feature_cache parquet 讀取最新一日特徵（Redis 不可用時的備用路徑）。
    """
    if feature_cols is None:
        from app.tft_dataset import TFT_FEATURE_COLS
        feature_cols = TFT_FEATURE_COLS

    try:
        from app.config import get_settings
        from app.tft_dataset import load_feature_cache

        settings = get_settings()
        df = load_feature_cache(
            settings.feature_cache_dir,
            start=date_str,
            end=date_str,
            columns=feature_cols,
        )
        if df.empty:
            return pd.DataFrame()

        df["trade_date"] = df["trade_date"].astype(str)
        df = df[df["trade_date"] == date_str].copy()

        if symbols:
            df = df[df["symbol"].isin(symbols)].copy()

        # 填 0（避免 NaN 進入推理）
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0.0
            else:
                df[col] = df[col].fillna(0.0)

        return df
    except Exception as exc:
        logger.debug("Parquet fallback 失敗: {}", exc)
        return pd.DataFrame()


# ── 主介面 ────────────────────────────────────────────────────────────

def get_online_features(
    symbols: list[str],
    date_str: str,
    feature_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    取得指定日期多個 symbol 的最新特徵。

    Fast path: Redis（若可用）
    Fallback : Parquet feature cache

    Args:
        symbols:      股票代碼清單
        date_str:     交易日期（YYYY-MM-DD）
        feature_cols: 特徵欄位（省略則使用 TFT_FEATURE_COLS）

    Returns:
        DataFrame，欄位：[symbol, trade_date] + feature_cols
    """
    if not symbols:
        return pd.DataFrame()

    if feature_cols is None:
        from app.tft_dataset import TFT_FEATURE_COLS
        feature_cols = TFT_FEATURE_COLS

    # Fast path: Redis
    if is_redis_available():
        df = get_features_from_redis(symbols, date_str, feature_cols)
        if not df.empty:
            df["trade_date"] = date_str
            logger.debug("Feature serving: Redis hit, {} symbols", len(df))
            return df

    # Fallback: Parquet
    logger.debug("Feature serving: Redis miss → parquet fallback")
    df = _parquet_fallback(symbols, date_str, feature_cols)
    if not df.empty and "trade_date" not in df.columns:
        df["trade_date"] = date_str
    return df


# ── Materialization（Parquet → Redis）────────────────────────────────

def materialize_to_redis(
    start_date: str,
    end_date: str,
    feature_cols: Optional[list[str]] = None,
) -> dict:
    """
    將 Parquet 特徵快取批次推送至 Redis（Feast materialize 的輕量替代）。

    適合在 Dagster `online_feature_store` asset 中呼叫，
    每日更新完 feature_cache 後將最新特徵推入 Redis。

    Args:
        start_date:   開始日期（YYYY-MM-DD）
        end_date:     結束日期（YYYY-MM-DD）
        feature_cols: 特徵欄位（省略則使用 TFT_FEATURE_COLS）

    Returns:
        {"status": "ok"/"skipped", "dates_pushed": N, "symbols_pushed": N}
    """
    sync_feature_store_metadata()

    if not is_redis_available():
        logger.warning("Redis 不可用，跳過 materialization")
        result = {"status": "skipped", "reason": "redis_not_available",
                  "dates_pushed": 0, "symbols_pushed": 0}
        record_materialization(
            start_date=start_date,
            end_date=end_date,
            source="feature_serving.materialize_to_redis",
            status=result["status"],
            dates_pushed=result["dates_pushed"],
            symbols_pushed=result["symbols_pushed"],
            metadata=result,
        )
        return result

    if feature_cols is None:
        from app.tft_dataset import TFT_FEATURE_COLS
        feature_cols = TFT_FEATURE_COLS

    try:
        from app.config import get_settings
        from app.tft_dataset import load_feature_cache

        settings = get_settings()
        cache_schema = get_feature_cache_schema(settings.feature_cache_dir)
        missing_requested_features = [
            col for col in feature_cols
            if col not in set(cache_schema.get("columns", []))
        ]
        df = load_feature_cache(
            settings.feature_cache_dir,
            start=start_date,
            end=end_date,
            columns=feature_cols,
        )

        if df.empty:
            logger.warning("無特徵資料可 materialize: {} ~ {}", start_date, end_date)
            result = {
                "status": "ok",
                "dates_pushed": 0,
                "symbols_pushed": 0,
                "backfilled_columns": missing_requested_features,
            }
            record_materialization(
                start_date=start_date,
                end_date=end_date,
                source="feature_serving.materialize_to_redis",
                status=result["status"],
                dates_pushed=result["dates_pushed"],
                symbols_pushed=result["symbols_pushed"],
                metadata=result,
            )
            return result

        df["trade_date"] = df["trade_date"].astype(str)
        dates  = sorted(df["trade_date"].unique())
        total_syms = 0

        for d in dates:
            day_df   = df[df["trade_date"] == d].copy()
            pushed   = push_features_to_redis(day_df, d, feature_cols)
            total_syms += pushed
            logger.debug("Materialized {} symbols → Redis ({})", pushed, d)

        logger.info("Materialize 完成: {} 個日期, {} 筆 symbol-date", len(dates), total_syms)
        result = {
            "status":        "ok",
            "dates_pushed":  len(dates),
            "symbols_pushed": total_syms,
            "backfilled_columns": missing_requested_features,
        }
        record_materialization(
            start_date=start_date,
            end_date=end_date,
            source="feature_serving.materialize_to_redis",
            status=result["status"],
            dates_pushed=result["dates_pushed"],
            symbols_pushed=result["symbols_pushed"],
            metadata=result,
        )
        return result
    except Exception as exc:
        logger.error("Materialize 失敗: {}", exc)
        result = {"status": "error", "reason": str(exc),
                  "dates_pushed": 0, "symbols_pushed": 0}
        record_materialization(
            start_date=start_date,
            end_date=end_date,
            source="feature_serving.materialize_to_redis",
            status=result["status"],
            dates_pushed=result["dates_pushed"],
            symbols_pushed=result["symbols_pushed"],
            metadata=result,
        )
        return result


# ── Redis 健康查詢 ────────────────────────────────────────────────────

def get_redis_info() -> dict:
    """
    回傳 Redis 狀態資訊（用於 API health check）。

    Returns:
        {"available": bool, "host": str, "port": int,
         "keys_count": int, "connected_clients": int}
    """
    host, port = _get_redis_url()
    base = {"available": False, "host": host, "port": port}
    if not _REDIS_AVAILABLE:
        return {**base, "reason": "redis package not installed"}
    try:
        client = get_redis_client()
        if client is None:
            return {**base, "reason": "connection failed"}
        info = client.info("clients")
        keys = client.dbsize()
        return {
            "available":        True,
            "host":             host,
            "port":             port,
            "keys_count":       keys,
            "connected_clients": info.get("connected_clients", -1),
        }
    except Exception as exc:
        return {**base, "reason": str(exc)}


def get_feature_store_runtime_status(include_cache_snapshot: bool = True) -> dict:
    status = get_feature_store_status(include_cache_snapshot=include_cache_snapshot)
    status["runtime"] = {
        "feast_package_available": _FEAST_AVAILABLE,
        "redis_package_available": _REDIS_AVAILABLE,
        "redis_available": is_redis_available(),
    }
    return status
