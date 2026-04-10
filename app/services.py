"""
API service 層：從 API handler 抽出的資料讀取邏輯。

這裡的函式只做資料查詢，不處理 HTTP 關注點（status code、HTTPException）。
可預期的「無資料」情境回傳 None / 空容器；非預期例外記錄 log 後重新拋出。
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from loguru import logger
from sqlalchemy import text

from app.db import get_engine


def fetch_instrument_names() -> dict[str, str]:
    """回傳 {symbol: name} 對照表。查詢失敗時 log 並回傳空 dict。"""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT symbol, name FROM instruments WHERE name IS NOT NULL")
            ).fetchall()
        return {r[0]: r[1] for r in rows}
    except Exception:
        logger.exception("fetch_instrument_names 失敗，回傳空 dict")
        return {}


def fetch_instrument_name(symbol: str) -> Optional[str]:
    """查詢單一 symbol 的公司名稱，找不到時回傳 None。"""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT name FROM instruments WHERE symbol = :sym"),
                {"sym": symbol},
            ).fetchone()
        return row[0] if row else None
    except Exception:
        logger.exception("fetch_instrument_name(%s) 失敗", symbol)
        return None


def fetch_latest_price(symbol: str) -> Optional[float]:
    """從 eod_prices 取最新一筆收盤價，找不到時回傳 None。"""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT close FROM eod_prices"
                    " WHERE symbol = :sym ORDER BY trade_date DESC LIMIT 1"
                ),
                {"sym": symbol},
            ).fetchone()
        return float(row[0]) if row else None
    except Exception:
        logger.exception("fetch_latest_price(%s) 失敗", symbol)
        return None


def fetch_latest_prices(symbols: list[str]) -> dict[str, float]:
    """
    批次查詢多個 symbol 的最新收盤價，一次 SQL 取代 N 次單筆查詢。
    回傳 {symbol: close_price}；查詢失敗時 log 並回傳空 dict。
    """
    if not symbols:
        return {}
    try:
        engine = get_engine()
        # DISTINCT ON 確保每個 symbol 只取最近一筆
        q = text("""
            SELECT DISTINCT ON (symbol) symbol, close
            FROM eod_prices
            WHERE symbol = ANY(:symbols)
            ORDER BY symbol, trade_date DESC
        """)
        with engine.connect() as conn:
            rows = conn.execute(q, {"symbols": list(symbols)}).fetchall()
        return {r[0]: float(r[1]) for r in rows}
    except Exception:
        logger.exception("fetch_latest_prices 失敗，回傳空 dict")
        return {}


def fetch_price_history(
    symbols: list[str],
    end_date: str,
    lookback_days: int = 80,
) -> pd.DataFrame:
    """
    批次查詢多個 symbol 近 lookback_days 個交易日的收盤價歷史，
    供 Black-Litterman 最佳化使用。

    Args:
        symbols:       股票代碼清單
        end_date:      截止日期（含），格式 "YYYY-MM-DD"
        lookback_days: 最多回溯幾個交易日（預設 80，足夠算 60 日共變異數）

    Returns:
        DataFrame，index=trade_date（date），columns=symbol，值為收盤價。
        查詢失敗時回傳空 DataFrame。
    """
    if not symbols:
        return pd.DataFrame()
    try:
        engine = get_engine()
        # 用子查詢取「各 symbol 在 end_date 前最新的 lookback_days 筆」
        q = text("""
            SELECT trade_date, symbol, close
            FROM eod_prices
            WHERE symbol = ANY(:symbols)
              AND trade_date <= :end_date
            ORDER BY trade_date ASC
        """)
        with engine.connect() as conn:
            rows = conn.execute(
                q, {"symbols": list(symbols), "end_date": end_date}
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["trade_date", "symbol", "close"])
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        pivot = df.pivot(index="trade_date", columns="symbol", values="close")
        pivot.columns.name = None
        # 取最近 lookback_days+5 列（+5 留給計算 log return 的起始點）
        return pivot.tail(lookback_days + 5)
    except Exception:
        logger.warning("fetch_price_history DB 查詢失敗，嘗試 parquet fallback")
        return _fetch_price_history_from_parquet(symbols, end_date, lookback_days)


def _fetch_price_history_from_parquet(
    symbols: list[str],
    end_date: str,
    lookback_days: int = 80,
) -> pd.DataFrame:
    """
    從 feature cache parquet 取歷史收盤價（DB 不可用時的 fallback）。
    """
    try:
        from app.config import get_settings
        from pathlib import Path
        settings = get_settings()
        path = Path(settings.feature_cache_dir) / "features_daily"
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_parquet(path, columns=["trade_date", "symbol", "close"])
        df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str))
        end_dt = pd.to_datetime(end_date)
        df = df[(df["symbol"].isin(symbols)) & (df["trade_date"] <= end_dt)]
        if df.empty:
            return pd.DataFrame()
        pivot = df.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last")
        pivot.columns.name = None
        return pivot.tail(lookback_days + 5)
    except Exception:
        logger.exception("fetch_price_history parquet fallback 失敗")
        return pd.DataFrame()


def fetch_weekly_prices(symbols: list[str], ref_date: str) -> dict[str, dict]:
    """
    回傳每個 symbol 本週的最高價、最低價，及週五收盤價。
    若當週尚無週五資料，以最新收盤價 fallback。
    查詢失敗時 log 並回傳空 dict。
    """
    if not symbols:
        return {}
    try:
        engine = get_engine()
        ref = pd.Timestamp(ref_date)
        week_start = (ref - pd.Timedelta(days=ref.weekday())).date()

        q = text("""
            SELECT DISTINCT ON (symbol)
                symbol,
                MAX(high)  OVER (PARTITION BY symbol) AS week_high,
                MIN(low)   OVER (PARTITION BY symbol) AS week_low,
                MAX(CASE WHEN EXTRACT(ISODOW FROM trade_date) = 5
                         THEN close ELSE NULL END)
                    OVER (PARTITION BY symbol) AS fri_close,
                close AS latest_close
            FROM eod_prices
            WHERE symbol = ANY(:symbols)
              AND trade_date >= :week_start
              AND trade_date <= :ref_date
            ORDER BY symbol, trade_date DESC
        """)
        with engine.connect() as conn:
            rows = conn.execute(
                q,
                {"symbols": list(symbols), "week_start": week_start, "ref_date": ref.date()},
            ).fetchall()

        result: dict[str, dict] = {}
        for r in rows:
            fri = r[3] if r[3] is not None else r[4]
            result[r[0]] = {
                "week_high": round(r[1], 2) if r[1] is not None else None,
                "week_low":  round(r[2], 2) if r[2] is not None else None,
                "fri_close": round(fri, 2)  if fri  is not None else None,
            }
        return result
    except Exception:
        logger.exception("fetch_weekly_prices 失敗，回傳空 dict")
        return {}
