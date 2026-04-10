"""
app/timesfm_client.py
=====================
Client for the TimesFM prediction server running on the GPU machine.
Fetches predicted returns for all stocks on a given trade date.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
import requests
from sqlalchemy import text

from app.config import get_settings
from app.db import get_engine

logger = logging.getLogger(__name__)

TIMESFM_URL = os.environ.get("TIMESFM_URL", "http://localhost:8600")
LOOKBACK = 192  # TimesFM input window (trading days)
HORIZON = 20


def _get_price_histories(
    trade_date: pd.Timestamp,
    symbols: list[str],
) -> dict[str, np.ndarray]:
    """Fetch close price histories ending on trade_date for each symbol."""
    engine = get_engine()
    start_date = trade_date - pd.Timedelta(days=LOOKBACK * 2)  # extra buffer for non-trading days

    query = text("""
        SELECT symbol, trade_date, close
        FROM eod_prices
        WHERE trade_date BETWEEN :start AND :end
          AND symbol = ANY(:symbols)
        ORDER BY symbol, trade_date
    """)
    df = pd.read_sql_query(
        query, engine,
        params={
            "start": start_date.date(),
            "end": trade_date.date(),
            "symbols": symbols,
        },
    )
    if df.empty:
        return {}

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    result = {}
    for sym, grp in df.groupby("symbol"):
        prices = grp.sort_values("trade_date")["close"].values.astype(np.float64)
        if len(prices) >= 32:
            result[str(sym)] = prices[-LOOKBACK:] if len(prices) > LOOKBACK else prices
    return result


def fetch_timesfm_predictions(
    trade_date: str | pd.Timestamp,
    symbols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Fetch TimesFM predicted returns for stocks on a given trade date.

    Returns DataFrame with columns: [symbol, timesfm_pred_ret_20d]
    Returns empty DataFrame if the TimesFM server is unreachable.
    """
    trade_dt = pd.to_datetime(trade_date)

    # Get symbols from feature cache if not provided
    if symbols is None:
        engine = get_engine()
        result = engine.execute(
            text("SELECT DISTINCT symbol FROM eod_prices WHERE trade_date = :d"),
            {"d": trade_dt.date()},
        )
        symbols = [str(row[0]) for row in result]

    if not symbols:
        logger.warning("No symbols found for %s", trade_date)
        return pd.DataFrame(columns=["symbol", "timesfm_pred_ret_20d"])

    # Fetch price histories
    price_map = _get_price_histories(trade_dt, symbols)
    if not price_map:
        logger.warning("No price histories available for %s", trade_date)
        return pd.DataFrame(columns=["symbol", "timesfm_pred_ret_20d"])

    valid_symbols = list(price_map.keys())
    price_lists = [price_map[s].tolist() for s in valid_symbols]

    # Call TimesFM server
    try:
        resp = requests.post(
            f"{TIMESFM_URL}/predict",
            json={
                "symbols": valid_symbols,
                "prices": price_lists,
                "horizon": HORIZON,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error("TimesFM server error: %s", e)
        return pd.DataFrame(columns=["symbol", "timesfm_pred_ret_20d"])

    return pd.DataFrame({
        "symbol": data["symbols"],
        "timesfm_pred_ret_20d": data["predicted_returns"],
    })
