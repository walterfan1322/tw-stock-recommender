from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from app.db import get_engine


@dataclass
class DelistEvent:
    symbol: str
    delist_date: pd.Timestamp
    last_price: float
    reason: str = "unknown"
    source: str = "csv"


@dataclass
class CorporateActionEvent:
    symbol: str
    effective_date: pd.Timestamp
    action_type: str
    ratio: float | None = None
    cash_amount: float | None = None
    notes: str = ""
    source: str = "csv"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_csv_path(filename: str) -> Path:
    return _repo_root() / "data" / filename


def _ensure_market_event_tables(engine=None) -> None:
    engine = engine or get_engine()
    action_id_type = (
        "BIGSERIAL PRIMARY KEY"
        if getattr(engine.dialect, "name", "") in {"postgresql", "postgres"}
        else "INTEGER PRIMARY KEY AUTOINCREMENT"
    )
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS delistings (
                symbol TEXT PRIMARY KEY,
                delist_date DATE NOT NULL,
                last_trade_date DATE,
                last_price DOUBLE PRECISION,
                reason TEXT NOT NULL DEFAULT 'unknown',
                source TEXT NOT NULL DEFAULT 'csv',
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS corporate_actions (
                id {action_id_type},
                symbol TEXT NOT NULL,
                effective_date DATE NOT NULL,
                action_type TEXT NOT NULL,
                ratio DOUBLE PRECISION,
                cash_amount DOUBLE PRECISION,
                notes TEXT,
                source TEXT NOT NULL DEFAULT 'csv',
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    csv_path = Path(path)
    if not csv_path.exists():
        return []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    text_value = str(value).strip().replace(",", "")
    if not text_value or text_value.lower() in {"na", "n/a", "nan", "--", "-"}:
        return None
    try:
        return float(text_value)
    except ValueError:
        return None


def _parse_timestamp(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    text_value = str(value).strip()
    if not text_value:
        return None
    try:
        return pd.Timestamp(text_value)
    except (TypeError, ValueError):
        return None


def _rows_to_delist_events(rows: list[dict[str, str]], source: str) -> dict[str, DelistEvent]:
    events: dict[str, DelistEvent] = {}
    for row in rows:
        symbol = str(row.get("symbol") or "").strip()
        delist_date = _parse_timestamp(row.get("delist_date"))
        if not symbol or delist_date is None:
            continue
        events[symbol] = DelistEvent(
            symbol=symbol,
            delist_date=delist_date,
            last_price=float(_parse_float(row.get("last_price")) or 0.0),
            reason=str(row.get("reason") or "unknown").strip() or "unknown",
            source=source,
        )
    return events


def _rows_to_corporate_actions(
    rows: list[dict[str, str]],
    source: str,
) -> list[CorporateActionEvent]:
    events: list[CorporateActionEvent] = []
    for row in rows:
        symbol = str(row.get("symbol") or "").strip()
        effective_date = _parse_timestamp(row.get("effective_date"))
        action_type = str(row.get("action_type") or "").strip().lower()
        if not symbol or effective_date is None or not action_type:
            continue
        events.append(
            CorporateActionEvent(
                symbol=symbol,
                effective_date=effective_date,
                action_type=action_type,
                ratio=_parse_float(row.get("ratio")),
                cash_amount=_parse_float(row.get("cash_amount")),
                notes=str(row.get("notes") or "").strip(),
                source=source,
            )
        )
    return events


def sync_delistings_from_csv(path: str | Path | None = None, engine=None) -> int:
    engine = engine or get_engine()
    _ensure_market_event_tables(engine)
    csv_path = Path(path) if path else _default_csv_path("delistings.csv")
    events = _rows_to_delist_events(_read_csv(csv_path), source="csv")
    if not events:
        return 0

    query = text("""
        INSERT INTO delistings (
            symbol, delist_date, last_trade_date, last_price, reason, source, updated_at
        )
        VALUES (
            :symbol, :delist_date, :last_trade_date, :last_price, :reason, :source, CURRENT_TIMESTAMP
        )
        ON CONFLICT (symbol) DO UPDATE SET
            delist_date = EXCLUDED.delist_date,
            last_trade_date = EXCLUDED.last_trade_date,
            last_price = EXCLUDED.last_price,
            reason = EXCLUDED.reason,
            source = EXCLUDED.source,
            updated_at = CURRENT_TIMESTAMP
    """)
    payload = [
        {
            "symbol": event.symbol,
            "delist_date": event.delist_date.date(),
            "last_trade_date": None,
            "last_price": event.last_price,
            "reason": event.reason,
            "source": event.source,
        }
        for event in events.values()
    ]
    with engine.begin() as conn:
        conn.execute(query, payload)
    return len(payload)


def infer_delist_events(
    as_of_date: str | pd.Timestamp | None = None,
    stale_after_days: int = 20,
    engine=None,
) -> int:
    engine = engine or get_engine()
    _ensure_market_event_tables(engine)
    as_of = (_parse_timestamp(as_of_date) if as_of_date is not None else pd.Timestamp.utcnow()).normalize()
    cutoff = (as_of - pd.Timedelta(days=stale_after_days)).date()

    rows = []
    with engine.begin() as conn:
        result = conn.execute(text("""
            SELECT
                i.symbol,
                COALESCE(i.last_seen_date, MAX(p.trade_date)) AS last_trade_date,
                MAX(p.close) FILTER (WHERE p.trade_date = COALESCE(i.last_seen_date, p.trade_date)) AS last_price
            FROM instruments i
            LEFT JOIN eod_prices p ON p.symbol = i.symbol
            GROUP BY i.symbol, i.last_seen_date
        """)).mappings().all()
        for row in result:
            last_trade_date = row.get("last_trade_date")
            if not last_trade_date or last_trade_date > cutoff:
                continue
            rows.append(
                {
                    "symbol": row["symbol"],
                    "delist_date": last_trade_date,
                    "last_trade_date": last_trade_date,
                    "last_price": float(row.get("last_price") or 0.0),
                    "reason": "inactive_gap",
                    "source": "inferred_gap",
                }
            )
        if rows:
            conn.execute(
                text("""
                    INSERT INTO delistings (
                        symbol, delist_date, last_trade_date, last_price, reason, source, updated_at
                    )
                    VALUES (
                        :symbol, :delist_date, :last_trade_date, :last_price, :reason, :source, CURRENT_TIMESTAMP
                    )
                    ON CONFLICT (symbol) DO UPDATE SET
                        delist_date = EXCLUDED.delist_date,
                        last_trade_date = EXCLUDED.last_trade_date,
                        last_price = EXCLUDED.last_price,
                        reason = EXCLUDED.reason,
                        source = EXCLUDED.source,
                        updated_at = CURRENT_TIMESTAMP
                """),
                rows,
            )
    return len(rows)


def sync_corporate_actions_from_csv(path: str | Path | None = None, engine=None) -> int:
    engine = engine or get_engine()
    _ensure_market_event_tables(engine)
    csv_path = Path(path) if path else _default_csv_path("corporate_actions.csv")
    events = _rows_to_corporate_actions(_read_csv(csv_path), source="csv")
    if not events:
        return 0

    with engine.begin() as conn:
        conn.execute(
            text("""
                DELETE FROM corporate_actions
                WHERE source = 'csv'
            """)
        )
        conn.execute(
            text("""
                INSERT INTO corporate_actions (
                    symbol, effective_date, action_type, ratio,
                    cash_amount, notes, source, updated_at
                )
                VALUES (
                    :symbol, :effective_date, :action_type, :ratio,
                    :cash_amount, :notes, :source, CURRENT_TIMESTAMP
                )
            """),
            [
                {
                    "symbol": event.symbol,
                    "effective_date": event.effective_date.date(),
                    "action_type": event.action_type,
                    "ratio": event.ratio,
                    "cash_amount": event.cash_amount,
                    "notes": event.notes,
                    "source": event.source,
                }
                for event in events
            ],
        )
    return len(events)


def load_delist_events(path: str | Path | None = None, engine=None) -> dict[str, DelistEvent]:
    engine = engine or get_engine()
    _ensure_market_event_tables(engine)
    events: dict[str, DelistEvent] = {}

    with engine.begin() as conn:
        rows = conn.execute(text("""
            SELECT symbol, delist_date, last_price, reason, source
            FROM delistings
        """)).mappings().all()
        for row in rows:
            events[str(row["symbol"])] = DelistEvent(
                symbol=str(row["symbol"]),
                delist_date=pd.Timestamp(row["delist_date"]),
                last_price=float(row.get("last_price") or 0.0),
                reason=str(row.get("reason") or "unknown"),
                source=str(row.get("source") or "db"),
            )

    csv_path = Path(path) if path else _default_csv_path("delistings.csv")
    events.update(_rows_to_delist_events(_read_csv(csv_path), source="csv"))
    return events


def load_corporate_actions(
    path: str | Path | None = None,
    engine=None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> dict[pd.Timestamp, list[CorporateActionEvent]]:
    engine = engine or get_engine()
    _ensure_market_event_tables(engine)
    by_date: dict[pd.Timestamp, list[CorporateActionEvent]] = {}
    start_ts = _parse_timestamp(start) if start is not None else None
    end_ts = _parse_timestamp(end) if end is not None else None

    query = """
        SELECT symbol, effective_date, action_type, ratio, cash_amount, notes, source
        FROM corporate_actions
    """
    params: dict[str, Any] = {}
    clauses: list[str] = []
    if start_ts is not None:
        clauses.append("effective_date >= :start_date")
        params["start_date"] = start_ts.date()
    if end_ts is not None:
        clauses.append("effective_date <= :end_date")
        params["end_date"] = end_ts.date()
    if clauses:
        query += " WHERE " + " AND ".join(clauses)

    with engine.begin() as conn:
        rows = conn.execute(text(query), params).mappings().all()
        for row in rows:
            event = CorporateActionEvent(
                symbol=str(row["symbol"]),
                effective_date=pd.Timestamp(row["effective_date"]),
                action_type=str(row["action_type"]),
                ratio=_parse_float(row.get("ratio")),
                cash_amount=_parse_float(row.get("cash_amount")),
                notes=str(row.get("notes") or ""),
                source=str(row.get("source") or "db"),
            )
            by_date.setdefault(event.effective_date.normalize(), []).append(event)

    csv_path = Path(path) if path else _default_csv_path("corporate_actions.csv")
    for event in _rows_to_corporate_actions(_read_csv(csv_path), source="csv"):
        event_date = event.effective_date.normalize()
        if start_ts is not None and event_date < start_ts.normalize():
            continue
        if end_ts is not None and event_date > end_ts.normalize():
            continue
        by_date.setdefault(event_date, []).append(event)

    return by_date


def filter_active_symbols(
    symbols: list[str],
    as_of_date: pd.Timestamp,
    delist_map: dict[str, DelistEvent],
) -> list[str]:
    if not delist_map:
        return symbols
    as_of = pd.Timestamp(as_of_date)
    return [symbol for symbol in symbols if symbol not in delist_map or delist_map[symbol].delist_date > as_of]


def detect_newly_delisted(
    holdings: dict[str, dict],
    current_date: pd.Timestamp,
    delist_map: dict[str, DelistEvent],
) -> list[str]:
    if not delist_map or not holdings:
        return []
    current = pd.Timestamp(current_date)
    return [
        symbol
        for symbol in holdings
        if symbol in delist_map and delist_map[symbol].delist_date <= current
    ]


def apply_delist_shock(
    holdings: dict[str, dict],
    cash: float,
    delist_symbols: list[str],
    delist_map: dict[str, DelistEvent],
    shock: float = -0.3,
    tax_rate: float = 0.003,
) -> tuple[dict[str, dict], float, list[dict]]:
    forced_trades: list[dict] = []
    for symbol in delist_symbols:
        if symbol not in holdings or symbol not in delist_map:
            continue
        info = holdings[symbol]
        event = delist_map[symbol]
        base_price = event.last_price if event.last_price > 0 else info.get("entry_price", 0.0)
        exit_price = max(base_price * (1.0 + shock), 0.0)
        shares = float(info.get("shares", 0.0))
        proceeds = shares * exit_price
        tax = proceeds * tax_rate
        cash += proceeds - tax
        forced_trades.append(
            {
                "symbol": symbol,
                "side": "SELL",
                "shares": shares,
                "price": exit_price,
                "trade_value": proceeds,
                "commission": 0.0,
                "tax": tax,
                "slippage": 0.0,
                "reason": f"delist:{event.reason}",
            }
        )
        del holdings[symbol]
    return holdings, cash, forced_trades


def apply_corporate_actions(
    holdings: dict[str, dict],
    cash: float,
    events: list[CorporateActionEvent],
) -> tuple[dict[str, dict], float, list[dict]]:
    records: list[dict] = []
    for event in events:
        if event.symbol not in holdings:
            continue
        info = holdings[event.symbol]
        shares = float(info.get("shares", 0.0))
        if shares <= 0:
            continue
        if event.action_type == "split" and event.ratio and event.ratio > 0:
            info["shares"] = shares * event.ratio
            if info.get("entry_price"):
                info["entry_price"] = float(info["entry_price"]) / event.ratio
            records.append(
                {
                    "symbol": event.symbol,
                    "action_type": "split",
                    "ratio": event.ratio,
                    "cash_amount": 0.0,
                    "notes": event.notes,
                }
            )
        elif event.action_type in {"cash_dividend", "cash_distribution"} and event.cash_amount:
            payout = shares * event.cash_amount
            cash += payout
            records.append(
                {
                    "symbol": event.symbol,
                    "action_type": event.action_type,
                    "ratio": None,
                    "cash_amount": payout,
                    "notes": event.notes,
                }
            )
    return holdings, cash, records
