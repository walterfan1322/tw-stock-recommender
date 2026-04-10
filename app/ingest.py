from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

from loguru import logger
from sqlalchemy import select

from app.db import get_session
from app.models import EODPrice, Fundamental, IndexPrice, Instrument
from app.schemas import EODPriceRow, FundamentalRow, IndexPriceRow


def _parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def _parse_number(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"na", "n/a", "nan", "--", "-"}:
        return None
    text = text.replace(",", "")
    return float(text)


def _normalize_symbol(symbol: str) -> str:
    if symbol is None:
        return ""
    s = str(symbol).strip().upper()
    if s in {"", "NAN", "NONE"}:
        return ""
    for suffix in [".TW", ".TWO"]:
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [row for row in reader]


def _to_dict(model) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _dialect_insert(session):
    dialect = session.bind.dialect.name  # type: ignore[union-attr]
    if dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as dialect_insert
        return dialect_insert
    from sqlalchemy.dialects.postgresql import insert as dialect_insert
    return dialect_insert


def _validate_eod_row(row: dict[str, str], trade_date: date) -> EODPriceRow | None:
    symbol = _normalize_symbol(row.get("symbol", ""))
    close = _parse_number(row.get("close"))
    if close is None:
        logger.warning("reject_missing_close symbol={} date={}", symbol, trade_date)
        return None
    open_px = _parse_number(row.get("open"))
    high = _parse_number(row.get("high"))
    low = _parse_number(row.get("low"))
    volume = _parse_number(row.get("volume"))
    turnover = _parse_number(row.get("turnover"))
    values = [open_px, high, low, close, volume, turnover]
    if any(v is None for v in values):
        logger.warning("reject_missing_fields symbol={} date={}", symbol, trade_date)
        return None
    if any(v < 0 for v in values):
        logger.warning("reject_negative_values symbol={} date={}", symbol, trade_date)
        return None
    return EODPriceRow(
        trade_date=trade_date,
        symbol=symbol,
        open=open_px,
        high=high,
        low=low,
        close=close,
        volume=volume,
        turnover=turnover,
        adj_factor=_parse_number(row.get("adj_factor")),
    )


def _validate_index_row(row: dict[str, str], trade_date: date, index_code: str) -> IndexPriceRow | None:
    close = _parse_number(row.get("close"))
    if close is None:
        logger.warning("reject_missing_close index={} date={}", index_code, trade_date)
        return None
    if close < 0:
        logger.warning("reject_negative_values index={} date={}", index_code, trade_date)
        return None
    code = row.get("index_code") or index_code
    return IndexPriceRow(trade_date=trade_date, index_code=code.upper(), close=close)


def _validate_fundamental_row(row: dict[str, str]) -> FundamentalRow | None:
    symbol = _normalize_symbol(row.get("symbol", ""))
    if symbol == "":
        return None
    report_date = _parse_date(row.get("report_date", ""))
    announce_date = _parse_date(row.get("announce_date", ""))
    return FundamentalRow(
        symbol=symbol,
        report_date=report_date,
        announce_date=announce_date,
        roe=_parse_number(row.get("roe")),
        eps=_parse_number(row.get("eps")),
        revenue_yoy=_parse_number(row.get("revenue_yoy")),
    )


def _warn_spike(trade_date: date, symbol: str, close: float) -> None:
    with get_session() as session:
        stmt = (
            select(EODPrice.close)
            .where(EODPrice.symbol == symbol, EODPrice.trade_date < trade_date)
            .order_by(EODPrice.trade_date.desc())
            .limit(1)
        )
        result = session.execute(stmt).scalar()
    if result is None or result == 0:
        return
    ret_1d = close / result - 1
    if abs(ret_1d) > 0.3:
        logger.warning("spike_detected symbol={} date={} ret_1d={}", symbol, trade_date, ret_1d)


def ingest_eod(trade_date: str, source: str) -> int:
    trade_dt = _parse_date(trade_date)
    source_lower = source.lower()
    if source_lower not in {"twse", "tpex"}:
        raise ValueError("source must be twse or tpex")
    path = Path("data/ingest") / source_lower / f"{trade_date}.csv"
    rows = _read_csv_rows(path)
    seen: set[tuple[date, str]] = set()
    valid_rows: list[EODPriceRow] = []
    instruments: dict[str, dict[str, str]] = {}
    for row in rows:
        parsed = _validate_eod_row(row, trade_dt)
        if parsed is None:
            continue
        key = (parsed.trade_date, parsed.symbol)
        if key in seen:
            continue
        seen.add(key)
        valid_rows.append(parsed)
        instruments[parsed.symbol] = {
            "symbol": parsed.symbol,
            "name": row.get("name") or None,
            "market": source_lower.upper(),
            "type": "COMMON",
            "is_active": True,
            "listing_board": source_lower.upper(),
            "last_seen_date": trade_dt,
        }
    for row in valid_rows:
        _warn_spike(row.trade_date, row.symbol, row.close)
    with get_session() as session:
        insert = _dialect_insert(session)
        if instruments:
            stmt = insert(Instrument).values(list(instruments.values()))
            stmt = stmt.on_conflict_do_update(
                index_elements=["symbol"],
                set_={
                    "name": stmt.excluded.name,
                    "market": stmt.excluded.market,
                    "type": stmt.excluded.type,
                    "is_active": stmt.excluded.is_active,
                    "listing_board": stmt.excluded.listing_board,
                    "last_seen_date": stmt.excluded.last_seen_date,
                },
            )
            session.execute(stmt)
        if valid_rows:
            stmt = insert(EODPrice).values([_to_dict(r) for r in valid_rows])
            stmt = stmt.on_conflict_do_nothing(index_elements=["trade_date", "symbol"])
            session.execute(stmt)
        session.commit()
    return len(valid_rows)


def ingest_index(trade_date: str, index_code: str) -> int:
    trade_dt = _parse_date(trade_date)
    code = index_code.upper()
    path = Path("data/ingest") / "index" / code.lower() / f"{trade_date}.csv"
    rows = _read_csv_rows(path)
    valid_rows: list[IndexPriceRow] = []
    seen: set[tuple[date, str]] = set()
    for row in rows:
        parsed = _validate_index_row(row, trade_dt, code)
        if parsed is None:
            continue
        key = (parsed.trade_date, parsed.index_code)
        if key in seen:
            continue
        seen.add(key)
        valid_rows.append(parsed)
    with get_session() as session:
        insert = _dialect_insert(session)
        if valid_rows:
            stmt = insert(IndexPrice).values([_to_dict(r) for r in valid_rows])
            stmt = stmt.on_conflict_do_nothing(index_elements=["trade_date", "index_code"])
            session.execute(stmt)
        session.commit()
    return len(valid_rows)


def ingest_fundamentals(rows: Iterable[dict[str, str]]) -> int:
    valid_rows: list[FundamentalRow] = []
    seen: set[tuple[str, date]] = set()
    for row in rows:
        parsed = _validate_fundamental_row(row)
        if parsed is None:
            continue
        key = (parsed.symbol, parsed.report_date)
        if key in seen:
            continue
        seen.add(key)
        valid_rows.append(parsed)
    with get_session() as session:
        insert = _dialect_insert(session)
        if valid_rows:
            stmt = insert(Fundamental).values([_to_dict(r) for r in valid_rows])
            stmt = stmt.on_conflict_do_nothing(index_elements=["symbol", "report_date"])
            session.execute(stmt)
        session.commit()
    return len(valid_rows)


def ingest_instrument_metadata(rows: Iterable[dict[str, str]]) -> int:
    values: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        symbol = _normalize_symbol(row.get("symbol", ""))
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        values.append(
            {
                "symbol": symbol,
                "name": row.get("name") or None,
                "market": (row.get("market") or "").strip().upper() or "UNKNOWN",
                "type": (row.get("type") or "COMMON").strip().upper(),
                "is_active": str(row.get("is_active", "true")).strip().lower() not in {"0", "false", "no"},
                "industry": row.get("industry") or None,
                "listing_board": (row.get("listing_board") or row.get("market") or "").strip().upper() or None,
                "market_cap": _parse_number(row.get("market_cap")),
                "last_seen_date": _parse_date(row["last_seen_date"]) if row.get("last_seen_date") else None,
            }
        )

    if not values:
        return 0

    with get_session() as session:
        insert = _dialect_insert(session)
        stmt = insert(Instrument).values(values)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol"],
            set_={
                "name": stmt.excluded.name,
                "market": stmt.excluded.market,
                "type": stmt.excluded.type,
                "is_active": stmt.excluded.is_active,
                "industry": stmt.excluded.industry,
                "listing_board": stmt.excluded.listing_board,
                "market_cap": stmt.excluded.market_cap,
                "last_seen_date": stmt.excluded.last_seen_date,
            },
        )
        session.execute(stmt)
        session.commit()
    return len(values)
