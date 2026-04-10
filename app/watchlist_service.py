"""
自選股 CRUD 服務
─────────────────
以純 SQL（text()）操作，兼容 SQLite（測試）與 PostgreSQL（生產）。
- CREATE TABLE IF NOT EXISTS：兩端皆支援
- INSERT ... ON CONFLICT (symbol) DO UPDATE：SQLite 3.24+ / PG 9.5+
- 無 RETURNING 子句（SQLite 不支援）
- tags 以 JSON 字串存入 TEXT 欄位，讀取時還原為 list[str]
"""
from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta

from sqlalchemy import text


_TZ_TAIPEI = timezone(timedelta(hours=8))


def _now() -> str:
    """回傳台灣當前時間字串 YYYY-MM-DD HH:MM:SS。"""
    return datetime.now(_TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S")


# ── DB 初始化 ─────────────────────────────────────────────────────────────────

def init_watchlist_db(engine) -> None:
    """建立 watchlist_items 資料表（若不存在）。SQLite + PostgreSQL 相容。"""
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS watchlist_items (
                symbol     VARCHAR(32)  PRIMARY KEY,
                name       VARCHAR(128),
                note       TEXT,
                tags       TEXT,
                created_at TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))
        conn.commit()


# ── 查詢 ──────────────────────────────────────────────────────────────────────

def get_watchlist(engine) -> list[dict]:
    """取得所有自選股（依加入時間排序），tags 解碼為 list[str]。"""
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT symbol, name, note, tags, created_at, updated_at "
            "FROM watchlist_items ORDER BY created_at"
        )).fetchall()

    result = []
    for row in rows:
        result.append({
            "symbol":     row[0],
            "name":       row[1],
            "note":       row[2],
            "tags":       json.loads(row[3]) if row[3] else [],
            "created_at": str(row[4]),
            "updated_at": str(row[5]),
        })
    return result


def get_watchlist_symbols(engine) -> set[str]:
    """快速取得所有自選股的 symbol 集合。"""
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT symbol FROM watchlist_items"
        )).fetchall()
    return {row[0] for row in rows}


# ── 新增 / UPSERT ──────────────────────────────────────────────────────────────

def add_watchlist_item(
    engine,
    symbol: str,
    name: str | None = None,
    note: str | None = None,
    tags: list[str] | None = None,
) -> dict:
    """新增或覆寫自選股（UPSERT on symbol）。回傳最終 dict。"""
    now = _now()
    tags_json = json.dumps(tags or [], ensure_ascii=False)

    with engine.connect() as conn:
        conn.execute(text("""
            INSERT INTO watchlist_items (symbol, name, note, tags, created_at, updated_at)
            VALUES (:symbol, :name, :note, :tags, :now, :now)
            ON CONFLICT (symbol) DO UPDATE SET
                name       = excluded.name,
                note       = excluded.note,
                tags       = excluded.tags,
                updated_at = excluded.updated_at
        """), {"symbol": symbol, "name": name, "note": note, "tags": tags_json, "now": now})
        conn.commit()

    return {
        "symbol":     symbol,
        "name":       name,
        "note":       note,
        "tags":       tags or [],
        "created_at": now,
        "updated_at": now,
    }


# ── 部分更新 ───────────────────────────────────────────────────────────────────

def update_watchlist_item(
    engine,
    symbol: str,
    name: str | None = None,
    note: str | None = None,
    tags: list[str] | None = None,
) -> dict | None:
    """
    部分更新自選股欄位（只更新非 None 的參數）。
    回傳更新後的 dict；symbol 不存在時回傳 None。
    """
    now = _now()
    updates: dict = {"updated_at": now}
    if name is not None:
        updates["name"] = name
    if note is not None:
        updates["note"] = note
    if tags is not None:
        updates["tags"] = json.dumps(tags, ensure_ascii=False)

    set_clause = ", ".join(f"{k} = :{k}" for k in updates)
    params = {**updates, "symbol": symbol}

    with engine.connect() as conn:
        result = conn.execute(
            text(f"UPDATE watchlist_items SET {set_clause} WHERE symbol = :symbol"),
            params,
        )
        conn.commit()
        if result.rowcount == 0:
            return None

    # 讀取更新後的完整 row（不使用 RETURNING）
    with engine.connect() as conn:
        row = conn.execute(text(
            "SELECT symbol, name, note, tags, created_at, updated_at "
            "FROM watchlist_items WHERE symbol = :symbol"
        ), {"symbol": symbol}).fetchone()

    if row is None:
        return None

    return {
        "symbol":     row[0],
        "name":       row[1],
        "note":       row[2],
        "tags":       json.loads(row[3]) if row[3] else [],
        "created_at": str(row[4]),
        "updated_at": str(row[5]),
    }


# ── 刪除 ──────────────────────────────────────────────────────────────────────

def delete_watchlist_item(engine, symbol: str) -> bool:
    """刪除自選股，回傳是否實際刪除（True=刪除成功，False=不存在）。"""
    with engine.connect() as conn:
        result = conn.execute(
            text("DELETE FROM watchlist_items WHERE symbol = :symbol"),
            {"symbol": symbol},
        )
        conn.commit()
    return result.rowcount > 0
