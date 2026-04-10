"""
模擬股市 – 虛擬交易帳戶
使用 PostgreSQL JSONB 儲存狀態，重啟 Docker 不會遺失。
每次寫入時同步備份到 /app/data/simulation_backup.json（掛載至 host ./data/）。
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

# 台灣時區 UTC+8
_TZ_TAIPEI = timezone(timedelta(hours=8))


def _now() -> datetime:
    """回傳台灣當前時間（UTC+8）。"""
    return datetime.now(_TZ_TAIPEI)

from sqlalchemy import text

# 自動備份檔路徑（./data/ 掛載自 host，重裝 Docker 也不會消失）
BACKUP_FILE = Path("/app/data/simulation_backup.json")

_lock = threading.Lock()

DEFAULT_STATE: dict = {
    "cash": 100_000.0,
    "initial_cash": 100_000.0,
    "positions": {},   # { symbol: {shares, avg_cost, name} }
    "trades": [],
    "equity_history": [],
}


# ── DB helpers ────────────────────────────────────────────────────────────────

def init_db(engine) -> None:
    """建立 simulation_state 資料表（若不存在）。"""
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS simulation_state (
                id  INT PRIMARY KEY,
                state JSONB NOT NULL,
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """))
        conn.commit()


def _load(engine) -> dict:
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT state FROM simulation_state WHERE id = 1")
        ).fetchone()
    if row:
        raw = row[0]
        return raw if isinstance(raw, dict) else json.loads(raw)

    # Fallback: recover from host-mounted backup if DB row is missing.
    try:
        if BACKUP_FILE.exists():
            backup_state = json.loads(BACKUP_FILE.read_text(encoding="utf-8"))
            required = {"cash", "initial_cash", "positions", "trades", "equity_history"}
            if required.issubset(backup_state.keys()):
                _save(engine, backup_state)
                return backup_state
    except Exception:
        pass

    return dict(DEFAULT_STATE)


def _save(engine, state: dict) -> None:
    with engine.connect() as conn:
        conn.execute(text("""
            INSERT INTO simulation_state (id, state, updated_at)
            VALUES (1, CAST(:s AS JSONB), NOW())
            ON CONFLICT (id) DO UPDATE
              SET state = CAST(:s AS JSONB),
                  updated_at = NOW()
        """), {"s": json.dumps(state, ensure_ascii=False)})
        conn.commit()
    # ── 自動備份到 host 掛載目錄（不影響主操作）──────────────────────
    try:
        BACKUP_FILE.parent.mkdir(parents=True, exist_ok=True)
        BACKUP_FILE.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass  # 備份失敗不中斷主要流程


# ── Public API ────────────────────────────────────────────────────────────────

def get_state(engine) -> dict:
    with _lock:
        return _load(engine)


def initialize(engine, initial_cash: float) -> dict:
    """重置帳戶，設定新初始資金。"""
    with _lock:
        state = {
            "cash": float(initial_cash),
            "initial_cash": float(initial_cash),
            "positions": {},
            "trades": [],
            "equity_history": [{
                "date": _now().strftime("%Y-%m-%d"),
                "equity": float(initial_cash),
            }],
        }
        _save(engine, state)
        return state


def buy(engine, symbol: str, name: str, shares: int, price: float) -> dict:
    """買入股票。返回更新後的 state。"""
    with _lock:
        state = _load(engine)

        fee = max(20.0, price * shares * 0.001425)   # 0.1425%，最低 20 元
        total_cost = price * shares + fee

        if state["cash"] < total_cost:
            raise ValueError(
                f"資金不足：需要 {total_cost:,.0f} 元，"
                f"現有現金 {state['cash']:,.0f} 元"
            )

        state["cash"] -= total_cost

        positions: dict = state["positions"]
        if symbol in positions:
            pos = positions[symbol]
            old_total = pos["avg_cost"] * pos["shares"]
            new_shares = pos["shares"] + shares
            pos["avg_cost"] = (old_total + price * shares) / new_shares
            pos["shares"] = new_shares
            pos["name"] = name
        else:
            positions[symbol] = {
                "shares": shares,
                "avg_cost": float(price),
                "name": name,
            }

        state["trades"].append({
            "date":   _now().strftime("%Y-%m-%d %H:%M"),
            "symbol": symbol,
            "name":   name,
            "action": "買入",
            "shares": shares,
            "price":  round(price, 2),
            "fee":    round(fee, 2),
            "tax":    0.0,
            "amount": round(price * shares, 2),
            "total":  round(total_cost, 2),
        })

        _save(engine, state)
        return state


def sell(
    engine,
    symbol: str,
    shares: int,
    price: float,
    reason: str = "manual_sell",
) -> dict:
    """
    賣出股票。返回更新後的 state。

    reason 取值（機器可讀，供績效分析用）：
      - "manual_sell"    手動賣出（預設）
      - "stop_loss"      停損觸發
      - "rebalance_exit" 換股訊號移除
      - "rebalance_rotate" 輪換換股
    """
    with _lock:
        state = _load(engine)

        positions: dict = state["positions"]
        if symbol not in positions:
            raise ValueError(f"沒有持有 {symbol}")

        pos = positions[symbol]
        if pos["shares"] < shares:
            raise ValueError(
                f"持股不足：持有 {pos['shares']} 股，"
                f"無法賣出 {shares} 股"
            )

        fee = max(20.0, price * shares * 0.001425)
        tax = price * shares * 0.003           # 0.3% 證交稅
        proceeds = price * shares - fee - tax

        state["cash"] += proceeds
        name = pos["name"]
        pos["shares"] -= shares
        if pos["shares"] == 0:
            del positions[symbol]

        state["trades"].append({
            "date":        _now().strftime("%Y-%m-%d %H:%M"),
            "symbol":      symbol,
            "name":        name,
            "action":      "賣出",
            "shares":      shares,
            "price":       round(price, 2),
            "fee":         round(fee, 2),
            "tax":         round(tax, 2),
            "amount":      round(price * shares, 2),
            "total":       round(proceeds, 2),
            "sell_reason": reason,
        })

        _save(engine, state)
        return state


def record_equity(engine, equity: float) -> None:
    """每天記錄一筆資產快照（同日多次呼叫只更新最後一筆）。"""
    with _lock:
        state = _load(engine)
        today = _now().strftime("%Y-%m-%d")
        history: list = state.get("equity_history", [])

        if history and history[-1]["date"] == today:
            history[-1]["equity"] = round(equity, 2)
        else:
            history.append({"date": today, "equity": round(equity, 2)})

        state["equity_history"] = history
        _save(engine, state)


def restore_state(engine, state: dict) -> dict:
    """從傳入的 state dict 還原帳戶（上傳備份檔用）。"""
    with _lock:
        required = ("cash", "initial_cash", "positions", "trades", "equity_history")
        for key in required:
            if key not in state:
                raise ValueError(f"備份資料缺少欄位：{key}")
        _save(engine, state)
        return state
