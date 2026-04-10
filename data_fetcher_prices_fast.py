#!/usr/bin/env python3
"""
快速股價批次下載 — 使用 TWSE / TPEX 官方每日批次 API

每天只需 3 次 API 呼叫（vs FinMind 逐股需 60+ 分鐘）：
  TWSE: STOCK_DAY_ALL — 上市全部股票日成交資訊（1 call）
  TPEX: stk_quote_result — 上櫃全部股票日成交資訊（1 call）
  TAIEX: MI_INDEX type=IND — 大盤指數收盤（1 call）

使用方式:
    python data_fetcher_prices_fast.py --date 2026-02-23
    python data_fetcher_prices_fast.py --start 2026-02-20 --end 2026-02-23
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

DATA_DIR = Path(__file__).parent / "data" / "ingest"
REQUEST_INTERVAL = 2.0
_last_request_time = 0.0

TWSE_STOCK_ALL_URL = "https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL"
TPEX_DAILY_URL     = "https://www.tpex.org.tw/web/stock/aftertrading/daily_close_quotes/stk_quote_result.php"
TAIEX_INDEX_URL    = "https://www.twse.com.tw/exchangeReport/MI_INDEX"

FIELDNAMES = ["symbol", "name", "open", "high", "low", "close", "volume", "turnover", "adj_factor"]


# ── 通用工具 ────────────────────────────────────────────────────

def _throttle():
    global _last_request_time
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < REQUEST_INTERVAL:
        time.sleep(REQUEST_INTERVAL - elapsed)
    _last_request_time = time.time()


def _get_json(url: str, params: dict | None = None) -> dict | None:
    _throttle()
    try:
        resp = requests.get(
            url, params=params, timeout=30,
            headers={"User-Agent": "Mozilla/5.0 (compatible; tw-stock-bot/1.0)"},
        )
        if resp.status_code == 200:
            return resp.json()
        print(f"    HTTP {resp.status_code}")
    except Exception as e:
        print(f"    Error: {e}")
    return None


def _parse_num(s) -> float | None:
    """去掉逗號後轉 float，無效值回傳 None。"""
    if s is None:
        return None
    text = str(s).strip().replace(",", "")
    if text in ("", "--", "-", "N/A"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _is_common_stock(symbol: str) -> bool:
    """只保留 4 碼數字的一般股票，排除 ETF / 權證等。"""
    s = symbol.strip()
    return len(s) == 4 and s.isdigit()


def _to_roc_date(d: date) -> str:
    """公曆 → 民國曆字串，e.g. 2026-02-23 → '115/02/23'"""
    return f"{d.year - 1911}/{d.month:02d}/{d.day:02d}"


# ── 各來源抓取 ──────────────────────────────────────────────────

def fetch_twse(trade_date: date) -> tuple[list[dict], date | None]:
    """
    TWSE STOCK_DAY_ALL — 上市全部股票。
    回應 fields: [證券代號, 名稱, 成交股數, 成交金額, 開盤價, 最高價, 最低價, 收盤價, ...]
    回傳 (rows, actual_date)。
    注意：TWSE STOCK_DAY_ALL 永遠回傳最新可用交易日資料，actual_date 可能與 trade_date 不同。
    """
    date_str = trade_date.strftime("%Y%m%d")
    data = _get_json(TWSE_STOCK_ALL_URL, {"response": "json", "date": date_str})
    if not data or data.get("stat") != "OK":
        return [], None

    returned_date_str = data.get("date", "")
    try:
        actual_date = date(
            int(returned_date_str[:4]),
            int(returned_date_str[4:6]),
            int(returned_date_str[6:8]),
        )
    except (ValueError, IndexError):
        return [], None

    rows = []
    for row in data.get("data", []):
        if len(row) < 8:
            continue
        symbol = str(row[0]).strip()
        if not _is_common_stock(symbol):
            continue

        close    = _parse_num(row[7])
        open_px  = _parse_num(row[4])
        high     = _parse_num(row[5])
        low      = _parse_num(row[6])
        volume   = _parse_num(row[2])   # 成交股數（股）
        turnover = _parse_num(row[3])   # 成交金額（元）

        if any(v is None for v in [close, open_px, high, low, volume, turnover]):
            continue
        if any(v < 0 for v in [close, open_px, high, low, volume, turnover]):
            continue

        rows.append({
            "symbol": symbol,
            "name":   str(row[1]).strip(),
            "open":   open_px,
            "high":   high,
            "low":    low,
            "close":  close,
            "volume": volume,
            "turnover": turnover,
            "adj_factor": 1.0,
        })
    return rows, actual_date


def fetch_tpex(trade_date: date, actual_date: date | None = None) -> list[dict]:
    """
    TPEX stk_quote_result — 上櫃全部股票。
    新版 API 回應格式（tables[0].data）：
      [0]=代號 [1]=名稱 [2]=收盤 [3]=漲跌 [4]=開盤 [5]=最高 [6]=最低
      [7]=均價 [8]=成交股數 [9]=成交金額(千元) [10]=成交筆數
    注意: TPEX 成交金額單位是「千元」，需乘以 1000 對齊 TWSE。
    actual_date: 已從 TWSE 取得的實際交易日（若提供，使用此日期請求 TPEX）。
    """
    req_date = actual_date if actual_date is not None else trade_date
    roc_date = _to_roc_date(req_date)
    data = _get_json(TPEX_DAILY_URL, {"l": "zh-tw", "d": roc_date, "se": "EW"})
    if not data:
        return []

    # 新版 API: data.tables[0].data；舊版 API: data.aaData
    raw_rows: list = []
    tables = data.get("tables")
    if tables and isinstance(tables, list) and len(tables) > 0:
        raw_rows = tables[0].get("data", [])
    if not raw_rows:
        raw_rows = data.get("aaData", data.get("data", []))

    rows = []
    for row in raw_rows:
        if len(row) < 10:
            continue
        symbol = str(row[0]).strip()
        if not _is_common_stock(symbol):
            continue

        close    = _parse_num(row[2])
        open_px  = _parse_num(row[4])
        high     = _parse_num(row[5])
        low      = _parse_num(row[6])
        volume   = _parse_num(row[8])    # 成交股數（股）
        turnover_k = _parse_num(row[9]) # 成交金額（千元）
        turnover = turnover_k * 1000 if turnover_k is not None else None

        if any(v is None for v in [close, open_px, high, low, volume, turnover]):
            continue
        if any(v < 0 for v in [close, open_px, high, low, volume, turnover]):
            continue

        rows.append({
            "symbol": symbol,
            "name":   str(row[1]).strip(),
            "open":   open_px,
            "high":   high,
            "low":    low,
            "close":  close,
            "volume": volume,
            "turnover": turnover,
            "adj_factor": 1.0,
        })
    return rows


def fetch_taiex(trade_date: date) -> float | None:
    """
    TWSE MI_INDEX type=IND — 大盤指數收盤。
    在 tables[*].data 中找「發行量加權股價指數」列的收盤值（新版 API）。
    同時相容舊版 data0/data1 格式。
    """
    date_str = trade_date.strftime("%Y%m%d")
    data = _get_json(TAIEX_INDEX_URL, {"response": "json", "date": date_str, "type": "IND"})
    if not data or data.get("stat") != "OK":
        return None

    def _search_rows(rows_iter) -> float | None:
        for row in rows_iter:
            if not isinstance(row, list) or len(row) < 2:
                continue
            name = str(row[0])
            if "加權" in name or "發行量" in name:
                close = _parse_num(row[1])
                if close and close > 100:
                    return close
        return None

    # 新版 API：tables[*].data
    tables = data.get("tables")
    if tables and isinstance(tables, list):
        for table in tables:
            if isinstance(table, dict):
                val = _search_rows(table.get("data", []))
                if val is not None:
                    return val

    # 舊版 API：data0 / data1 / ... 頂層 list 欄位
    for key, val in data.items():
        if not isinstance(val, list):
            continue
        result = _search_rows(val)
        if result is not None:
            return result

    return None


# ── CSV 存檔 ────────────────────────────────────────────────────

def _save_price_csv(rows: list[dict], market: str, trade_date: date) -> int:
    out_dir = DATA_DIR / market
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{trade_date.isoformat()}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _save_taiex_csv(close: float, trade_date: date):
    out_dir = DATA_DIR / "index" / "taiex"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{trade_date.isoformat()}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index_code", "close"])
        writer.writeheader()
        writer.writerow({"index_code": "TAIEX", "close": close})


# ── 單日完整流程 ────────────────────────────────────────────────

def fetch_and_save_day(trade_date: date) -> dict:
    """
    下載並儲存單日 TWSE + TPEX + TAIEX 資料。
    回傳 {"twse": N, "tpex": N, "taiex": X.XX, "is_trading_day": bool, "actual_date": "YYYY-MM-DD"}
    注意：actual_date 可能與 trade_date 不同（TWSE 永遠回傳最新可用交易日）。
    """
    date_str = trade_date.isoformat()
    result: dict = {"date": date_str, "is_trading_day": False}

    # ── TWSE ── (取得實際可用的最新交易日)
    rows_twse, actual_date = fetch_twse(trade_date)
    if not rows_twse or actual_date is None:
        result["twse"] = 0
        return result   # 無資料

    actual_date_str = actual_date.isoformat()
    result["actual_date"] = actual_date_str
    result["is_trading_day"] = True

    twse_path = DATA_DIR / "twse" / f"{actual_date_str}.csv"
    if twse_path.exists() and twse_path.stat().st_size > 100:
        result["twse"] = "skip"
    else:
        result["twse"] = _save_price_csv(rows_twse, "twse", actual_date)

    # ── TPEX ── (使用 actual_date 請求，避免日期不符)
    tpex_path = DATA_DIR / "tpex" / f"{actual_date_str}.csv"
    if tpex_path.exists() and tpex_path.stat().st_size > 100:
        result["tpex"] = "skip"
    else:
        rows_tpex = fetch_tpex(trade_date, actual_date=actual_date)
        result["tpex"] = _save_price_csv(rows_tpex, "tpex", actual_date) if rows_tpex else 0

    # ── TAIEX ──
    taiex_path = DATA_DIR / "index" / "taiex" / f"{actual_date_str}.csv"
    if taiex_path.exists() and taiex_path.stat().st_size > 0:
        result["taiex"] = "skip"
    else:
        close = fetch_taiex(actual_date)
        if close:
            _save_taiex_csv(close, actual_date)
            result["taiex"] = close
        else:
            result["taiex"] = None

    return result


# ── CLI 入口 ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="快速股價批次下載 (TWSE/TPEX 官方 API)")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--date",  help="單日 YYYY-MM-DD")
    grp.add_argument("--start", help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", help="結束日期 YYYY-MM-DD（搭配 --start）")
    args = parser.parse_args()

    if args.date:
        dates = [datetime.strptime(args.date, "%Y-%m-%d").date()]
    else:
        start_dt = datetime.strptime(args.start, "%Y-%m-%d").date()
        end_dt   = datetime.strptime(args.end or args.start, "%Y-%m-%d").date()
        dates, d = [], start_dt
        while d <= end_dt:
            if d.weekday() < 5:
                dates.append(d)
            d += timedelta(days=1)

    print(f"嘗試下載 {len(dates)} 個候選交易日...")
    trading = 0
    downloaded_dates: set[str] = set()
    for d in dates:
        r = fetch_and_save_day(d)
        if r["is_trading_day"]:
            actual = r.get("actual_date", d.isoformat())
            if actual not in downloaded_dates:
                downloaded_dates.add(actual)
                trading += 1
                print(f"  {d} → 實際日期 {actual} — TWSE:{r['twse']} TPEX:{r['tpex']} TAIEX:{r.get('taiex')}")
            else:
                print(f"  {d} → 實際日期 {actual} 已下載，略過")
        else:
            print(f"  {d} — 無資料，略過")
    print(f"完成！實際交易日 {trading}/{len(dates)} 天")


if __name__ == "__main__":
    main()
