#!/usr/bin/env python3
"""
法人買賣超資料抓取 — 從 TWSE / TPEX 官方 API 下載三大法人買賣超並存成 parquet。

TWSE: T86 (三大法人買賣超日報，19欄)
      index 0=symbol, 4=外資淨, 10=投信淨, 11=自營淨, 18=三大合計
TPEX: 3itrade_hedge_result (24欄)
      index 0=symbol, 23=三大合計

使用方式:
    python data_fetcher_institutional.py --start 2024-07-01 --end 2025-11-30
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

OUTPUT_DIR = Path(__file__).parent / "data" / "institutional"
REQUEST_INTERVAL = 3.0
_last_request_time = 0.0


def _throttle():
    global _last_request_time
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < REQUEST_INTERVAL:
        time.sleep(REQUEST_INTERVAL - elapsed)
    _last_request_time = time.time()


def _get_json(url: str, params: dict | None = None, retries: int = 3) -> dict | None:
    for attempt in range(1, retries + 1):
        _throttle()
        try:
            resp = requests.get(url, params=params, timeout=30,
                                headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                return resp.json()
            print(f"  HTTP {resp.status_code} (attempt {attempt})")
        except Exception as e:
            print(f"  Error: {e} (attempt {attempt})")
        if attempt < retries:
            time.sleep(5 * attempt)
    return None


def _parse_num(s: str) -> float:
    try:
        return float(str(s).replace(",", "").replace("--", "0").strip())
    except (ValueError, TypeError):
        return 0.0


def fetch_twse_institutional(date_str: str) -> pd.DataFrame:
    """
    TWSE T86 三大法人買賣超日報 (上市)
    Columns: [0]symbol [1]name [2]外資買 [3]外資賣 [4]外資淨
             [5]外資自營買 [6]外資自營賣 [7]外資自營淨
             [8]投信買 [9]投信賣 [10]投信淨
             [11]自營淨合計 [12-14]自營自行 [15-17]自營避險 [18]三大合計
    """
    url = "https://www.twse.com.tw/fund/T86"
    data = _get_json(url, params={"response": "json", "date": date_str, "selectType": "ALL"})
    if not data or data.get("stat") not in ("OK", "ok"):
        return pd.DataFrame()

    raw = data.get("data", [])
    rows = []
    for item in raw:
        if len(item) < 19:
            continue
        symbol = str(item[0]).strip()
        if not symbol or not symbol[0].isdigit():
            continue
        rows.append({
            "symbol": symbol,
            "foreign_net":     _parse_num(item[4]),
            "trust_net":       _parse_num(item[10]),
            "dealer_net":      _parse_num(item[11]),
            "total_inst_net":  _parse_num(item[18]),
        })
    return pd.DataFrame(rows)


def fetch_tpex_institutional(date_str: str) -> pd.DataFrame:
    """
    TPEX 三大法人買賣明細 (上櫃)
    Columns: [0]symbol [1]name ... [23]三大合計
    """
    dt = datetime.strptime(date_str, "%Y%m%d")
    roc_year = dt.year - 1911
    roc_date = f"{roc_year}/{dt.month:02d}/{dt.day:02d}"

    url = "https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php"
    params = {"l": "zh-tw", "o": "json", "se": "EW", "t": "D", "d": roc_date}
    data = _get_json(url, params=params)
    if not data:
        return pd.DataFrame()

    # TPEX 新格式: {"tables":[{"data":[...]}]}
    tables = data.get("tables", [])
    raw = []
    if tables:
        raw = tables[0].get("data", [])
    else:
        raw = data.get("aaData", [])

    rows = []
    for item in raw:
        if len(item) < 24:
            continue
        symbol = str(item[0]).strip()
        if not symbol or not symbol[0].isdigit():
            continue
        rows.append({
            "symbol": symbol,
            "foreign_net":    _parse_num(item[4]),
            "trust_net":      _parse_num(item[10]),
            "dealer_net":     _parse_num(item[17]),
            "total_inst_net": _parse_num(item[23]),
        })
    return pd.DataFrame(rows)


def _trading_dates_in_range(start: str, end: str) -> list[str]:
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt   = datetime.strptime(end,   "%Y-%m-%d")
    dates = []
    cur = start_dt
    while cur <= end_dt:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return dates


def fetch_and_save(start: str, end: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dates = _trading_dates_in_range(start, end)
    total = len(dates)
    success = 0
    skip = 0

    for i, date_str in enumerate(dates, 1):
        out_file = OUTPUT_DIR / f"{date_str}.parquet"
        if out_file.exists():
            skip += 1
            if skip % 50 == 0:
                print(f"[{i:3d}/{total}] skipped {skip} files so far...")
            continue

        dt_disp = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
        print(f"[{i:3d}/{total}] {dt_disp} ", end="", flush=True)

        twse_df = fetch_twse_institutional(date_str)
        tpex_df = fetch_tpex_institutional(date_str)

        frames = [df for df in [twse_df, tpex_df] if not df.empty]
        if not frames:
            print("(no data - holiday?)")
            # create empty marker to avoid re-fetching
            pd.DataFrame().to_parquet(out_file, index=False)
            continue

        combined = pd.concat(frames, ignore_index=True)
        combined["trade_date"] = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
        combined.to_parquet(out_file, index=False)
        n_twse = len(twse_df)
        n_tpex = len(tpex_df)
        print(f"OK (TWSE:{n_twse} TPEX:{n_tpex})")
        success += 1

    print(f"\n完成: {success} 天新下載, {skip} 天已跳過 (共 {total} 天)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end",   required=True)
    args = parser.parse_args()
    fetch_and_save(args.start, args.end)
