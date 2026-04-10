#!/usr/bin/env python3
"""
融資融券資料抓取 — 從 TWSE / TPEX 官方 API 下載每日融資融券餘額並存成 parquet。

TWSE: TWT93U（上市融資融券日報，15欄）
      index 0=symbol, 6=融資餘額, 11=融券餘額
TPEX: margin_bal_result（上櫃融資融券日報，20欄）
      index 0=symbol, 6=融資餘額, 14=融券餘額

使用方式:
    python data_fetcher_margin.py --start 2024-07-01 --end 2026-03-19
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

OUTPUT_DIR = Path(__file__).parent / "data" / "margin"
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
        return float(str(s).replace(",", "").replace("--", "0").replace(" ", "").strip())
    except (ValueError, TypeError):
        return 0.0


def fetch_twse_margin(date_str: str) -> pd.DataFrame:
    """
    TWSE TWT93U 融資融券日報（上市）
    Columns: [0]symbol [1]name
             [2]融資買進 [3]融資賣出 [4]融資現金償還 [5]融資限額 [6]融資餘額
             [7]融資限額千元 [8]融券賣出 [9]融券買進 [10]融券現金償還
             [11]融券餘額 [12]融券限額 [13]資券相抵 [14]備註
    """
    url = "https://www.twse.com.tw/rwd/zh/marginTrading/TWT93U"
    data = _get_json(url, params={"date": date_str, "response": "json"})
    if not data or data.get("stat") not in ("OK", "ok"):
        return pd.DataFrame()

    raw = data.get("data", [])
    rows = []
    for item in raw:
        if len(item) < 12:
            continue
        symbol = str(item[0]).strip()
        if not symbol or not symbol[0].isdigit():
            continue
        rows.append({
            "symbol":         symbol,
            "margin_balance": _parse_num(item[6]),    # 融資餘額（張）
            "short_balance":  _parse_num(item[11]),   # 融券餘額（張）
        })
    return pd.DataFrame(rows)


def fetch_tpex_margin(date_str: str) -> pd.DataFrame:
    """
    TPEX 融資融券日報（上櫃）
    Columns: [0]symbol [1]name
             [2]融資買進 [3]融資賣出 [4]融資現償 [5]前資餘額 [6]今資餘額
             [7]融資限額 [8]資使用率% [9]融資金額
             [10]融券賣出 [11]融券買回 [12]融券現償 [13]前券餘額 [14]今券餘額
             [15]融券限額 [16]券使用率% [17]融券金額 [18]資券相抵 [19]備註
    """
    dt = datetime.strptime(date_str, "%Y%m%d")
    roc_year = dt.year - 1911
    roc_date = f"{roc_year}/{dt.month:02d}/{dt.day:02d}"

    url = "https://www.tpex.org.tw/web/stock/margin_trading/margin_balance/margin_bal_result.php"
    params = {"l": "zh-tw", "o": "json", "d": roc_date, "se": "EW"}
    data = _get_json(url, params=params)
    if not data:
        return pd.DataFrame()

    # Response uses tables format
    tables = data.get("tables", [])
    raw = tables[0].get("data", []) if tables else data.get("aaData", [])

    rows = []
    for item in raw:
        if len(item) < 15:
            continue
        symbol = str(item[0]).strip()
        if not symbol or not symbol[0].isdigit():
            continue
        rows.append({
            "symbol":         symbol,
            "margin_balance": _parse_num(item[6]),    # 今資餘額（張）
            "short_balance":  _parse_num(item[14]),   # 今券餘額（張）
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

        twse_df = fetch_twse_margin(date_str)
        tpex_df = fetch_tpex_margin(date_str)

        frames = [df for df in [twse_df, tpex_df] if not df.empty]
        if not frames:
            print("(no data - holiday?)")
            pd.DataFrame(columns=["symbol", "margin_balance", "short_balance"]).to_parquet(
                out_file, index=False)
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
