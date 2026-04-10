#!/usr/bin/env python3
"""
台股資料抓取腳本 — 從 FinMind API 取得歷史資料並存成專案需要的 CSV 格式。

使用方式:
    python data_fetcher.py --start 2024-01-01 --end 2026-02-14
    python data_fetcher.py --start 2024-01-01 --end 2026-02-14 --token YOUR_FINMIND_TOKEN
    python data_fetcher.py --only prices         # 只抓行情
    python data_fetcher.py --only index           # 只抓指數
    python data_fetcher.py --only fundamentals    # 只抓基本面
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

try:
    import requests
except ImportError:
    print("需要安裝 requests: pip install requests")
    sys.exit(1)

BASE_URL = "https://api.finmindtrade.com/api/v4/data"
DATA_DIR = Path(__file__).parent / "data" / "ingest"

# ── 通用 HTTP 工具 ──────────────────────────────────────────────

REQUEST_INTERVAL = 4.0  # 每次請求間隔秒數
_last_request_time = 0.0


def _throttle():
    """確保每次請求之間至少間隔 REQUEST_INTERVAL 秒。"""
    global _last_request_time
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < REQUEST_INTERVAL:
        time.sleep(REQUEST_INTERVAL - elapsed)
    _last_request_time = time.time()


def api_get(params: dict, token: str | None = None, retries: int = 3) -> list[dict]:
    """呼叫 FinMind API 並回傳 data 陣列，含重試機制。"""
    if token:
        params["token"] = token
    for attempt in range(1, retries + 1):
        _throttle()
        try:
            resp = requests.get(BASE_URL, params=params, timeout=30)
            body = resp.json()
        except Exception as e:
            print(f"  [!] 請求失敗 (第 {attempt} 次): {e}")
            if attempt < retries:
                time.sleep(5 * attempt)
                continue
            return []
        status = body.get("status", 0)
        if status == 200:
            return body.get("data", [])
        msg = body.get("msg", "")
        if status == 402 or "rate limit" in msg.lower() or "sponsor" in msg.lower():
            wait = 60 * attempt
            print(f"  [!] 頻率限制，等待 {wait} 秒 ...")
            time.sleep(wait)
            continue
        if "free" in msg.lower() and "level" in msg.lower():
            # 免費版限制，跳過
            return []
        print(f"  [!] API 回應 status={status} msg={msg}")
        if attempt < retries:
            time.sleep(5 * attempt)
            continue
        return []
    return []


# ── 1. 台股每日行情 ─────────────────────────────────────────────

def _is_common_stock(stock_id: str) -> bool:
    """過濾只留一般股票（4 碼數字），排除 ETF/權證/DR/特別股等。"""
    s = stock_id.strip()
    # 一般股票: 4 碼數字 (1101~9999)
    if len(s) == 4 and s.isdigit():
        return True
    # 創新板等: 4 碼數字 (6000 系列)
    return False


def fetch_stock_list(token: str | None = None) -> dict[str, list[dict]]:
    """取得所有上市 (twse) + 上櫃 (tpex) 股票清單，按市場分類。

    只保留一般股票（4 碼數字），排除 ETF、權證、DR、特別股、REITs 等。
    """
    print("[1/3] 抓取股票清單 ...")
    data = api_get({"dataset": "TaiwanStockInfo"}, token)
    result: dict[str, list[dict]] = {"twse": [], "tpex": []}
    skipped = 0
    for row in data:
        market = row.get("type", "").lower()
        if market not in result:
            continue
        sid = row.get("stock_id", "")
        if not _is_common_stock(sid):
            skipped += 1
            continue
        result[market].append(row)
    print(f"  TWSE: {len(result['twse'])} 檔, TPEX: {len(result['tpex'])} 檔 (已過濾 {skipped} 檔 ETF/權證/DR 等)")
    return result


def fetch_stock_prices(
    stock_id: str,
    start: str,
    end: str,
    token: str | None = None,
) -> list[dict]:
    """抓取單一股票在日期範圍內的日行情。"""
    return api_get(
        {
            "dataset": "TaiwanStockPrice",
            "data_id": stock_id,
            "start_date": start,
            "end_date": end,
        },
        token,
    )


def save_daily_prices(
    all_records: list[dict],
    market: str,
    stock_names: dict[str, str],
):
    """將一堆行情記錄按日期拆分存成 CSV。"""
    by_date: dict[str, list[dict]] = defaultdict(list)
    for rec in all_records:
        d = rec.get("date", "")
        if d:
            by_date[d].append(rec)

    out_dir = DATA_DIR / market
    out_dir.mkdir(parents=True, exist_ok=True)

    for trade_date, rows in sorted(by_date.items()):
        csv_path = out_dir / f"{trade_date}.csv"
        # 不覆蓋已存在且有內容的檔案（追加模式：合併新股票進去）
        existing_symbols: set[str] = set()
        existing_rows: list[dict] = []
        if csv_path.exists() and csv_path.stat().st_size > 0:
            with csv_path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for er in reader:
                    existing_symbols.add(er.get("symbol", ""))
                    existing_rows.append(er)

        new_rows = []
        for r in rows:
            symbol = r.get("stock_id", "")
            if symbol in existing_symbols:
                continue
            new_rows.append(
                {
                    "symbol": symbol,
                    "name": stock_names.get(symbol, ""),
                    "open": r.get("open", ""),
                    "high": r.get("max", ""),
                    "low": r.get("min", ""),
                    "close": r.get("close", ""),
                    "volume": r.get("Trading_Volume", ""),
                    "turnover": r.get("Trading_money", ""),
                    "adj_factor": 1.0,
                }
            )

        all_rows = existing_rows + new_rows
        if not all_rows:
            continue

        fieldnames = [
            "symbol", "name", "open", "high", "low", "close",
            "volume", "turnover", "adj_factor",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)


def _done_file(market: str) -> Path:
    return DATA_DIR / market / ".fetched_symbols.txt"


def _already_fetched_symbols(market: str, start: str, end: str) -> set[str]:
    """讀取已查詢過 API 的股票代號清單。"""
    path = _done_file(market)
    if not path.exists():
        return set()
    return set(path.read_text(encoding="utf-8").strip().splitlines())


def _mark_fetched(market: str, symbol: str):
    """記錄已查詢過 API 的股票代號。"""
    path = _done_file(market)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(symbol + "\n")


def run_prices(start: str, end: str, token: str | None = None):
    """主流程：抓取所有上市櫃股票行情。"""
    stock_map = fetch_stock_list(token)

    for market, stocks in stock_map.items():
        stock_ids = [s["stock_id"] for s in stocks]
        stock_names = {s["stock_id"]: s.get("stock_name", "") for s in stocks}
        done = _already_fetched_symbols(market, start, end)
        remaining = [sid for sid in stock_ids if sid not in done]

        total = len(stock_ids)
        skip = len(done)
        print(f"\n[{market.upper()}] 共 {total} 檔, 已完成 {skip} 檔, 剩餘 {len(remaining)} 檔")

        for i, sid in enumerate(remaining, 1):
            pct = (skip + i) / total * 100
            print(f"  ({skip + i}/{total}, {pct:.1f}%) 抓取 {sid} {stock_names.get(sid, '')} ...", end="", flush=True)
            records = fetch_stock_prices(sid, start, end, token)
            if records:
                save_daily_prices(records, market, stock_names)
                print(f" {len(records)} 筆")
            else:
                print(" 無資料")
            _mark_fetched(market, sid)

    print("\n[OK] 股票行情抓取完成")


# ── 2. TAIEX 加權指數 ──────────────────────────────────────────

def run_index(start: str, end: str, token: str | None = None):
    """抓取 TAIEX 每日收盤指數。

    使用 TaiwanVariousIndicators5Seconds，每天一次 API call，
    取當天最後一筆作為收盤價。
    """
    print("\n[2/3] 抓取 TAIEX 指數 ...")
    out_dir = DATA_DIR / "index" / "taiex"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_dt = datetime.strptime(start, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end, "%Y-%m-%d").date()

    # 先確認哪些日期已經有檔案
    existing_dates: set[str] = set()
    for p in out_dir.glob("*.csv"):
        if p.stat().st_size > 0:
            existing_dates.add(p.stem)

    # 產生所有工作日（週一到週五）
    trading_days: list[date] = []
    d = start_dt
    while d <= end_dt:
        if d.weekday() < 5:  # 0=Mon, 4=Fri
            ds = d.strftime("%Y-%m-%d")
            if ds not in existing_dates:
                trading_days.append(d)
        d += timedelta(days=1)

    total = len(trading_days)
    print(f"  需抓取 {total} 個交易日 (已跳過 {len(existing_dates)} 天)")

    consecutive_empty = 0
    for i, td in enumerate(trading_days, 1):
        ds = td.strftime("%Y-%m-%d")
        print(f"  ({i}/{total}) {ds} ...", end="", flush=True)

        data = api_get(
            {"dataset": "TaiwanVariousIndicators5Seconds", "start_date": ds},
            token,
        )
        if not data:
            print(" (非交易日或無資料)")
            consecutive_empty += 1
            if consecutive_empty > 10:
                # 可能到了未來日期
                print("  連續 10 天無資料，停止")
                break
            continue
        consecutive_empty = 0

        # 取最後一筆作為收盤
        last = data[-1]
        close_val = last.get("TAIEX", "")

        csv_path = out_dir / f"{ds}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["index_code", "close"])
            writer.writeheader()
            writer.writerow({"index_code": "TAIEX", "close": close_val})
        print(f" {close_val}")

    print("[OK] TAIEX 指數抓取完成")


# ── 3. 基本面資料 ──────────────────────────────────────────────

def _fetch_financial_statement(
    stock_id: str, start: str, end: str, token: str | None
) -> dict[str, dict]:
    """抓取單一股票的損益表，回傳 {quarter_date: {type: value}}。"""
    data = api_get(
        {
            "dataset": "TaiwanStockFinancialStatements",
            "data_id": stock_id,
            "start_date": start,
            "end_date": end,
        },
        token,
    )
    result: dict[str, dict] = {}
    for row in data:
        d = row.get("date", "")
        t = row.get("type", "")
        v = row.get("value")
        if d and t:
            result.setdefault(d, {})[t] = v
    return result


def _fetch_balance_sheet(
    stock_id: str, start: str, end: str, token: str | None
) -> dict[str, dict]:
    """抓取單一股票的資產負債表，回傳 {quarter_date: {type: value}}。"""
    data = api_get(
        {
            "dataset": "TaiwanStockBalanceSheet",
            "data_id": stock_id,
            "start_date": start,
            "end_date": end,
        },
        token,
    )
    result: dict[str, dict] = {}
    for row in data:
        d = row.get("date", "")
        t = row.get("type", "")
        v = row.get("value")
        if d and t:
            result.setdefault(d, {})[t] = v
    return result


def _fetch_monthly_revenue(
    stock_id: str, start: str, end: str, token: str | None
) -> list[dict]:
    """抓取單一股票的月營收。"""
    return api_get(
        {
            "dataset": "TaiwanStockMonthRevenue",
            "data_id": stock_id,
            "start_date": start,
            "end_date": end,
        },
        token,
    )


def _compute_revenue_yoy(revenue_data: list[dict], quarter_date: str) -> float | None:
    """從月營收計算某季的 revenue_yoy。

    quarter_date 格式 "2024-03-31"，對應 Q1 (1-3 月)。
    """
    dt = datetime.strptime(quarter_date, "%Y-%m-%d").date()
    year = dt.year
    month = dt.month

    # 判斷季度包含哪幾個月
    if month == 3:
        months = [1, 2, 3]
    elif month == 6:
        months = [4, 5, 6]
    elif month == 9:
        months = [7, 8, 9]
    elif month == 12:
        months = [10, 11, 12]
    else:
        return None

    # 建立 {(year, month): revenue} 的查詢表
    rev_map: dict[tuple[int, int], float] = {}
    for r in revenue_data:
        ry = r.get("revenue_year")
        rm = r.get("revenue_month")
        rv = r.get("revenue")
        if ry and rm and rv is not None:
            rev_map[(int(ry), int(rm))] = float(rv)

    current = sum(rev_map.get((year, m), 0) for m in months)
    previous = sum(rev_map.get((year - 1, m), 0) for m in months)

    if previous == 0:
        return None
    return (current - previous) / previous


def run_fundamentals(start: str, end: str, token: str | None = None):
    """抓取基本面資料：EPS、ROE（計算）、revenue_yoy（計算）。"""
    print("\n[3/3] 抓取基本面資料 ...")

    out_path = DATA_DIR / "fundamentals.csv"

    # 讀取已完成的股票
    done_symbols: set[str] = set()
    existing_rows: list[dict] = []
    if out_path.exists() and out_path.stat().st_size > 0:
        with out_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_rows.append(row)
                done_symbols.add(row.get("symbol", ""))

    # 取股票清單 — 只取有行情資料的股票
    all_symbols: set[str] = set()
    for market_dir in [DATA_DIR / "twse", DATA_DIR / "tpex"]:
        if market_dir.exists():
            for csv_file in market_dir.glob("*.csv"):
                if csv_file.stat().st_size == 0:
                    continue
                with csv_file.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        s = row.get("symbol", "").strip()
                        if s:
                            all_symbols.add(s)
                break  # 只讀一個日期檔案就夠了

    if not all_symbols:
        # 如果沒有行情資料，從 API 抓前 100 大股
        print("  沒有行情資料，抓取主要股票清單 ...")
        stock_map = fetch_stock_list(token)
        for market_stocks in stock_map.values():
            for s in market_stocks[:50]:
                all_symbols.add(s["stock_id"])

    remaining = sorted(all_symbols - done_symbols)
    total = len(all_symbols)
    skip = len(done_symbols)
    print(f"  共 {total} 檔股票, 已完成 {skip} 檔, 剩餘 {len(remaining)} 檔")

    # 用更早的起始日期來取得完整營收 YoY 計算所需的前一年資料
    start_dt = datetime.strptime(start, "%Y-%m-%d").date()
    extended_start = date(start_dt.year - 1, 1, 1).strftime("%Y-%m-%d")

    fieldnames = ["symbol", "report_date", "announce_date", "roe", "eps", "revenue_yoy"]
    new_rows: list[dict] = []

    for i, sid in enumerate(remaining, 1):
        pct = (skip + i) / total * 100
        print(f"  ({skip + i}/{total}, {pct:.1f}%) {sid} ...", end="", flush=True)

        fin_stmt = _fetch_financial_statement(sid, extended_start, end, token)
        bal_sheet = _fetch_balance_sheet(sid, extended_start, end, token)
        revenue_data = _fetch_monthly_revenue(sid, extended_start, end, token)

        if not fin_stmt:
            print(" 無財報資料")
            continue

        count = 0
        for quarter_date in sorted(fin_stmt.keys()):
            # 只保留在請求範圍內的季度
            if quarter_date < start:
                continue

            fs = fin_stmt.get(quarter_date, {})
            bs = bal_sheet.get(quarter_date, {})

            eps = fs.get("EPS")
            net_income = fs.get("IncomeAfterTaxes")
            equity = bs.get("Equity")

            roe = None
            if net_income is not None and equity is not None and equity != 0:
                roe = round(float(net_income) / float(equity), 4)

            rev_yoy = _compute_revenue_yoy(revenue_data, quarter_date)
            if rev_yoy is not None:
                rev_yoy = round(rev_yoy, 4)

            # announce_date: 季報通常在季度結束後 1-2 個月公布
            # Q1 (03-31) → 05-15, Q2 (06-30) → 08-14
            # Q3 (09-30) → 11-14, Q4 (12-31) → 03-31 次年
            qd = datetime.strptime(quarter_date, "%Y-%m-%d").date()
            if qd.month == 3:
                announce = date(qd.year, 5, 15)
            elif qd.month == 6:
                announce = date(qd.year, 8, 14)
            elif qd.month == 9:
                announce = date(qd.year, 11, 14)
            elif qd.month == 12:
                announce = date(qd.year + 1, 3, 31)
            else:
                announce = qd + timedelta(days=60)

            new_rows.append(
                {
                    "symbol": sid,
                    "report_date": quarter_date,
                    "announce_date": announce.strftime("%Y-%m-%d"),
                    "roe": roe if roe is not None else "",
                    "eps": eps if eps is not None else "",
                    "revenue_yoy": rev_yoy if rev_yoy is not None else "",
                }
            )
            count += 1

        print(f" {count} 季")

        # 每 20 檔存一次（斷點續傳）
        if i % 20 == 0 and new_rows:
            _save_fundamentals(out_path, fieldnames, existing_rows + new_rows)

    # 最終存檔
    _save_fundamentals(out_path, fieldnames, existing_rows + new_rows)
    print("[OK] 基本面資料抓取完成")


def _save_fundamentals(path: Path, fieldnames: list[str], rows: list[dict]):
    """存檔基本面 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── 主程式 ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="台股資料抓取腳本 — 從 FinMind API 取得歷史資料"
    )
    parser.add_argument("--start", required=True, help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="結束日期 YYYY-MM-DD")
    parser.add_argument("--token", default=None, help="FinMind API token (可選，有的話額度更高)")
    parser.add_argument(
        "--only",
        choices=["prices", "index", "fundamentals"],
        default=None,
        help="只執行指定的抓取任務",
    )
    args = parser.parse_args()

    print(f"=== 台股資料抓取 ===")
    print(f"日期範圍: {args.start} ~ {args.end}")
    print(f"Token: {'有' if args.token else '無 (免費額度 300 次/小時)'}")
    print(f"資料目錄: {DATA_DIR.resolve()}")
    print()

    if args.only is None or args.only == "prices":
        run_prices(args.start, args.end, args.token)
    if args.only is None or args.only == "index":
        run_index(args.start, args.end, args.token)
    if args.only is None or args.only == "fundamentals":
        run_fundamentals(args.start, args.end, args.token)

    print("\n=== 全部完成 ===")


if __name__ == "__main__":
    main()
