"""
自動更新 Pipeline — 一鍵抓取股價 + 法人資料 + 融資融券資料 + 重建特徵快取。

完整流程:
  1. 偵測今天日期 vs DB 最新日期 → 計算需補齊的交易日
  2. 下載缺漏交易日的股價 CSV（TWSE + TPEX + TAIEX）
  3. 匯入 CSV 到 DB（ingest_eod + ingest_index）
  4. 下載缺漏交易日的法人買賣超 parquet
  5. 下載缺漏交易日的融資融券 parquet
  6. 重建特徵快取（從 2022-01-01 起算，保留足夠 MA 200 lookback）
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from app.config import get_settings
from app.db import get_engine
from app.feature_store import sync_offline_feature_store
from app.features import build_features, materialize_instrument_metadata
from app.ingest import ingest_eod, ingest_fundamentals, ingest_index, ingest_instrument_metadata
from app.sentiment import get_latest_sentiment_date, materialize_sentiment_features
from app.survivorship import infer_delist_events, sync_corporate_actions_from_csv, sync_delistings_from_csv


# ── 資料更新進度追蹤（thread-safe）────────────────────────────────
_progress: dict = {
    "running": False,
    "percent": 0,
    "message": "閒置",
    "done": True,
    "error": None,
    "result": None,
}
_progress_lock = threading.Lock()

# ── 模型重新訓練進度追蹤（thread-safe）────────────────────────────
_retrain_progress: dict = {
    "running": False,
    "percent": 0,
    "message": "閒置",
    "done": True,
    "error": None,
    "result": None,
}
_retrain_lock = threading.Lock()


def get_progress() -> dict:
    """回傳目前 pipeline 執行進度（供 API 查詢）。"""
    with _progress_lock:
        return dict(_progress)


def _set_progress(percent: int, message: str) -> None:
    with _progress_lock:
        _progress["percent"] = percent
        _progress["message"] = message
        _progress["running"] = True
        _progress["done"] = False
        _progress["error"] = None


def _set_done(result: dict) -> None:
    with _progress_lock:
        _progress["percent"] = 100
        _progress["message"] = "✅ 更新完成！"
        _progress["running"] = False
        _progress["done"] = True
        _progress["result"] = result


def _set_error(err: str) -> None:
    with _progress_lock:
        _progress["running"] = False
        _progress["done"] = True
        _progress["error"] = err


def run_update_async() -> None:
    """在背景 Thread 啟動 update_data()；若已在執行中則忽略。"""
    with _progress_lock:
        if _progress.get("running"):
            return
        _progress.update({"running": True, "percent": 0, "message": "啟動中...",
                           "done": False, "error": None, "result": None})

    def _run():
        try:
            result = update_data()
            _set_done(result)
        except Exception as e:
            _set_error(str(e))

    threading.Thread(target=_run, daemon=True).start()


# ── 模型訓練 helpers ───────────────────────────────────────────────

def get_retrain_progress() -> dict:
    """回傳目前模型訓練進度。"""
    with _retrain_lock:
        return dict(_retrain_progress)


def _set_retrain_progress(percent: int, message: str) -> None:
    with _retrain_lock:
        _retrain_progress["percent"] = percent
        _retrain_progress["message"] = message
        _retrain_progress["running"] = True
        _retrain_progress["done"] = False
        _retrain_progress["error"] = None


def _set_retrain_done(result: dict) -> None:
    with _retrain_lock:
        _retrain_progress["percent"] = 100
        _retrain_progress["message"] = "✅ 訓練完成！"
        _retrain_progress["running"] = False
        _retrain_progress["done"] = True
        _retrain_progress["result"] = result


def _set_retrain_error(err: str) -> None:
    with _retrain_lock:
        _retrain_progress["running"] = False
        _retrain_progress["done"] = True
        _retrain_progress["error"] = err


def run_retrain_async(train_window_days: int = 480, test_window_days: int = 60) -> None:
    """在背景 Thread 啟動模型重新訓練；若已在執行中則忽略。"""
    with _retrain_lock:
        if _retrain_progress.get("running"):
            return
        _retrain_progress.update({
            "running": True, "percent": 0, "message": "初始化訓練...",
            "done": False, "error": None, "result": None,
        })

    def _run():
        try:
            from app.hybrid_train import TrainParams, train_hybrid
            _set_retrain_progress(5, "載入訓練資料集...")
            latest = get_latest_feature_date() or get_latest_db_date()
            end_str   = str(latest)          if latest else date.today().isoformat()
            start_str = str(date(2022, 1, 1))
            params = TrainParams(
                start=start_str,
                end=end_str,
                horizon=20,
                step_days=60,
                train_window_days=train_window_days,
                test_window_days=test_window_days,
            )
            _set_retrain_progress(15, "開始 Walk-Forward 訓練（共多個 fold）...")
            result = train_hybrid(params)
            _set_retrain_done(result)
        except Exception as e:
            _set_retrain_error(str(e))

    threading.Thread(target=_run, daemon=True).start()


# ── 日期查詢 ──────────────────────────────────────────────────────

def get_latest_db_date() -> date | None:
    """DB 中最新的 EOD 收盤日。"""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT MAX(trade_date) FROM eod_prices"))
            val = result.fetchone()[0]
        return val if val else None
    except Exception:
        return None


def _latest_parquet_date(dir_name: str) -> date | None:
    """回傳指定 data 子目錄中最新的 YYYYMMDD.parquet 檔案日期。"""
    for candidate in (Path(f"/app/data/{dir_name}"), Path(f"data/{dir_name}")):
        if candidate.exists():
            files = sorted(candidate.glob("*.parquet"))
            if files:
                try:
                    stem = files[-1].stem
                    return date(int(stem[:4]), int(stem[4:6]), int(stem[6:8]))
                except Exception:
                    pass
    return None


def get_latest_inst_date() -> date | None:
    """本地 institutional parquet 最新日期 (檔名格式 YYYYMMDD.parquet)。"""
    return _latest_parquet_date("institutional")


def get_latest_margin_date() -> date | None:
    """本地 margin parquet 最新日期 (檔名格式 YYYYMMDD.parquet)。"""
    return _latest_parquet_date("margin")


def get_latest_feature_date() -> date | None:
    """特徵快取中最新的交易日。"""
    try:
        settings = get_settings()
        features_path = Path(settings.feature_cache_dir) / "features_daily"
        if not features_path.exists():
            return None
        df = pd.read_parquet(features_path, columns=["trade_date"])
        if df.empty:
            return None
        dates = sorted(df["trade_date"].astype(str).unique().tolist())
        return date.fromisoformat(dates[-1])
    except Exception:
        return None


# ── 目標日期計算 ─────────────────────────────────────────────────

def _target_end_date() -> date:
    """
    計算本次更新的目標截止日：
    - 台股收盤 13:30，資料通常 15:00 後可查
    - 若現在（UTC+8）已過 15:30，目標為今天；否則為昨天
    """
    now_tw = datetime.utcnow() + timedelta(hours=8)
    cutoff = now_tw.replace(hour=15, minute=30, second=0, microsecond=0)
    if now_tw >= cutoff:
        return now_tw.date()
    return (now_tw - timedelta(days=1)).date()


def _weekdays_between(start: date, end: date) -> list[date]:
    """回傳 start（含）到 end（含）之間的所有週一~週五。"""
    days, d = [], start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


# ── 股價下載 + 匯入 ──────────────────────────────────────────────

def _find_fast_fetcher() -> Path | None:
    candidates = [
        Path("/app/data_fetcher_prices_fast.py"),
        Path(__file__).parent.parent / "data_fetcher_prices_fast.py",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _download_and_ingest_prices(
    dates: list[date],
    progress_cb=None,          # callback(percent: int, message: str)
    pct_start: int = 5,        # 此步驟在整體進度的起始 %
    pct_end: int = 42,         # 此步驟在整體進度的結束 %
) -> dict:
    """
    下載並匯入股價：
    1. 先匯入 twse 目錄中已存在但 DB 尚未有的 CSV（處理之前下載但未匯入的情況）
    2. 執行一次下載取得 TWSE 最新可用交易日資料
    3. 匯入新下載的 CSV

    注意：TWSE STOCK_DAY_ALL 永遠回傳最新可用交易日資料，
    因此實際取得的日期可能與請求日期不同。
    """
    script = _find_fast_fetcher()
    if script is None:
        return {"error": "找不到 data_fetcher_prices_fast.py"}

    data_dir = Path("/app/data/ingest")
    if not data_dir.exists():
        data_dir = Path("data/ingest")

    twse_dir = data_dir / "twse"
    new_days = 0
    errors: list[str] = []
    ingested_dates: set[str] = set()

    # ── Step A: 匯入 twse 目錄中已存在但尚未入 DB 的 CSV ────────
    db_before_str = (get_latest_db_date() or date(2000, 1, 1)).isoformat()
    if twse_dir.exists():
        for csv_f in sorted(twse_dir.glob("*.csv")):
            d_str = csv_f.stem
            if d_str > db_before_str and csv_f.stat().st_size > 100:
                if progress_cb:
                    progress_cb(pct_start, f"匯入已存在的股價資料 {d_str}...")
                try:
                    n_twse = ingest_eod(d_str, "twse")
                    n_tpex = ingest_eod(d_str, "tpex")
                    n_idx  = ingest_index(d_str, "TAIEX")
                except Exception as e:
                    errors.append(f"{d_str}: ingest failed: {e}")
                    continue
                new_days += 1
                ingested_dates.add(d_str)
                print(f"  [OK] {d_str} (pre-existing): TWSE={n_twse} TPEX={n_tpex} TAIEX={n_idx}")

    # ── Step B: 下載最新可用資料並匯入 ──────────────────────────
    if not dates:
        return {"new_days": new_days, "skipped_non_trading": 0, "errors": errors}

    if progress_cb:
        progress_cb(pct_start + 5, "下載最新股價資料...")

    # 紀錄下載前的 CSV 集合，以偵測新增檔案
    existing_before: set[str] = {
        f.stem for f in twse_dir.glob("*.csv") if f.stat().st_size > 100
    } if twse_dir.exists() else set()

    # 用最近的候選日期觸發下載（TWSE 只回傳最新，無論傳入哪個日期）
    latest_candidate = dates[-1]
    cmd = [sys.executable, str(script), "--date", latest_candidate.isoformat()]
    dl_result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if dl_result.returncode != 0:
        errors.append(f"download: {dl_result.stderr[-200:]}")
    else:
        if twse_dir.exists():
            current_csvs = {
                f.stem for f in twse_dir.glob("*.csv") if f.stat().st_size > 100
            }
        else:
            current_csvs = set()
        new_csvs = current_csvs - existing_before - ingested_dates

        for actual_date_str in sorted(new_csvs):
            if progress_cb:
                progress_cb(pct_end - 5, f"匯入股價 {actual_date_str}...")
            try:
                n_twse = ingest_eod(actual_date_str, "twse")
                n_tpex = ingest_eod(actual_date_str, "tpex")
                n_idx  = ingest_index(actual_date_str, "TAIEX")
            except Exception as e:
                errors.append(f"{actual_date_str}: ingest failed: {e}")
                continue
            new_days += 1
            ingested_dates.add(actual_date_str)
            print(f"  [OK] {actual_date_str}: TWSE={n_twse} TPEX={n_tpex} TAIEX={n_idx}")

    skipped = max(0, len(dates) - new_days)
    return {
        "new_days": new_days,
        "skipped_non_trading": skipped,
        "errors": errors,
    }


# ── 法人資料下載 ────────────────────────────────────────────────

def _download_institutional(start: str, end: str) -> dict:
    """呼叫 data_fetcher_institutional.py 下載法人資料。"""
    candidates = [
        Path("/app/data_fetcher_institutional.py"),
        Path(__file__).parent.parent / "data_fetcher_institutional.py",
    ]
    script = next((p for p in candidates if p.exists()), None)
    if script is None:
        return {"error": "找不到 data_fetcher_institutional.py"}

    cmd = [sys.executable, str(script), "--start", start, "--end", end]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        return {"error": result.stderr[-500:] if result.stderr else "Unknown error"}
    return {"ok": True}


# ── 融資融券資料下載 ────────────────────────────────────────────

def _download_margin(start: str, end: str) -> dict:
    """呼叫 data_fetcher_margin.py 下載融資融券資料。"""
    candidates = [
        Path("/app/data_fetcher_margin.py"),
        Path(__file__).parent.parent / "data_fetcher_margin.py",
    ]
    script = next((p for p in candidates if p.exists()), None)
    if script is None:
        return {"error": "找不到 data_fetcher_margin.py"}

    cmd = [sys.executable, str(script), "--start", start, "--end", end]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        return {"error": result.stderr[-500:] if result.stderr else "Unknown error"}
    return {"ok": True}


def _ingest_local_fundamentals() -> dict:
    """Import bundled fundamentals CSV into the DB when available."""
    candidates = [
        Path("/app/data/ingest/fundamentals.csv"),
        Path(__file__).parent.parent / "data" / "ingest" / "fundamentals.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        return {"error": "fundamentals.csv not found"}

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    if df.empty:
        return {"ok": True, "rows": 0}

    rows = ingest_fundamentals(df.to_dict(orient="records"))
    return {"ok": True, "rows": rows}


def _ingest_local_instrument_metadata() -> dict:
    candidates = [
        Path("/app/data/ingest/instrument_metadata.csv"),
        Path(__file__).parent.parent / "data" / "ingest" / "instrument_metadata.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        return {"error": "instrument_metadata.csv not found"}

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    if df.empty:
        return {"ok": True, "rows": 0}

    rows = ingest_instrument_metadata(df.to_dict(orient="records"))
    return {"ok": True, "rows": rows}


# ── 完整更新 Pipeline ───────────────────────────────────────────

FEATURE_REBUILD_START = "2022-01-01"   # 保留足夠的 MA200 lookback


def update_data() -> dict:
    """
    一鍵完整更新，回傳進度字典。
    Steps: 股價下載→匯入DB → 法人資料下載 → 融資融券下載 → 特徵快取重建

    進度百分比配置：
      0–4%   : 初始化 / 計算日期範圍
      5–42%  : 下載 + 匯入股價（每個候選日等比例）
      43–49% : 確認 DB 更新
      50–62% : 下載法人資料
      63–75% : 下載融資融券資料
      76–97% : 重建特徵快取
      98–100%: 收尾
    """
    t0 = time.time()
    status: dict = {}

    # ── Step 0: 計算目標截止日 ─────────────────────────────────────
    _set_progress(2, "計算更新範圍...")
    target_end = _target_end_date()
    status["target_end"] = str(target_end)

    # ── Step 1: 下載並匯入新股價 ──────────────────────────────────
    latest_db = get_latest_db_date()
    status["db_before"] = str(latest_db) if latest_db else None

    if latest_db is None or latest_db < target_end:
        fetch_start = (latest_db + timedelta(days=1)) if latest_db else date(2022, 1, 1)
        candidates = _weekdays_between(fetch_start, target_end)

        if candidates:
            _set_progress(5, f"開始下載 {len(candidates)} 個候選交易日股價...")
            print(f"[pipeline] 嘗試下載 {len(candidates)} 個候選交易日股價...")
            price_result = _download_and_ingest_prices(
                candidates,
                progress_cb=_set_progress,
                pct_start=5,
                pct_end=42,
            )
            new_days = price_result.get("new_days", 0)
            skipped  = price_result.get("skipped_non_trading", 0)
            errs     = price_result.get("errors", [])

            _set_progress(43, "確認資料庫更新...")
            latest_db_new = get_latest_db_date()
            status["prices_status"] = (
                f"✅ 新增 {new_days} 個交易日"
                f"（跳過 {skipped} 個非交易日）"
            )
            if errs:
                status["prices_status"] += f" ⚠️ {len(errs)} 個錯誤"
            status["db_after"] = str(latest_db_new) if latest_db_new else None
            latest_db = latest_db_new
        else:
            status["prices_status"] = "✅ 股價已是最新"
            status["db_after"] = str(latest_db)
    else:
        _set_progress(43, "股價已是最新，跳過下載...")
        status["prices_status"] = f"✅ 股價已是最新 ({latest_db})"
        status["db_after"] = str(latest_db)

    if latest_db is None:
        return {**status, "error": "資料庫仍無資料", "elapsed_seconds": round(time.time() - t0, 1)}

    # ── Step 2: 法人資料補齊 ──────────────────────────────────────
    _set_progress(50, "檢查法人資料...")
    latest_inst = get_latest_inst_date()
    status["inst_before"] = str(latest_inst) if latest_inst else None
    _extra_data_updated = False  # 追蹤本次是否有新下載法人/融資融券資料

    if latest_inst is None or latest_inst < latest_db:
        inst_start = (latest_inst + timedelta(days=1)) if latest_inst else date(2022, 1, 1)
        _set_progress(52, f"下載法人資料 {inst_start} → {latest_db}...")
        print(f"[pipeline] 下載法人資料 {inst_start} → {latest_db}...")
        inst_result = _download_institutional(str(inst_start), str(latest_db))
        if "error" in inst_result:
            status["inst_status"] = f"⚠️ 下載失敗: {inst_result['error']}"
        else:
            new_inst = get_latest_inst_date()
            status["inst_status"] = f"✅ 已下載 {inst_start} → {latest_db}"
            status["inst_after"]  = str(new_inst) if new_inst else None
            _extra_data_updated = True
    else:
        status["inst_status"] = f"✅ 法人資料已是最新 ({latest_inst})"
        status["inst_after"]  = str(latest_inst)

    # ── Step 3: 融資融券資料補齊 ──────────────────────────────────
    _set_progress(63, "檢查融資融券資料...")
    latest_margin = get_latest_margin_date()
    status["margin_before"] = str(latest_margin) if latest_margin else None

    if latest_margin is None or latest_margin < latest_db:
        margin_start = (latest_margin + timedelta(days=1)) if latest_margin else date(2022, 1, 1)
        _set_progress(65, f"下載融資融券資料 {margin_start} → {latest_db}...")
        print(f"[pipeline] 下載融資融券資料 {margin_start} → {latest_db}...")
        margin_result = _download_margin(str(margin_start), str(latest_db))
        if "error" in margin_result:
            status["margin_status"] = f"⚠️ 下載失敗: {margin_result['error']}"
        else:
            new_margin = get_latest_margin_date()
            status["margin_status"] = f"✅ 已下載 {margin_start} → {latest_db}"
            status["margin_after"]  = str(new_margin) if new_margin else None
            _extra_data_updated = True
    else:
        status["margin_status"] = f"✅ 融資融券資料已是最新 ({latest_margin})"
        status["margin_after"]  = str(latest_margin)

    # Step 3.5: bundled fundamentals feed the quality/growth factors.
    _set_progress(72, "匯入基本面資料...")
    try:
        fundamentals_result = _ingest_local_fundamentals()
        if "error" in fundamentals_result:
            status["fundamentals_status"] = f"⚠️ 基本面匯入失敗: {fundamentals_result['error']}"
        else:
            status["fundamentals_status"] = f"✅ 基本面匯入完成，共 {fundamentals_result.get('rows', 0):,} 筆"
    except Exception as e:
        status["fundamentals_status"] = f"⚠️ 基本面匯入失敗: {e}"

    # ── Step 4: 特徵快取重建 ──────────────────────────────────────
    _set_progress(76, "檢查特徵快取...")
    latest_feat = get_latest_feature_date()
    status["feat_before"] = str(latest_feat) if latest_feat else None

    if latest_feat is None or latest_feat < latest_db or _extra_data_updated:
        _set_progress(78, f"重建特徵快取（{FEATURE_REBUILD_START} → {latest_db}，需要數分鐘）...")
        print(f"[pipeline] 重建特徵快取 {FEATURE_REBUILD_START} → {latest_db}...")
        try:
            n = build_features(FEATURE_REBUILD_START, str(latest_db))
            new_feat = get_latest_feature_date()
            status["features_status"]    = f"✅ 特徵重建完成，共 {n:,} 筆"
            status["latest_feature_date"] = str(new_feat) if new_feat else str(latest_db)
        except Exception as e:
            status["features_status"]    = f"⚠️ 特徵重建失敗: {e}"
            status["latest_feature_date"] = str(latest_feat) if latest_feat else None
    else:
        status["features_status"]    = f"✅ 特徵快取已是最新 ({latest_feat})"
        status["latest_feature_date"] = str(latest_feat)

    _set_progress(98, "整理結果...")
    status["elapsed_seconds"] = round(time.time() - t0, 1)
    return status


def update_data() -> dict:
    """Run the daily update pipeline and return a structured status summary."""
    t0 = time.time()
    status: dict[str, object] = {}

    _set_progress(2, "計算更新範圍...")
    target_end = _target_end_date()
    status["target_end"] = str(target_end)

    latest_db = get_latest_db_date()
    status["db_before"] = str(latest_db) if latest_db else None

    if latest_db is None or latest_db < target_end:
        fetch_start = (latest_db + timedelta(days=1)) if latest_db else date(2022, 1, 1)
        candidates = _weekdays_between(fetch_start, target_end)
        if candidates:
            _set_progress(5, f"下載並匯入 {len(candidates)} 個交易日...")
            price_result = _download_and_ingest_prices(
                candidates,
                progress_cb=_set_progress,
                pct_start=5,
                pct_end=42,
            )
            latest_db = get_latest_db_date()
            status["prices_status"] = {
                "status": "ok",
                "new_days": int(price_result.get("new_days", 0) or 0),
                "skipped_non_trading": int(price_result.get("skipped_non_trading", 0) or 0),
                "errors": list(price_result.get("errors", []) or []),
            }
        else:
            status["prices_status"] = {"status": "up_to_date", "reason": "no_missing_weekdays"}
    else:
        status["prices_status"] = {"status": "up_to_date", "latest_db": str(latest_db)}

    status["db_after"] = str(latest_db) if latest_db else None
    if latest_db is None:
        status["error"] = "database is still empty after price update"
        status["elapsed_seconds"] = round(time.time() - t0, 1)
        return status

    _extra_data_updated = False

    _set_progress(50, "同步法人資料...")
    latest_inst = get_latest_inst_date()
    status["inst_before"] = str(latest_inst) if latest_inst else None
    if latest_inst is None or latest_inst < latest_db:
        inst_start = (latest_inst + timedelta(days=1)) if latest_inst else date(2022, 1, 1)
        inst_result = _download_institutional(str(inst_start), str(latest_db))
        if "error" in inst_result:
            status["inst_status"] = {"status": "error", "message": inst_result["error"]}
        else:
            _extra_data_updated = True
            latest_inst = get_latest_inst_date()
            status["inst_status"] = {"status": "ok", "start": str(inst_start), "end": str(latest_db)}
    else:
        status["inst_status"] = {"status": "up_to_date", "latest": str(latest_inst)}
    status["inst_after"] = str(latest_inst) if latest_inst else None

    _set_progress(63, "同步融資融券資料...")
    latest_margin = get_latest_margin_date()
    status["margin_before"] = str(latest_margin) if latest_margin else None
    if latest_margin is None or latest_margin < latest_db:
        margin_start = (latest_margin + timedelta(days=1)) if latest_margin else date(2022, 1, 1)
        margin_result = _download_margin(str(margin_start), str(latest_db))
        if "error" in margin_result:
            status["margin_status"] = {"status": "error", "message": margin_result["error"]}
        else:
            _extra_data_updated = True
            latest_margin = get_latest_margin_date()
            status["margin_status"] = {"status": "ok", "start": str(margin_start), "end": str(latest_db)}
    else:
        status["margin_status"] = {"status": "up_to_date", "latest": str(latest_margin)}
    status["margin_after"] = str(latest_margin) if latest_margin else None

    _set_progress(72, "同步基本面與 universe 事件...")
    try:
        fundamentals_result = _ingest_local_fundamentals()
        if "error" in fundamentals_result:
            status["fundamentals_status"] = {"status": "error", "message": fundamentals_result["error"]}
        else:
            if fundamentals_result.get("rows", 0):
                _extra_data_updated = True
            status["fundamentals_status"] = {
                "status": "ok",
                "rows": int(fundamentals_result.get("rows", 0) or 0),
            }
    except Exception as exc:
        status["fundamentals_status"] = {"status": "error", "message": str(exc)}

    try:
        metadata_result = _ingest_local_instrument_metadata()
        if "error" in metadata_result:
            status["instrument_metadata_import_status"] = {
                "status": "error",
                "message": metadata_result["error"],
            }
        else:
            if metadata_result.get("rows", 0):
                _extra_data_updated = True
            status["instrument_metadata_import_status"] = {
                "status": "ok",
                "rows": int(metadata_result.get("rows", 0) or 0),
            }
    except Exception as exc:
        status["instrument_metadata_import_status"] = {"status": "error", "message": str(exc)}

    try:
        status["delistings_status"] = {
            "status": "ok",
            "csv_synced": int(sync_delistings_from_csv() or 0),
            "inferred": int(infer_delist_events(as_of_date=str(latest_db)) or 0),
        }
    except Exception as exc:
        status["delistings_status"] = {"status": "error", "message": str(exc)}

    try:
        status["corporate_actions_status"] = {
            "status": "ok",
            "rows": int(sync_corporate_actions_from_csv() or 0),
        }
    except Exception as exc:
        status["corporate_actions_status"] = {"status": "error", "message": str(exc)}

    latest_feat = get_latest_feature_date()
    status["feat_before"] = str(latest_feat) if latest_feat else None
    feature_rebuild_start = FEATURE_REBUILD_START
    if not _extra_data_updated and latest_feat is not None and latest_feat < latest_db:
        feature_rebuild_start = str(latest_feat + timedelta(days=1))

    _set_progress(76, "同步情緒與 metadata 快照...")
    try:
        latest_sent = get_latest_sentiment_date()
        status["sentiment_before"] = str(latest_sent) if latest_sent else None
        sentiment_start = None
        if latest_sent is None:
            sentiment_start = feature_rebuild_start
        elif latest_sent < latest_db:
            sentiment_start = str(latest_sent + timedelta(days=1))

        if sentiment_start is not None and sentiment_start <= str(latest_db):
            sentiment_result = materialize_sentiment_features(
                sentiment_start,
                str(latest_db),
                symbol_limit=300,
                use_finbert=False,
                ptt_pages=1,
            )
            status["sentiment_status"] = {"status": "ok", **sentiment_result}
        else:
            status["sentiment_status"] = {
                "status": "up_to_date",
                "latest": str(latest_sent) if latest_sent else None,
            }
    except Exception as exc:
        status["sentiment_status"] = {"status": "error", "message": str(exc)}

    try:
        status["universe_metadata_status"] = materialize_instrument_metadata(
            feature_rebuild_start,
            str(latest_db),
        )
    except Exception as exc:
        status["universe_metadata_status"] = {"status": "error", "message": str(exc)}

    _set_progress(82, "重建特徵與 offline feature store...")
    if latest_feat is None or latest_feat < latest_db or _extra_data_updated:
        try:
            rebuilt_rows = build_features(feature_rebuild_start, str(latest_db))
            latest_feat = get_latest_feature_date()
            status["features_status"] = {
                "status": "ok",
                "rows": int(rebuilt_rows),
                "start": feature_rebuild_start,
                "end": str(latest_db),
            }
            status["latest_feature_date"] = str(latest_feat) if latest_feat else str(latest_db)
            status["offline_feature_store_status"] = sync_offline_feature_store(
                feature_rebuild_start,
                str(latest_db),
            )
        except Exception as exc:
            status["features_status"] = {"status": "error", "message": str(exc)}
            status["latest_feature_date"] = str(latest_feat) if latest_feat else None
            status["offline_feature_store_status"] = {"status": "error", "message": str(exc)}
    else:
        status["features_status"] = {"status": "up_to_date", "latest": str(latest_feat)}
        status["latest_feature_date"] = str(latest_feat)
        try:
            status["offline_feature_store_status"] = sync_offline_feature_store(
                str(latest_feat),
                str(latest_feat),
            )
        except Exception as exc:
            status["offline_feature_store_status"] = {"status": "error", "message": str(exc)}

    _set_progress(98, "完成收尾...")
    status["elapsed_seconds"] = round(time.time() - t0, 1)
    return status
