"""
dagster_defs.py
===============
TW Stock Recommender — Dagster Software-Defined Assets。

DAG 結構:
  eod_prices ──────────────┐
  institutional_data ───────┼──→ feature_cache ──→ online_feature_store
  margin_data ──────────────┘         │
                                      └──→ ml_model

排程:
  daily_update_schedule  : 週一~五 16:30 台灣時間（08:30 UTC）
                           自動更新原始資料 + 重建特徵快取 + 推送 Redis
  weekly_retrain_schedule: 週六 18:00 台灣時間（10:00 UTC）
                           完整管線 + 重新訓練 LightGBM 模型

Dagster 儲存後端: SQLite（/app/data/dagster/ 或 data/dagster/）
"""
from __future__ import annotations

from datetime import date, timedelta

from dagster import (
    Definitions,
    Output,
    ScheduleDefinition,
    asset,
    define_asset_job,
    get_dagster_logger,
)

# ── 常數 ─────────────────────────────────────────────────────────

FEATURE_REBUILD_START = "2024-07-01"
DEFAULT_TRAIN_START   = "2022-01-01"
TRAIN_HORIZON         = 20   # 預測期（交易日）
TRAIN_STEP_DAYS       = 60   # Walk-Forward 步進天數
TRAIN_WINDOW_DAYS     = 720  # Walk-Forward 訓練視窗
TEST_WINDOW_DAYS      = 60   # Walk-Forward 測試視窗


# ── 原始資料 Assets ────────────────────────────────────────────────

@asset(
    group_name="raw_data",
    description="EOD 股價（TWSE + TPEX + TAIEX 指數）匯入 PostgreSQL",
)
def eod_prices(context) -> Output[dict]:
    """下載並匯入最新股價（TWSE STOCK_DAY_ALL + TPEX + TAIEX index）。"""
    from app.pipeline import (
        _download_and_ingest_prices,
        _target_end_date,
        _weekdays_between,
        get_latest_db_date,
    )

    log = get_dagster_logger()
    target_end = _target_end_date()
    latest_db  = get_latest_db_date()
    log.info(f"目標截止日: {target_end}，DB 最新: {latest_db}")

    if latest_db is not None and latest_db >= target_end:
        log.info("股價已是最新，跳過下載。")
        return Output(
            {"status": "up_to_date", "latest_date": str(latest_db)},
            metadata={"latest_date": str(latest_db), "new_days": 0},
        )

    fetch_start = (latest_db + timedelta(days=1)) if latest_db else date(2022, 1, 1)
    candidates  = _weekdays_between(fetch_start, target_end)
    log.info(f"下載 {len(candidates)} 個候選交易日股價...")
    result   = _download_and_ingest_prices(candidates)
    new_days = result.get("new_days", 0)
    log.info(f"成功匯入 {new_days} 個新交易日。")
    return Output(
        result,
        metadata={"new_days": new_days, "target_end": str(target_end)},
    )


@asset(
    group_name="raw_data",
    description="三大法人每日買賣超 parquet（外資 / 投信 / 自營商）",
)
def institutional_data(context) -> Output[dict]:
    """下載法人買賣超資料到 data/institutional/*.parquet。"""
    from app.pipeline import (
        _download_institutional,
        get_latest_db_date,
        get_latest_inst_date,
    )

    log = get_dagster_logger()
    latest_db   = get_latest_db_date()
    if latest_db is None:
        log.warning("DB 無資料，跳過法人資料下載。")
        return Output({"status": "skipped"}, metadata={})

    latest_inst = get_latest_inst_date()
    if latest_inst is not None and latest_inst >= latest_db:
        log.info(f"法人資料已是最新: {latest_inst}")
        return Output(
            {"status": "up_to_date", "latest_date": str(latest_inst)},
            metadata={"latest_date": str(latest_inst)},
        )

    start = (latest_inst + timedelta(days=1)) if latest_inst else date(2022, 1, 1)
    log.info(f"下載法人資料 {start} → {latest_db}...")
    result      = _download_institutional(str(start), str(latest_db))
    new_latest  = get_latest_inst_date()
    if "error" in result:
        log.error(f"下載失敗: {result['error']}")
    return Output(
        {"status": "ok" if "ok" in result else "error", "latest_date": str(new_latest)},
        metadata={"latest_date": str(new_latest or "")},
    )


@asset(
    group_name="raw_data",
    description="融資融券每日餘額 parquet（data/margin/YYYYMMDD.parquet）",
)
def margin_data(context) -> Output[dict]:
    """下載融資融券資料到 data/margin/*.parquet。"""
    from app.pipeline import (
        _download_margin,
        get_latest_db_date,
        get_latest_margin_date,
    )

    log = get_dagster_logger()
    latest_db     = get_latest_db_date()
    if latest_db is None:
        log.warning("DB 無資料，跳過融資融券資料下載。")
        return Output({"status": "skipped"}, metadata={})

    latest_margin = get_latest_margin_date()
    if latest_margin is not None and latest_margin >= latest_db:
        log.info(f"融資融券資料已是最新: {latest_margin}")
        return Output(
            {"status": "up_to_date", "latest_date": str(latest_margin)},
            metadata={"latest_date": str(latest_margin)},
        )

    start = (latest_margin + timedelta(days=1)) if latest_margin else date(2022, 1, 1)
    log.info(f"下載融資融券資料 {start} → {latest_db}...")
    result     = _download_margin(str(start), str(latest_db))
    new_latest = get_latest_margin_date()
    if "error" in result:
        log.error(f"下載失敗: {result['error']}")
    return Output(
        {"status": "ok" if "ok" in result else "error", "latest_date": str(new_latest)},
        metadata={"latest_date": str(new_latest or "")},
    )


# ── 特徵工程 Asset ────────────────────────────────────────────────

@asset(
    group_name="features",
    deps=[eod_prices, institutional_data, margin_data],
    description=(
        "ML 特徵快取（價格技術指標 + HMM 大盤狀態 + 法人籌碼 + 融資融券），"
        "輸出到 data/feature_cache/features_daily/"
    ),
)
def feature_cache(context) -> Output[dict]:
    """重建特徵 parquet 快取（從 FEATURE_REBUILD_START 至最新 DB 日期）。"""
    from app.features import build_features
    from app.pipeline import get_latest_db_date, get_latest_feature_date

    log = get_dagster_logger()
    latest_db = get_latest_db_date()
    if latest_db is None:
        log.error("DB 無資料，無法重建特徵快取。")
        return Output({"status": "error", "reason": "no_db_data"}, metadata={})

    log.info(f"重建特徵快取 {FEATURE_REBUILD_START} → {latest_db}（可能需要數分鐘）...")
    n = build_features(FEATURE_REBUILD_START, str(latest_db))
    new_feat = get_latest_feature_date()
    log.info(f"特徵快取完成: {n:,} 筆，最新日期: {new_feat}")
    return Output(
        {"status": "ok", "rows": n, "latest_date": str(new_feat)},
        metadata={"rows": n, "latest_date": str(new_feat or "")},
    )


# ── Online Feature Store Asset ────────────────────────────────────

@asset(
    group_name="serving",
    deps=[feature_cache],
    description=(
        "將最新特徵推送至 Redis 線上 Feature Store（Feast online store）。"
        "提供 TFT 推理的低延遲特徵查詢，Redis 不可用時自動跳過。"
    ),
)
def online_feature_store(context) -> Output[dict]:
    """Materialize 最新特徵快取 → Redis（作為線上特徵服務）。"""
    from app.feature_serving import (
        get_feature_store_runtime_status,
        is_redis_available,
        materialize_to_redis,
    )
    from app.pipeline import get_latest_feature_date

    log = get_dagster_logger()

    if not is_redis_available():
        log.warning("Redis 不可用（未安裝 redis 套件或連線失敗），跳過 online store 更新。")
        return Output(
            {"status": "skipped", "reason": "redis_not_available"},
            metadata={"redis_available": False},
        )

    latest = get_latest_feature_date()
    if latest is None:
        log.error("無特徵快取資料，無法推送 Redis。")
        return Output({"status": "error", "reason": "no_feature_data"}, metadata={})

    date_str = str(latest)
    log.info("推送特徵至 Redis: %s", date_str)
    result   = materialize_to_redis(date_str, date_str)
    store_status = get_feature_store_runtime_status()
    log.info("Redis 推送完成: %s symbols", result.get("symbols_pushed", 0))

    return Output(
        result,
        metadata={
            "date":           date_str,
            "symbols_pushed": result.get("symbols_pushed", 0),
            "redis_available": True,
            "feature_store_name": store_status.get("store", {}).get("store_name", ""),
            "feature_schema_count": store_status.get("feature_counts", {}).get("schema_count", 0),
        },
    )


# ── ML 模型 Asset ─────────────────────────────────────────────────

@asset(
    group_name="models",
    deps=[feature_cache],
    description=(
        "Walk-Forward LightGBM 混合模型（技術動能 + 法人籌碼 + 融資融券），"
        "輸出到 artifacts/hybrid_model.pkl"
    ),
)
def ml_model(context) -> Output[dict]:
    """重新訓練 Walk-Forward LightGBM 模型。"""
    from app.hybrid_train import TrainParams, train_hybrid
    from app.pipeline import get_latest_db_date, get_latest_feature_date

    log = get_dagster_logger()
    end_date = get_latest_feature_date() or get_latest_db_date()
    if end_date is None:
        log.error("無特徵快取資料，無法訓練模型。")
        return Output({"status": "error", "reason": "no_data"}, metadata={})

    params = TrainParams(
        start=DEFAULT_TRAIN_START,
        end=str(end_date),
        horizon=TRAIN_HORIZON,
        step_days=TRAIN_STEP_DAYS,
        train_window_days=TRAIN_WINDOW_DAYS,
        test_window_days=TEST_WINDOW_DAYS,
    )
    log.info(f"開始 Walk-Forward 訓練: {DEFAULT_TRAIN_START} → {end_date}")
    result = train_hybrid(params)
    log.info(f"模型訓練完成: {result}")
    return Output(
        result,
        metadata={"model_path": str(result.get("model_path", ""))},
    )


# ── Jobs（任務組合）──────────────────────────────────────────────

#: 每日資料更新：下載原始資料 + 重建特徵快取 + 推送 Redis


# ── LINE 通知 Asset ──────────────────────────────────────────────────────────

@asset(
    group_name="serving",
    deps=[feature_cache],
    description="每日選股完成後，透過 LINE 推送買賣清單",
)
def line_notification(context) -> Output[dict]:
    """呼叫 API 取得最新推薦，整理成買賣清單推送到 LINE。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("line_notify", "/app/data/line_notify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    send_daily_notification = mod.send_daily_notification

    log = get_dagster_logger()
    log.info("開始推送 LINE 每日選股通知...")
    result = send_daily_notification()
    if result.get("status") == "ok":
        log.info(f"LINE 通知已送出 ({result.get('message_length', 0)} chars)")
    else:
        log.error(f"LINE 通知失敗: {result.get('error', 'unknown')}")
    return Output(result, metadata={"status": result.get("status", "unknown")})


daily_update_job = define_asset_job(
    name="daily_update_job",
    selection=[eod_prices, institutional_data, margin_data, feature_cache, online_feature_store, line_notification],
    description="每日管線：下載原始資料 → 重建特徵快取 → 推送 Redis",
)

#: 每週完整重訓：下載原始資料 + 重建特徵快取 + 推送 Redis + 重新訓練 LightGBM
weekly_retrain_job = define_asset_job(
    name="weekly_retrain_job",
    selection=[eod_prices, institutional_data, margin_data,
               feature_cache, online_feature_store, ml_model],
    description="每週完整管線：下載資料 + 重建特徵 + 推送 Redis + 重新訓練模型",
)


# ── Schedules（排程）──────────────────────────────────────────────

#: 週一~五 16:30 台灣時間（UTC+8）= 08:30 UTC
daily_update_schedule = ScheduleDefinition(
    name="daily_update_schedule",
    job=daily_update_job,
    cron_schedule="30 8 * * 1-5",
    description="每日資料更新（週一~五 台灣時間 16:30）",
)

#: 週六 18:00 台灣時間（UTC+8）= 10:00 UTC
weekly_retrain_schedule = ScheduleDefinition(
    name="weekly_retrain_schedule",
    job=weekly_retrain_job,
    cron_schedule="0 10 * * 6",
    description="每週完整重訓（週六 台灣時間 18:00）",
)


# ── Dagster Definitions（入口點）─────────────────────────────────

defs = Definitions(
    assets=[eod_prices, institutional_data, margin_data,
            feature_cache, online_feature_store, ml_model],
    jobs=[daily_update_job, weekly_retrain_job],
    schedules=[daily_update_schedule, weekly_retrain_schedule],
)
