from datetime import datetime, timedelta
import json
from pathlib import Path
import threading
import time
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, status
from loguru import logger
from pydantic import BaseModel, Field

from app.backtest import AllocationParams, backtest, backtest_hybrid, normalize_allocation_mode
from app.config import get_settings
from app.dagster_client import (
    dagster_is_available,
    dagster_is_enabled,
    get_job_progress,
    launch_job,
)
from app.db import get_engine
from app.hybrid_strategy import HybridParams, build_hybrid_recommendations
from app.pipeline import (
    get_latest_db_date, get_latest_feature_date, get_latest_inst_date,
    get_latest_margin_date,
    get_progress, run_update_async, update_data,
    get_retrain_progress, run_retrain_async,
)
from app.tft_train import (
    TFTParams,
    get_tft_progress,
    run_tft_train_async,
    predict_tft,
    tft_model_exists,
)
from app.report import ReportParams, generate_report
from app.services import (
    fetch_instrument_name,
    fetch_instrument_names,
    fetch_latest_price,
    fetch_latest_prices,
    fetch_price_history,
    fetch_weekly_prices,
)
from app.bl_optimizer import build_bl_weights
from app.strategy import StrategyParams, build_recommendations
from app import simulation as sim
from app import watchlist_service as wl

app = FastAPI()

_DAGSTER_PIPELINE_TRACKER = "pipeline_update"
_DAGSTER_RETRAIN_TRACKER = "model_retrain"


# ── Simulation helpers ────────────────────────────────────────────────────────

def _ensure_sim_db() -> None:
    """確保 simulation_state 表已建立。初始化失敗時 log 並重新拋出。"""
    try:
        sim.init_db(get_engine())
    except Exception:
        logger.exception("simulation DB 初始化失敗")
        raise


# ── Watchlist helpers ─────────────────────────────────────────────────────────

def _ensure_watchlist_db() -> None:
    """確保 watchlist_items 表已建立。初始化失敗時 log 並重新拋出。"""
    try:
        wl.init_watchlist_db(get_engine())
    except Exception:
        logger.exception("watchlist DB 初始化失敗")
        raise


@app.get("/health")
def health():
    from app.feature_serving import get_feature_store_runtime_status, get_redis_info
    feature_store = get_feature_store_runtime_status(include_cache_snapshot=False)
    return {
        "status": "ok",
        "redis":  get_redis_info(),
        "feature_store": {
            "store_name": feature_store.get("store", {}).get("store_name"),
            "schema_count": feature_store.get("feature_counts", {}).get("schema_count"),
            "latest_materialization_status": (feature_store.get("latest_materialization") or {}).get("status"),
            "redis_available": feature_store.get("runtime", {}).get("redis_available"),
            "feast_package_available": feature_store.get("runtime", {}).get("feast_package_available"),
        },
        "dagster": {
            "enabled": dagster_is_enabled(),
            "available": dagster_is_available(),
        },
    }


def _require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    settings = get_settings()
    if not settings.api_key:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="api_key_missing")
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_api_key")


def _get_weekly_equity_baseline(state: dict, current_equity: float) -> float:
    """Return the most recent equity snapshot from at least 7 days ago."""
    history = state.get("equity_history") or []
    if not history:
        return current_equity

    cutoff = sim._now().date() - timedelta(days=7)
    candidates: list[tuple[datetime.date, float]] = []

    for item in history:
        try:
            hist_date = datetime.strptime(str(item.get("date", ""))[:10], "%Y-%m-%d").date()
            equity = float(item.get("equity", current_equity))
        except (TypeError, ValueError):
            continue

        if hist_date <= cutoff:
            candidates.append((hist_date, equity))

    if not candidates:
        return current_equity

    candidates.sort(key=lambda row: row[0])
    return candidates[-1][1]


class BacktestRequest(BaseModel):
    start: str
    end: str
    strategy: str
    top: int = 20
    allocation_mode: str = "black_litterman"
    allocation_max_weight: float = 0.08
    allocation_lookback: int = 60
    allocation_view_confidence: float = 0.30
    # Step 8：動態滑價 + 倖存者偏差修正
    slippage_model: str = "static"         # "static" | "dynamic"
    impact_coeff: float = 0.1              # 動態滑價市場衝擊係數
    survivorship_path: str | None = None   # 退市事件 CSV 路徑


class FeatureDatasetRequest(BaseModel):
    start: str
    end: str
    horizon: int = 20
    required_columns: list[str] = Field(default_factory=list)
    optional_columns: list[str] = Field(default_factory=list)
    symbols: list[str] | None = None
    include_labels: bool = True


class FeatureDatasetExtractRequest(FeatureDatasetRequest):
    output_path: str | None = None
    file_format: str | None = None


# ── process-level 快取：latest trade date ──────────────────────────────────
# 每次讀 parquet 掃描所有 trade_date，成本不小；同一個 process 同一批請求不需要重算。
# pipeline update 完成後呼叫 _invalidate_trade_date_cache() 手動清除。
_TRADE_DATE_CACHE: dict = {"value": None, "ts": 0.0}
_TRADE_DATE_TTL = 120.0   # 秒


def _extract_breakdown_value(item: dict, key: str) -> float | None:
    if item.get(key) is not None:
        try:
            return float(item[key])
        except (TypeError, ValueError):
            return None
    raw = item.get("breakdown_json")
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    value = data.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_allocation_params(
    mode: str,
    max_weight: float,
    lookback: int,
    view_confidence: float,
) -> AllocationParams:
    return AllocationParams(
        mode=normalize_allocation_mode(mode),
        max_weight=float(max_weight),
        lookback=int(lookback),
        view_confidence=float(view_confidence),
    )


def _build_point_in_time_request(payload: FeatureDatasetRequest):
    from app.point_in_time import PointInTimeRequest

    return PointInTimeRequest(
        start=payload.start,
        end=payload.end,
        horizon=int(payload.horizon),
        required_columns=list(payload.required_columns),
        optional_columns=list(payload.optional_columns),
        symbols=list(payload.symbols) if payload.symbols else None,
        include_labels=bool(payload.include_labels),
    )


def _latest_trade_date() -> str | None:
    now = time.monotonic()
    if _TRADE_DATE_CACHE["value"] is not None and now - _TRADE_DATE_CACHE["ts"] < _TRADE_DATE_TTL:
        return _TRADE_DATE_CACHE["value"]
    settings = get_settings()
    path = Path(settings.feature_cache_dir) / "features_daily"
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=["trade_date"])
    if df.empty:
        return None
    result = pd.to_datetime(df["trade_date"].astype(str)).max().date().isoformat()
    _TRADE_DATE_CACHE["value"] = result
    _TRADE_DATE_CACHE["ts"] = now
    return result


def _invalidate_trade_date_cache() -> None:
    """Pipeline 更新完成後呼叫，強制下次重新讀取 parquet。"""
    _TRADE_DATE_CACHE["value"] = None
    _TRADE_DATE_CACHE["ts"] = 0.0


# ── process-level 快取：recommendation 結果 ────────────────────────────────
# key = (date, strategy, top_n, adv_volume_min, adv_turnover_min)
_REC_CACHE: dict[tuple, tuple[float, dict]] = {}
_REC_WARM_STATE: set[tuple] = set()
_REC_TTL = 120.0   # 秒

# 流動性篩選預設值（OR 邏輯：量或金額任一達標即通過）
# 1,000,000 shares = 1,000 張；100,000,000 NT$ = 1 億（高價股安全網）
_DEFAULT_ADV_VOLUME_MIN: float = 1_000_000.0     # 1,000 張/日
_DEFAULT_ADV_TURNOVER_MIN: float = 100_000_000.0  # 1 億/日（高價股 OR 條件）


def _get_cached_recommendations(
    date: str, strategy: str, top: int,
    adv_volume_min: float, adv_turnover_min: float,
) -> dict | None:
    key = (date, strategy, top, adv_volume_min, adv_turnover_min)
    entry = _REC_CACHE.get(key)
    if entry and time.monotonic() - entry[0] < _REC_TTL:
        return entry[1]
    return None


def _set_cached_recommendations(
    date: str, strategy: str, top: int,
    adv_volume_min: float, adv_turnover_min: float,
    payload: dict,
) -> None:
    key = (date, strategy, top, adv_volume_min, adv_turnover_min)
    _REC_CACHE[key] = (time.monotonic(), payload)
    _REC_WARM_STATE.add(key)


def _invalidate_rec_cache() -> None:
    """Pipeline 更新完成後呼叫。"""
    _REC_CACHE.clear()
    _REC_WARM_STATE.clear()
    _REC_CHANGES_CACHE.clear()


# ── process-level 快取：recommendation changes ──────────────────────────────
# key = (date, prev_date, strategy, top, watchlist_only)
def _warm_recommendation_caches() -> None:
    try:
        time.sleep(5)
        latest = _latest_trade_date()
        if latest is None:
            return

        default_strategy = "tw_multifactor"
        default_top = 10
        _get_or_build_rec_payload(latest, default_strategy, default_top)

        prev_date = _prev_available_date(latest)
        if prev_date is not None:
            _get_or_build_rec_payload(prev_date, default_strategy, default_top)
            get_recommendation_changes(
                date=latest,
                prev_date=prev_date,
                strategy=default_strategy,
                top=default_top,
                watchlist_only=False,
            )
    except Exception:
        logger.exception("warm recommendation caches failed")


@app.on_event("startup")
def _startup_warm_caches() -> None:
    threading.Thread(target=_warm_recommendation_caches, daemon=True).start()


_REC_CHANGES_CACHE: dict[tuple, tuple[float, dict]] = {}
_REC_CHANGES_TTL = 120.0   # 秒


def _prev_available_date(date_str: str) -> str | None:
    """從特徵快取找出 date_str 之前最近一個有資料的交易日，回傳 ISO 字串。"""
    settings = get_settings()
    path = Path(settings.feature_cache_dir) / "features_daily"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path, columns=["trade_date"])
        if df.empty:
            return None
        dates = sorted(pd.to_datetime(df["trade_date"].astype(str)).dt.date.unique())
        target = pd.Timestamp(date_str).date()
        candidates = [d for d in dates if d < target]
        return str(candidates[-1]) if candidates else None
    except Exception:
        return None


def _get_or_build_rec_payload(
    date: str,
    strategy: str,
    top: int,
    adv_volume_min: float = _DEFAULT_ADV_VOLUME_MIN,
    adv_turnover_min: float = _DEFAULT_ADV_TURNOVER_MIN,
) -> dict | None:
    """
    取得或建立推薦 payload（不拋例外，失敗回 None）。
    供其他端點重用，避免重複建構相同資料。

    流動性過濾（OR 邏輯）：
      adv_volume_min   : 日均成交量下限（shares，1 張 = 1000 shares），預設 1,000 張
      adv_turnover_min : 日均成交額下限（NT$），預設 1 億（高價股安全網）
    """
    cached = _get_cached_recommendations(date, strategy, top, adv_volume_min, adv_turnover_min)
    if cached is not None:
        return cached

    try:
        params = StrategyParams(top_n=top, adv_volume_min=adv_volume_min, adv_turnover_min=adv_turnover_min)
        if strategy == "tw_multifactor":
            result = build_recommendations(date, params)
        elif strategy == "tw_hybrid":
            result = build_hybrid_recommendations(date, params, HybridParams())
        else:
            return None

        if result.empty or "symbol" not in result.columns:
            return None

        result = (
            result.sort_values("score", ascending=False)
            .drop_duplicates(subset=["symbol"], keep="first")
            .head(top)
        )

        name_map = fetch_instrument_names()
        result = result.copy()
        result["name"] = result["symbol"].map(name_map).fillna("")
        price_map = fetch_weekly_prices(result["symbol"].tolist(), date)
        result["fri_close"] = result["symbol"].map(
            lambda s: (price_map.get(s) or {}).get("fri_close"))
        result["week_high"]  = result["symbol"].map(
            lambda s: (price_map.get(s) or {}).get("week_high"))
        result["week_low"]   = result["symbol"].map(
            lambda s: (price_map.get(s) or {}).get("week_low"))

        items = result.to_dict(orient="records")
        payload = {
            "date": date,
            "strategy": strategy,
            "exposure": _extract_breakdown_value(items[0], "exposure") if items else None,
            "items": items,
        }
        _set_cached_recommendations(date, strategy, top, adv_volume_min, adv_turnover_min, payload)
        return payload
    except Exception:
        logger.exception(f"建立推薦 payload 失敗：date={date}, strategy={strategy}")
        return None


@app.get("/recommendations/latest")
def get_recommendations_latest(
    strategy: str = "tw_multifactor",
    top: int = 20,
    adv_volume_min: float = _DEFAULT_ADV_VOLUME_MIN,
    adv_turnover_min: float = _DEFAULT_ADV_TURNOVER_MIN,
    _: None = Depends(_require_api_key),
):
    latest = _latest_trade_date()
    if latest is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_data")
    return get_recommendations(latest, strategy, top, adv_volume_min, adv_turnover_min)


@app.get("/recommendations/warm-status")
def get_recommendations_warm_status(
    strategy: str = "tw_hybrid",
    top: int = 10,
    _: None = Depends(_require_api_key),
):
    latest = _latest_trade_date()
    if latest is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_data")
    cached = _get_cached_recommendations(latest, strategy, top, _DEFAULT_ADV_VOLUME_MIN, _DEFAULT_ADV_TURNOVER_MIN)
    warm = (latest, strategy, top, _DEFAULT_ADV_VOLUME_MIN, _DEFAULT_ADV_TURNOVER_MIN) in _REC_WARM_STATE
    return {
        "date": latest,
        "strategy": strategy,
        "top": top,
        "warm": warm,
        "cached": cached is not None,
    }


# NOTE: /recommendations/changes MUST be registered before /recommendations/{date}
# so FastAPI does not swallow "changes" as a path parameter.
@app.get("/recommendations/changes")
def get_recommendation_changes(
    date: Optional[str] = None,
    prev_date: Optional[str] = None,
    strategy: str = "tw_multifactor",
    top: int = 20,
    watchlist_only: bool = False,
    adv_volume_min: float = _DEFAULT_ADV_VOLUME_MIN,
    adv_turnover_min: float = _DEFAULT_ADV_TURNOVER_MIN,
    _: None = Depends(_require_api_key),
):
    """
    推薦清單相比前一交易日的變動。
    - status: new / out / up / down / unchanged
    - rank_delta > 0 = 排名改善（名次變小）
    """
    if strategy not in ("tw_multifactor", "tw_hybrid"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="unsupported_strategy")

    # ── 1. 決定比較日期 ─────────────────────────────────────────────────────
    if date is None:
        date = _latest_trade_date()
        if date is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_data")

    if prev_date is None:
        prev_date = _prev_available_date(date)
        if prev_date is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_prev_date")

    # ── 2. 快取命中 ──────────────────────────────────────────────────────────
    cache_key = (date, prev_date, strategy, top, watchlist_only, adv_volume_min, adv_turnover_min)
    entry = _REC_CHANGES_CACHE.get(cache_key)
    if entry and time.monotonic() - entry[0] < _REC_CHANGES_TTL:
        return entry[1]

    # ── 3. 取得當日與前一日推薦 payload ─────────────────────────────────────
    curr_payload = _get_or_build_rec_payload(date, strategy, top, adv_volume_min, adv_turnover_min)
    prev_payload = _get_or_build_rec_payload(prev_date, strategy, top, adv_volume_min, adv_turnover_min)

    if curr_payload is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_current_data")
    if prev_payload is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_prev_data")

    # ── 4. 建立 rank / score 對照表 ──────────────────────────────────────────
    curr_items = curr_payload.get("items", [])
    prev_items = prev_payload.get("items", [])
    curr_rank: dict[str, tuple[int, float]] = {
        item["symbol"]: (i + 1, float(item.get("score", 0.0)))
        for i, item in enumerate(curr_items)
    }
    prev_rank: dict[str, tuple[int, float]] = {
        item["symbol"]: (i + 1, float(item.get("score", 0.0)))
        for i, item in enumerate(prev_items)
    }

    # ── 5. 可選：只看自選股 ──────────────────────────────────────────────────
    wl_symbols: set[str] = set()
    if watchlist_only:
        try:
            _ensure_watchlist_db()
            wl_symbols = wl.get_watchlist_symbols(get_engine())
        except Exception:
            logger.warning("取得自選股清單失敗，忽略 watchlist_only 過濾")

    # ── 6. 分類變動 ──────────────────────────────────────────────────────────
    all_symbols = set(curr_rank) | set(prev_rank)
    if watchlist_only and wl_symbols:
        all_symbols &= wl_symbols

    # 建立 symbol → name 對照
    name_lookup: dict[str, str] = {}
    for item in curr_items + prev_items:
        sym = item.get("symbol", "")
        if sym and sym not in name_lookup:
            name_lookup[sym] = item.get("name", "")

    changes: list[dict] = []
    for symbol in all_symbols:
        in_curr = symbol in curr_rank
        in_prev = symbol in prev_rank

        rank_now,   score_now   = curr_rank.get(symbol, (None, None))
        rank_prev,  score_prev  = prev_rank.get(symbol, (None, None))

        if in_curr and not in_prev:
            change_type = "new"
        elif not in_curr and in_prev:
            change_type = "out"
        else:
            rd = (rank_prev or 0) - (rank_now or 0)  # >0 改善
            change_type = "up" if rd > 0 else ("down" if rd < 0 else "unchanged")

        changes.append({
            "symbol":      symbol,
            "name":        name_lookup.get(symbol, ""),
            "status":      change_type,
            "rank_now":    rank_now,
            "rank_prev":   rank_prev,
            "rank_delta":  (rank_prev - rank_now)
                           if (rank_now is not None and rank_prev is not None) else None,
            "score_now":   round(score_now, 4) if score_now is not None else None,
            "score_prev":  round(score_prev, 4) if score_prev is not None else None,
            "score_delta": round(score_now - score_prev, 4)
                           if (score_now is not None and score_prev is not None) else None,
        })

    # 排序：new→up→unchanged→down→out；同類別依 rank_now 升序
    _order = {"new": 0, "up": 1, "unchanged": 2, "down": 3, "out": 4}
    changes.sort(key=lambda x: (_order.get(x["status"], 9), x["rank_now"] or 9999))

    result = {
        "date":      date,
        "prev_date": prev_date,
        "strategy":  strategy,
        "top":       top,
        "changes":   changes,
    }
    _REC_CHANGES_CACHE[cache_key] = (time.monotonic(), result)
    return result


# NOTE: /recommendations/bl_weights MUST be registered before /recommendations/{date}
@app.get("/recommendations/bl_weights")
def get_bl_weights(
    date: str = None,
    strategy: str = "tw_hybrid",
    top: int = 5,
    exposure: float = None,
    max_weight: float = 0.08,
    lookback: int = 60,
    view_confidence: float = 0.30,
    _: None = Depends(_require_api_key),
):
    """
    Black-Litterman 投組最佳化權重。

    取得最新（或指定日期）推薦股票的 BL 最佳化倉位配置。
    與等權配置相比，BL 權重依 ML 信心分數與歷史共變異數結構，
    給予高信心股票較重的倉位、並考量股票間的相關性。

    Query params:
        date:            日期（YYYY-MM-DD），省略時使用最新交易日
        strategy:        策略名稱（預設 tw_hybrid）
        top:             推薦股票數（預設 5）
        exposure:        目標總倉位（省略時使用 HMM 計算的動態倉位）
        max_weight:      單一股票最大倉位（預設 0.08 = 8%）
        lookback:        計算共變異數的歷史天數（預設 60）
        view_confidence: 最高分股票的年化超額報酬觀點（預設 0.30 = 30%）

    Returns:
        {
          "date": ...,
          "strategy": ...,
          "exposure": ...,
          "optimization": "black_litterman",
          "weights": {"symbol": weight, ...},
          "recommendations": [{...原始推薦欄位..., "bl_weight": ..., "equal_weight": ...}, ...]
        }
    """
    if strategy not in ("tw_multifactor", "tw_hybrid"):
        raise HTTPException(status_code=400, detail="unsupported_strategy")

    # 確定日期
    if date is None:
        date_str = _latest_trade_date()
        if date_str is None:
            raise HTTPException(status_code=404, detail="no_data")
    else:
        date_str = date

    # 取得推薦清單
    payload = _get_or_build_rec_payload(date_str, strategy, top)
    if payload is None:
        raise HTTPException(status_code=404, detail="no_data")

    items = payload.get("items") or payload.get("recommendations") or []
    if not items:
        raise HTTPException(status_code=404, detail="no_data")

    # 提取 ML 分數（hybrid 使用 ml_score，multifactor 使用 score）
    scores: dict[str, float] = {}
    for item in items:
        sym = item.get("symbol", "")
        sc  = item.get("ml_score") or item.get("score") or 0.0
        if sym:
            scores[sym] = float(sc)

    # 決定 exposure（優先使用參數，其次從 payload 或 items 讀取 HMM exposure）
    if exposure is None:
        exposure = float(
            payload.get("exposure")
            or (_extract_breakdown_value(items[0], "exposure") if items else None)
            or 1.0
        )

    # 從 DB 取歷史收盤價
    symbols = list(scores.keys())
    prices_df = fetch_price_history(symbols, date_str, lookback_days=lookback + 10)

    # BL 最佳化
    bl_weights = build_bl_weights(
        scores=scores,
        prices_df=prices_df,
        exposure=exposure,
        max_weight=max_weight,
        lookback=lookback,
        view_confidence=view_confidence,
    )

    # 等權參考（用於對比）
    n = len(scores)
    equal_w = min(exposure / n, max_weight) if n > 0 else 0.0

    # 組裝回傳
    enriched = [
        {
            **item,
            "bl_weight":    round(bl_weights.get(item.get("symbol", ""), 0.0), 6),
            "equal_weight": round(equal_w, 6),
        }
        for item in items
    ]

    return {
        "date":           date_str,
        "strategy":       strategy,
        "exposure":       round(exposure, 4),
        "optimization":   "black_litterman",
        "weights":        {s: round(w, 6) for s, w in bl_weights.items()},
        "total_weight":   round(sum(bl_weights.values()), 6),
        "recommendations": enriched,
    }


@app.get("/recommendations/{date}")
def get_recommendations(
    date: str,
    strategy: str = "tw_multifactor",
    top: int = 20,
    adv_volume_min: float = _DEFAULT_ADV_VOLUME_MIN,
    adv_turnover_min: float = _DEFAULT_ADV_TURNOVER_MIN,
    _: None = Depends(_require_api_key),
):
    if strategy not in ("tw_multifactor", "tw_hybrid"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="unsupported_strategy")
    payload = _get_or_build_rec_payload(date, strategy, top, adv_volume_min, adv_turnover_min)
    if payload is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_data")
    return payload


@app.post("/backtests")
def create_backtest(payload: BacktestRequest, _: None = Depends(_require_api_key)):
    from app.backtest import CostParams
    params = StrategyParams(top_n=payload.top)
    costs = CostParams(
        slippage_model=payload.slippage_model,
        impact_coeff=payload.impact_coeff,
        survivorship_path=payload.survivorship_path,
    )
    try:
        allocation = _build_allocation_params(
            payload.allocation_mode,
            payload.allocation_max_weight,
            payload.allocation_lookback,
            payload.allocation_view_confidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if payload.strategy == "tw_multifactor":
        result = backtest(payload.start, payload.end, params, costs, allocation)
    elif payload.strategy == "tw_hybrid":
        result = backtest_hybrid(payload.start, payload.end, params, HybridParams(), costs, allocation)
    else:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="unsupported_strategy")
    if not result:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_data")
    backtest_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = Path("artifacts") / "backtests"
    path.mkdir(parents=True, exist_ok=True)
    equity_curve = result.get("equity_curve", pd.DataFrame())
    if not equity_curve.empty:
        equity_curve = equity_curve.copy()
        equity_curve["trade_date"] = equity_curve["trade_date"].astype(str)
    equity_payload = equity_curve.to_dict(orient="records") if not equity_curve.empty else []
    record = {
        "id": backtest_id,
        "request": payload.model_dump(),
        "report": result.get("report", {}),
        "equity_curve": equity_payload,
    }
    (path / f"{backtest_id}.json").write_text(json.dumps(record), encoding="utf-8")
    return record


@app.get("/backtests/{backtest_id}")
def get_backtest(backtest_id: str, _: None = Depends(_require_api_key)):
    path = Path("artifacts") / "backtests" / f"{backtest_id}.json"
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/pipeline/status")
def get_pipeline_status(_: None = Depends(_require_api_key)):
    """查詢各資料來源的最新日期。"""
    return {
        "latest_db_date": str(get_latest_db_date() or ""),
        "latest_inst_date": str(get_latest_inst_date() or ""),
        "latest_margin_date": str(get_latest_margin_date() or ""),
        "latest_feature_date": str(get_latest_feature_date() or ""),
    }


@app.get("/feature-store/status")
def get_feature_store_status_api(_: None = Depends(_require_api_key)):
    from app.feature_serving import get_feature_store_runtime_status

    return get_feature_store_runtime_status(include_cache_snapshot=True)


@app.post("/feature-store/materialize")
def materialize_feature_store(
    start_date: str | None = None,
    end_date: str | None = None,
    _: None = Depends(_require_api_key),
):
    from app.feature_serving import materialize_to_redis

    latest = str(get_latest_feature_date() or "")
    start = start_date or latest
    end = end_date or latest
    if not start or not end:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_feature_data")
    return materialize_to_redis(start, end)


@app.post("/feature-store/dataset/summary")
def summarize_feature_dataset(
    payload: FeatureDatasetRequest,
    _: None = Depends(_require_api_key),
):
    from app.point_in_time import build_point_in_time_dataset, summarize_point_in_time_dataset

    try:
        request = _build_point_in_time_request(payload)
        dataset, label_col = build_point_in_time_dataset(request)
        summary = summarize_point_in_time_dataset(dataset, label_col)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "request": payload.model_dump(),
        "summary": summary,
    }


@app.post("/feature-store/dataset/extract")
def extract_feature_dataset(
    payload: FeatureDatasetExtractRequest,
    _: None = Depends(_require_api_key),
):
    from app.point_in_time import export_point_in_time_dataset

    try:
        request = _build_point_in_time_request(payload)
        result = export_point_in_time_dataset(
            request,
            output_path=payload.output_path,
            file_format=payload.file_format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return {
        "request": payload.model_dump(),
        "summary": result,
    }


@app.post("/pipeline/update")
def run_pipeline_update(_: None = Depends(_require_api_key)):
    """在背景啟動完整更新，立即回傳。用 GET /pipeline/progress 查詢即時進度。"""
    if dagster_is_available():
        try:
            dagster_prog = get_job_progress(
                _DAGSTER_PIPELINE_TRACKER,
                pending_message="Dagster 正在執行每日資料更新...",
            )
            if dagster_prog and dagster_prog.get("running"):
                return {
                    "status": "already_running",
                    "message": "Dagster 更新已在執行中，請查詢 /pipeline/progress",
                    "orchestrator": "dagster",
                    "run_id": (dagster_prog.get("result") or {}).get("run_id"),
                }

            _invalidate_trade_date_cache()
            _invalidate_rec_cache()
            run = launch_job(
                "daily_update_job",
                tracker_key=_DAGSTER_PIPELINE_TRACKER,
                tags={"source": "api", "endpoint": "/pipeline/update"},
            )
            return {
                "status": "started",
                "message": "Dagster 更新已在背景啟動",
                "orchestrator": "dagster",
                "run_id": run.get("runId"),
            }
        except Exception:
            logger.exception("Dagster 更新啟動失敗，退回 thread pipeline")

    prog = get_progress()
    if prog.get("running"):
        return {
            "status": "already_running",
            "message": "更新已在執行中，請查詢 /pipeline/progress",
            "orchestrator": "thread",
        }
    # 清除 process-level 快取，確保更新完成後下次請求不會讀到舊資料
    _invalidate_trade_date_cache()
    _invalidate_rec_cache()
    run_update_async()
    return {"status": "started", "message": "更新已在背景啟動", "orchestrator": "thread"}


@app.get("/pipeline/progress")
def get_pipeline_progress(_: None = Depends(_require_api_key)):
    """查詢 pipeline 即時進度：percent(0-100)、message、done、error、result。"""
    dagster_prog = get_job_progress(
        _DAGSTER_PIPELINE_TRACKER,
        pending_message="Dagster 正在執行每日資料更新...",
    )
    if dagster_prog:
        dagster_prog["orchestrator"] = "dagster"
        return dagster_prog

    return get_progress()


@app.post("/model/retrain")
def run_model_retrain(
    train_window_days: int = 480,
    test_window_days: int = 60,
    _: None = Depends(_require_api_key),
):
    """在背景啟動模型重新訓練，立即回傳。用 GET /model/retrain/progress 查詢進度。"""
    if dagster_is_available():
        try:
            dagster_prog = get_job_progress(
                _DAGSTER_RETRAIN_TRACKER,
                pending_message="Dagster 正在執行每週完整重訓...",
            )
            if dagster_prog and dagster_prog.get("running"):
                return {
                    "status": "already_running",
                    "message": "Dagster 訓練已在執行中，請查詢 /model/retrain/progress",
                    "orchestrator": "dagster",
                    "run_id": (dagster_prog.get("result") or {}).get("run_id"),
                }

            _invalidate_rec_cache()
            run = launch_job(
                "weekly_retrain_job",
                tracker_key=_DAGSTER_RETRAIN_TRACKER,
                tags={
                    "source": "api",
                    "endpoint": "/model/retrain",
                    "train_window_days": str(train_window_days),
                    "test_window_days": str(test_window_days),
                },
            )
            return {
                "status": "started",
                "message": "Dagster 訓練已在背景啟動",
                "orchestrator": "dagster",
                "run_id": run.get("runId"),
            }
        except Exception:
            logger.exception("Dagster 訓練啟動失敗，退回 thread retrain")

    prog = get_retrain_progress()
    if prog.get("running"):
        return {
            "status": "already_running",
            "message": "訓練已在執行中，請查詢 /model/retrain/progress",
            "orchestrator": "thread",
        }
    _invalidate_rec_cache()
    run_retrain_async(train_window_days=train_window_days, test_window_days=test_window_days)
    return {
        "status": "started",
        "message": "模型訓練已在背景啟動",
        "orchestrator": "thread",
    }


@app.get("/model/retrain/progress")
def get_model_retrain_progress(_: None = Depends(_require_api_key)):
    """查詢模型訓練進度。"""
    dagster_prog = get_job_progress(
        _DAGSTER_RETRAIN_TRACKER,
        pending_message="Dagster 正在執行每週完整重訓...",
    )
    if dagster_prog:
        dagster_prog["orchestrator"] = "dagster"
        return dagster_prog

    return get_retrain_progress()


# ── TFT 時間序列模型端點 ──────────────────────────────────────────

@app.post("/models/tft/train")
def post_tft_train(
    seq_len:           int   = 30,
    horizon:           int   = 20,
    hidden_size:       int   = 64,
    num_layers:        int   = 2,
    num_heads:         int   = 4,
    epochs:            int   = 30,
    batch_size:        int   = 512,
    train_window_days: int   = 480,
    _: None = Depends(_require_api_key),
):
    """
    在背景啟動 TFT Walk-Forward 訓練。

    若 PyTorch 未安裝，回傳 503。
    使用 GET /models/tft/progress 查詢進度。
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="torch_not_installed: 請在容器中執行 pip install torch",
        )

    prog = get_tft_progress()
    if prog.get("running"):
        return {"status": "already_running", "message": "TFT 訓練已在執行中，請查詢 /models/tft/progress"}

    params = TFTParams(
        seq_len=seq_len,
        horizon=horizon,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        epochs=epochs,
        batch_size=batch_size,
        train_window_days=train_window_days,
    )
    run_tft_train_async(params)
    return {"status": "started", "message": "TFT 訓練已在背景啟動，請查詢 /models/tft/progress"}


@app.get("/models/tft/progress")
def get_tft_train_progress(_: None = Depends(_require_api_key)):
    """查詢 TFT 訓練進度。"""
    return get_tft_progress()


@app.get("/models/tft/status")
def get_tft_status(_: None = Depends(_require_api_key)):
    """
    查詢 TFT 模型狀態（是否已訓練、設定摘要）。
    """
    import importlib.util
    torch_available = importlib.util.find_spec("torch") is not None
    model_exists = tft_model_exists()

    result = {
        "torch_available": torch_available,
        "model_trained":   model_exists,
    }

    if model_exists:
        import json
        from app.tft_train import _config_path
        try:
            cfg = json.loads(_config_path().read_text(encoding="utf-8"))
            result["config"] = {
                "seq_len":      cfg.get("seq_len"),
                "horizon":      cfg.get("horizon"),
                "hidden_size":  cfg.get("hidden_size"),
                "num_layers":   cfg.get("num_layers"),
                "n_features":   cfg.get("input_size"),
            }
        except Exception:
            pass

    return result


@app.get("/models/tft/predict")
def get_tft_predict(
    date:     str = None,
    strategy: str = "tw_hybrid",
    top:      int = 5,
    _: None = Depends(_require_api_key),
):
    """
    使用已訓練的 TFT 模型，對最新推薦股票輸出時間序列分數。

    需先執行 POST /models/tft/train 訓練模型。
    回傳結果包含 tft_score（TFT 分數）、lgbm_score（LightGBM 分數）
    及 ensemble_score（0.6×lgbm + 0.4×tft 的加權平均）。
    """
    import importlib.util
    if not importlib.util.find_spec("torch"):
        raise HTTPException(status_code=503, detail="torch_not_installed")

    if not tft_model_exists():
        raise HTTPException(
            status_code=404,
            detail="tft_model_not_found: 請先執行 POST /models/tft/train"
        )

    # 取得推薦清單（含 ML 分數）
    if date is None:
        date_str = _latest_trade_date()
        if date_str is None:
            raise HTTPException(status_code=404, detail="no_data")
    else:
        date_str = date

    payload = _get_or_build_rec_payload(date_str, strategy, top)
    if payload is None:
        raise HTTPException(status_code=404, detail="no_data")

    items = payload.get("items") or payload.get("recommendations") or []
    if not items:
        raise HTTPException(status_code=404, detail="no_data")

    symbols = [item["symbol"] for item in items if "symbol" in item]

    # 載入特徵歷史（TFT 需要 seq_len+5 天的歷史，取 50 天保險）
    from app.tft_train import _config_path
    import json
    try:
        cfg = json.loads(_config_path().read_text(encoding="utf-8"))
        seq_len      = cfg.get("seq_len", 30)
        feature_cols = cfg.get("feature_cols")
    except Exception:
        seq_len, feature_cols = 30, None

    from app.point_in_time import load_point_in_time_features

    # 往前多取 5 天以防萬一（weekends + holidays）
    try:
        end_dt = pd.Timestamp(date_str)
        start_dt = end_dt - pd.Timedelta(days=int(seq_len * 1.8))
        df = load_point_in_time_features(
            start=start_dt.strftime("%Y-%m-%d"),
            end=date_str,
            columns=feature_cols or [],
            symbols=symbols,
        )
        tft_scores = predict_tft(df, symbols=symbols)
    except Exception as exc:
        logger.warning(f"TFT 推理失敗: {exc}")
        tft_scores = {}

    # 組裝結果
    lgbm_alpha = 0.6
    tft_alpha  = 0.4
    enriched = []
    for item in items:
        sym = item.get("symbol", "")
        lgbm_sc = float(item.get("ml_score") or item.get("score") or 0.5)
        tft_sc  = float(tft_scores.get(sym, 0.5))  # 沒有 TFT 分數則用中性值
        ens_sc  = lgbm_alpha * lgbm_sc + tft_alpha * tft_sc
        enriched.append({
            **item,
            "lgbm_score":     round(lgbm_sc, 4),
            "tft_score":      round(tft_sc, 4),
            "ensemble_score": round(ens_sc, 4),
        })

    # 按 ensemble_score 降序排序
    enriched.sort(key=lambda x: x["ensemble_score"], reverse=True)

    return {
        "date":         date_str,
        "strategy":     strategy,
        "tft_weight":   tft_alpha,
        "lgbm_weight":  lgbm_alpha,
        "recommendations": enriched,
    }


@app.get("/reports/{date}")
def get_report(
    date: str,
    strategy: str = "tw_multifactor",
    _: None = Depends(_require_api_key),
):
    report = generate_report(ReportParams(date=date, strategy=strategy))
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no_data")
    return report


# ── 新聞情緒端點 ──────────────────────────────────────────────────────

@app.get("/features/sentiment")
def get_sentiment(
    symbols:     str  = "",
    date:        str  = "",
    use_finbert: bool = False,
    ptt_pages:   int  = 0,
    _: None = Depends(_require_api_key),
):
    """
    即時計算多支股票的新聞情緒分數。

    Query params:
      symbols:     逗號分隔的股票代碼（e.g. "2330,2317,2454"）
      date:        參考日期 YYYY-MM-DD（預設今日，用作快取 key）
      use_finbert: True 時嘗試使用 FinBERT（需安裝 transformers+torch）
      ptt_pages:   爬取 PTT Stock 板頁數（0 = 不爬 PTT）

    Returns:
      { "date": ..., "results": [{"symbol": ..., "trade_date": ..., "sent_score_5d": ...}] }
    """
    from app.sentiment import build_sentiment_features
    from datetime import date as _date_cls

    trade_date = date.strip() if date.strip() else _date_cls.today().isoformat()
    sym_list   = [s.strip() for s in symbols.split(",") if s.strip()]

    if not sym_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="symbols 參數不能為空（格式：?symbols=2330,2317）",
        )

    try:
        df = build_sentiment_features(
            sym_list,
            trade_date,
            use_finbert=use_finbert,
            ptt_pages=max(0, min(ptt_pages, 5)),   # 上限 5 頁防濫用
        )
    except Exception as exc:
        logger.warning("情緒特徵計算失敗: {}", exc)
        df = pd.DataFrame(
            [{"symbol": s, "trade_date": trade_date, "sent_score_5d": 0.0} for s in sym_list]
        )

    return {
        "date":    trade_date,
        "results": df.to_dict(orient="records"),
    }


# ════════════════════════════════════════════════════════════════════════════
# 自選股 endpoints
# ════════════════════════════════════════════════════════════════════════════

class WatchlistAddRequest(BaseModel):
    symbol: str
    name: Optional[str] = None
    note: Optional[str] = None
    tags: list[str] = []


class WatchlistUpdateRequest(BaseModel):
    name: Optional[str] = None
    note: Optional[str] = None
    tags: Optional[list[str]] = None


@app.get("/watchlist")
def get_watchlist_items(_: None = Depends(_require_api_key)):
    """
    取得自選股清單，每筆附加：
    - in_latest_recommendations: 是否在最新推薦中
    - is_held: 是否正在模擬持倉
    - latest_price: 最新收盤價（可為 null）
    """
    _ensure_watchlist_db()
    engine = get_engine()
    items = wl.get_watchlist(engine)

    if not items:
        return {"items": []}

    symbols = [item["symbol"] for item in items]

    # 最新推薦（批次取得，不重複 build）
    latest_date = _latest_trade_date()
    rec_symbols: set[str] = set()
    if latest_date:
        try:
            payload = _get_or_build_rec_payload(latest_date, "tw_hybrid", 20)
            if payload:
                rec_symbols = {i["symbol"] for i in payload.get("items", [])}
        except Exception:
            pass

    # 現有模擬持倉（可選，失敗時安全降級）
    held_symbols: set[str] = set()
    try:
        state = sim.get_state(engine)
        held_symbols = set(state.get("positions", {}).keys())
    except Exception:
        pass

    # 批次查最新價格
    price_map = fetch_latest_prices(symbols)

    for item in items:
        sym = item["symbol"]
        item["in_latest_recommendations"] = sym in rec_symbols
        item["is_held"] = sym in held_symbols
        item["latest_price"] = price_map.get(sym)

    return {"items": items}


@app.post("/watchlist")
def add_to_watchlist(req: WatchlistAddRequest, _: None = Depends(_require_api_key)):
    """新增或覆寫自選股（以 symbol 為 PK，重複加入視為更新）。"""
    _ensure_watchlist_db()
    engine = get_engine()
    item = wl.add_watchlist_item(engine, req.symbol, req.name, req.note, req.tags)
    return {"status": "ok", "item": item}


@app.patch("/watchlist/{symbol}")
def update_watchlist_item_route(
    symbol: str,
    req: WatchlistUpdateRequest,
    _: None = Depends(_require_api_key),
):
    """部分更新自選股的 name / note / tags（只傳要改的欄位）。"""
    _ensure_watchlist_db()
    engine = get_engine()
    item = wl.update_watchlist_item(engine, symbol, req.name, req.note, req.tags)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="symbol_not_found")
    return {"status": "ok", "item": item}


@app.delete("/watchlist/{symbol}")
def delete_from_watchlist(symbol: str, _: None = Depends(_require_api_key)):
    """從自選股刪除指定 symbol。"""
    _ensure_watchlist_db()
    engine = get_engine()
    deleted = wl.delete_watchlist_item(engine, symbol)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="symbol_not_found")
    return {"status": "ok", "symbol": symbol}


# ════════════════════════════════════════════════════════════════════════════
# 模擬股市 endpoints
# ════════════════════════════════════════════════════════════════════════════

class SimBuyRequest(BaseModel):
    symbol: str
    name: str = ""
    shares: int
    price: Optional[float] = None   # None → 使用最新收盤價


class SimSellRequest(BaseModel):
    symbol: str
    shares: int
    price: Optional[float] = None       # None → 使用最新收盤價
    reason: str = "manual_sell"         # 賣出原因（供績效分析用）


class SimResetRequest(BaseModel):
    initial_cash: float = 100_000.0


class SimRestoreRequest(BaseModel):
    state: dict


@app.get("/simulation/portfolio")
def get_simulation_portfolio(_: None = Depends(_require_api_key)):
    """取得模擬帳戶完整狀態：持倉（含即時損益）、現金、資產走勢、交易紀錄。"""
    _ensure_sim_db()
    engine = get_engine()
    state = sim.get_state(engine)

    positions_map: dict = state.get("positions", {})

    # ── 批次查價（一次 SQL 取代 N 次）──────────────────────────────────────────
    price_map = fetch_latest_prices(list(positions_map.keys()))

    positions_list = []
    stock_value = 0.0

    for symbol, pos in positions_map.items():
        current_price = price_map.get(symbol) or pos["avg_cost"]
        shares = pos["shares"]
        market_value = current_price * shares
        cost_basis = pos["avg_cost"] * shares
        pnl = market_value - cost_basis
        pnl_pct = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0

        positions_list.append({
            "symbol":        symbol,
            "name":          pos.get("name", symbol),
            "shares":        shares,
            "avg_cost":      round(pos["avg_cost"], 2),
            "current_price": round(current_price, 2),
            "market_value":  round(market_value, 2),
            "cost_basis":    round(cost_basis, 2),
            "pnl":           round(pnl, 2),
            "pnl_pct":       round(pnl_pct, 2),
        })
        stock_value += market_value

    total_equity = state["cash"] + stock_value
    initial_cash = state.get("initial_cash", total_equity) or total_equity
    weekly_baseline = _get_weekly_equity_baseline(state, total_equity)
    total_return = (
        (total_equity - weekly_baseline) / weekly_baseline * 100
        if weekly_baseline > 0 else 0.0
    )
    total_pnl = total_equity - initial_cash

    # record_equity 只在交易後呼叫（不在 GET 每次查詢時寫入）
    return {
        "cash":           round(state["cash"], 2),
        "stock_value":    round(stock_value, 2),
        "total_equity":   round(total_equity, 2),
        "initial_cash":   round(initial_cash, 2),
        "weekly_baseline_equity": round(weekly_baseline, 2),
        "total_return":   round(total_return, 2),
        "total_pnl":      round(total_pnl, 2),
        "positions":      positions_list,
        "trades":         list(reversed(state.get("trades", [])))[:100],
        "equity_history": state.get("equity_history", []),
    }


@app.get("/simulation/price/{symbol}")
def get_simulation_price(symbol: str, _: None = Depends(_require_api_key)):
    """取得個股最新收盤價。"""
    price = fetch_latest_price(symbol)
    if price is None:
        raise HTTPException(status_code=404, detail=f"找不到 {symbol} 的價格資料")
    name = fetch_instrument_name(symbol) or symbol
    return {"symbol": symbol, "name": name, "price": price}


@app.post("/simulation/buy")
def simulation_buy(req: SimBuyRequest, _: None = Depends(_require_api_key)):
    _ensure_sim_db()
    engine = get_engine()

    price = req.price
    if price is None:
        price = fetch_latest_price(req.symbol)
        if price is None:
            raise HTTPException(status_code=404, detail=f"找不到 {req.symbol} 的價格資料")

    name = req.name or fetch_instrument_name(req.symbol) or req.symbol

    try:
        sim.buy(engine, req.symbol, name, req.shares, price)
        # 交易後記錄資產快照
        try:
            state = sim.get_state(engine)
            prices = fetch_latest_prices(list(state.get("positions", {}).keys()))
            eq = state["cash"] + sum(
                (prices.get(s) or v["avg_cost"]) * v["shares"]
                for s, v in state.get("positions", {}).items()
            )
            sim.record_equity(engine, eq)
        except Exception:
            logger.warning("買入後記錄 equity 失敗（非致命）")
        return {
            "status": "ok",
            "message": f"✅ 買入 {req.symbol} {req.shares} 股 @ {price:.2f} 元",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/simulation/sell")
def simulation_sell(req: SimSellRequest, _: None = Depends(_require_api_key)):
    _ensure_sim_db()
    engine = get_engine()

    price = req.price
    if price is None:
        price = fetch_latest_price(req.symbol)
        if price is None:
            raise HTTPException(status_code=404, detail=f"找不到 {req.symbol} 的價格資料")

    try:
        sim.sell(engine, req.symbol, req.shares, price, reason=req.reason)
        # 交易後記錄資產快照
        try:
            state = sim.get_state(engine)
            prices = fetch_latest_prices(list(state.get("positions", {}).keys()))
            eq = state["cash"] + sum(
                (prices.get(s) or v["avg_cost"]) * v["shares"]
                for s, v in state.get("positions", {}).items()
            )
            sim.record_equity(engine, eq)
        except Exception:
            logger.warning("賣出後記錄 equity 失敗（非致命）")
        return {
            "status": "ok",
            "message": f"✅ 賣出 {req.symbol} {req.shares} 股 @ {price:.2f} 元",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/simulation/reset")
def simulation_reset(req: SimResetRequest, _: None = Depends(_require_api_key)):
    _ensure_sim_db()
    engine = get_engine()
    sim.initialize(engine, req.initial_cash)
    return {
        "status": "ok",
        "message": f"✅ 已重置模擬帳戶，初始資金 {req.initial_cash:,.0f} 元",
    }


@app.get("/simulation/raw_state")
def get_simulation_raw_state(_: None = Depends(_require_api_key)):
    """回傳原始 JSONB 狀態（供備份下載用）。"""
    _ensure_sim_db()
    engine = get_engine()
    return sim.get_state(engine)


@app.post("/simulation/restore")
def simulation_restore(req: SimRestoreRequest, _: None = Depends(_require_api_key)):
    """從上傳的備份 dict 還原帳戶狀態。"""
    _ensure_sim_db()
    engine = get_engine()
    try:
        sim.restore_state(engine, req.state)
        return {"status": "ok", "message": "✅ 帳戶已從備份還原"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── 一鍵換股 ──────────────────────────────────────────────────────────────────

class SimRebalanceRequest(BaseModel):
    strategy: str = "tw_hybrid"
    top_n: int = 20
    allocation_mode: str = "black_litterman"
    allocation_max_weight: float = 0.08
    allocation_lookback: int = 60
    allocation_view_confidence: float = 0.30
    stop_loss_pct: float = 15.0   # 停損線：跌超過此%強制賣出
    dry_run: bool = True           # True=預覽, False=實際執行


@app.post("/simulation/rebalance")
def simulation_rebalance(req: SimRebalanceRequest, _: None = Depends(_require_api_key)):
    """
    一鍵換股：依最新選股訊號，自動計算並（可選）執行換倉。

    邏輯：
    1. 取最新推薦清單（週五訊號）
    2. 比對現有持倉：
       - 停損賣出：持倉跌幅 >= stop_loss_pct
       - 訊號賣出：持倉不在新訊號清單中
       - 繼續持有：持倉仍在新訊號清單中
       - 新增買入：新訊號中尚未持有的股票
    3. dry_run=True → 回傳預覽；dry_run=False → 實際執行
    """
    _ensure_sim_db()
    engine = get_engine()

    # ── 1. 取得最新推薦訊號 ─────────────────────────────────────────────────
    latest_date = _latest_trade_date()
    if latest_date is None:
        raise HTTPException(status_code=404, detail="no_data")

    params = StrategyParams(top_n=req.top_n)
    if req.strategy == "tw_hybrid":
        rec_df = build_hybrid_recommendations(latest_date, params, HybridParams())
    elif req.strategy == "tw_multifactor":
        rec_df = build_recommendations(latest_date, params)
    else:
        raise HTTPException(status_code=400, detail="unsupported_strategy")

    if rec_df.empty or "symbol" not in rec_df.columns:
        raise HTTPException(status_code=404, detail="no_recommendations")
    rec_df = (
        rec_df.sort_values("score", ascending=False)
        .drop_duplicates(subset=["symbol"], keep="first")
        .reset_index(drop=True)
    )

    name_map = fetch_instrument_names()
    signal_symbols = set(rec_df["symbol"].tolist())

    # 建立訊號 symbol → score 對照
    score_map: dict[str, float] = {}
    for _, row in rec_df.iterrows():
        score_map[row["symbol"]] = float(row.get("score", 0.0))

    try:
        allocation = _build_allocation_params(
            req.allocation_mode,
            req.allocation_max_weight,
            req.allocation_lookback,
            req.allocation_view_confidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    exposure = _extract_breakdown_value(rec_df.iloc[0].to_dict(), "exposure") or 1.0
    allocation_mode = normalize_allocation_mode(allocation.mode)
    if allocation_mode == "black_litterman":
        prices_df = fetch_price_history(
            list(signal_symbols),
            latest_date,
            lookback_days=allocation.lookback + 10,
        )
        target_weights = build_bl_weights(
            scores=score_map,
            prices_df=prices_df,
            exposure=exposure,
            max_weight=allocation.max_weight,
            lookback=allocation.lookback,
            view_confidence=allocation.view_confidence,
        )
    else:
        equal_weight = min(exposure / len(signal_symbols), allocation.max_weight) if signal_symbols else 0.0
        target_weights = {symbol: equal_weight for symbol in signal_symbols}
    if not any(float(weight) > 0 for weight in target_weights.values()):
        equal_weight = min(exposure / len(signal_symbols), allocation.max_weight) if signal_symbols else 0.0
        target_weights = {symbol: equal_weight for symbol in signal_symbols}

    # ── 2. 取得現有持倉 ─────────────────────────────────────────────────────
    state = sim.get_state(engine)
    positions: dict = state.get("positions", {})
    cash: float = state["cash"]

    to_sell_stop: list[dict] = []   # 停損賣出
    to_sell_exit: list[dict] = []   # 訊號換出
    to_keep:      list[dict] = []   # 繼續持有
    to_buy:       list[dict] = []   # 新增買入

    # ── 3a. 批次查現有持倉最新價格（一次 SQL）─────────────────────────────
    position_symbols = list(positions.keys())
    position_price_map = fetch_latest_prices(position_symbols)
    current_market_values = {
        symbol: (position_price_map.get(symbol) or pos["avg_cost"]) * pos["shares"]
        for symbol, pos in positions.items()
    }
    total_equity = cash + sum(current_market_values.values())

    for symbol, pos in positions.items():
        current_price = position_price_map.get(symbol) or pos["avg_cost"]
        avg_cost      = pos["avg_cost"]
        shares        = pos["shares"]
        pnl_pct       = (current_price - avg_cost) / avg_cost * 100 if avg_cost > 0 else 0.0
        market_value  = current_price * shares

        fee = max(20.0, current_price * shares * 0.001425)
        tax = current_price * shares * 0.003
        proceeds = current_price * shares - fee - tax

        base = {
            "symbol":        symbol,
            "name":          pos.get("name", name_map.get(symbol, symbol)),
            "shares":        shares,
            "avg_cost":      round(avg_cost, 2),
            "current_price": round(current_price, 2),
            "market_value":  round(market_value, 2),
            "pnl_pct":       round(pnl_pct, 2),
            "sell_proceeds": round(proceeds, 2),
        }

        if pnl_pct <= -req.stop_loss_pct:
            to_sell_stop.append({
                **base,
                "reason":      f"跌幅 {pnl_pct:.1f}% ≥ 停損線 {req.stop_loss_pct:.0f}%",
                "sell_reason": "stop_loss",
            })
        elif symbol not in signal_symbols:
            to_sell_exit.append({
                **base,
                "reason":      "不在新訊號清單中",
                "sell_reason": "rebalance_exit",
            })
        else:
            current_weight = market_value / total_equity if total_equity > 0 else 0.0
            to_keep.append({
                **base,
                "score": round(score_map.get(symbol, 0.0), 4),
                "current_weight": round(current_weight, 6),
                "target_weight": round(float(target_weights.get(symbol, 0.0)), 6),
            })

    # ── 3b. 批次查新增買入候選價格 ──────────────────────────────────────────
    existing_symbols = set(positions.keys())
    candidate_symbols = [
        row["symbol"] for _, row in rec_df.iterrows()
        if row["symbol"] not in existing_symbols
    ]
    candidate_price_map = fetch_latest_prices(candidate_symbols)

    for _, row in rec_df.iterrows():
        symbol = row["symbol"]
        if symbol in existing_symbols:
            continue  # 已持有 → 繼續持有，不重複買
        current_price = candidate_price_map.get(symbol)
        if current_price is None:
            continue
        to_buy.append({
            "symbol":        symbol,
            "name":          name_map.get(symbol, symbol),
            "current_price": round(current_price, 2),
            "score":         round(float(row.get("score", 0.0)), 4),
            "target_weight": round(float(target_weights.get(symbol, 0.0)), 6),
            "shares":        0,   # 待計算
            "est_cost":      0.0, # 待計算
        })

    # ── 4. 計算預估可用資金與每檔買入股數 ─────────────────────────────────
    sell_proceeds_total = sum(
        item["sell_proceeds"] for item in to_sell_stop + to_sell_exit
    )
    available_for_buy = cash + sell_proceeds_total
    n_buy = len(to_buy)
    buy_weight_sum = sum(float(item.get("target_weight", 0.0)) for item in to_buy)
    per_stock_budget = (available_for_buy / n_buy) if n_buy > 0 else 0.0

    for item in to_buy:
        price = item["current_price"]
        budget = (
            available_for_buy * float(item.get("target_weight", 0.0)) / buy_weight_sum
            if buy_weight_sum > 0
            else per_stock_budget
        )
        item["budget"] = round(budget, 2)
        if price > 0 and budget > 0:
            # 扣除手續費後最多能買多少股
            max_shares = int(budget / (price * 1.001425))
            est_cost   = price * max_shares + max(20.0, price * max_shares * 0.001425)
            item["shares"]   = max_shares
            item["est_cost"] = round(est_cost, 2)

    # ── 5a. 預覽模式 → 直接回傳計畫 ────────────────────────────────────────
    if req.dry_run:
        return {
            "date":               latest_date,
            "strategy":           req.strategy,
            "allocation_mode":    allocation_mode,
            "exposure":           round(exposure, 4),
            "stop_loss_pct":      req.stop_loss_pct,
            "to_sell_stop":       to_sell_stop,
            "to_sell_exit":       to_sell_exit,
            "to_keep":            to_keep,
            "to_buy":             to_buy,
            "cash_before":        round(cash, 2),
            "total_equity":       round(total_equity, 2),
            "sell_proceeds_total":round(sell_proceeds_total, 2),
            "available_for_buy":  round(available_for_buy, 2),
            "per_stock_budget":   round(per_stock_budget, 2),
            "n_sell":             len(to_sell_stop) + len(to_sell_exit),
            "n_buy":              n_buy,
            "n_keep":             len(to_keep),
        }

    # ── 5b. 執行模式 → 先賣後買 ─────────────────────────────────────────────
    results: list[dict] = []

    # 先執行所有賣出
    for item in to_sell_stop + to_sell_exit:
        try:
            sim.sell(
                engine, item["symbol"], item["shares"], item["current_price"],
                reason=item.get("sell_reason", "rebalance_exit"),
            )
            results.append({
                "action":  "賣出",
                "symbol":  item["symbol"],
                "name":    item["name"],
                "shares":  item["shares"],
                "price":   item["current_price"],
                "status":  "ok",
            })
        except Exception as e:
            results.append({
                "action":  "賣出",
                "symbol":  item["symbol"],
                "name":    item["name"],
                "status":  "error",
                "message": str(e),
            })

    # 重新讀取現金（已更新）
    state_after_sell = sim.get_state(engine)
    cash_after_sell  = state_after_sell["cash"]
    per_stock_budget_actual = (cash_after_sell / n_buy) if n_buy > 0 else 0.0

    # 再執行所有買入
    for item in to_buy:
        price = item["current_price"]
        if price <= 0:
            continue
        actual_budget = (
            cash_after_sell * float(item.get("target_weight", 0.0)) / buy_weight_sum
            if buy_weight_sum > 0
            else per_stock_budget_actual
        )
        max_shares = int(actual_budget / (price * 1.001425))
        if max_shares <= 0:
            results.append({
                "action":  "買入",
                "symbol":  item["symbol"],
                "name":    item["name"],
                "status":  "skip",
                "message": "資金不足，跳過",
            })
            continue
        try:
            sim.buy(engine, item["symbol"], item["name"], max_shares, price)
            results.append({
                "action":  "買入",
                "symbol":  item["symbol"],
                "name":    item["name"],
                "shares":  max_shares,
                "price":   price,
                "status":  "ok",
            })
        except Exception as e:
            results.append({
                "action":  "買入",
                "symbol":  item["symbol"],
                "name":    item["name"],
                "status":  "error",
                "message": str(e),
            })

    ok_count  = sum(1 for r in results if r["status"] == "ok")
    err_count = sum(1 for r in results if r["status"] == "error")

    # 換股完成後記錄資產快照
    try:
        state_final = sim.get_state(engine)
        final_prices = fetch_latest_prices(list(state_final.get("positions", {}).keys()))
        eq_final = state_final["cash"] + sum(
            (final_prices.get(s) or v["avg_cost"]) * v["shares"]
            for s, v in state_final.get("positions", {}).items()
        )
        sim.record_equity(engine, eq_final)
    except Exception:
        logger.warning("換股後記錄 equity 失敗（非致命）")

    return {
        "status":  "ok",
        "date":    latest_date,
        "summary": f"執行完成：{ok_count} 筆成功，{err_count} 筆失敗",
        "results": results,
    }


# ── 模擬績效分析（FIFO）──────────────────────────────────────────────────────

def _compute_sim_performance(trades: list[dict]) -> dict:
    """
    FIFO 配對已結算交易，計算績效指標。

    買賣配對原則：
    - 依交易時間排序
    - 每筆賣出往前尋找最早未配對的買入批次（FIFO）
    - 已含手續費 / 稅的 proceeds / cost_basis
    - 舊格式交易（無 sell_reason）以 "manual_sell" 補齊
    """
    buy_queues: dict[str, list[dict]] = {}   # symbol → [{date, price, shares, fee_per_share}]
    closed: list[dict] = []

    for trade in sorted(trades, key=lambda t: t.get("date", "")):
        action  = trade.get("action", "")
        symbol  = trade.get("symbol", "")
        shares  = int(trade.get("shares", 0))
        price   = float(trade.get("price", 0.0))
        fee     = float(trade.get("fee", 0.0))
        tax     = float(trade.get("tax", 0.0))
        t_date  = str(trade.get("date", ""))

        if action == "買入":
            buy_queues.setdefault(symbol, []).append({
                "date":          t_date,
                "price":         price,
                "shares":        shares,
                "fee_per_share": fee / shares if shares > 0 else 0.0,
            })

        elif action == "賣出" and shares > 0:
            sell_proceeds_total = price * shares - fee - tax
            remaining   = shares
            cost_basis  = 0.0
            lot_info: list[tuple[int, int]] = []   # (use_shares, holding_days)

            queue = buy_queues.get(symbol, [])
            while remaining > 0 and queue:
                lot      = queue[0]
                use      = min(remaining, lot["shares"])
                cost_basis += (lot["price"] + lot["fee_per_share"]) * use

                try:
                    buy_dt  = datetime.strptime(lot["date"][:10], "%Y-%m-%d")
                    sell_dt = datetime.strptime(t_date[:10], "%Y-%m-%d")
                    days    = max(0, (sell_dt - buy_dt).days)
                except Exception:
                    days = 0

                lot_info.append((use, days))
                lot["shares"] -= use
                remaining     -= use
                if lot["shares"] == 0:
                    queue.pop(0)

            matched = shares - remaining
            if matched > 0:
                scale          = matched / shares       # 部分賣出時按比例縮放 proceeds
                realized_pnl   = sell_proceeds_total * scale - cost_basis
                avg_hold_days  = (
                    sum(u * d for u, d in lot_info) / matched if matched > 0 else 0.0
                )
                closed.append({
                    "sell_date":     t_date[:10],
                    "symbol":        symbol,
                    "name":          trade.get("name", ""),
                    "shares":        matched,
                    "sell_price":    round(price, 2),
                    "sell_proceeds": round(sell_proceeds_total * scale, 2),
                    "cost_basis":    round(cost_basis, 2),
                    "realized_pnl":  round(realized_pnl, 2),
                    "pnl_pct":       round(realized_pnl / cost_basis * 100, 2)
                                     if cost_basis > 0 else 0.0,
                    "holding_days":  round(avg_hold_days, 1),
                    "sell_reason":   trade.get("sell_reason", "manual_sell"),
                })

    if not closed:
        return {
            "total_trades": 0, "win_rate": 0.0, "profit_factor": None,
            "avg_win_pnl": 0.0, "avg_loss_pnl": 0.0,
            "max_win_pnl": 0.0, "max_loss_pnl": 0.0,
            "avg_holding_days": 0.0, "total_realized_pnl": 0.0,
            "by_sell_reason": {}, "closed_trades": [],
        }

    wins   = [t for t in closed if t["realized_pnl"] > 0]
    losses = [t for t in closed if t["realized_pnl"] <= 0]

    total_win_pnl  = sum(t["realized_pnl"] for t in wins)
    total_loss_pnl = abs(sum(t["realized_pnl"] for t in losses))

    by_reason: dict[str, dict] = {}
    for t in closed:
        r = t["sell_reason"]
        if r not in by_reason:
            by_reason[r] = {"count": 0, "wins": 0, "total_pnl": 0.0}
        by_reason[r]["count"]     += 1
        by_reason[r]["total_pnl"] += t["realized_pnl"]
        if t["realized_pnl"] > 0:
            by_reason[r]["wins"] += 1
    for r_data in by_reason.values():
        r_data["win_rate"]   = round(r_data["wins"] / r_data["count"] * 100, 1) if r_data["count"] else 0.0
        r_data["total_pnl"]  = round(r_data["total_pnl"], 2)

    profit_factor = (
        round(total_win_pnl / total_loss_pnl, 3) if total_loss_pnl > 0 else None
    )

    return {
        "total_trades":     len(closed),
        "win_rate":         round(len(wins) / len(closed) * 100, 1),
        "profit_factor":    profit_factor,
        "avg_win_pnl":      round(total_win_pnl / len(wins), 2)   if wins   else 0.0,
        "avg_loss_pnl":     round(sum(t["realized_pnl"] for t in losses) / len(losses), 2)
                            if losses else 0.0,
        "max_win_pnl":      round(max((t["realized_pnl"] for t in wins),   default=0.0), 2),
        "max_loss_pnl":     round(min((t["realized_pnl"] for t in losses), default=0.0), 2),
        "avg_holding_days": round(sum(t["holding_days"] for t in closed) / len(closed), 1),
        "total_realized_pnl": round(sum(t["realized_pnl"] for t in closed), 2),
        "by_sell_reason":   by_reason,
        "closed_trades":    closed,
    }


@app.get("/simulation/performance")
def get_simulation_performance(_: None = Depends(_require_api_key)):
    """
    模擬帳戶已結算交易的 FIFO 績效分析。

    回傳：
    - total_trades, win_rate, profit_factor
    - avg_win_pnl, avg_loss_pnl, max_win_pnl, max_loss_pnl
    - avg_holding_days, total_realized_pnl
    - by_sell_reason: 依賣出原因分群統計
    - closed_trades: 每筆已結算明細
    """
    _ensure_sim_db()
    engine = get_engine()
    state  = sim.get_state(engine)
    return _compute_sim_performance(state.get("trades", []))
