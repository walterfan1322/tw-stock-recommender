"""
app/backtest.py
===============
回測引擎。

Step 8 升級：
  - 動態滑價（Kyle's lambda 近似）：slippage_model="dynamic"
  - 倖存者偏差修正：survivorship_path 指向退市事件 CSV
  - HMM exposure 優先（fallback → MA200 → 1.0）
  - 重構共用引擎 _run_backtest_engine()，消除重複程式碼
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from app.bl_optimizer import build_bl_weights
from app.config import get_settings
from app.features import dedupe_feature_rows
from app.hybrid_strategy import HybridParams, rank_hybrid
from app.strategy import StrategyParams, add_breakdown, rank_universe
from app.survivorship import (
    CorporateActionEvent,
    DelistEvent,
    apply_delist_shock,
    apply_corporate_actions,
    detect_newly_delisted,
    filter_active_symbols,
    load_corporate_actions,
    load_delist_events,
)


# ── 參數 ──────────────────────────────────────────────────────────


@dataclass
class CostParams:
    commission_rate: float = 0.001425     # 單邊券商手續費
    transaction_tax_rate: float = 0.003   # 賣出證交稅
    slippage_bps: float = 5.0             # 靜態基礎滑價（bps）
    slippage_model: str = "static"        # "static" | "dynamic"
    impact_coeff: float = 0.1             # 動態滑價市場衝擊係數
    survivorship_path: Optional[str] = None  # 退市事件 CSV；None = 不修正
    corporate_actions_path: Optional[str] = None
    participation_limit: float = 0.10
    block_limit_moves: bool = True
    block_zero_volume: bool = True


# ── Utilities ─────────────────────────────────────────────────────


@dataclass
class AllocationParams:
    mode: str = "equal_weight"
    max_weight: float = 0.08
    lookback: int = 60
    view_confidence: float = 0.30


def normalize_allocation_mode(mode: str | None) -> str:
    value = (mode or "equal_weight").strip().lower()
    aliases = {
        "equal": "equal_weight",
        "equal_weight": "equal_weight",
        "ew": "equal_weight",
        "black_litterman": "black_litterman",
        "bl": "black_litterman",
    }
    normalized = aliases.get(value)
    if normalized is None:
        raise ValueError("unsupported_allocation_mode")
    return normalized


def compute_metrics(equity_curve: pd.DataFrame) -> dict:
    series = equity_curve.copy().sort_values("trade_date")
    series["return"] = series["equity"].pct_change().fillna(0.0)
    daily = series["return"]
    if len(daily) <= 1:
        return {
            "cagr": 0.0,
            "annual_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "worst_month_return": 0.0,
        }
    num_days = len(daily) - 1
    cagr = (series["equity"].iloc[-1] / series["equity"].iloc[0]) ** (252 / num_days) - 1
    annual_vol = daily.std(ddof=0) * np.sqrt(252)
    sharpe = (daily.mean() * 252) / annual_vol if annual_vol != 0 else 0.0
    running_max = series["equity"].cummax()
    max_drawdown = (series["equity"] / running_max - 1).min()
    monthly = (
        series.set_index(pd.to_datetime(series["trade_date"]))["equity"]
        .resample("ME")
        .last()
        .pct_change()
    )
    worst_month = monthly.min() if not monthly.dropna().empty else 0.0
    return {
        "cagr": float(cagr),
        "annual_vol": float(annual_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "worst_month_return": float(worst_month),
    }


def _weekly_rebalance_dates(trade_dates: pd.Series) -> list[pd.Timestamp]:
    weeks = trade_dates.dt.to_period("W-FRI")
    grouped = trade_dates.groupby(weeks).max()
    return list(grouped.sort_values())


def _get_exposure(daily: pd.DataFrame) -> float:
    """
    HMM 狀態驅動的動態曝險。
    使用 HMM 計算的 exposure（bull=1.0, sideways=0.6, bear=0.2）。
    Grid backtest 驗證：bear override 無顯著效果，已移除。
    """
    # 使用 HMM exposure
    if "hmm_exposure" in daily.columns:
        vals = daily["hmm_exposure"].dropna()
        if not vals.empty:
            return float(vals.iloc[0])
    if "ma200_regime_flag" in daily.columns:
        regime = daily["ma200_regime_flag"].dropna()
        if not regime.empty:
            return 1.0 if int(regime.iloc[0]) == 1 else 0.5
    return 1.0


def _build_targets(
    daily: pd.DataFrame,
    params: StrategyParams,
    exposure: float,
    allocation: AllocationParams,
    price_history: pd.DataFrame | None = None,
    delist_map: dict[str, DelistEvent] | None = None,
    as_of_date: pd.Timestamp | None = None,
) -> dict[str, float]:
    ranked = rank_universe(daily, params).drop_duplicates(subset=["symbol"], keep="first")
    if ranked.empty:
        return {}
    if delist_map and as_of_date is not None:
        active_symbols = set(filter_active_symbols(ranked["symbol"].astype(str).tolist(), as_of_date, delist_map))
        ranked = ranked[ranked["symbol"].astype(str).isin(active_symbols)].copy()
        if ranked.empty:
            return {}
    return _allocate_targets(ranked, "score", exposure, allocation, price_history)


def _build_hybrid_targets(
    daily: pd.DataFrame,
    params: StrategyParams,
    hybrid: HybridParams,
    exposure: float,
    allocation: AllocationParams,
    price_history: pd.DataFrame | None = None,
    delist_map: dict[str, DelistEvent] | None = None,
    as_of_date: pd.Timestamp | None = None,
) -> dict[str, float]:
    ranked = rank_hybrid(daily, params, hybrid).drop_duplicates(subset=["symbol"], keep="first")
    if ranked.empty:
        return {}
    if delist_map and as_of_date is not None:
        active_symbols = set(filter_active_symbols(ranked["symbol"].astype(str).tolist(), as_of_date, delist_map))
        ranked = ranked[ranked["symbol"].astype(str).isin(active_symbols)].copy()
        if ranked.empty:
            return {}
    return _allocate_targets(ranked, "hybrid_score", exposure, allocation, price_history)


def _equal_weight_targets(
    symbols: list[str],
    exposure: float,
    max_weight: float,
) -> dict[str, float]:
    if not symbols:
        return {}
    weight = min(exposure / len(symbols), max_weight)
    return {symbol: weight for symbol in symbols}


def _allocate_targets(
    ranked: pd.DataFrame,
    score_col: str,
    exposure: float,
    allocation: AllocationParams,
    price_history: pd.DataFrame | None,
) -> dict[str, float]:
    symbols = ranked["symbol"].astype(str).tolist()
    if not symbols:
        return {}

    # 波動度防護：高波動時自動降低曝險
    if "vol_20d" in ranked.columns:
        avg_vol = ranked["vol_20d"].dropna().mean()
        if avg_vol > 0.04:    # 年化波動 > 63% (0.04*sqrt(252))
            exposure = min(exposure, 0.35)
        elif avg_vol > 0.03:  # 年化波動 > 47%
            exposure = min(exposure, 0.50)

    mode = normalize_allocation_mode(allocation.mode)
    if mode == "equal_weight":
        return _equal_weight_targets(symbols, exposure, allocation.max_weight)

    scores = ranked.set_index("symbol")[score_col].astype(float).to_dict()
    weights = build_bl_weights(
        scores=scores,
        prices_df=price_history if price_history is not None else pd.DataFrame(),
        exposure=exposure,
        max_weight=allocation.max_weight,
        lookback=allocation.lookback,
        view_confidence=allocation.view_confidence,
    )
    positive = {symbol: float(weight) for symbol, weight in weights.items() if weight > 0}
    if positive:
        return positive
    return _equal_weight_targets(symbols, exposure, allocation.max_weight)


def _slice_price_history(
    close_matrix: pd.DataFrame,
    signal_date: pd.Timestamp,
    symbols: list[str],
    lookback: int,
) -> pd.DataFrame:
    if close_matrix.empty or not symbols:
        return pd.DataFrame()
    available = [symbol for symbol in symbols if symbol in close_matrix.columns]
    if not available:
        return pd.DataFrame()
    history = close_matrix.loc[:signal_date, available]
    if history.empty:
        return history
    return history.tail(lookback + 5)


def _apply_stop_rule(
    holdings: dict[str, dict],
    daily: pd.DataFrame,
) -> set[str]:
    """
    雙重停損規則：
    1. 固定停損：從進場價跌超過 -15% → 停損
    2. 追蹤停損：從持倉期間最高價回撤超過 -20% → 停損
    每天都檢查（不只在再平衡日）。
    """
    if daily.empty or not holdings:
        return set()
    close_map = daily.set_index("symbol")["close"].to_dict()
    stop = set()
    for symbol, info in holdings.items():
        close = close_map.get(symbol)
        entry = info.get("entry_price")
        if close is None or entry is None or entry == 0:
            continue
        # 更新最高價（trailing stop 用）
        peak = info.get("peak_price", entry)
        if close > peak:
            info["peak_price"] = close
            peak = close
        # Rule 1: 固定停損 -15%（從進場價）
        if close / entry - 1 <= -0.15:
            stop.add(symbol)
        # Rule 2: 追蹤停損 -20%（從最高價回撤）
        elif peak > 0 and close / peak - 1 <= -0.20:
            stop.add(symbol)
    return stop


def _compute_dynamic_slippage(
    trade_value: float,
    adv: float,
    base_bps: float = 5.0,
    impact_coeff: float = 0.1,
) -> float:
    """
    動態滑價（比例，非 bps）：

    .. code-block::

        participation = min(trade_value / adv, 1.0)
        slip = (base_bps + impact_coeff * sqrt(participation) * 10000) / 10000

    當 adv 不可用（≤ 0）時，退回靜態 base_bps。
    """
    if adv <= 0 or trade_value <= 0:
        return base_bps / 10000.0
    participation = min(trade_value / adv, 1.0)
    dynamic_bps = base_bps + impact_coeff * math.sqrt(participation) * 10000.0
    return dynamic_bps / 10000.0


def _scalar_from_row(row: pd.Series | pd.DataFrame, column: str, default=None):
    if isinstance(row, pd.DataFrame):
        if row.empty or column not in row.columns:
            return default
        values = row[column].dropna()
        return values.iloc[0] if not values.empty else default
    value = row.get(column, default)
    if isinstance(value, pd.Series):
        values = value.dropna()
        return values.iloc[0] if not values.empty else default
    return value


def _is_limit_locked(row: pd.Series, is_buy: bool) -> bool:
    if not bool(_scalar_from_row(row, "limit_up_down_flag", False)):
        return False
    ret_1d = float(_scalar_from_row(row, "ret_1d", 0.0) or 0.0)
    return ret_1d >= 0.095 if is_buy else ret_1d <= -0.095


def _cap_trade_delta(
    delta: float,
    row: pd.Series,
    costs: CostParams,
) -> float:
    if abs(delta) < 1e-9:
        return 0.0
    volume = float(_scalar_from_row(row, "volume", 0.0) or 0.0)
    if costs.block_zero_volume and volume <= 0:
        return 0.0
    if costs.participation_limit <= 0:
        return delta
    max_shares = volume * float(costs.participation_limit)
    if max_shares <= 0:
        return 0.0
    if abs(delta) <= max_shares:
        return delta
    return math.copysign(max_shares, delta)


# ── 共用回測引擎 ──────────────────────────────────────────────────


def _run_backtest_engine(
    idx_dates: list[pd.Timestamp],
    rebalance_dates: set[pd.Timestamp],
    pending_targets: dict[pd.Timestamp, dict[str, float]],
    date_to_df: dict[pd.Timestamp, pd.DataFrame],
    costs: CostParams,
    delist_map: dict[str, DelistEvent],
    corporate_actions: dict[pd.Timestamp, list[CorporateActionEvent]],
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    共用回測執行迴圈。

    Returns
    -------
    (equity_rows, trade_rows, turnover_rows)
    """
    date_index = {d: i for i, d in enumerate(idx_dates)}
    holdings: dict[str, dict] = {}
    cash = 1.0
    equity_rows: list[dict] = []
    trade_rows: list[dict] = []
    turnover_rows: list[dict] = []

    for current_date in idx_dates:
        if corporate_actions:
            events = corporate_actions.get(current_date.normalize(), [])
            if events:
                holdings, cash, action_rows = apply_corporate_actions(holdings, cash, events)
                for action in action_rows:
                    action["trade_date"] = current_date.date()
                    action["side"] = str(action.get("action_type", "")).upper()
                    action["trade_value"] = action.get("cash_amount", 0.0)
                    action["commission"] = 0.0
                    action["tax"] = 0.0
                    action["slippage"] = 0.0
                    action["shares"] = holdings.get(action["symbol"], {}).get("shares", 0.0)
                    action["price"] = holdings.get(action["symbol"], {}).get("entry_price", 0.0)
                    action["reason"] = f"corporate_action:{action['action_type']}"
                trade_rows.extend(action_rows)

        # ── Step A：在 rebalance date 排除停損 & 退市標的 ──────────
        if current_date in rebalance_dates:
            daily = date_to_df.get(current_date, pd.DataFrame()).copy()
            stop_symbols = _apply_stop_rule(holdings, daily)
            targets = pending_targets.get(current_date, {}).copy()
            for sym in list(targets.keys()):
                if sym in stop_symbols:
                    targets.pop(sym, None)
                elif sym in delist_map and delist_map[sym].delist_date <= current_date:
                    # 倖存者偏差修正：已退市標的不再納入
                    targets.pop(sym, None)
            pending_targets[current_date] = targets

        # ── Step B：每天偵測持倉中的退市標的，施加衝擊平倉 ─────────
        if delist_map:
            newly_delisted = detect_newly_delisted(holdings, current_date, delist_map)
            if newly_delisted:
                holdings, cash, forced = apply_delist_shock(
                    holdings, cash, newly_delisted, delist_map,
                    tax_rate=costs.transaction_tax_rate,
                )
                for t in forced:
                    t["trade_date"] = current_date.date()
                trade_rows.extend(forced)

        # ── Step B.5：每日停損檢查 → 強制平倉 ──────────────────────
        if holdings:
            daily_for_stop = date_to_df.get(current_date, pd.DataFrame()).copy()
            stop_symbols = _apply_stop_rule(holdings, daily_for_stop)
            if stop_symbols and not daily_for_stop.empty:
                stop_close = daily_for_stop.set_index("symbol")["close"].to_dict()
                for sym in stop_symbols:
                    if sym not in holdings:
                        continue
                    info = holdings[sym]
                    close_px = stop_close.get(sym)
                    if close_px is None or close_px <= 0:
                        continue
                    shares = info["shares"]
                    trade_val = shares * close_px
                    commission = trade_val * costs.commission_rate
                    tax = trade_val * costs.transaction_tax_rate
                    cash += trade_val - commission - tax
                    trade_rows.append({
                        "trade_date": current_date.date(),
                        "symbol": sym,
                        "side": "SELL",
                        "shares": shares,
                        "price": close_px,
                        "trade_value": trade_val,
                        "commission": commission,
                        "tax": tax,
                        "slippage": 0.0,
                        "reason": "stop_loss",
                    })
                    del holdings[sym]
                # Also remove stopped symbols from any pending targets
                for td in list(pending_targets.keys()):
                    for sym in stop_symbols:
                        pending_targets[td].pop(sym, None)

        # ── Step C：執行換倉（次日開盤） ────────────────────────────
        idx = date_index.get(current_date)
        if idx is not None and idx > 0:
            prev_date = idx_dates[idx - 1]
            if prev_date in pending_targets:
                targets = pending_targets[prev_date]
                daily_exec = date_to_df.get(current_date, pd.DataFrame()).copy()
                if not daily_exec.empty:
                    exec_rows = daily_exec.set_index("symbol")
                    open_map = exec_rows["open"].to_dict()
                    close_map = exec_rows["close"].to_dict()
                    # ADV（用 turnover 欄位近似日均成交金額）
                    adv_map: dict[str, float] = {}
                    if "turnover" in exec_rows.columns:
                        adv_map = exec_rows["turnover"].fillna(0.0).to_dict()

                    # 計算目前持倉價值
                    total_value = cash
                    current_values: dict[str, float] = {}
                    for sym, info in holdings.items():
                        price = open_map.get(sym) or close_map.get(sym)
                        if price is None:
                            continue
                        val = info["shares"] * price
                        current_values[sym] = val
                        total_value += val

                    current_weights = {
                        sym: val / total_value for sym, val in current_values.items()
                    }
                    target_weights = {k: v for k, v in targets.items() if k in open_map}

                    turnover = 0.5 * sum(
                        abs(target_weights.get(s, 0.0) - current_weights.get(s, 0.0))
                        for s in set(current_weights) | set(target_weights)
                    )
                    turnover_rows.append({"trade_date": current_date.date(), "turnover": turnover})

                    for sym in set(current_weights) | set(target_weights):
                        tgt_wt = target_weights.get(sym, 0.0)
                        tgt_val = total_value * tgt_wt
                        open_px = open_map.get(sym)
                        if open_px is None or open_px == 0:
                            continue
                        if sym not in exec_rows.index:
                            continue
                        row = exec_rows.loc[sym]
                        tgt_shares = tgt_val / open_px
                        cur_shares = holdings.get(sym, {}).get("shares", 0.0)
                        delta = tgt_shares - cur_shares
                        if abs(delta) < 1e-9:
                            continue

                        is_buy = delta > 0
                        if costs.block_limit_moves and _is_limit_locked(row, is_buy):
                            continue
                        delta = _cap_trade_delta(delta, row, costs)
                        if abs(delta) < 1e-9:
                            continue
                        trade_value_raw = abs(delta) * open_px

                        # 動態 vs 靜態滑價
                        if costs.slippage_model == "dynamic":
                            adv = adv_map.get(sym, 0.0)
                            slip = _compute_dynamic_slippage(
                                trade_value_raw, adv,
                                costs.slippage_bps, costs.impact_coeff,
                            )
                        else:
                            slip = costs.slippage_bps / 10000.0

                        exec_price = open_px * (1 + slip if is_buy else 1 - slip)
                        trade_val = abs(delta) * exec_price
                        commission = trade_val * costs.commission_rate
                        tax = trade_val * costs.transaction_tax_rate if not is_buy else 0.0
                        slippage_cost = abs(delta) * open_px * slip

                        if is_buy:
                            cash -= trade_val + commission + tax
                        else:
                            cash += trade_val - commission - tax

                        trade_rows.append(
                            {
                                "trade_date": current_date.date(),
                                "symbol": sym,
                                "side": "BUY" if is_buy else "SELL",
                                "shares": abs(delta),
                                "price": exec_price,
                                "trade_value": trade_val,
                                "commission": commission,
                                "tax": tax,
                                "slippage": slippage_cost,
                            }
                        )
                        if tgt_shares == 0:
                            holdings.pop(sym, None)
                        else:
                            if cur_shares == 0:
                                entry_price = exec_price
                            else:
                                prev_entry = holdings[sym]["entry_price"]
                                entry_price = (
                                    prev_entry * cur_shares + exec_price * abs(delta)
                                ) / (cur_shares + abs(delta))
                            holdings[sym] = {"shares": tgt_shares, "entry_price": entry_price, "peak_price": entry_price}

        # ── Step D：MTM 估值 ─────────────────────────────────────────
        daily = date_to_df.get(current_date, pd.DataFrame()).copy()
        close_map = daily.set_index("symbol")["close"].to_dict() if not daily.empty else {}
        total_value = cash
        position_value = 0.0
        for sym, info in holdings.items():
            close_px = close_map.get(sym)
            if close_px is None:
                continue
            val = info["shares"] * close_px
            position_value += val
            total_value += val
        exposure_ratio = 0.0 if total_value == 0 else position_value / total_value
        equity_rows.append(
            {
                "trade_date": current_date.date(),
                "equity": total_value,
                "exposure": exposure_ratio,
            }
        )

    return equity_rows, trade_rows, turnover_rows


# ── 公開回測函式 ──────────────────────────────────────────────────


def backtest(
    start: str,
    end: str,
    params: StrategyParams,
    costs: CostParams | None = None,
    allocation: AllocationParams | None = None,
) -> dict:
    """多因子策略回測（含倖存者偏差修正 & 動態滑價）。"""
    settings = get_settings()
    costs = costs or CostParams()
    allocation = allocation or AllocationParams()
    features_path = Path(settings.feature_cache_dir) / "features_daily"
    if not features_path.exists():
        return {}

    # 用 pyarrow dataset 統一 schema（避免 null vs double 不一致）
    import pyarrow.dataset as ds
    dataset = ds.dataset(features_path, format="parquet", partitioning="hive")
    features = dataset.to_table().to_pandas()
    features["trade_date"] = pd.to_datetime(features["trade_date"].astype(str))
    start_dt, end_dt = pd.to_datetime(start), pd.to_datetime(end)
    features = features[
        (features["trade_date"] >= start_dt) & (features["trade_date"] <= end_dt)
    ]
    features = dedupe_feature_rows(features)
    if features.empty:
        return {}

    delist_map = load_delist_events(costs.survivorship_path)
    corporate_actions = load_corporate_actions(
        path=costs.corporate_actions_path,
        start=start_dt,
        end=end_dt,
    )

    trade_dates = features["trade_date"].drop_duplicates().sort_values()
    rebalance_dates = set(_weekly_rebalance_dates(trade_dates))
    date_to_df = {d: df for d, df in features.groupby("trade_date")}
    close_matrix = features.pivot_table(
        index="trade_date",
        columns="symbol",
        values="close",
        aggfunc="last",
    )
    idx_dates = list(trade_dates)

    # 訊號計算（前一天晚收盤後）
    pending_targets: dict[pd.Timestamp, dict[str, float]] = {}
    for signal_date in rebalance_dates:
        daily = date_to_df.get(signal_date, pd.DataFrame()).copy()
        if daily.empty:
            continue
        exposure = _get_exposure(daily)
        price_history = _slice_price_history(
            close_matrix,
            signal_date,
            daily["symbol"].astype(str).tolist(),
            allocation.lookback,
        )
        pending_targets[signal_date] = _build_targets(
            daily,
            params,
            exposure,
            allocation,
            price_history,
            delist_map=delist_map,
            as_of_date=signal_date,
        )

    equity_rows, trade_rows, turnover_rows = _run_backtest_engine(
        idx_dates, rebalance_dates, pending_targets,
        date_to_df, costs, delist_map, corporate_actions,
    )

    return _finalize_backtest(
        start, end, "tw_multifactor",
        equity_rows, trade_rows, turnover_rows,
        artifacts_subdir="",
        allocation=allocation,
    )


def backtest_hybrid(
    start: str,
    end: str,
    params: StrategyParams,
    hybrid: HybridParams,
    costs: CostParams | None = None,
    allocation: AllocationParams | None = None,
) -> dict:
    """Hybrid 策略回測（含倖存者偏差修正 & 動態滑價）。"""
    settings = get_settings()
    costs = costs or CostParams()
    allocation = allocation or AllocationParams()
    features_path = Path(settings.feature_cache_dir) / "features_daily"
    if not features_path.exists():
        return {}

    # 用 pyarrow dataset 統一 schema（避免 null vs double 不一致）
    import pyarrow.dataset as ds
    dataset = ds.dataset(features_path, format="parquet", partitioning="hive")
    features = dataset.to_table().to_pandas()
    features["trade_date"] = pd.to_datetime(features["trade_date"].astype(str))
    start_dt, end_dt = pd.to_datetime(start), pd.to_datetime(end)
    features = features[
        (features["trade_date"] >= start_dt) & (features["trade_date"] <= end_dt)
    ]
    features = dedupe_feature_rows(features)
    if features.empty:
        return {}

    delist_map = load_delist_events(costs.survivorship_path)
    corporate_actions = load_corporate_actions(
        path=costs.corporate_actions_path,
        start=start_dt,
        end=end_dt,
    )

    trade_dates = features["trade_date"].drop_duplicates().sort_values()
    rebalance_dates = set(_weekly_rebalance_dates(trade_dates))
    date_to_df = {d: df for d, df in features.groupby("trade_date")}
    close_matrix = features.pivot_table(
        index="trade_date",
        columns="symbol",
        values="close",
        aggfunc="last",
    )
    idx_dates = list(trade_dates)

    pending_targets: dict[pd.Timestamp, dict[str, float]] = {}
    for signal_date in rebalance_dates:
        daily = date_to_df.get(signal_date, pd.DataFrame()).copy()
        if daily.empty:
            continue
        exposure = _get_exposure(daily)
        price_history = _slice_price_history(
            close_matrix,
            signal_date,
            daily["symbol"].astype(str).tolist(),
            allocation.lookback,
        )
        pending_targets[signal_date] = _build_hybrid_targets(
            daily,
            params,
            hybrid,
            exposure,
            allocation,
            price_history,
            delist_map=delist_map,
            as_of_date=signal_date,
        )

    equity_rows, trade_rows, turnover_rows = _run_backtest_engine(
        idx_dates, rebalance_dates, pending_targets,
        date_to_df, costs, delist_map, corporate_actions,
    )

    return _finalize_backtest(
        start, end, "tw_hybrid",
        equity_rows, trade_rows, turnover_rows,
        artifacts_subdir="hybrid_backtest",
        allocation=allocation,
    )


# ── 內部：整理輸出 ────────────────────────────────────────────────


def _finalize_backtest(
    start: str,
    end: str,
    strategy_name: str,
    equity_rows: list[dict],
    trade_rows: list[dict],
    turnover_rows: list[dict],
    artifacts_subdir: str = "",
    allocation: AllocationParams | None = None,
) -> dict:
    equity_curve = pd.DataFrame(equity_rows)
    metrics = compute_metrics(equity_curve)
    turnover_df = pd.DataFrame(turnover_rows)
    avg_turnover = turnover_df["turnover"].mean() if not turnover_df.empty else 0.0
    trades_df = pd.DataFrame(trade_rows)

    artifacts_dir = Path("artifacts")
    if artifacts_subdir:
        artifacts_dir = artifacts_dir / artifacts_subdir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    equity_curve.to_csv(artifacts_dir / "equity_curve.csv", index=False)
    trades_df.to_csv(artifacts_dir / "trades.csv", index=False)

    report = {
        "start": start,
        "end": end,
        "strategy": strategy_name,
        "allocation_mode": normalize_allocation_mode(allocation.mode) if allocation else "equal_weight",
        "allocation_max_weight": float(allocation.max_weight) if allocation else 0.08,
        "metrics": metrics,
        "avg_turnover": float(avg_turnover),
    }
    (artifacts_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    report_md = [
        "# Backtest Report",
        "",
        f"- Strategy: {strategy_name}",
        f"- Start: {start}",
        f"- End: {end}",
        "",
        "## Metrics",
        f"- Allocation Mode: {report['allocation_mode']}",
        f"- Max Weight: {report['allocation_max_weight']:.4f}",
        f"- CAGR: {metrics['cagr']:.6f}",
        f"- Annual Vol: {metrics['annual_vol']:.6f}",
        f"- Sharpe: {metrics['sharpe']:.6f}",
        f"- Max Drawdown: {metrics['max_drawdown']:.6f}",
        f"- Worst Month Return: {metrics['worst_month_return']:.6f}",
        f"- Avg Turnover: {avg_turnover:.6f}",
        "",
        "## Artifacts",
        f"- {artifacts_dir}/equity_curve.csv",
        f"- {artifacts_dir}/trades.csv",
        f"- {artifacts_dir}/report.json",
    ]
    (artifacts_dir / "report.md").write_text("\n".join(report_md), encoding="utf-8")

    return {
        "equity_curve": equity_curve,
        "trades": trades_df,
        "report": report,
    }


# ── 策略比較 ──────────────────────────────────────────────────────


def compare_strategies(
    start: str,
    end: str,
    strategies: list[str],
    params: StrategyParams,
    hybrid: HybridParams,
    costs: CostParams | None = None,
    allocation: AllocationParams | None = None,
) -> pd.DataFrame:
    rows = []
    for name in strategies:
        if name == "tw_multifactor":
            result = backtest(start, end, params, costs, allocation)
        elif name == "tw_hybrid":
            result = backtest_hybrid(start, end, params, hybrid, costs, allocation)
        else:
            continue
        equity = result.get("equity_curve", pd.DataFrame())
        report = result.get("report", {})
        metrics = report.get("metrics", {})
        avg_exposure = equity["exposure"].mean() if not equity.empty else 0.0
        rows.append(
            {
                "strategy": name,
                "cagr": metrics.get("cagr", 0.0),
                "max_drawdown": metrics.get("max_drawdown", 0.0),
                "worst_month_return": metrics.get("worst_month_return", 0.0),
                "avg_turnover": report.get("avg_turnover", 0.0),
                "avg_exposure": avg_exposure,
            }
        )
    return pd.DataFrame(rows)
