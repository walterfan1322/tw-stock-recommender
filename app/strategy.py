from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import get_settings
from app.features import load_daily_feature_slice
from app.hmm_regime import get_hmm_info_from_daily


@dataclass
class StrategyParams:
    adv_turnover_min: float = 0.0
    adv_volume_min: float = 0.0
    min_price: float = 0.0
    vol_exclude_pct: float = 0.0   # 改為0：高波動股IC為正，不應被過濾
    exclude_spike: bool = False
    top_n: int = 20


def _winsorize(series: pd.Series, lower: float = 0.05, upper: float = 0.95) -> pd.Series:
    if series.dropna().empty:
        return series
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lower=lo, upper=hi)


def _zscore(series: pd.Series) -> pd.Series:
    mean = series.mean()
    std = series.std(ddof=0)
    if std == 0 or np.isnan(std):
        return series * 0
    return (series - mean) / std


def _sector_neutralize_stub(frame: pd.DataFrame) -> pd.DataFrame:
    return frame


def _apply_filters(frame: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    df = frame.copy()
    df = df[df["close"] >= params.min_price]
    # 流動性過濾：OR 邏輯
    # 若量（張）與金額皆設門檻，任一達標即通過（處理高價股陷阱）。
    # 若只設其中一個，則只套用該條件。
    if params.adv_volume_min > 0 and params.adv_turnover_min > 0:
        liq_ok = (
            (df["adv_volume_20d"] >= params.adv_volume_min)
            | (df["adv_turnover_20d"] >= params.adv_turnover_min)
        )
        df = df[liq_ok]
    else:
        if params.adv_turnover_min > 0:
            df = df[df["adv_turnover_20d"] >= params.adv_turnover_min]
        if params.adv_volume_min > 0:
            df = df[df["adv_volume_20d"] >= params.adv_volume_min]
    if params.exclude_spike:
        if "spike_flag" in df.columns:
            df = df[~df["spike_flag"].astype(bool)]
        else:
            df = df[df["ret_1d"].abs() <= 0.3]
    if not df.empty and params.vol_exclude_pct > 0:
        cutoff = df["vol_20d"].quantile(1 - params.vol_exclude_pct)
        df = df[df["vol_20d"] <= cutoff]
    return df


def _score_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    多因子 z-score 合成 (v3)。
    Baseline: ret_120d (60%) + roe (25%) + revenue_yoy (15%)
    + IMOM 日內動量 (20%): ablation study 驗證唯一有正 alpha 的新因子
    Sharpe 改善 +0.17 across 3 test periods.
    """
    out = df.copy()
    out["factor_momentum"] = _zscore(_winsorize(out["ret_120d"]))
    out["factor_quality"] = _zscore(_winsorize(out["roe"]))
    out["factor_growth"] = _zscore(_winsorize(out["revenue_yoy"]))

    # IMOM: 日內動量信號 (open-to-close cumulative return)
    if "imom_signal" in out.columns and out["imom_signal"].notna().sum() > 50:
        out["factor_imom"] = _zscore(_winsorize(
            pd.to_numeric(out["imom_signal"], errors="coerce")
        ))
    else:
        out["factor_imom"] = 0.0

    # 保留顯示用
    if "inst_net_10d" in out.columns:
        out["factor_institutional"] = _zscore(
            _winsorize(pd.to_numeric(out["inst_net_10d"], errors="coerce"))
        )
    else:
        out["factor_institutional"] = 0.0
    out["factor_risk"] = _zscore(_winsorize(out["vol_20d"]))

    # 加權: baseline 80% + IMOM 20%
    out["score"] = (
        0.48 * out["factor_momentum"]    # 60% * 0.80
        + 0.20 * out["factor_quality"]   # 25% * 0.80
        + 0.12 * out["factor_growth"]    # 15% * 0.80
        + 0.20 * out["factor_imom"]      # new
    )
    return out


def apply_filters(frame: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    return _apply_filters(frame, params)


def score_factors(frame: pd.DataFrame) -> pd.DataFrame:
    return _score_factors(frame)


def rank_universe(frame: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    filtered = _apply_filters(frame, params)
    if filtered.empty:
        return filtered
    scored = _score_factors(filtered)
    scored = _sector_neutralize_stub(scored)
    scored = scored.sort_values("score", ascending=False)
    return scored.head(params.top_n)


def _build_breakdown(
    row: pd.Series,
    exposure: float,
    hmm_info: dict | None = None,
) -> str:
    data = {
        "momentum":     float(row.get("factor_momentum",    np.nan)),
        "quality":      float(row.get("factor_quality",     np.nan)),
        "growth":       float(row.get("factor_growth",      np.nan)),
        "risk":         float(row.get("factor_risk",        np.nan)),
        "institutional":float(row.get("factor_institutional",np.nan)),
        "score":        float(row.get("score",              np.nan)),
        "exposure":     exposure,
    }
    if hmm_info:
        data["hmm_state"]        = hmm_info.get("hmm_state")
        data["hmm_bull_prob"]    = hmm_info.get("hmm_bull_prob")
        data["hmm_sideways_prob"]= hmm_info.get("hmm_sideways_prob")
        data["hmm_bear_prob"]    = hmm_info.get("hmm_bear_prob")
    return json.dumps(data, ensure_ascii=False)


def add_breakdown(
    frame: pd.DataFrame,
    exposure: float,
    hmm_info: dict | None = None,
) -> pd.DataFrame:
    df = frame.copy()
    df["breakdown_json"] = df.apply(
        lambda r: _build_breakdown(r, exposure, hmm_info), axis=1
    )
    return df


def build_recommendations(trade_date: str, params: StrategyParams) -> pd.DataFrame:
    settings = get_settings()
    daily = load_daily_feature_slice(trade_date)
    if daily.empty:
        return pd.DataFrame()

    hmm_info = get_hmm_info_from_daily(daily)
    exposure = hmm_info["hmm_exposure"]

    ranked = rank_universe(daily, params)
    if ranked.empty:
        return pd.DataFrame()

    ranked = add_breakdown(ranked, exposure, hmm_info)
    output = ranked[["trade_date", "symbol", "score", "breakdown_json"]].copy()
    output["trade_date"] = output["trade_date"].dt.date

    output_dir = Path(settings.feature_cache_dir) / "recommendations"
    output_dir.mkdir(parents=True, exist_ok=True)
    output.to_parquet(output_dir, partition_cols=["trade_date"], index=False)
    return output
