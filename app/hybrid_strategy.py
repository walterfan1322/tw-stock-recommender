from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import get_settings
from app.features import load_daily_feature_slice
from app.hmm_regime import get_hmm_info_from_daily
from app.strategy import StrategyParams, apply_filters, score_factors


@dataclass
class HybridParams:
    alpha: float = 0.4
    model_path: str | None = None


_MODEL_CACHE: dict[str, tuple[float, dict]] = {}


def _find_latest_model() -> Path | None:
    base = Path("artifacts") / "hybrid_models"
    if not base.exists():
        return None
    candidates = [p for p in base.iterdir() if p.is_dir() and (p / "model.pkl").exists()]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.name)[-1] / "model.pkl"


def _load_model(model_path: str | None) -> dict | None:
    path = Path(model_path) if model_path else _find_latest_model()
    if path is None or not path.exists():
        return None

    cache_key = str(path.resolve())
    mtime = path.stat().st_mtime
    cached = _MODEL_CACHE.get(cache_key)
    if cached and cached[0] == mtime:
        return cached[1]

    with path.open("rb") as handle:
        bundle = pickle.load(handle)
    _MODEL_CACHE[cache_key] = (mtime, bundle)
    return bundle


def _compute_ml_score(df: pd.DataFrame, model_bundle: dict) -> pd.Series:
    features = model_bundle.get("features") or []
    model = model_bundle.get("model")
    scaler = model_bundle.get("scaler")
    if model is None or scaler is None or not features:
        return pd.Series(dtype="float64")
    sub = pd.DataFrame(index=df.index)
    for feature in features:
        if feature in df.columns:
            sub[feature] = pd.to_numeric(df[feature], errors="coerce")
        else:
            sub[feature] = 0.0

    # Use neutral zeros for sparse real-world inputs such as margin data on holidays.
    sub = sub.replace([float("inf"), float("-inf")], float("nan")).fillna(0.0)
    result = pd.Series(float("nan"), index=df.index)
    if not sub.empty:
        x_scaled = scaler.transform(sub.to_numpy())
        result.loc[sub.index] = model.predict(x_scaled)
    return result


def _build_hybrid_breakdown(
    row: pd.Series,
    exposure: float,
    hmm_info: dict | None = None,
) -> str:
    data = {
        "momentum":    float(row.get("factor_momentum", np.nan)),
        "quality":     float(row.get("factor_quality",  np.nan)),
        "growth":      float(row.get("factor_growth",   np.nan)),
        "risk":        float(row.get("factor_risk",     np.nan)),
        "factor_score":float(row.get("factor_score",    np.nan)),
        "ml_score":    float(row.get("ml_score",        np.nan)),
        "hybrid_score":float(row.get("hybrid_score",    np.nan)),
        "exposure":    exposure,
    }
    if hmm_info:
        data["hmm_state"]        = hmm_info.get("hmm_state")
        data["hmm_bull_prob"]    = hmm_info.get("hmm_bull_prob")
        data["hmm_sideways_prob"]= hmm_info.get("hmm_sideways_prob")
        data["hmm_bear_prob"]    = hmm_info.get("hmm_bear_prob")
    return json.dumps(data, ensure_ascii=False)


def rank_hybrid(
    daily: pd.DataFrame,
    params: StrategyParams,
    hybrid: HybridParams,
) -> pd.DataFrame:
    filtered = apply_filters(daily, params)
    if filtered.empty:
        return filtered

    scored = score_factors(filtered).rename(columns={"score": "factor_score"})
    model_bundle = _load_model(hybrid.model_path)
    if model_bundle is None:
        return pd.DataFrame()

    scored["ml_score"] = _compute_ml_score(scored, model_bundle)
    scored = scored.dropna(subset=["ml_score"])
    if scored.empty:
        return scored

    alpha = hybrid.alpha
    scored["hybrid_score"] = alpha * scored["factor_score"] + (1 - alpha) * scored["ml_score"]
    scored = scored.sort_values("hybrid_score", ascending=False)
    return scored.head(params.top_n)


def build_hybrid_recommendations(
    trade_date: str,
    params: StrategyParams,
    hybrid: HybridParams,
) -> pd.DataFrame:
    settings = get_settings()
    daily = load_daily_feature_slice(trade_date)
    if daily.empty:
        return pd.DataFrame()

    hmm_info = get_hmm_info_from_daily(daily)
    exposure = hmm_info["hmm_exposure"]

    ranked = rank_hybrid(daily, params, hybrid)
    if ranked.empty:
        return pd.DataFrame()

    ranked["breakdown_json"] = ranked.apply(
        lambda r: _build_hybrid_breakdown(r, exposure, hmm_info), axis=1
    )
    output = ranked[["trade_date", "symbol", "hybrid_score", "breakdown_json"]].copy()
    output = output.rename(columns={"hybrid_score": "score"})
    output["trade_date"] = output["trade_date"].dt.date

    output_dir = Path(settings.feature_cache_dir) / "recommendations_hybrid"
    output_dir.mkdir(parents=True, exist_ok=True)
    output.to_parquet(output_dir, partition_cols=["trade_date"], index=False)
    return output
