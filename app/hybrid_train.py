from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml_dataset import WalkForwardWindow, build_ml_dataset, build_walk_forward_splits

try:
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None
    StandardScaler = None


@dataclass
class TrainParams:
    start: str
    end: str
    horizon: int
    train_window_days: int
    test_window_days: int
    step_days: int


BASE_FEATURE_COLUMNS = [
    # 多尺度動能
    "ret_20d",
    "ret_60d",
    "ret_120d",
    # 品質 & 成長
    "roe",
    "revenue_yoy",
    # 波動 & 流動性
    "vol_20d",
    "adv_turnover_20d",
    "adv_volume_20d",
    # 相對均線位置
    "price_to_sma20",
    "price_to_sma200",
    # 52週高點距離
    "pct_from_52w_high",
]
OPTIONAL_FEATURE_COLUMNS = [
    # 法人買賣超（三大法人 + 外資 / 投信分拆）
    "inst_net_5d", "inst_net_10d",
    "foreign_net_5d", "trust_net_5d",
    # 融資融券（Step 2 新增）
    "short_long_ratio",   # 券資比：高 → 空方擁擠 / 潛在軋空
    "margin_chg_5d",      # 5日融資餘額變化率：高 → 散戶加碼
    # 強化因子 v2
    "days_since_earnings",    # 財報事件：距上次財報天數 (log)
    "earnings_surprise",      # 財報事件：EPS 季增率
    "sector_momentum_20d",    # 產業動量：同級距股票群體報酬
    "volume_surprise",
    # Alpha v2
    "persistent_momentum",
    "imom_60d",
    "omom_60d",
    "imom_signal",
    "ivol_60d",        # 成交量異常：近5日/20日均量比
]
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS  # 向後相容


def _get_feature_columns(dataset: pd.DataFrame) -> list[str]:
    """動態決定特徵欄位（只包含 dataset 中實際存在的欄位）。"""
    cols = [c for c in BASE_FEATURE_COLUMNS if c in dataset.columns]
    for c in OPTIONAL_FEATURE_COLUMNS:
        if c in dataset.columns and dataset[c].notna().sum() > 100:
            cols.append(c)
    return cols


def _spearman(a: pd.Series, b: pd.Series) -> float:
    if a.empty or b.empty:
        return 0.0
    return float(a.rank().corr(b.rank()))


def _top_decile_excess(test_df: pd.DataFrame, score_col: str, label_col: str) -> float:
    if test_df.empty:
        return 0.0
    cutoff = test_df[score_col].quantile(0.9)
    top = test_df[test_df[score_col] >= cutoff][label_col].mean()
    overall = test_df[label_col].mean()
    if pd.isna(top) or pd.isna(overall):
        return 0.0
    return float(top - overall)


def _fit_fold(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list[str] | None = None) -> tuple[pd.Series, dict]:
    if lgb is None or StandardScaler is None:
        raise RuntimeError("lightgbm and scikit-learn are required for training")
    if feature_cols is None:
        feature_cols = FEATURE_COLUMNS
    x_train = train_df[feature_cols].to_numpy()
    y_train = train_df["label_ret_fwd_20d"].to_numpy()
    x_test = test_df[feature_cols].to_numpy()

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    model.fit(x_train_scaled, y_train)
    preds = model.predict(x_test_scaled)
    test_df = test_df.copy()
    test_df["ml_score"] = preds
    # LightGBM 用 feature_importances_ 取代 coef_
    importances = model.feature_importances_.tolist()
    metrics = {
        "spearman": _spearman(test_df["ml_score"], test_df["label_ret_fwd_20d"]),
        "top_decile_excess": _top_decile_excess(test_df, "ml_score", "label_ret_fwd_20d"),
        "coefficients": importances,
        "intercept": 0.0,
    }
    return test_df["ml_score"], metrics


def _filter_by_window(df: pd.DataFrame, window: WalkForwardWindow) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_mask = (df["trade_date"] >= window.train_start) & (df["trade_date"] <= window.train_end)
    test_mask = (df["trade_date"] >= window.test_start) & (df["trade_date"] <= window.test_end)
    return df[train_mask], df[test_mask]


def train_hybrid(params: TrainParams) -> dict:
    dataset = build_ml_dataset(params.start, params.end, params.horizon)
    if dataset.empty:
        return {}
    dataset = dataset.copy()
    dataset["trade_date"] = pd.to_datetime(dataset["trade_date"]).dt.date.astype(str)

    # 動態決定特徵欄位（含法人資料時自動加入）
    feature_cols = _get_feature_columns(dataset)

    splits = build_walk_forward_splits(
        params.start,
        params.end,
        params.train_window_days,
        params.test_window_days,
        params.step_days,
    )
    fold_rows = []
    all_coeffs = []
    for idx, window in enumerate(splits, start=1):
        train_df, test_df = _filter_by_window(dataset, window)
        if train_df.empty or test_df.empty:
            continue
        _, fold_metrics = _fit_fold(train_df, test_df, feature_cols)
        all_coeffs.append(fold_metrics["coefficients"])
        fold_rows.append(
            {
                "fold": idx,
                "train_start": window.train_start,
                "train_end": window.train_end,
                "test_start": window.test_start,
                "test_end": window.test_end,
                "spearman": fold_metrics["spearman"],
                "top_decile_excess": fold_metrics["top_decile_excess"],
                **{f"coef_{name}": val for name, val in zip(feature_cols, fold_metrics["coefficients"])},
                "intercept": fold_metrics["intercept"],
            }
        )

    if not fold_rows:
        return {}

    coeff_matrix = np.array(all_coeffs)
    coef_drift = coeff_matrix.std(axis=0).tolist()

    metrics = {
        "avg_spearman": float(np.mean([r["spearman"] for r in fold_rows])),
        "avg_top_decile_excess": float(np.mean([r["top_decile_excess"] for r in fold_rows])),
        "coef_drift": {name: float(val) for name, val in zip(feature_cols, coef_drift)},
        "feature_columns": feature_cols,
    }

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base_dir = Path("artifacts") / "hybrid_models" / timestamp
    base_dir.mkdir(parents=True, exist_ok=True)
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(base_dir / "folds.csv", index=False)
    (base_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if lgb is None or StandardScaler is None:
        raise RuntimeError("lightgbm and scikit-learn are required for training")
    x_all = dataset[feature_cols].to_numpy()
    y_all = dataset["label_ret_fwd_20d"].to_numpy()
    scaler = StandardScaler()
    x_all_scaled = scaler.fit_transform(x_all)
    model = lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    model.fit(x_all_scaled, y_all)
    with (base_dir / "model.pkl").open("wb") as handle:
        pickle.dump({"model": model, "scaler": scaler, "features": feature_cols}, handle)

    return {
        "timestamp": timestamp,
        "metrics": metrics,
        "folds": folds_df,
    }
