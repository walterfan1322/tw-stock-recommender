from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.config import get_settings
from app.point_in_time import PointInTimeRequest, build_point_in_time_dataset


@dataclass
class WalkForwardWindow:
    train_start: str
    train_end: str
    test_start: str
    test_end: str


def build_walk_forward_splits(
    start: str,
    end: str,
    train_window_days: int,
    test_window_days: int,
    step_days: int,
) -> list[WalkForwardWindow]:
    if train_window_days <= 0 or test_window_days <= 0 or step_days <= 0:
        raise ValueError("window and step must be positive")
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    splits: list[WalkForwardWindow] = []
    train_start = start_dt
    while True:
        train_end = train_start + pd.Timedelta(days=train_window_days - 1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.Timedelta(days=test_window_days - 1)
        if test_end > end_dt:
            break
        splits.append(
            WalkForwardWindow(
                train_start=str(train_start.date()),
                train_end=str(train_end.date()),
                test_start=str(test_start.date()),
                test_end=str(test_end.date()),
            )
        )
        train_start = train_start + pd.Timedelta(days=step_days)
    return splits


def build_ml_dataset(start: str, end: str, horizon: int = 20) -> pd.DataFrame:
    base_cols = [
        "trade_date",
        "symbol",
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
        # 標籤
        "label_ret_fwd_20d",
    ]

    # 可選：法人買賣超 + 融資融券 + 籌碼集中度（有資料才加，缺值填 0）
    optional_cols = [
        "inst_net_5d", "inst_net_10d",
        "foreign_net_5d", "trust_net_5d",    # 籌碼集中度（Step 2 新增）
        "short_long_ratio", "margin_chg_5d",  # 融資融券（Step 2 新增）
        # 強化因子 v2
        "days_since_earnings",                 # 財報事件：距上次財報天數 (log)
        "earnings_surprise",                   # 財報事件：EPS 季增率
        "sector_momentum_20d",                 # 產業動量：同級距股票群體報酬
        "volume_surprise",                     # 成交量異常：近5日/20日均量比 預測 20 日報酬
        # Alpha v2 因子
        "persistent_momentum",
        "imom_60d",
        "omom_60d",
        "imom_signal",
        "ivol_60d",
    ]

    request = PointInTimeRequest(
        start=start,
        end=end,
        horizon=horizon,
        required_columns=[col for col in base_cols if col not in {"trade_date", "symbol", "label_ret_fwd_20d"}],
        optional_columns=optional_cols,
        include_labels=True,
    )
    dataset, label_col = build_point_in_time_dataset(request)
    if dataset.empty or label_col is None:
        return pd.DataFrame()

    if label_col != "label_ret_fwd_20d" and label_col in dataset.columns:
        dataset = dataset.rename(columns={label_col: "label_ret_fwd_20d"})
    return dataset
