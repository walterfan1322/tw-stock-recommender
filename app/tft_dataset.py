"""
app/tft_dataset.py
==================
TFT 資料集建構：從特徵快取轉換為 LSTM 訓練序列。

特徵欄位（18 個數值特徵，對應 build_features() 輸出）:
  價格技術面: ret_1d, ret_20d, ret_60d, vol_20d,
              price_to_sma20, price_to_sma200, pct_from_52w_high
  HMM 大盤狀態: hmm_bull_prob, hmm_sideways_prob, hmm_bear_prob, hmm_exposure
  法人籌碼:  inst_net_5d, inst_net_10d, foreign_net_5d, trust_net_5d
  融資融券:  short_long_ratio, margin_chg_5d
  新聞情緒:  sent_score_5d

序列格式:
  X: float32 array, shape [N, seq_len, n_features]
  y: float32 array, shape [N],  forward horizon-day return（訓練用）
  meta: list of (symbol, trade_date) tuples

此模組純用 pandas/numpy，不依賴 PyTorch（可獨立測試）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from loguru import logger


# ── 預設特徵欄位（固定順序以確保模型相容性）─────────────────────

TFT_FEATURE_COLS: list[str] = [
    # ── 價格動能 ──
    "ret_1d",            # 1 日報酬率
    "ret_20d",           # 20 日報酬率（動能）
    "ret_60d",           # 60 日報酬率（中期動能）
    "vol_20d",           # 20 日歷史波動率
    "price_to_sma20",    # 收盤價 / SMA20（短期趨勢強度）
    "price_to_sma200",   # 收盤價 / SMA200（長期趨勢方向）
    "pct_from_52w_high", # 距 52 週高點的跌幅（高低位置）
    # ── HMM 大盤狀態 ──
    "hmm_bull_prob",     # HMM 牛市機率
    "hmm_sideways_prob", # HMM 盤整機率
    "hmm_bear_prob",     # HMM 熊市機率
    "hmm_exposure",      # HMM 平滑倉位（連續值 0.2–1.0）
    # ── 法人籌碼 ──
    "inst_net_5d",       # 5 日法人淨買超（千張）
    "inst_net_10d",      # 10 日法人淨買超（千張）
    "foreign_net_5d",    # 5 日外資淨買超（千張）
    "trust_net_5d",      # 5 日投信淨買超（千張）
    # ── 融資融券 ──
    "short_long_ratio",  # 券資比（融券餘額 / 融資餘額）
    "margin_chg_5d",     # 5 日融資餘額變化率（%）
    # ── 新聞情緒 ──
    "sent_score_5d",     # 5 日新聞情緒分數 ∈ [−1, 1]（FinBERT / 關鍵字）
]

# 極端值 clip 範圍（防止異常值污染梯度）
_CLIP_MIN = -10.0
_CLIP_MAX = 10.0


def _feature_cache_path(cache_dir: str) -> Path:
    return Path(cache_dir) / "features_daily"


def normalize_trade_date_series(values: pd.Series) -> pd.Series:
    normalized = pd.to_datetime(values.astype(str), errors="coerce")
    return normalized.dt.date.astype(str)


def get_feature_cache_columns(cache_dir: str) -> list[str]:
    path = _feature_cache_path(cache_dir)
    if not path.exists():
        return []
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    return sorted(dataset.schema.names)


def get_feature_cache_schema(cache_dir: str) -> dict:
    columns = get_feature_cache_columns(cache_dir)
    available = set(columns)
    required = ["trade_date", "symbol", "close"]
    return {
        "path": str(_feature_cache_path(cache_dir).resolve()),
        "available": bool(columns),
        "columns": columns,
        "column_count": len(columns),
        "required_columns": required,
        "missing_required_columns": [col for col in required if col not in available],
        "missing_tft_features": [col for col in TFT_FEATURE_COLS if col not in available],
    }


# ── 特徵快取讀取 ──────────────────────────────────────────────────

def load_feature_cache(
    cache_dir: str,
    start: str,
    end: str,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    從 feature_cache/features_daily/ 讀取 parquet 並篩選日期範圍。

    Args:
        cache_dir: 特徵快取根目錄（FEATURE_CACHE_DIR 設定值）
        start:     開始日期（含），格式 YYYY-MM-DD
        end:       結束日期（含），格式 YYYY-MM-DD
        columns:   指定只讀取的欄位（省略則讀全部，節省記憶體）

    Returns:
        DataFrame，已過濾到 [start, end] 日期範圍。
    """
    path = _feature_cache_path(cache_dir)
    if not path.exists():
        raise FileNotFoundError(f"Feature cache 不存在: {path}")

    needed = None
    requested: list[str] | None = None
    missing_feature_columns: list[str] = []
    if columns is not None:
        requested = list(dict.fromkeys(["trade_date", "symbol", "close", *columns]))
        available_columns = set(get_feature_cache_columns(cache_dir))
        missing_required = [
            col for col in ("trade_date", "symbol", "close")
            if col not in available_columns
        ]
        if missing_required:
            raise RuntimeError(
                f"Feature cache missing required columns: {', '.join(missing_required)}"
            )
        needed = [col for col in requested if col in available_columns]
        missing_feature_columns = [
            col for col in requested
            if col not in available_columns and col not in {"trade_date", "symbol", "close"}
        ]

    filters = [("trade_date", ">=", start), ("trade_date", "<=", end)]
    df = pd.read_parquet(path, columns=needed, filters=filters)
    if "trade_date" not in df.columns:
        raise RuntimeError("Feature cache missing trade_date column")

    df["trade_date"] = normalize_trade_date_series(df["trade_date"])
    df = df[df["trade_date"] != "NaT"].copy()

    for col in missing_feature_columns:
        df[col] = 0.0

    mask = (df["trade_date"] >= start) & (df["trade_date"] <= end)
    result = df[mask].copy()

    if requested is not None:
        ordered = [col for col in requested if col in result.columns]
        extras = [col for col in result.columns if col not in ordered]
        result = result[ordered + extras]

    return result


# ── 序列建構 ──────────────────────────────────────────────────────

def build_tft_sequences(
    df: pd.DataFrame,
    seq_len: int = 30,
    horizon: int = 20,
    feature_cols: Optional[list[str]] = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]]:
    """
    從特徵 DataFrame 建立 LSTM 訓練序列。

    對每支股票、每個合法時間步 t，建立：
      X[i] = feature_matrix[t - seq_len + 1 : t + 1]   shape [seq_len, F]
      y[i] = forward_return at t                        float

    前向報酬計算：fwd_ret[t] = close[t+horizon] / close[t] - 1

    Args:
        df:           特徵 DataFrame（需含 trade_date, symbol, close 及所有 feature_cols）
        seq_len:      輸入序列長度（交易日，預設 30）
        horizon:      預測期（交易日，預設 20）
        feature_cols: 使用的特徵欄位（省略則使用 TFT_FEATURE_COLS）

    Returns:
        X:    np.ndarray float32, shape [N, seq_len, n_features]
        y:    np.ndarray float32, shape [N]（前向 horizon 日報酬）
        meta: list of (symbol, trade_date_str)，長度 N
    """
    if feature_cols is None:
        feature_cols = TFT_FEATURE_COLS

    # 確保所有特徵欄位存在（缺失欄位填 0）
    for col in feature_cols:
        if col not in df.columns:
            logger.warning(f"特徵欄位缺失，以 0 填充: {col}")
            df[col] = 0.0

    df = df.sort_values(["symbol", "trade_date"]).copy()
    df["trade_date"] = df["trade_date"].astype(str)

    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    meta_list: list[tuple[str, str]] = []

    for symbol, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("trade_date").reset_index(drop=True)

        # 必須有 close 欄位才能計算前向報酬
        if "close" not in grp.columns:
            continue

        # 前向 horizon 日報酬: close[t+h] / close[t] - 1
        # pct_change(h).shift(-h) 等同於 close.shift(-h) / close - 1
        grp["fwd_ret"] = grp["close"].pct_change(horizon).shift(-horizon)

        # 特徵矩陣：填 NaN → 0，clip 極端值
        feat = grp[feature_cols].fillna(0.0).values.astype(np.float32)
        feat = np.clip(feat, _CLIP_MIN, _CLIP_MAX)

        fwd = grp["fwd_ret"].values.astype(np.float32)
        dates = grp["trade_date"].values
        n = len(grp)

        # 有效時間步：[seq_len-1, n-horizon)（確保有完整序列和非 NaN target）
        for t in range(seq_len - 1, n - horizon):
            if np.isnan(fwd[t]):
                continue
            seq = feat[t - seq_len + 1 : t + 1]  # [seq_len, F]
            if seq.shape[0] < seq_len:
                continue
            X_list.append(seq)
            y_list.append(float(fwd[t]))
            meta_list.append((str(symbol), str(dates[t])))

    if not X_list:
        n_feat = len(feature_cols)
        return (
            np.empty((0, seq_len, n_feat), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            [],
        )

    X = np.stack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y, meta_list


def build_inference_sequences(
    df: pd.DataFrame,
    seq_len: int = 30,
    feature_cols: Optional[list[str]] = None,
) -> tuple[np.ndarray, list[str]]:
    """
    為最新交易日的所有股票建立推理序列（無 target）。

    每支股票取最後 seq_len 個交易日的特徵作為輸入序列。
    只有在最新交易日有資料且歷史長度 ≥ seq_len 的股票才包含在輸出中。

    Args:
        df:          特徵 DataFrame（應包含最新 seq_len+5 天的歷史資料）
        seq_len:     序列長度（需與訓練時一致）
        feature_cols: 特徵欄位（需與訓練時一致）

    Returns:
        X:       np.ndarray float32, shape [N_stocks, seq_len, n_features]
        symbols: list[str]，長度 N_stocks
    """
    if feature_cols is None:
        feature_cols = TFT_FEATURE_COLS

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    df = df.sort_values(["symbol", "trade_date"]).copy()
    df["trade_date"] = df["trade_date"].astype(str)
    latest_date = df["trade_date"].max()

    X_list: list[np.ndarray] = []
    sym_list: list[str] = []

    for symbol, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("trade_date").reset_index(drop=True)

        # 只處理在最新日期有資料的股票
        if grp["trade_date"].iloc[-1] < latest_date:
            continue

        feat = grp[feature_cols].fillna(0.0).values.astype(np.float32)
        feat = np.clip(feat, _CLIP_MIN, _CLIP_MAX)

        if len(feat) < seq_len:
            continue  # 歷史不足

        seq = feat[-seq_len:]  # 取最後 seq_len 天
        X_list.append(seq)
        sym_list.append(str(symbol))

    if not X_list:
        n_feat = len(feature_cols)
        return np.empty((0, seq_len, n_feat), dtype=np.float32), []

    return np.stack(X_list).astype(np.float32), sym_list


# ── Walk-forward 分割 ─────────────────────────────────────────────

def build_walk_forward_date_splits(
    all_dates: list[str],
    train_window: int,
    test_window: int,
    step: int,
) -> list[tuple[str, str, str, str]]:
    """
    依交易日清單建立 walk-forward 日期分割（不重疊驗證集）。

    Args:
        all_dates:    排序後的交易日清單（YYYY-MM-DD 字串）
        train_window: 訓練視窗天數
        test_window:  驗證視窗天數
        step:         每次前進的步數

    Returns:
        list of (train_start, train_end, val_start, val_end)
    """
    dates = sorted(set(all_dates))
    n = len(dates)
    splits = []
    i = train_window
    while i + test_window <= n:
        train_start = dates[max(0, i - train_window)]
        train_end   = dates[i - 1]
        val_start   = dates[i]
        val_end     = dates[min(i + test_window - 1, n - 1)]
        splits.append((train_start, train_end, val_start, val_end))
        i += step
    return splits
