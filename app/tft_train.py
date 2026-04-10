"""
app/tft_train.py
================
TFT-lite Walk-Forward 訓練與推理。

訓練流程（Walk-Forward Cross-Validation）:
  ┌──────────────────────────────────────────┐
  │ Train [t0 .. t_train_end]                │
  │ Val   [t_train_end+1 .. t_val_end]       │  ← 1 fold
  └──────────────────────────────────────────┘
  步進 step_days 後進入下一個 fold，
  所有 fold 中 val_loss 最低的模型被保存。

推理流程:
  1. 載入 artifacts/tft_model.pt + artifacts/tft_config.json
  2. 對最新日期所有股票建立輸入序列
  3. Forward pass → 原始分數 → rank 正規化到 [0, 1]
  4. 回傳 {symbol: tft_score}

主要 public API:
  train_tft(params)          → dict（訓練摘要）
  predict_tft(df, symbols)   → dict[str, float]
  run_tft_train_async(params) → None（背景 Thread）
  get_tft_progress()         → dict
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from app.point_in_time import load_point_in_time_features
from app.tft_dataset import (
    TFT_FEATURE_COLS,
    build_inference_sequences,
    build_tft_sequences,
    build_walk_forward_date_splits,
)


# ── 路徑常數 ──────────────────────────────────────────────────────

def _artifacts_dir() -> Path:
    for candidate in (Path("/app/artifacts"), Path("artifacts")):
        if candidate.exists():
            return candidate
    path = Path("artifacts")
    path.mkdir(parents=True, exist_ok=True)
    return path


_MODEL_FILENAME  = "tft_model.pt"
_CONFIG_FILENAME = "tft_config.json"


def _model_path() -> Path:
    return _artifacts_dir() / _MODEL_FILENAME


def _config_path() -> Path:
    return _artifacts_dir() / _CONFIG_FILENAME


# ── 訓練參數 ──────────────────────────────────────────────────────

@dataclass
class TFTParams:
    """TFT 模型訓練超參數（含預設值）。"""

    # ── 資料範圍 ──
    start: str = "2024-07-01"    # 訓練起始日（含）
    end:   str = ""              # 訓練截止日（空字串=從特徵快取讀最新日期）

    # ── 序列設定 ──
    seq_len: int = 30            # 輸入序列長度（交易日）
    horizon: int = 20            # 預測期（前向報酬天數）

    # ── 模型架構 ──
    hidden_size: int = 64        # LSTM 隱藏單元數
    num_layers:  int = 2         # LSTM 層數
    num_heads:   int = 4         # Self-Attention 頭數（需整除 hidden_size）
    dropout:     float = 0.10    # Dropout 比率

    # ── 訓練超參數 ──
    epochs:       int   = 30     # 每 fold 最大訓練輪數
    batch_size:   int   = 512    # Mini-batch 大小
    lr:           float = 1e-3   # Adam 初始學習率
    weight_decay: float = 1e-4   # L2 正則化係數
    patience:     int   = 5      # Early stopping patience（val_loss 不降則停）

    # ── Walk-forward 設定 ──
    train_window_days: int = 480  # 訓練視窗天數
    test_window_days:  int = 60   # 驗證視窗天數
    step_days:         int = 60   # Walk-forward 步進天數

    # ── 特徵 ──
    feature_cols: list[str] = field(default_factory=lambda: list(TFT_FEATURE_COLS))


# ── 訓練進度追蹤（thread-safe）────────────────────────────────────

_tft_progress: dict = {
    "running": False,
    "percent": 0,
    "message": "閒置",
    "done": True,
    "error": None,
    "result": None,
}
_tft_lock = threading.Lock()


def get_tft_progress() -> dict:
    """回傳目前 TFT 訓練進度（供 API 查詢）。"""
    with _tft_lock:
        return dict(_tft_progress)


def _set_tft_progress(percent: int, message: str) -> None:
    with _tft_lock:
        _tft_progress.update({
            "running": True, "percent": percent,
            "message": message, "done": False, "error": None,
        })


def _set_tft_done(result: dict) -> None:
    with _tft_lock:
        _tft_progress.update({
            "running": False, "percent": 100,
            "message": "✅ TFT 訓練完成！",
            "done": True, "result": result,
        })


def _set_tft_error(err: str) -> None:
    with _tft_lock:
        _tft_progress.update({
            "running": False, "done": True,
            "error": err, "message": f"❌ 訓練失敗: {err}",
        })


def run_tft_train_async(params: Optional[TFTParams] = None) -> None:
    """在背景 Thread 啟動 TFT 訓練；若已在執行中則忽略。"""
    with _tft_lock:
        if _tft_progress.get("running"):
            return
        _tft_progress.update({
            "running": True, "percent": 0,
            "message": "初始化 TFT 訓練...",
            "done": False, "error": None, "result": None,
        })

    def _run():
        try:
            result = train_tft(params)
            _set_tft_done(result)
        except Exception as exc:
            _set_tft_error(str(exc))

    threading.Thread(target=_run, daemon=True).start()


# ── 正規化工具 ────────────────────────────────────────────────────

def _normalize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    對 [N, T, F] 的特徵陣列做 per-feature 標準化（以訓練集統計量）。

    Returns:
        X_norm, mean [1, 1, F], std [1, 1, F]
    """
    mean = X.mean(axis=(0, 1), keepdims=True)       # [1, 1, F]
    std  = X.std(axis=(0, 1), keepdims=True) + 1e-8  # [1, 1, F]
    return (X - mean) / std, mean, std


# ── 主訓練函式 ────────────────────────────────────────────────────

def train_tft(params: Optional[TFTParams] = None) -> dict:
    """
    Walk-Forward TFT 訓練主函式。

    Args:
        params: TFTParams 超參數（省略則使用預設值）

    Returns:
        訓練摘要字典，包含：
          best_val_loss, folds, model_path, config_path,
          n_sequences, elapsed_seconds

    Raises:
        ImportError: 若 PyTorch 未安裝
        FileNotFoundError: 若 Feature cache 不存在
        RuntimeError: 若所有 fold 訓練失敗
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        raise ImportError(
            "TFT 訓練需要 PyTorch。\n"
            "請執行：pip install 'tw-stock-recommender[tft]'\n"
            "或：pip install torch"
        )
    from app.tft_model import TFTLite

    if params is None:
        params = TFTParams()

    t0 = time.time()

    # ── Step 1: 載入特徵快取 ──────────────────────────────────────
    _set_tft_progress(5, "載入特徵快取...")
    end = params.end or pd.Timestamp.today().strftime("%Y-%m-%d")
    needed_cols = list(set(params.feature_cols))
    df = load_point_in_time_features(params.start, end, needed_cols)
    if df.empty:
        raise RuntimeError("Feature cache 為空，無法訓練 TFT")

    all_dates = sorted(df["trade_date"].astype(str).unique().tolist())
    logger.info(f"TFT 訓練：{len(df):,} 筆，{len(all_dates)} 個交易日")

    # ── Step 2: 建立訓練序列 ──────────────────────────────────────
    _set_tft_progress(10, "建立 LSTM 訓練序列...")
    X, y, meta = build_tft_sequences(df, params.seq_len, params.horizon, params.feature_cols)
    if len(X) == 0:
        raise RuntimeError("無法建立訓練序列（資料不足）")

    meta_dates = [m[1] for m in meta]
    unique_seq_dates = sorted(set(meta_dates))
    logger.info(f"序列總數：{len(X):,}，涵蓋 {len(unique_seq_dates)} 個交易日")

    # ── Step 3: Walk-forward 分割 ─────────────────────────────────
    splits = build_walk_forward_date_splits(
        unique_seq_dates,
        params.train_window_days,
        params.test_window_days,
        params.step_days,
    )
    if not splits:
        raise RuntimeError("日期資料不足以建立 walk-forward 分割（需要更長歷史）")

    logger.info(f"Walk-forward folds：{len(splits)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用裝置：{device}")

    # ── Step 4: Walk-forward 訓練 ─────────────────────────────────
    best_global_val_loss = float("inf")
    best_model_state: Optional[dict] = None
    best_norm_stats: Optional[tuple] = None
    fold_results: list[dict] = []

    meta_dates_arr = np.array(meta_dates)

    for fold_idx, (tr_s, tr_e, vl_s, vl_e) in enumerate(splits):
        fold_pct = 15 + int(75 * fold_idx / len(splits))
        _set_tft_progress(fold_pct, f"Fold {fold_idx + 1}/{len(splits)}：訓練中...")

        # 分割索引
        tr_mask = (meta_dates_arr >= tr_s) & (meta_dates_arr <= tr_e)
        vl_mask = (meta_dates_arr >= vl_s) & (meta_dates_arr <= vl_e)
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_vl, y_vl = X[vl_mask], y[vl_mask]

        if len(X_tr) < 200 or len(X_vl) < 20:
            logger.warning(f"  Fold {fold_idx + 1} 資料不足（train={len(X_tr)}, val={len(X_vl)}），跳過")
            continue

        # Per-feature 標準化（fit on train only）
        X_tr_n, mean, std = _normalize(X_tr)
        X_vl_n = (X_vl - mean) / (std + 1e-8)

        # DataLoader
        def _to_loader(Xn: np.ndarray, yn: np.ndarray, shuffle: bool) -> "DataLoader":
            ds = TensorDataset(torch.from_numpy(Xn), torch.from_numpy(yn))
            return DataLoader(ds, batch_size=params.batch_size, shuffle=shuffle, pin_memory=False)

        train_loader = _to_loader(X_tr_n, y_tr, True)
        val_loader   = _to_loader(X_vl_n, y_vl, False)

        # 模型初始化
        model = TFTLite(
            input_size=len(params.feature_cols),
            hidden_size=params.hidden_size,
            num_layers=params.num_layers,
            num_heads=params.num_heads,
            dropout=params.dropout,
        ).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(), lr=params.lr, weight_decay=params.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=params.epochs
        )
        criterion = nn.HuberLoss(delta=0.1)

        # 訓練循環
        no_improve = 0
        best_fold_val_loss = float("inf")
        best_fold_state: Optional[dict] = None

        for epoch in range(params.epochs):
            # Train
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            # Validate
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_loss += criterion(model(xb), yb).item() * len(xb)
            val_loss /= len(X_vl_n)

            if val_loss < best_fold_val_loss:
                best_fold_val_loss = val_loss
                best_fold_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= params.patience:
                    logger.debug(f"  Fold {fold_idx + 1} early stop @ epoch {epoch + 1}")
                    break

        fold_results.append({
            "fold": fold_idx + 1,
            "train_start": tr_s, "train_end": tr_e,
            "val_start": vl_s, "val_end": vl_e,
            "val_loss": round(best_fold_val_loss, 6),
        })
        logger.info(f"  Fold {fold_idx + 1} val_loss: {best_fold_val_loss:.6f}")

        if best_fold_val_loss < best_global_val_loss:
            best_global_val_loss = best_fold_val_loss
            best_model_state = best_fold_state
            best_norm_stats = (mean.tolist(), std.tolist())

    if best_model_state is None:
        raise RuntimeError("所有 Walk-Forward fold 訓練失敗")

    # ── Step 5: 儲存最佳模型 ──────────────────────────────────────
    _set_tft_progress(92, "儲存模型...")
    artifacts = _artifacts_dir()
    model_pt   = artifacts / _MODEL_FILENAME
    config_fp  = artifacts / _CONFIG_FILENAME

    torch.save({"model_state_dict": best_model_state}, str(model_pt))

    config_data = {
        "input_size":   len(params.feature_cols),
        "hidden_size":  params.hidden_size,
        "num_layers":   params.num_layers,
        "num_heads":    params.num_heads,
        "dropout":      params.dropout,
        "seq_len":      params.seq_len,
        "horizon":      params.horizon,
        "feature_cols": params.feature_cols,
        # 正規化統計量（全局近似）
        "norm_mean": best_norm_stats[0] if best_norm_stats else None,
        "norm_std":  best_norm_stats[1] if best_norm_stats else None,
    }
    config_fp.write_text(json.dumps(config_data, indent=2, ensure_ascii=False))

    elapsed = round(time.time() - t0, 1)
    logger.info(f"TFT 訓練完成：best_val_loss={best_global_val_loss:.6f}，耗時 {elapsed}s")

    return {
        "best_val_loss":   round(best_global_val_loss, 6),
        "folds":           fold_results,
        "model_path":      str(model_pt),
        "config_path":     str(config_fp),
        "n_sequences":     int(len(X)),
        "n_folds":         len(fold_results),
        "elapsed_seconds": elapsed,
    }


# ── 推理函式 ──────────────────────────────────────────────────────

def predict_tft(
    df: pd.DataFrame,
    symbols: Optional[list[str]] = None,
) -> dict[str, float]:
    """
    使用已訓練的 TFT 模型，對指定股票輸出 [0, 1] 分數。

    Args:
        df:      特徵 DataFrame（需包含最近 seq_len+5 天的歷史，含 feature_cols）
        symbols: 指定股票清單（省略則推理所有可用股票）

    Returns:
        {symbol: tft_score}，分數越高代表 TFT 預期相對表現越好。
        回傳空 dict 表示無可用序列（歷史不足或模型未訓練）。

    Raises:
        ImportError:      若 PyTorch 未安裝
        FileNotFoundError: 若模型檔案不存在
    """
    try:
        import torch
    except ImportError:
        raise ImportError("TFT 推理需要 PyTorch。請執行：pip install torch")

    from app.tft_model import TFTLite

    model_fp  = _model_path()
    config_fp = _config_path()

    if not model_fp.exists() or not config_fp.exists():
        raise FileNotFoundError(
            f"找不到 TFT 模型（{model_fp}）。請先執行 POST /models/tft/train 訓練模型。"
        )

    # 載入配置
    config = json.loads(config_fp.read_text(encoding="utf-8"))
    seq_len      = config["seq_len"]
    feature_cols = config["feature_cols"]
    norm_mean    = np.array(config["norm_mean"], dtype=np.float32).reshape(1, 1, -1)
    norm_std     = np.array(config["norm_std"],  dtype=np.float32).reshape(1, 1, -1)

    # 載入模型
    checkpoint = torch.load(str(model_fp), map_location="cpu", weights_only=True)
    model = TFTLite(
        input_size=config["input_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        dropout=0.0,  # 推理時關閉 Dropout
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 過濾 symbols
    if symbols is not None:
        df = df[df["symbol"].isin(symbols)].copy()

    # 建立推理序列
    X_raw, sym_list = build_inference_sequences(df, seq_len, feature_cols)
    if len(X_raw) == 0:
        logger.warning("TFT 推理：沒有可用序列（歷史不足或 symbols 不匹配）")
        return {}

    # 正規化
    X_norm = (X_raw - norm_mean) / (norm_std + 1e-8)
    X_tensor = torch.from_numpy(X_norm)

    # Forward pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    with torch.no_grad():
        raw_scores = model(X_tensor.to(device)).cpu().numpy()

    # Rank 正規化到 [0, 1]（比直接 sigmoid 更穩定）
    ranks = raw_scores.argsort().argsort().astype(float)
    n_sym = max(len(ranks) - 1, 1)
    normalized = ranks / n_sym

    return {sym: float(score) for sym, score in zip(sym_list, normalized)}


def tft_model_exists() -> bool:
    """回傳 TFT 模型是否已訓練完成（model + config 都存在）。"""
    return _model_path().exists() and _config_path().exists()
