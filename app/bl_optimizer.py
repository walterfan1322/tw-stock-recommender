"""
app/bl_optimizer.py
===================
Black-Litterman 投組最佳化模組。

數學符號:
  N     : 股票數量
  K     : 觀點數量（此處 K = N，每支股票一個絕對觀點）
  δ     : 風險趨避係數（Risk Aversion，預設 2.5）
  Σ     : 年化共變異數矩陣（N×N），採 Ledoit-Wolf 收縮估計
  w_mkt : 市場組合權重（等權近似，N×1）
  π     : 市場均衡報酬 = δ·Σ·w_mkt（N×1）
  τ     : 不確定性參數（He-Litterman 建議 0.025）
  P     : 觀點挑選矩陣（K×N，此處為單位矩陣）
  Q     : 觀點報酬向量（K×1），由正規化 ML 分數轉換
  Ω     : 觀點不確定性矩陣（K×K，對角，與 ML 信心成反比）
  μ_BL  : BL 後驗期望報酬（N×1）
  Σ_BL  : BL 後驗共變異數（N×N）
  w*    : 均值-變異數最佳化後的投組權重（N×1）

BL 後驗公式:
  M     = (τΣ)⁻¹ + Pᵀ Ω⁻¹ P
  μ_BL  = M⁻¹ · [(τΣ)⁻¹ π + Pᵀ Ω⁻¹ Q]
  Σ_BL  = Σ + M⁻¹

均值-變異數最佳化（SLSQP）:
  min   -(μ_BL)ᵀw + (δ/2) wᵀ Σ_BL w
  s.t.  Σ wᵢ = exposure
        0 ≤ wᵢ ≤ max_weight
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


# ── 核心計算函式 ──────────────────────────────────────────────────

def compute_equilibrium_returns(
    cov: np.ndarray,
    market_weights: np.ndarray,
    delta: float = 2.5,
) -> np.ndarray:
    """計算市場均衡隱含報酬 π = δ·Σ·w_mkt。

    Args:
        cov:            年化共變異數矩陣（N×N）
        market_weights: 市場組合權重（N×1），通常用等權或市值加權
        delta:          風險趨避係數（預設 2.5）

    Returns:
        π: N×1 均衡期望報酬向量
    """
    return delta * cov @ market_weights


def compute_bl_posterior(
    equilibrium: np.ndarray,
    cov: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    Omega: np.ndarray,
    tau: float = 0.025,
) -> tuple[np.ndarray, np.ndarray]:
    """計算 Black-Litterman 後驗期望報酬與共變異數。

    Args:
        equilibrium: π（N×1）均衡報酬
        cov:         Σ（N×N）年化共變異數
        P:           觀點挑選矩陣（K×N）
        Q:           觀點報酬向量（K×1）
        Omega:       觀點不確定性矩陣（K×K，對角）
        tau:         不確定性參數（預設 0.025）

    Returns:
        (μ_BL, Σ_BL): 後驗期望報酬（N×1）和後驗共變異數（N×N）
    """
    tau_cov = tau * cov
    tau_cov_inv = np.linalg.inv(tau_cov)
    omega_inv = np.linalg.inv(Omega)

    # M = (τΣ)⁻¹ + Pᵀ Ω⁻¹ P  （N×N）
    M = tau_cov_inv + P.T @ omega_inv @ P
    M_inv = np.linalg.inv(M)

    # μ_BL = M⁻¹ · [(τΣ)⁻¹ π + Pᵀ Ω⁻¹ Q]
    mu_bl = M_inv @ (tau_cov_inv @ equilibrium + P.T @ omega_inv @ Q)

    # Σ_BL = Σ + M⁻¹
    cov_bl = cov + M_inv

    return mu_bl, cov_bl


def optimize_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    delta: float = 2.5,
    exposure: float = 1.0,
    max_weight: float = 0.08,
) -> np.ndarray:
    """均值-變異數最佳化，回傳最佳投組權重。

    目標函式（minimize）: -(μᵀw) + (δ/2) wᵀΣw
    限制條件: Σwᵢ = exposure, 0 ≤ wᵢ ≤ max_weight

    Args:
        mu:         期望報酬向量（N×1）
        cov:        共變異數矩陣（N×N）
        delta:      風險趨避係數
        exposure:   目標總倉位（0.0–1.0）
        max_weight: 單一股票最大權重

    Returns:
        w: 最佳化後的權重向量（N×1），所有元素 ≥ 0
    """
    from scipy.optimize import minimize

    n = len(mu)
    max_w = min(max_weight, exposure)

    # 可行性修正：n 支股票的最大可分配倉位 = n × max_w
    # 若 exposure > n × max_w，縮小目標倉位以保持問題可行
    effective_exposure = min(exposure, n * max_w)

    def _objective(w: np.ndarray) -> float:
        return float(-(mu @ w) + (delta / 2) * w @ cov @ w)

    def _gradient(w: np.ndarray) -> np.ndarray:
        return -mu + delta * cov @ w

    # 線性等式限制：Σwᵢ = effective_exposure
    constraints = [{"type": "eq", "fun": lambda w: float(w.sum() - effective_exposure)}]
    bounds = [(0.0, max_w)] * n

    # 初始猜測：等權，clip 到上限，再正規化至 effective_exposure
    w0 = np.clip(np.full(n, effective_exposure / n), 0.0, max_w)
    if w0.sum() > 1e-9:
        w0 = w0 / w0.sum() * effective_exposure

    result = minimize(
        _objective,
        w0,
        method="SLSQP",
        jac=_gradient,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10},
    )

    if not result.success:
        logger.warning(f"MV 最佳化未完全收斂: {result.message}，使用最佳已知值")

    # Clip 負數（數值誤差）並重新正規化到 effective_exposure，同時確保不超過 max_w
    w = np.clip(result.x, 0.0, max_w)
    total = w.sum()
    if total > 1e-9:
        w = w / total * effective_exposure

    return w


# ── 主函式 ────────────────────────────────────────────────────────

def build_bl_weights(
    scores: dict[str, float],
    prices_df: pd.DataFrame,
    exposure: float = 1.0,
    delta: float = 2.5,
    tau: float = 0.025,
    view_confidence: float = 0.30,
    max_weight: float = 0.08,
    lookback: int = 60,
) -> dict[str, float]:
    """
    Black-Litterman 投組最佳化主函式。

    Args:
        scores:          {symbol: ml_score}，ML 模型對各股票的打分
        prices_df:       歷史收盤價 DataFrame（index=trade_date，columns=symbol）
        exposure:        目標總倉位（0.0–1.0，由 HMM 大盤狀態決定）
        delta:           風險趨避係數（預設 2.5）
        tau:             均衡報酬不確定性參數（預設 0.025）
        view_confidence: 最高分股票的年化超額報酬觀點（預設 30%）
        max_weight:      單一股票最大倉位（預設 8%）
        lookback:        計算共變異數使用的歷史天數（預設 60 個交易日）

    Returns:
        {symbol: weight} 字典，各股票的 BL 最佳化權重（未在候選中的股票為 0.0）

    回退機制:
        若歷史資料不足、最佳化失敗等，自動回退至等權分配。
    """
    symbols = list(scores.keys())
    n = len(symbols)

    if n == 0:
        return {}

    if n == 1:
        return {symbols[0]: min(exposure, max_weight)}

    # ── 等權回退 helper ────────────────────────────────────────────
    def _equal_weights() -> dict[str, float]:
        w_eq = min(exposure / n, max_weight)
        return {s: w_eq for s in symbols}

    # ── 嘗試 BL 最佳化 ─────────────────────────────────────────────
    try:
        if prices_df is None or prices_df.empty:
            logger.warning("prices_df 為空，回退至等權")
            return _equal_weights()

        # 只保留推薦清單中且有價格資料的股票
        available = [s for s in symbols if s in prices_df.columns]
        if len(available) < 2:
            logger.warning(f"有效股票數不足（{len(available)}），回退至等權")
            return _equal_weights()

        # 取最近 lookback+5 天（+5 補充計算 return 需要的起始點）
        price_matrix = (
            prices_df[available]
            .dropna(how="all")
            .tail(lookback + 5)
        )
        # 移除資料點不足的股票（至少需要 lookback//2 個非 NaN）
        min_obs = max(20, lookback // 2)
        price_matrix = price_matrix.dropna(axis=1, thresh=min_obs)

        if price_matrix.shape[0] < 21:
            logger.warning(f"歷史價格天數不足（{price_matrix.shape[0]}），回退至等權")
            return _equal_weights()

        usable = price_matrix.columns.tolist()

        # 計算對數日報酬率
        log_returns = np.log(price_matrix / price_matrix.shift(1)).dropna()

        if log_returns.shape[0] < 20:
            logger.warning("有效報酬率行數不足，回退至等權")
            return _equal_weights()

        # ── 共變異數估計（Ledoit-Wolf 收縮，比樣本估計更穩定）──────
        try:
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf()
            lw.fit(log_returns.values)
            cov_daily = lw.covariance_
        except Exception:
            cov_daily = np.cov(log_returns.values.T)

        # 年化（252 個交易日）
        cov = cov_daily * 252

        # 確保正定（加微小正則化）
        cov = cov + np.eye(len(usable)) * 1e-8

        n_use = len(usable)

        # ── 市場均衡報酬（等權近似）───────────────────────────────
        w_mkt = np.ones(n_use) / n_use
        pi = compute_equilibrium_returns(cov, w_mkt, delta=delta)

        # ── 觀點構建（ML 分數 → 年化超額報酬）────────────────────
        # 正規化分數到 [0, 1]
        s_arr = np.array([scores.get(sym, 0.5) for sym in usable], dtype=float)
        s_min, s_max = s_arr.min(), s_arr.max()
        s_norm = (
            (s_arr - s_min) / (s_max - s_min)
            if s_max > s_min
            else np.full(n_use, 0.5)
        )

        # 絕對觀點：E[r_i] = π_i + (s_norm_i - 0.5) × 2 × view_confidence
        # 最高分股票：π_i + view_confidence（超額年化 30%）
        # 最低分股票：π_i - view_confidence
        Q = pi + (s_norm - 0.5) * 2.0 * view_confidence
        P = np.eye(n_use)  # 絕對觀點：每支股票有獨立觀點

        # ── 觀點不確定性（與 ML 信心成反比）─────────────────────
        # confidence_arr ∈ [0.5, 1.0]（最高分最有信心）
        confidence_arr = 0.5 + 0.5 * s_norm
        # Ω_ii = τ·Σ_ii / confidence_i（He-Litterman proportional uncertainty）
        Omega = np.diag(tau * np.diag(cov) / confidence_arr)

        # ── BL 後驗 ──────────────────────────────────────────────
        mu_bl, cov_bl = compute_bl_posterior(pi, cov, P, Q, Omega, tau=tau)

        # ── 均值-變異數最佳化 ─────────────────────────────────────
        w_arr = optimize_weights(
            mu_bl, cov_bl, delta=delta, exposure=exposure, max_weight=max_weight
        )

        # 建立結果字典（不在 usable 的股票權重為 0）
        weight_map = dict(zip(usable, w_arr.tolist()))
        result = {s: float(weight_map.get(s, 0.0)) for s in symbols}

        logger.info(
            f"BL 最佳化完成：{len(usable)} 支股票，"
            f"總倉位={sum(result.values()):.3f}，"
            f"最大單一權重={max(result.values()):.3f}"
        )
        return result

    except Exception as exc:
        logger.warning(f"BL 最佳化例外: {exc}，回退至等權")
        return _equal_weights()
