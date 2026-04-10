"""
HMM 大盤狀態識別模組
====================
以 3-state Gaussian HMM 識別市場機制：
  - bull     （多頭低波動）
  - sideways （震盪盤整）
  - bear     （空頭高波動）

輸出平滑 exposure（0.2 ~ 1.0 連續值），取代 MA200 二元跳切（0.5 / 1.0）。
公式：exposure = P(bull)*1.0 + P(sideways)*0.6 + P(bear)*0.2
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

# ── 常數 ─────────────────────────────────────────────────────────────
_TRAIN_WINDOW = 480          # 最近交易日數（訓練 HMM）
_MIN_OBS      = 50           # 最少觀測點數（低於此值 fallback 到 MA200）
_EXPOSURE_WEIGHTS = {"bull": 1.0, "sideways": 0.6, "bear": 0.2}


# ── 內部工具 ─────────────────────────────────────────────────────────

def _label_states(model: GaussianHMM) -> dict[int, str]:
    """
    依各隱藏狀態的「日報酬率均值」由低→高排序，標記 bear / sideways / bull。
    當 n_components=3 時：最低=bear, 中=sideways, 最高=bull。
    當 n_components=2 時：最低=bear, 最高=bull。
    """
    n = model.n_components
    means = model.means_[:, 0]       # 取「報酬率」維度的均值
    order = np.argsort(means)        # 由低到高的 state id
    labels = ["bear", "sideways", "bull"][3 - n:]   # 依 n 取最後 n 個標籤
    return {int(order[i]): labels[i] for i in range(n)}


def _prepare_obs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    計算 HMM 觀測矩陣 (n_obs, 2)：
      col0 = TAIEX 日報酬率（捕捉方向）
      col1 = 20 日滾動波動率（捕捉恐慌程度）

    回傳 (obs_array, valid_dates_array)，只含非 NaN 行。
    """
    df = df.sort_values("trade_date").copy()
    df["_ret"]   = df["close"].pct_change()
    df["_vol20"] = df["_ret"].rolling(20, min_periods=10).std()
    valid = df.dropna(subset=["_ret", "_vol20"])
    obs   = valid[["_ret", "_vol20"]].to_numpy(dtype=float)
    dates = valid["trade_date"].to_numpy()
    return obs, dates


# ── 主要公開函式 ──────────────────────────────────────────────────────

def fit_and_decode(
    index_prices: pd.DataFrame,
    n_states: int = 3,
    train_window: int = _TRAIN_WINDOW,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    輸入 TAIEX 日收盤 DataFrame（欄位：trade_date, close）。
    訓練 Gaussian HMM，解碼每日狀態，計算平滑 exposure。

    回傳 DataFrame 含以下欄位：
      trade_date, hmm_state, hmm_bull_prob, hmm_sideways_prob,
      hmm_bear_prob, hmm_exposure, ma200_regime_flag
    """
    df = index_prices.sort_values("trade_date").copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # ── MA200（保留向後相容欄位）────────────────────────────────────
    df["_ma200"]          = df["close"].rolling(200, min_periods=200).mean()
    df["ma200_regime_flag"] = (df["close"] >= df["_ma200"]).astype("int64")

    # ── 初始化 HMM 輸出欄位 ─────────────────────────────────────────
    out_cols = ["hmm_state", "hmm_bull_prob", "hmm_sideways_prob",
                "hmm_bear_prob", "hmm_exposure"]
    for col in out_cols:
        df[col] = np.nan
    df["hmm_state"] = df["hmm_state"].astype(object)

    # ── 準備觀測序列 ────────────────────────────────────────────────
    obs, obs_dates = _prepare_obs(df)

    if len(obs) < _MIN_OBS:
        # 資料不足 → fallback 到 MA200 換算 exposure
        df["hmm_exposure"] = df["ma200_regime_flag"].map({1: 1.0, 0: 0.5})
        df["hmm_state"]    = df["ma200_regime_flag"].map({1: "bull", 0: "bear"})
        return df[["trade_date"] + out_cols + ["ma200_regime_flag"]]

    # ── 訓練 HMM（用全部 obs；diag 型共變異數更穩健）────────────────
    # 注意：訓練若只用最近 train_window 天，對歷史早期資料解碼時
    # 可能出現奇異矩陣。採 diag 型並訓練全段以保穩定性。
    train_obs = obs[-train_window:] if len(obs) > train_window else obs
    fitted = False
    model: GaussianHMM | None = None
    for cov_type in ("diag", "spherical"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _m = GaussianHMM(
                    n_components=n_states,
                    covariance_type=cov_type,
                    n_iter=300,
                    random_state=random_state,
                    tol=1e-4,
                )
                _m.fit(train_obs)
                # 測試解碼是否正常
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _m.score_samples(obs[-min(20, len(obs)):])
                model = _m
                fitted = True
                break
        except Exception:
            continue

    if not fitted or model is None:
        # 完全 fallback → MA200 換算 exposure
        df["hmm_exposure"] = df["ma200_regime_flag"].map({1: 1.0, 0: 0.5})
        df["hmm_state"]    = df["ma200_regime_flag"].map({1: "bull", 0: "bear"})
        return df[["trade_date"] + out_cols + ["ma200_regime_flag"]]

    state_labels = _label_states(model)

    # ── 解碼全段歷史（forward-backward 後驗機率）──────────────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, posteriors = model.score_samples(obs)   # (n_obs, n_states)
            viterbi_ids   = model.predict(obs)         # (n_obs,)
    except Exception:
        # 解碼失敗 → fallback
        df["hmm_exposure"] = df["ma200_regime_flag"].map({1: 1.0, 0: 0.5})
        df["hmm_state"]    = df["ma200_regime_flag"].map({1: "bull", 0: "bear"})
        return df[["trade_date"] + out_cols + ["ma200_regime_flag"]]

    # 彙整各標籤機率
    def _agg_prob(label: str) -> np.ndarray:
        idxs = [sid for sid, lbl in state_labels.items() if lbl == label]
        return posteriors[:, idxs].sum(axis=1) if idxs else np.zeros(len(obs))

    bull_prob = _agg_prob("bull")
    side_prob = _agg_prob("sideways")
    bear_prob = _agg_prob("bear")
    exposure  = (
        bull_prob * _EXPOSURE_WEIGHTS["bull"]
        + side_prob * _EXPOSURE_WEIGHTS["sideways"]
        + bear_prob * _EXPOSURE_WEIGHTS["bear"]
    )
    state_str = np.array([state_labels[s] for s in viterbi_ids])

    # ── 寫回 df ─────────────────────────────────────────────────────
    # 以日期對齊（valid 行才有值）
    obs_date_series = pd.to_datetime(obs_dates)
    align = pd.DataFrame({
        "trade_date":       obs_date_series,
        "hmm_bull_prob":    bull_prob,
        "hmm_sideways_prob": side_prob,
        "hmm_bear_prob":    bear_prob,
        "hmm_exposure":     exposure,
        "hmm_state":        state_str,
    })
    df = df.drop(columns=out_cols).merge(align, on="trade_date", how="left")

    return df[["trade_date"] + out_cols + ["ma200_regime_flag"]]


def get_exposure_from_daily(daily: pd.DataFrame) -> float:
    """
    從 feature slice（單日全市場 DataFrame）讀取 exposure 值。
    優先 hmm_exposure → fallback MA200 → default 1.0。
    """
    if "hmm_exposure" in daily.columns:
        vals = daily["hmm_exposure"].dropna()
        if not vals.empty:
            return float(vals.iloc[0])
    if "ma200_regime_flag" in daily.columns:
        vals = daily["ma200_regime_flag"].dropna()
        if not vals.empty:
            return 1.0 if int(vals.iloc[0]) == 1 else 0.5
    return 1.0


def get_hmm_info_from_daily(daily: pd.DataFrame) -> dict:
    """
    從 feature slice 讀取 HMM 狀態完整資訊，供 breakdown JSON 使用。

    回傳 dict：
      hmm_state       : str | None   ('bull' / 'sideways' / 'bear')
      hmm_bull_prob   : float | None
      hmm_sideways_prob: float | None
      hmm_bear_prob   : float | None
      hmm_exposure    : float        (0.2 ~ 1.0)
    """
    info: dict = {
        "hmm_state":        None,
        "hmm_bull_prob":    None,
        "hmm_sideways_prob": None,
        "hmm_bear_prob":    None,
        "hmm_exposure":     get_exposure_from_daily(daily),
    }
    for col in ["hmm_state", "hmm_bull_prob", "hmm_sideways_prob", "hmm_bear_prob"]:
        if col in daily.columns:
            vals = daily[col].dropna()
            if not vals.empty:
                v = vals.iloc[0]
                info[col] = str(v) if col == "hmm_state" else float(v)
    return info
