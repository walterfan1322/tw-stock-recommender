from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from app.config import get_settings
from app.db import get_engine
from app.hmm_regime import fit_and_decode as _hmm_fit_and_decode
from app.sentiment import ensure_sentiment_tables


def _find_data_dir(name: str) -> Path:
    """Docker（/app/data/…）與本機（專案根目錄/data/…）皆可運作。"""
    docker_path = Path(f"/app/data/{name}")
    if docker_path.exists():
        return docker_path
    return Path(__file__).parent.parent / "data" / name


def dedupe_feature_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "symbol" not in frame.columns:
        return frame
    keys = ["symbol"]
    if "trade_date" in frame.columns:
        keys.insert(0, "trade_date")
    if not frame.duplicated(keys).any():
        return frame

    working = frame.copy()
    non_key_cols = [column for column in working.columns if column not in keys]
    working["_nonnull_score"] = working[non_key_cols].notna().sum(axis=1)
    working["_row_order"] = np.arange(len(working))
    working = working.sort_values(
        by=[*keys, "_nonnull_score", "_row_order"],
        ascending=[True] * len(keys) + [False, False],
        kind="stable",
    )
    working = working.drop_duplicates(keys, keep="first")
    return working.drop(columns=["_nonnull_score", "_row_order"]).reset_index(drop=True)


def load_daily_feature_slice(trade_date: str | pd.Timestamp) -> pd.DataFrame:
    """Load a single trade date from the partitioned feature cache."""
    settings = get_settings()
    features_path = Path(settings.feature_cache_dir) / "features_daily"
    if not features_path.exists():
        return pd.DataFrame()

    trade_day = pd.to_datetime(trade_date).date().isoformat()
    partition_path = features_path / f"trade_date={trade_day}"

    if partition_path.exists():
        daily = pd.read_parquet(partition_path)
    else:
        daily = pd.read_parquet(features_path, filters=[("trade_date", "==", trade_day)])

    if daily.empty:
        return daily

    if "trade_date" not in daily.columns:
        daily["trade_date"] = trade_day
    daily["trade_date"] = pd.to_datetime(daily["trade_date"].astype(str))
    target_date = pd.to_datetime(trade_day)
    daily = daily[daily["trade_date"] == target_date].copy()
    return dedupe_feature_rows(daily)


def compute_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    df = df.sort_values(["symbol", "trade_date"])
    grouped = df.groupby("symbol", group_keys=False)
    df["ret_1d"] = grouped["close"].pct_change(1)
    df["ret_20d"] = grouped["close"].pct_change(20)
    df["ret_60d"] = grouped["close"].pct_change(60)
    df["ret_120d"] = grouped["close"].pct_change(120)
    df["sma_20"] = (
        grouped["close"].rolling(20, min_periods=20).mean().reset_index(level=0, drop=True)
    )
    df["sma_60"] = (
        grouped["close"].rolling(60, min_periods=60).mean().reset_index(level=0, drop=True)
    )
    df["sma_200"] = (
        grouped["close"].rolling(200, min_periods=200).mean().reset_index(level=0, drop=True)
    )
    df["vol_20d"] = (
        grouped["ret_1d"].rolling(20, min_periods=20).std().reset_index(level=0, drop=True)
    )
    df["adv_turnover_20d"] = (
        grouped["turnover"].rolling(20, min_periods=20).mean().reset_index(level=0, drop=True)
    )
    df["adv_volume_20d"] = (
        grouped["volume"].rolling(20, min_periods=20).mean().reset_index(level=0, drop=True)
    )
    df["limit_up_down_flag"] = df["ret_1d"].abs() >= 0.095

    # ── 衍生技術特徵（ML 模型使用）──────────────────────────────
    # 相對均線位置
    df["price_to_sma20"] = (
        df["close"] / df["sma_20"].replace(0, float("nan")) - 1
    )
    df["price_to_sma200"] = (
        df["close"] / df["sma_200"].replace(0, float("nan")) - 1
    )
    # 52 週高點距離（252日最高價滾動最大值）
    high_52w = (
        grouped["high"].rolling(252, min_periods=60).max()
        .reset_index(level=0, drop=True)
    )
    df["pct_from_52w_high"] = df["close"] / high_52w.replace(0, float("nan")) - 1

    return df


def build_taiex_regime(index_prices: pd.DataFrame) -> pd.DataFrame:
    """
    以 HMM 三態模型識別大盤機制，輸出平滑 exposure。
    同時保留 ma200_regime_flag 欄位以供向後相容。

    新增欄位：hmm_state, hmm_bull_prob, hmm_sideways_prob,
              hmm_bear_prob, hmm_exposure, ma200_regime_flag
    """
    return _hmm_fit_and_decode(index_prices)


def asof_join_fundamentals(prices: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    if fundamentals.empty:
        return prices
    left = prices.sort_values(["trade_date", "symbol"])
    right = fundamentals.sort_values(["announce_date", "symbol"])
    merged = pd.merge_asof(
        left,
        right,
        by="symbol",
        left_on="trade_date",
        right_on="announce_date",
        direction="backward",
        allow_exact_matches=True,
    )
    return merged


def load_institutional_features(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.DataFrame:
    """
    讀取 data/institutional/*.parquet，計算滾動法人淨買超 + 籌碼集中度。
    回傳欄位: trade_date, symbol,
              inst_net_5d, inst_net_10d,
              foreign_net_5d, trust_net_5d
    inst_net_5d/10d  : 5/10日三大法人淨買超累計（張）
    foreign_net_5d   : 5日外資淨買超累計（張）—  籌碼集中度代理指標
    trust_net_5d     : 5日投信淨買超累計（張）—  法人籌碼集中度
    """
    inst_dir = _find_data_dir("institutional")
    if not inst_dir.exists():
        return pd.DataFrame()

    files = sorted(inst_dir.glob("*.parquet"))
    if not files:
        return pd.DataFrame()

    # 多讀 lookback 以便計算滾動值
    lookback = start_dt - pd.Timedelta(days=30)
    frames = []
    for f in files:
        try:
            df = pd.read_parquet(f)
            if df.empty or "trade_date" not in df.columns or "total_inst_net" not in df.columns:
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            if df["trade_date"].iloc[0] < lookback or df["trade_date"].iloc[0] > end_dt:
                continue
            cols = ["trade_date", "symbol", "total_inst_net"]
            for c in ("foreign_net", "trust_net"):
                if c in df.columns:
                    cols.append(c)
            frames.append(df[cols])
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()

    inst = pd.concat(frames, ignore_index=True)
    # 補缺欄位（舊格式 parquet 可能無 foreign_net / trust_net）
    for c in ("foreign_net", "trust_net"):
        if c not in inst.columns:
            inst[c] = 0.0
    inst = inst.sort_values(["symbol", "trade_date"])

    grouped = inst.groupby("symbol", group_keys=False)
    inst["inst_net_5d"]    = grouped["total_inst_net"].transform(
        lambda x: x.rolling(5, min_periods=1).sum()
    )
    inst["inst_net_10d"]   = grouped["total_inst_net"].transform(
        lambda x: x.rolling(10, min_periods=1).sum()
    )
    inst["foreign_net_5d"] = grouped["foreign_net"].transform(
        lambda x: x.rolling(5, min_periods=1).sum()
    )
    inst["trust_net_5d"]   = grouped["trust_net"].transform(
        lambda x: x.rolling(5, min_periods=1).sum()
    )

    # 只回傳目標區間
    inst = inst[(inst["trade_date"] >= start_dt) & (inst["trade_date"] <= end_dt)]
    return inst[["trade_date", "symbol",
                 "inst_net_5d", "inst_net_10d",
                 "foreign_net_5d", "trust_net_5d"]]


def load_margin_features(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.DataFrame:
    """
    讀取 data/margin/*.parquet（融資融券日報），計算券資比與變化率。

    回傳欄位: trade_date, symbol,
              margin_balance    : 融資餘額（張）
              short_balance     : 融券餘額（張）
              short_long_ratio  : 券資比 = 融券 / 融資（高 → 空方擁擠，潛在軋空）
              margin_chg_5d     : 5日融資餘額變化率（融資增加 → 散戶加碼，潛在反轉訊號）
    """
    margin_dir = _find_data_dir("margin")
    if not margin_dir.exists():
        return pd.DataFrame()

    files = sorted(margin_dir.glob("*.parquet"))
    if not files:
        return pd.DataFrame()

    # 多讀 lookback 以便計算 5 日變化率
    lookback = start_dt - pd.Timedelta(days=15)
    frames = []
    for f in files:
        try:
            df = pd.read_parquet(f)
            if df.empty or "trade_date" not in df.columns:
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            if df["trade_date"].iloc[0] < lookback or df["trade_date"].iloc[0] > end_dt:
                continue
            frames.append(df[["trade_date", "symbol", "margin_balance", "short_balance"]])
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()

    mg = pd.concat(frames, ignore_index=True)
    mg = mg.sort_values(["symbol", "trade_date"])

    # 券資比：融券 / 融資（避免除以零）
    margin_safe = mg["margin_balance"].replace(0, np.nan)
    mg["short_long_ratio"] = mg["short_balance"] / margin_safe

    # 5日融資餘額變化率
    grouped = mg.groupby("symbol", group_keys=False)
    mg["margin_chg_5d"] = grouped["margin_balance"].transform(
        lambda x: x.pct_change(5)
    )

    mg = mg[(mg["trade_date"] >= start_dt) & (mg["trade_date"] <= end_dt)]
    return mg[["trade_date", "symbol",
               "margin_balance", "short_balance",
               "short_long_ratio", "margin_chg_5d"]]


def init_feature_support_tables(engine=None) -> None:
    engine = engine or get_engine()
    ensure_sentiment_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS instrument_metadata_history (
                trade_date DATE NOT NULL,
                symbol TEXT NOT NULL,
                listing_market TEXT,
                industry TEXT,
                market_cap_bucket TEXT,
                liquidity_tier TEXT,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (trade_date, symbol)
            )
        """))


def load_sentiment_features_from_db(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.DataFrame:
    engine = get_engine()
    init_feature_support_tables(engine)
    df = pd.read_sql_query(
        text("""
            SELECT trade_date, symbol, sent_score_5d
            FROM daily_sentiment_features
            WHERE trade_date BETWEEN :start_date AND :end_date
        """),
        engine,
        params={"start_date": start_dt.date(), "end_date": end_dt.date()},
    )
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def load_market_sentiment_from_db(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.DataFrame:
    engine = get_engine()
    init_feature_support_tables(engine)
    df = pd.read_sql_query(
        text("""
            SELECT trade_date, market_sent_score
            FROM market_sentiment_daily
            WHERE trade_date BETWEEN :start_date AND :end_date
        """),
        engine,
        params={"start_date": start_dt.date(), "end_date": end_dt.date()},
    )
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def load_instrument_metadata_from_db(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.DataFrame:
    engine = get_engine()
    init_feature_support_tables(engine)
    df = pd.read_sql_query(
        text("""
            SELECT trade_date, symbol, listing_market, industry, market_cap_bucket, liquidity_tier
            FROM instrument_metadata_history
            WHERE trade_date BETWEEN :start_date AND :end_date
        """),
        engine,
        params={"start_date": start_dt.date(), "end_date": end_dt.date()},
    )
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def materialize_instrument_metadata(start: str, end: str, engine=None) -> dict:
    engine = engine or get_engine()
    init_feature_support_tables(engine)
    df = pd.read_sql_query(
        text("""
            SELECT
                p.trade_date,
                p.symbol,
                p.turnover,
                i.market AS listing_market,
                i.industry,
                i.market_cap
            FROM eod_prices p
            LEFT JOIN instruments i ON i.symbol = p.symbol
            WHERE p.trade_date BETWEEN :start_date AND :end_date
        """),
        engine,
        params={"start_date": start, "end_date": end},
    )
    if df.empty:
        return {"status": "ok", "rows": 0}

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["listing_market"] = df["listing_market"].fillna("UNKNOWN")
    df["industry"] = df["industry"].fillna("UNKNOWN")
    df["market_cap_bucket"] = "UNKNOWN"
    valid_cap = pd.to_numeric(df["market_cap"], errors="coerce")
    if valid_cap.notna().sum() >= 4:
        df.loc[valid_cap.notna(), "market_cap_bucket"] = pd.qcut(
            valid_cap[valid_cap.notna()],
            q=4,
            labels=["SMALL", "MID", "LARGE", "MEGA"],
            duplicates="drop",
        ).astype(str)

    df["liquidity_tier"] = "THIN"
    df["turnover_rank"] = df.groupby("trade_date")["turnover"].rank(method="first", pct=True)
    df.loc[df["turnover_rank"] >= 0.75, "liquidity_tier"] = "CORE"
    df.loc[(df["turnover_rank"] >= 0.50) & (df["turnover_rank"] < 0.75), "liquidity_tier"] = "ACTIVE"
    df.loc[(df["turnover_rank"] >= 0.25) & (df["turnover_rank"] < 0.50), "liquidity_tier"] = "MID"

    payload = df[[
        "trade_date",
        "symbol",
        "listing_market",
        "industry",
        "market_cap_bucket",
        "liquidity_tier",
    ]].copy()
    payload["trade_date"] = payload["trade_date"].dt.date

    with engine.begin() as conn:
        conn.execute(
            text("""
                DELETE FROM instrument_metadata_history
                WHERE trade_date BETWEEN :start_date AND :end_date
            """),
            {"start_date": start, "end_date": end},
        )
        conn.execute(
            text("""
                INSERT INTO instrument_metadata_history (
                    trade_date, symbol, listing_market, industry,
                    market_cap_bucket, liquidity_tier, updated_at
                )
                VALUES (
                    :trade_date, :symbol, :listing_market, :industry,
                    :market_cap_bucket, :liquidity_tier, CURRENT_TIMESTAMP
                )
            """),
            payload.to_dict(orient="records"),
        )

    return {"status": "ok", "rows": int(len(payload))}




def compute_earnings_event_features(
    fundamentals: pd.DataFrame, prices: pd.DataFrame
) -> pd.DataFrame:
    """
    財報事件信號：利用 fundamentals 的 announce_date 計算
    - days_since_earnings: log(1 + 距上次財報天數)
    - earnings_surprise: 本季 EPS vs 上季 EPS 變化率
    """
    if fundamentals.empty or prices.empty:
        return pd.DataFrame()

    fund = fundamentals.copy()
    fund["announce_date"] = pd.to_datetime(fund["announce_date"])
    fund = fund.sort_values(["symbol", "announce_date"])

    # EPS surprise: pct change from previous quarter
    fund["prev_eps"] = fund.groupby("symbol")["eps"].shift(1)
    fund["earnings_surprise"] = np.where(
        fund["prev_eps"].notna() & (fund["prev_eps"].abs() > 0.01),
        (fund["eps"] - fund["prev_eps"]) / fund["prev_eps"].abs(),
        0.0,
    )

    # For each (symbol, trade_date), find most recent announcement
    px = prices[["trade_date", "symbol"]].copy()
    px["trade_date"] = pd.to_datetime(px["trade_date"])

    fund_for_asof = fund[["symbol", "announce_date", "earnings_surprise"]].copy()
    fund_for_asof = fund_for_asof.sort_values(["announce_date", "symbol"])

    # merge_asof requires the ON key to be sorted globally
    px_sorted = px.sort_values("trade_date").reset_index(drop=True)
    fund_sorted = fund_for_asof.sort_values("announce_date").reset_index(drop=True)

    result = pd.merge_asof(
        px_sorted,
        fund_sorted,
        by="symbol",
        left_on="trade_date",
        right_on="announce_date",
        direction="backward",
        allow_exact_matches=True,
    )

    result["days_since_earnings"] = np.where(
        result["announce_date"].notna(),
        np.log1p((result["trade_date"] - result["announce_date"]).dt.days.clip(lower=0)),
        np.nan,
    )

    return result[["trade_date", "symbol", "days_since_earnings", "earnings_surprise"]]


def compute_sector_momentum(prices: pd.DataFrame, engine=None) -> pd.DataFrame:
    """
    產業動量：同市值級距股票的群體 20 日平均報酬。
    由於 instruments 表的 industry 欄位可能為空，
    使用 market_cap_bucket 作為替代分群依據。
    如果連 bucket 也沒有，就用成交額四分位作為分群。

    回傳: trade_date, symbol, sector_momentum_20d
    """
    if prices.empty:
        return pd.DataFrame()

    df = prices[["trade_date", "symbol", "close", "turnover"]].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["symbol", "trade_date"])

    # Compute 20d return per stock
    grouped = df.groupby("symbol", group_keys=False)
    df["ret_20d_raw"] = grouped["close"].pct_change(20)

    # Assign sector bucket based on turnover quartile per date
    df["sector_bucket"] = df.groupby("trade_date")["turnover"].transform(
        lambda x: pd.qcut(x.rank(method="first"), q=4, labels=["Q1", "Q2", "Q3", "Q4"])
    )

    # Sector average return (excluding self)
    sector_avg = df.groupby(["trade_date", "sector_bucket"])["ret_20d_raw"].transform("mean")
    n_sector = df.groupby(["trade_date", "sector_bucket"])["ret_20d_raw"].transform("count")

    # Exclude self: (sum - self) / (n - 1)
    df["sector_momentum_20d"] = np.where(
        n_sector > 1,
        (sector_avg * n_sector - df["ret_20d_raw"]) / (n_sector - 1),
        sector_avg,
    )

    return df[["trade_date", "symbol", "sector_momentum_20d"]].dropna(subset=["sector_momentum_20d"])


def compute_volume_surprise(prices: pd.DataFrame) -> pd.DataFrame:
    """
    成交量異常信號：近 5 日均量 vs 20 日均量的比值。
    volume_surprise > 1 表示近期放量，< 1 表示縮量。

    回傳: trade_date, symbol, volume_surprise
    """
    if prices.empty:
        return pd.DataFrame()

    df = prices[["trade_date", "symbol", "volume"]].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["symbol", "trade_date"])

    grouped = df.groupby("symbol", group_keys=False)
    vol_5d = grouped["volume"].transform(lambda x: x.rolling(5, min_periods=5).mean())
    vol_20d = grouped["volume"].transform(lambda x: x.rolling(20, min_periods=20).mean())

    df["volume_surprise"] = vol_5d / vol_20d.replace(0, np.nan)

    return df[["trade_date", "symbol", "volume_surprise"]].dropna(subset=["volume_surprise"])


def compute_persistent_momentum(prices: pd.DataFrame) -> pd.DataFrame:
    """
    持續性動量：計算股票連續處於月報酬前/後 quintile 的月數。
    研究顯示台股普通動量幾乎無效，但持續性動量年化 alpha ~9%。
    Ref: Hsiao & Lin (2023), Pacific-Basin Finance Journal.
    """
    df = prices[["trade_date", "symbol", "close"]].copy()
    df = df.sort_values(["symbol", "trade_date"])

    # Monthly return (approx 20 trading days)
    df["ret_20d"] = df.groupby("symbol")["close"].pct_change(20)

    # Rank into quintiles per date
    df["quintile"] = df.groupby("trade_date")["ret_20d"].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates="drop") if len(x.dropna()) >= 10 else pd.NA
    )

    # Count consecutive months in top quintile (4) or bottom (0)
    def _streak(series, target):
        """Count how many consecutive recent values equal target."""
        s = series.dropna().values
        count = 0
        for v in reversed(s):
            if v == target:
                count += 1
            else:
                break
        return count

    # Sample every ~20 days to get monthly quintile, then count streak
    df = df.sort_values(["symbol", "trade_date"])
    grouped = df.groupby("symbol")

    # For efficiency, compute rolling streak using shift logic
    df["is_top"] = (df["quintile"] == 4).astype(float)
    df["is_bottom"] = (df["quintile"] == 0).astype(float)

    # Rolling sum of consecutive top/bottom (approximate via rolling 60d = 3 months)
    g = df.groupby("symbol", group_keys=False)
    df["top_streak_60d"] = g["is_top"].rolling(60, min_periods=20).sum().reset_index(level=0, drop=True)
    df["bot_streak_60d"] = g["is_bottom"].rolling(60, min_periods=20).sum().reset_index(level=0, drop=True)

    # Persistent momentum signal: high top_streak = strong, high bot_streak = weak
    # Normalize: top_streak - bot_streak, scaled by window
    df["persistent_momentum"] = (df["top_streak_60d"] - df["bot_streak_60d"]) / 60.0

    result = df[["trade_date", "symbol", "persistent_momentum"]].dropna(subset=["persistent_momentum"])
    return result


def compute_imom(prices: pd.DataFrame) -> pd.DataFrame:
    """
    日內動量 (IMOM)：累積 open-to-close 報酬。
    研究顯示台股日內動量月化 alpha +0.91%，而隔夜動量為負。
    兩者在傳統動量中互相抵消，分開後可獨立獲利。
    Ref: Pacific-Basin Finance Journal (2023).
    """
    df = prices[["trade_date", "symbol", "open", "close"]].copy()
    df = df.sort_values(["symbol", "trade_date"])

    # Intraday return: (close - open) / open
    df["intraday_ret"] = (df["close"] - df["open"]) / df["open"].replace(0, float("nan"))

    # Overnight return: (today open - yesterday close) / yesterday close
    g = df.groupby("symbol", group_keys=False)
    df["prev_close"] = g["close"].shift(1)
    df["overnight_ret"] = (df["open"] - df["prev_close"]) / df["prev_close"].replace(0, float("nan"))

    # Cumulative intraday momentum over 60 trading days (~3 months)
    df["imom_60d"] = (
        g["intraday_ret"].rolling(60, min_periods=30).sum().reset_index(level=0, drop=True)
    )

    # Cumulative overnight (negative signal)
    df["omom_60d"] = (
        g["overnight_ret"].rolling(60, min_periods=30).sum().reset_index(level=0, drop=True)
    )

    # Combined: IMOM - OMOM (both directions are profitable)
    df["imom_signal"] = df["imom_60d"] - df["omom_60d"]

    result = df[["trade_date", "symbol", "imom_60d", "omom_60d", "imom_signal"]].dropna(
        subset=["imom_signal"]
    )
    return result


def compute_ivol(prices: pd.DataFrame, index_prices: pd.DataFrame) -> pd.DataFrame:
    """
    特異波動率 (IVOL)：個股報酬對大盤回歸的殘差標準差。
    台股存在顯著的低波動異常：低 IVOL 股票未來報酬較高。
    可作為獨立因子或其他因子的濾網。
    Ref: TEJ Factor Strategy - Idiosyncratic Volatility.
    """
    # Prepare market returns
    idx = index_prices[["trade_date", "close"]].copy()
    idx = idx.sort_values("trade_date")
    idx["mkt_ret"] = idx["close"].pct_change()
    idx = idx[["trade_date", "mkt_ret"]].dropna()

    df = prices[["trade_date", "symbol", "close"]].copy()
    df = df.sort_values(["symbol", "trade_date"])
    df["ret"] = df.groupby("symbol")["close"].pct_change()
    df = df.merge(idx, on="trade_date", how="left")

    # Rolling residual volatility (60-day window)
    def _rolling_ivol(group):
        group = group.sort_values("trade_date")
        ret = group["ret"].values
        mkt = group["mkt_ret"].values
        n = len(ret)
        ivol_vals = [float("nan")] * n
        window = 60
        for i in range(window, n):
            y = ret[i - window : i]
            x = mkt[i - window : i]
            mask = ~(np.isnan(y) | np.isnan(x))
            if mask.sum() < 30:
                continue
            y_clean, x_clean = y[mask], x[mask]
            # Simple OLS: y = alpha + beta * x + epsilon
            x_mean = x_clean.mean()
            y_mean = y_clean.mean()
            beta = ((x_clean - x_mean) * (y_clean - y_mean)).sum() / (
                (x_clean - x_mean) ** 2
            ).sum() if ((x_clean - x_mean) ** 2).sum() > 0 else 0
            residuals = y_clean - (y_mean + beta * (x_clean - x_mean))
            ivol_vals[i] = residuals.std()
        group["ivol_60d"] = ivol_vals
        return group[["trade_date", "symbol", "ivol_60d"]]

    results = []
    for sym, grp in df.groupby("symbol"):
        if len(grp) >= 60:
            r = _rolling_ivol(grp)
            results.append(r)

    if not results:
        return pd.DataFrame(columns=["trade_date", "symbol", "ivol_60d"])

    result = pd.concat(results, ignore_index=True).dropna(subset=["ivol_60d"])
    return result


def build_features(start: str, end: str) -> int:
    settings = get_settings()
    engine = get_engine()
    init_feature_support_tables(engine)
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    lookback_start = start_dt - pd.Timedelta(days=400)

    prices = pd.read_sql_query(
        text(
            """
            select trade_date, symbol, open, high, low, close, volume, turnover
            from eod_prices
            where trade_date between :start and :end
            order by symbol, trade_date
            """
        ),
        engine,
        params={"start": lookback_start.date(), "end": end_dt.date()},
    )
    if prices.empty:
        return 0

    index_prices = pd.read_sql_query(
        text(
            """
            select trade_date, close
            from index_prices
            where index_code = :code and trade_date between :start and :end
            order by trade_date
            """
        ),
        engine,
        params={"code": "TAIEX", "start": lookback_start.date(), "end": end_dt.date()},
    )

    fundamentals = pd.read_sql_query(
        text(
            """
            select symbol, report_date, announce_date, roe, eps, revenue_yoy
            from fundamentals
            where announce_date <= :end
            order by symbol, announce_date
            """
        ),
        engine,
        params={"end": end_dt.date()},
    )

    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    if not index_prices.empty:
        index_prices["trade_date"] = pd.to_datetime(index_prices["trade_date"])
    if not fundamentals.empty:
        fundamentals["announce_date"] = pd.to_datetime(fundamentals["announce_date"])
        fundamentals["report_date"] = pd.to_datetime(fundamentals["report_date"])

    features = compute_price_features(prices)
    if not index_prices.empty:
        regime = build_taiex_regime(index_prices)
        features = features.merge(regime, on="trade_date", how="left")
    else:
        features["ma200_regime_flag"] = pd.NA
    features = asof_join_fundamentals(features, fundamentals)

    # 整合法人買賣超特徵（含籌碼集中度）
    inst_df = load_institutional_features(start_dt, end_dt)
    if not inst_df.empty:
        features = features.merge(inst_df, on=["trade_date", "symbol"], how="left")
    else:
        for col in ("inst_net_5d", "inst_net_10d", "foreign_net_5d", "trust_net_5d"):
            features[col] = pd.NA

    # 整合融資融券特徵
    margin_df = load_margin_features(start_dt, end_dt)
    if not margin_df.empty:
        features = features.merge(margin_df, on=["trade_date", "symbol"], how="left")
    else:
        for col in ("margin_balance", "short_balance", "short_long_ratio", "margin_chg_5d"):
            features[col] = pd.NA

    sentiment_df = load_sentiment_features_from_db(start_dt, end_dt)
    if not sentiment_df.empty:
        features = features.merge(sentiment_df, on=["trade_date", "symbol"], how="left")

    market_sent_df = load_market_sentiment_from_db(start_dt, end_dt)
    if not market_sent_df.empty:
        features = features.merge(market_sent_df, on=["trade_date"], how="left")
    if "market_sent_score" not in features.columns:
        features["market_sent_score"] = 0.0

    if "sent_score_5d" not in features.columns:
        features["sent_score_5d"] = features["market_sent_score"]
    else:
        features["sent_score_5d"] = (
            pd.to_numeric(features["sent_score_5d"], errors="coerce")
            .fillna(pd.to_numeric(features["market_sent_score"], errors="coerce"))
            .fillna(0.0)
        )

    metadata_df = load_instrument_metadata_from_db(start_dt, end_dt)
    if not metadata_df.empty:
        features = features.merge(metadata_df, on=["trade_date", "symbol"], how="left")
    else:
        features["listing_market"] = "UNKNOWN"
        features["industry"] = "UNKNOWN"
        features["market_cap_bucket"] = "UNKNOWN"
        features["liquidity_tier"] = "UNKNOWN"

    # ── 新增強化因子 ──────────────────────────────────────────────
    # 財報事件信號
    earnings_df = compute_earnings_event_features(fundamentals, prices)
    if not earnings_df.empty:
        features = features.merge(earnings_df, on=["trade_date", "symbol"], how="left")
    for col in ("days_since_earnings", "earnings_surprise"):
        if col not in features.columns:
            features[col] = pd.NA

    # 產業/市值級距動量
    sector_df = compute_sector_momentum(prices)
    if not sector_df.empty:
        features = features.merge(sector_df, on=["trade_date", "symbol"], how="left")
    if "sector_momentum_20d" not in features.columns:
        features["sector_momentum_20d"] = pd.NA

    # 成交量異常信號
    vol_surprise_df = compute_volume_surprise(prices)
    if not vol_surprise_df.empty:
        features = features.merge(vol_surprise_df, on=["trade_date", "symbol"], how="left")
    if "volume_surprise" not in features.columns:
        features["volume_surprise"] = pd.NA

    # ── 新增 Alpha v2 因子 ──────────────────────────────────────
    # 持續性動量（替代簡單 ret_120d）
    persist_df = compute_persistent_momentum(prices)
    if not persist_df.empty:
        features = features.merge(persist_df, on=["trade_date", "symbol"], how="left")
    if "persistent_momentum" not in features.columns:
        features["persistent_momentum"] = pd.NA

    # 日內動量 IMOM（open-to-close 累積）
    imom_df = compute_imom(prices)
    if not imom_df.empty:
        features = features.merge(imom_df, on=["trade_date", "symbol"], how="left")
    for col in ("imom_60d", "omom_60d", "imom_signal"):
        if col not in features.columns:
            features[col] = pd.NA

    # 特異波動率 IVOL（對大盤回歸殘差）
    ivol_df = compute_ivol(prices, index_prices)
    if not ivol_df.empty:
        features = features.merge(ivol_df, on=["trade_date", "symbol"], how="left")
    if "ivol_60d" not in features.columns:
        features["ivol_60d"] = pd.NA

    features = features[
        (features["trade_date"] >= start_dt) & (features["trade_date"] <= end_dt)
    ].copy()
    features["trade_date"] = features["trade_date"].dt.date

    # 確保所有數值欄位為 float64，避免 partitioned parquet schema 不一致
    float_cols = [
        "persistent_momentum", "imom_60d", "omom_60d", "imom_signal", "ivol_60d",
        "days_since_earnings", "earnings_surprise", "sector_momentum_20d", "volume_surprise",
        "inst_net_5d", "inst_net_10d", "foreign_net_5d", "trust_net_5d",
        "short_long_ratio", "margin_chg_5d",
        "margin_balance", "short_balance",
        "sent_score_5d", "market_sent_score",
        "ret_1d", "ret_20d", "ret_60d", "ret_120d",
        "vol_20d", "adv_turnover_20d", "adv_volume_20d",
        "roe", "eps", "revenue_yoy",
        "hmm_bull_prob", "hmm_sideways_prob", "hmm_bear_prob", "hmm_exposure",
        "price_to_sma20", "price_to_sma200", "pct_from_52w_high",
    ]
    for col in float_cols:
        if col in features.columns:
            features[col] = pd.to_numeric(features[col], errors="coerce").astype("float64")

    output_dir = Path(settings.feature_cache_dir) / "features_daily"
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_dir, partition_cols=["trade_date"], index=False)
    return len(features)
