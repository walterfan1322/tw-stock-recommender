import json
import os
import time
from datetime import date, datetime, timedelta
from typing import Optional

import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)  # 自動讀取 .env，override=True 確保覆蓋既有環境變數

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="台股推薦系統",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* 整體背景 */
    .stApp { background-color: #0f1117; }

    /* 側欄 */
    [data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2d3348;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1e2130;
        border: 1px solid #2d3348;
        border-radius: 12px;
        padding: 16px 20px;
    }
    [data-testid="stMetricLabel"] { color: #8b92a5 !important; font-size: 13px !important; }
    [data-testid="stMetricValue"] { color: #ffffff !important; font-size: 26px !important; font-weight: 700 !important; }
    [data-testid="stMetricDelta"] { font-size: 13px !important; }

    /* 推薦表格 badge */
    .rank-badge {
        display: inline-block;
        width: 28px; height: 28px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-size: 12px; font-weight: 700;
        text-align: center; line-height: 28px;
    }

    /* Score bar */
    .score-bar-wrap { background: #2d3348; border-radius: 6px; height: 8px; width: 100%; }
    .score-bar-fill { background: linear-gradient(90deg, #667eea, #764ba2); border-radius: 6px; height: 8px; }

    /* Factor breakdown */
    .factor-row {
        display: flex; align-items: center; margin: 6px 0;
        background: #1e2130; border-radius: 8px; padding: 10px 14px;
    }
    .factor-label { color: #8b92a5; font-size: 13px; width: 90px; flex-shrink: 0; }
    .factor-bar-wrap { flex: 1; background: #2d3348; border-radius: 4px; height: 10px; margin: 0 12px; }
    .factor-bar-pos { background: #36d7b7; border-radius: 4px; height: 10px; }
    .factor-bar-neg { background: #ff6b6b; border-radius: 4px; height: 10px; margin-left: auto; }
    .factor-val { color: #ffffff; font-size: 13px; font-weight: 600; width: 55px; text-align: right; flex-shrink: 0; }

    /* Section headers */
    .section-title {
        color: #ffffff; font-size: 20px; font-weight: 700;
        margin: 24px 0 12px 0; padding-bottom: 8px;
        border-bottom: 2px solid #667eea;
    }

    /* Stock card */
    .stock-card {
        background: #1e2130; border: 1px solid #2d3348;
        border-radius: 10px; padding: 12px 16px;
        margin: 4px 0; cursor: pointer;
        transition: border-color 0.2s;
    }
    .stock-card:hover { border-color: #667eea; }
    .stock-symbol { color: #667eea; font-size: 18px; font-weight: 700; }
    .stock-score { color: #36d7b7; font-size: 14px; font-weight: 600; }

    /* Metric好壞色 */
    .good { color: #36d7b7; }
    .bad  { color: #ff6b6b; }
    .neutral { color: #8b92a5; }

    /* Dataframe 整體 */
    [data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

    /* Tabs */
    [data-baseweb="tab-list"] { background-color: #1e2130; border-radius: 10px; gap: 4px; }
    [data-baseweb="tab"] { color: #8b92a5 !important; border-radius: 8px !important; }
    [aria-selected="true"] { background-color: #667eea !important; color: #fff !important; }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; border: none; border-radius: 8px;
        padding: 10px 24px; font-weight: 600; font-size: 15px;
        width: 100%;
    }
    .stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }

    /* 隱藏 streamlit 預設 header/footer */
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Pipeline 進度標籤 ─────────────────────────────────────────────────────────
def _progress_step_label(pct: int) -> str:
    """依百分比回傳目前所在階段說明。"""
    if pct < 5:
        return "🔍 階段 1/4：初始化"
    elif pct < 43:
        return "📥 階段 1/4：下載 & 匯入股價（TWSE + TPEX + TAIEX）"
    elif pct < 50:
        return "💾 階段 2/4：確認資料庫更新"
    elif pct < 70:
        return "🏢 階段 3/4：下載法人買賣超資料"
    elif pct < 98:
        return "⚙️  階段 4/4：重建特徵快取（耗時最久，請耐心等候）"
    else:
        return "✨ 收尾整理中..."


# ── API helpers ───────────────────────────────────────────────────────────────
def _api_url() -> str:
    return os.environ.get("API_URL", "http://localhost:8000")

def _api_key() -> str:
    return os.environ.get("API_KEY", "")

def _headers() -> dict:
    return {"X-API-Key": _api_key()}

def _get(path: str, params: Optional[dict] = None, timeout: int = 60):
    url = f"{_api_url()}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            return client.get(url, params=params, headers=_headers())
    except Exception as e:
        return None

def _post(path: str, payload: dict):
    url = f"{_api_url()}{path}"
    try:
        with httpx.Client(timeout=120) as client:
            return client.post(url, json=payload, headers=_headers())
    except Exception as e:
        return None


def _parse_iso_date(value: object) -> Optional[date]:
    if value in (None, "", "null"):
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def _get_backtest_date_bounds() -> tuple[date, date]:
    min_dt = date(2024, 1, 1)
    status_payload = _fetch_pipeline_status(_api_url(), _api_key()) or {}
    available = [
        item
        for item in (
            _parse_iso_date(status_payload.get("latest_feature_date")),
            _parse_iso_date(status_payload.get("latest_db_date")),
            _parse_iso_date(status_payload.get("latest_inst_date")),
        )
        if item is not None
    ]
    max_dt = max(available) if available else date.today()
    if max_dt < min_dt:
        max_dt = min_dt
    return min_dt, max_dt


def _coerce_session_date(key: str, fallback: date, min_dt: date, max_dt: date) -> date:
    raw = st.session_state.get(key)
    parsed: Optional[date]
    if isinstance(raw, datetime):
        parsed = raw.date()
    elif isinstance(raw, date):
        parsed = raw
    else:
        parsed = _parse_iso_date(raw)
    if parsed is None:
        parsed = fallback
    if parsed < min_dt:
        parsed = min_dt
    if parsed > max_dt:
        parsed = max_dt
    st.session_state[key] = parsed
    return parsed


# ── Cached API fetchers（每次 rerun 共用，減少重複 HTTP 請求）─────────────────
# 回傳值為 dict（JSON 已解析）或 None，方便 st.cache_data 序列化。
# 需要參數化 url/key 才能讓快取 key 正確計算。

@st.cache_data(ttl=5, show_spinner=False)
def _fetch_retrain_progress(url: str, key: str) -> Optional[dict]:
    """訓練進度：最多 5 秒查一次。"""
    try:
        with httpx.Client(timeout=5) as c:
            r = c.get(f"{url}/model/retrain/progress", headers={"X-API-Key": key})
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_pipeline_status(url: str, key: str) -> Optional[dict]:
    """Pipeline 狀態：最多 30 秒查一次（側欄用）。"""
    try:
        with httpx.Client(timeout=30) as c:
            r = c.get(f"{url}/pipeline/status", headers={"X-API-Key": key})
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_recommendations(
    url: str, key: str, strategy: str, top: int,
    adv_volume_min: float = 1_000_000.0,
    adv_turnover_min: float = 100_000_000.0,
) -> Optional[dict]:
    """推薦清單：同 strategy/top 的結果 60 秒內共用快取。
    Tab 1、Tab 3 買入、批量買入 都呼叫同一個函式，只打一次 API。
    OR 邏輯：adv_volume_min（shares）或 adv_turnover_min（NT$）任一達標即通過。
    """
    try:
        with httpx.Client(timeout=60) as c:
            r = c.get(
                f"{url}/recommendations/latest",
                params={
                    "strategy": strategy, "top": top,
                    "adv_volume_min": adv_volume_min,
                    "adv_turnover_min": adv_turnover_min,
                },
                headers={"X-API-Key": key},
            )
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=3, show_spinner=False)
def _fetch_recommendation_warm_status(url: str, key: str, strategy: str, top: int) -> Optional[dict]:
    try:
        with httpx.Client(timeout=1) as c:
            r = c.get(
                f"{url}/recommendations/warm-status",
                params={"strategy": strategy, "top": top},
                headers={"X-API-Key": key},
            )
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_portfolio(url: str, key: str) -> Optional[dict]:
    """模擬帳戶：10 秒快取，交易後需主動呼叫 _fetch_portfolio.clear()。"""
    try:
        with httpx.Client(timeout=60) as c:
            r = c.get(f"{url}/simulation/portfolio", headers={"X-API-Key": key})
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_watchlist(url: str, key: str) -> Optional[dict]:
    """自選股清單：30 秒快取，增刪後需主動呼叫 _fetch_watchlist.clear()。"""
    try:
        with httpx.Client(timeout=15) as c:
            r = c.get(f"{url}/watchlist", headers={"X-API-Key": key})
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_changes(
    url: str, key: str, strategy: str, top: int,
    adv_volume_min: float = 1_000_000.0,
    adv_turnover_min: float = 100_000_000.0,
) -> Optional[dict]:
    """推薦變動：60 秒快取（同推薦清單 TTL）。"""
    try:
        with httpx.Client(timeout=30) as c:
            r = c.get(
                f"{url}/recommendations/changes",
                params={
                    "strategy": strategy, "top": top,
                    "adv_volume_min": adv_volume_min,
                    "adv_turnover_min": adv_turnover_min,
                },
                headers={"X-API-Key": key},
            )
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_performance(url: str, key: str) -> Optional[dict]:
    """模擬績效：30 秒快取，交易後需主動呼叫 _fetch_performance.clear()。"""
    try:
        with httpx.Client(timeout=15) as c:
            r = c.get(f"{url}/simulation/performance", headers={"X-API-Key": key})
            return r.json() if r.status_code == 200 else None
    except Exception:
        return None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 台股推薦系統")
    st.markdown("---")

    st.markdown("### ⚙️ 篩選設定")
    strategy_label = "tw_multifactor"
    top_n = st.slider("推薦檔數 (Top N)", min_value=5, max_value=50, value=10, step=5)

    # 流動性篩選：OR 邏輯（量達標 OR 金額達標皆可過，避免高價股被誤殺）
    # 1 張 = 1000 shares；volume_min 以 shares 傳給 API
    _LIQUIDITY_PRESETS = {
        "500 張/日 (合格)":   (500_000,   50_000_000),
        "1,000 張/日 (建議)": (1_000_000, 100_000_000),
        "2,000 張/日 (最佳)": (2_000_000, 200_000_000),
    }
    _liq_label = st.selectbox(
        "流動性門檻（日均成交量）",
        options=list(_LIQUIDITY_PRESETS.keys()),
        index=1,
        help=(
            "波段操作（3-7 日）建議至少 1,000 張/日。\n"
            "OR 邏輯：成交量或成交金額任一達標即通過，"
            "避免高價股（如台積電）因張數少被誤濾。"
        ),
    )
    adv_volume_min, adv_turnover_min = _LIQUIDITY_PRESETS[_liq_label]

    st.markdown("---")
    st.markdown("### 🧠 模型訓練")

    # ── 重新訓練按鈕（兩步確認）──────────────────────────────────
    if "retrain_confirm" not in st.session_state:
        st.session_state["retrain_confirm"] = False

    if not st.session_state["retrain_confirm"]:
        if st.button("🔁 重新訓練模型", help="重新訓練 LightGBM 模型（約 10~20 分鐘）"):
            st.session_state["retrain_confirm"] = True
            st.rerun()
    else:
        st.warning("⚠️ 確定要重新訓練模型？\n\n訓練期間約需 10~20 分鐘，期間推薦結果仍使用舊模型。")
        col_yes, col_no = st.columns(2)
        with col_yes:
            if st.button("✅ 確定", type="primary", key="retrain_yes"):
                st.session_state["retrain_confirm"] = False
                start_r = _post("/model/retrain", {})
                if start_r and start_r.status_code == 200:
                    rdata = start_r.json()
                    if rdata.get("status") == "already_running":
                        st.info("⏳ 訓練已在執行中...")
                    else:
                        st.success("🚀 訓練已啟動！可稍後回來查看進度。")
                else:
                    st.error("❌ 無法啟動訓練")
        with col_no:
            if st.button("❌ 取消", key="retrain_no"):
                st.session_state["retrain_confirm"] = False
                st.rerun()

    # ── 顯示訓練進度（若正在訓練中）─────────────────────────────
    rp = _fetch_retrain_progress(_api_url(), _api_key())
    if rp is not None:
        if rp.get("running"):
            pct = rp.get("percent", 0)
            st.progress(pct, text=f"訓練中... ({pct}%)")
            st.caption(rp.get("message", ""))
        elif rp.get("done") and rp.get("result"):
            res = rp.get("result", {})
            st.caption(f"✅ 上次訓練完成 | IC: {res.get('avg_spearman', 0):.4f}")
        # rp is not None but not running/done → idle，不顯示

    st.markdown("---")
    st.markdown("### 📋 策略說明")
    with st.expander("混合ML策略"):
        st.markdown("""
| 因子 | 說明 |
|------|------|
| 動能 | 60日 / 120日價格動能 |
| 品質 | ROE、毛利率 |
| 成長 | 營收 YoY、EPS |
| 風險 | 波動率、Beta |
| 法人 | 外資 / 投信買賣超 |
| LightGBM | 特徵組合 ML 預測 |
        """)
    with st.expander("大盤 Regime"):
        st.markdown(
            "**HMM 三態識別**（Hidden Markov Model）\n\n"
            "| 狀態 | 特徵 | 曝險係數 |\n"
            "|------|------|----------|\n"
            "| 🟢 多頭 Bull | 低波動、正報酬 | 1.0x |\n"
            "| 🟡 震盪 Sideways | 中波動、方向不明 | 0.6x |\n"
            "| 🔴 空頭 Bear | 高波動、負報酬 | 0.2x |\n\n"
            "**曝險公式**：P(多頭)×1.0 + P(震盪)×0.6 + P(空頭)×0.2\n\n"
            "取代原本 TAIEX vs MA200 二元切換（±0.5 硬跳），改為機率平滑過渡。"
        )

    st.markdown("---")
    st.markdown("### 🔄 資料更新")

    # 查詢目前各日期狀態（30 秒快取，不需要每次 rerun 都打 API）
    _ps = _fetch_pipeline_status(_api_url(), _api_key())
    if _ps is not None:
        db_date   = _ps.get("latest_db_date", "—")
        feat_date = _ps.get("latest_feature_date", "—")
        inst_date = _ps.get("latest_inst_date", "—")
        up_to_date = (db_date == feat_date and db_date != "")
        status_icon = "✅" if up_to_date else "⚠️"
        st.caption(f"{status_icon} DB: `{db_date}`")
        st.caption(f"特徵快取: `{feat_date}`")
        st.caption(f"法人資料: `{inst_date}`")
    else:
        up_to_date = True  # 無法取得就不顯示警示

    if not up_to_date:
        st.warning("⚠️ 特徵快取落後 DB，建議更新")

    if st.button("🔄 更新最新資料", help="下載股價 + 法人資料並重建特徵快取（約 5~10 分鐘）"):
        start_resp = _post("/pipeline/update", {})
        if start_resp is None or start_resp.status_code != 200:
            st.error("❌ 無法啟動更新，請確認 API 服務正常")
        else:
            resp_data = start_resp.json()
            if resp_data.get("status") == "already_running":
                st.info("⏳ 更新已在執行中，顯示目前進度...")

            # ── 進度條輪詢 ──────────────────────────────────────
            prog_bar  = st.progress(0, text="啟動中... (0%)")
            step_text = st.empty()

            seen_running = False   # 避免初始 idle 狀態（done=True）誤判為完成

            while True:
                prog_resp = _get("/pipeline/progress", timeout=5)
                if prog_resp and prog_resp.status_code == 200:
                    prog = prog_resp.json()
                    pct  = prog.get("percent", 0)
                    msg  = prog.get("message", "")

                    # 確認 pipeline 真的開始跑了（排除初始 idle 狀態）
                    if prog.get("running") or pct > 0:
                        seen_running = True

                    prog_bar.progress(pct, text=f"{msg}  ({pct}%)")
                    step_text.caption(_progress_step_label(pct))

                    if prog.get("done") and seen_running:
                        prog_bar.progress(100, text="完成！(100%)")
                        step_text.empty()
                        if prog.get("error"):
                            st.error(f"❌ 更新失敗：{prog['error']}")
                        else:
                            result = prog.get("result") or {}
                            st.success(
                                f"✅ 更新完成！耗時 {result.get('elapsed_seconds','?')} 秒\n\n"
                                f"**股價**：{result.get('prices_status','')}\n\n"
                                f"**法人**：{result.get('inst_status','')}\n\n"
                                f"**特徵**：{result.get('features_status','')}"
                            )
                        # 清除快取，讓下次 rerun 看到最新資料
                        _fetch_pipeline_status.clear()
                        _fetch_recommendations.clear()
                        _fetch_recommendation_warm_status.clear()
                        # 等 3 秒讓用戶看清楚結果，再刷新頁面
                        time.sleep(3)
                        st.rerun()
                        break
                time.sleep(0.8)


# ── Main ──────────────────────────────────────────────────────────────────────
PAGE_LABELS = ["📊 最新推薦", "🔄 回測分析", "🎮 模擬股市", "⭐ 自選股"]
active_page = st.radio(
    "Navigation",
    PAGE_LABELS,
    horizontal=True,
    label_visibility="collapsed",
    key="active_page",
)


# ════════════════════════════════════════════════════════════
# TAB 1 – 最新推薦
# ════════════════════════════════════════════════════════════
if active_page == PAGE_LABELS[0]:
    prewarm_state_key = "latest_recommendations_prewarm_started_at"
    is_default_latest_view = strategy_label == "tw_hybrid" and top_n == 10
    warm_status = _fetch_recommendation_warm_status(_api_url(), _api_key(), strategy_label, top_n)
    if not is_default_latest_view:
        st.session_state.pop(prewarm_state_key, None)
    elif warm_status is not None and warm_status.get("warm", False):
        st.session_state.pop(prewarm_state_key, None)

    prewarm_started_at = st.session_state.get(prewarm_state_key)
    should_wait_for_warm = False
    if is_default_latest_view and (warm_status is None or not warm_status.get("warm", False)):
        if prewarm_started_at is None:
            prewarm_started_at = time.time()
            st.session_state[prewarm_state_key] = prewarm_started_at
        should_wait_for_warm = (time.time() - prewarm_started_at) < 8

    if should_wait_for_warm:
        st.markdown('<div class="section-title">📊 最新推薦</div>', unsafe_allow_html=True)
        st.info("推薦快取預熱中，幾秒後會自動載入完整名單。")
        if warm_status is not None and warm_status.get("date"):
            st.caption(f"最新交易日：{warm_status['date']}｜預設首頁推薦：tw_hybrid / Top 10")
        progress = st.progress(15, text="正在暖機首頁推薦...")
        time.sleep(2)
        progress.progress(100, text="重新檢查推薦快取...")
        _fetch_recommendation_warm_status.clear()
        st.rerun()

    with st.spinner("載入推薦資料中..."):
        st.session_state.pop(prewarm_state_key, None)
        st.session_state.pop(prewarm_state_key, None)

        payload = _fetch_recommendations(_api_url(), _api_key(), strategy_label, top_n, adv_volume_min, adv_turnover_min)

    if payload is None:
        st.error("❌ 無法連線到 API，請確認服務是否正常運行")
    else:
        items = payload.get("items", [])
        reco_date = payload.get("date", "")

        if not items:
            st.info("目前沒有推薦資料")
        else:
            df = pd.DataFrame(items)
            df["breakdown"] = df["breakdown_json"].apply(
                lambda x: json.loads(x) if isinstance(x, str) and x else {}
            )

            # ── 標題列 ──
            col_title, col_date = st.columns([3, 1])
            with col_title:
                st.markdown(f'<div class="section-title">最新推薦股票 — Top {len(df)}</div>', unsafe_allow_html=True)
            with col_date:
                st.markdown(f"<br><span style='color:#8b92a5;font-size:13px'>📅 資料日期：{reco_date}</span>", unsafe_allow_html=True)

            # ── 分欄顯示：左側清單，右側因子分解 ──
            col_list, col_detail = st.columns([2, 3], gap="large")

            with col_list:
                st.markdown("**點選股票查看因子分解 👉**")

                # 建立可點選的股票清單
                selected_symbol = None
                max_score = df["score"].max()
                min_score = df["score"].min()
                score_range = max_score - min_score if max_score != min_score else 1

                for i, row in df.iterrows():
                    rank = df.index.get_loc(i) + 1
                    score_pct = int((row["score"] - min_score) / score_range * 100)
                    bd = row["breakdown"]
                    exposure = bd.get("exposure", 1.0)
                    regime_icon = "🟢" if exposure >= 1.0 else "🟡"

                    col_r, col_info = st.columns([1, 6])
                    with col_r:
                        st.markdown(f'<div class="rank-badge">{rank}</div>', unsafe_allow_html=True)
                    with col_info:
                        _name = row.get("name", "") or ""
                        _name_str = f"　{_name}" if _name else ""
                        btn_label = f"**{row['symbol']}**{_name_str}　Score: {row['score']:.3f}　{regime_icon}"
                        if st.button(btn_label, key=f"btn_{row['symbol']}"):
                            st.session_state["selected_symbol"] = row["symbol"]

                    # Score 進度條
                    st.markdown(
                        f'<div class="score-bar-wrap"><div class="score-bar-fill" style="width:{score_pct}%"></div></div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("<div style='margin-bottom:4px'></div>", unsafe_allow_html=True)

            with col_detail:
                selected = st.session_state.get("selected_symbol", df["symbol"].iloc[0])
                row_sel = df[df["symbol"] == selected]
                if row_sel.empty:
                    selected = df["symbol"].iloc[0]
                    row_sel = df[df["symbol"] == selected]
                row_sel = row_sel.iloc[0]
                bd = row_sel["breakdown"]

                _sel_name = (row_sel.get("name") or "") if isinstance(row_sel, pd.Series) else ""
                _sel_title = f"{selected}　{_sel_name}" if _sel_name else selected
                st.markdown(f"### 📌 {_sel_title} 因子分析")

                # 大盤 regime（HMM 三態）
                exposure    = bd.get("exposure", 1.0)
                hmm_state   = bd.get("hmm_state")
                bull_prob   = bd.get("hmm_bull_prob")
                side_prob   = bd.get("hmm_sideways_prob")
                bear_prob   = bd.get("hmm_bear_prob")
                _state_color = {"bull": "#36d7b7", "sideways": "#f0c040", "bear": "#ff6b6b"}
                _state_name  = {"bull": "🟢 多頭", "sideways": "🟡 震盪", "bear": "🔴 空頭"}
                if hmm_state:
                    regime_color = _state_color.get(hmm_state, "#aaa")
                    regime_label = _state_name.get(hmm_state, hmm_state)
                    if all(x is not None for x in [bull_prob, side_prob, bear_prob]):
                        prob_text = (
                            f"多頭 {bull_prob:.0%} / "
                            f"震盪 {side_prob:.0%} / "
                            f"空頭 {bear_prob:.0%}"
                        )
                        regime_text = f"{regime_label}（{prob_text}）"
                    else:
                        regime_text = regime_label
                else:
                    regime_color = "#36d7b7" if exposure >= 1.0 else "#f0c040"
                    regime_text  = "多頭（滿倉）" if exposure >= 1.0 else "空頭（半倉 50%）"
                st.markdown(
                    f"大盤 Regime：<span style='color:{regime_color};font-weight:700'>{regime_text}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("<br>", unsafe_allow_html=True)

                # 因子長條圖（用 Streamlit 原生）
                factors = {
                    "動能 (60%)": ("momentum", "#667eea"),
                    "品質 (25%)": ("quality",  "#36d7b7"),
                    "成長 (15%)": ("growth",   "#f0c040"),
                    "風險":       ("risk",     "#ff6b6b"),
                }

                factor_data = {}
                for label, (key, _) in factors.items():
                    factor_data[label] = round(bd.get(key, 0), 4)

                # Metric cards for 4 factors
                fc1, fc2, fc3, fc4 = st.columns(4)
                for col, (label, (key, color)) in zip([fc1, fc2, fc3, fc4], factors.items()):
                    val = bd.get(key, 0)
                    delta_str = f"{'↑' if val > 0 else '↓'} {abs(val):.3f}"
                    with col:
                        st.metric(label=label, value=f"{val:.3f}")

                st.markdown("<br>", unsafe_allow_html=True)

                # 橫向 bar chart
                factor_df = pd.DataFrame(
                    {"因子": list(factor_data.keys()), "Z-Score": list(factor_data.values())}
                ).set_index("因子")
                st.bar_chart(factor_df, color="#667eea", height=200)

                # 綜合分數
                st.markdown("---")
                score_col, exp_col = st.columns(2)
                with score_col:
                    st.metric("綜合評分", f"{row_sel['score']:.4f}")
                with exp_col:
                    st.metric("曝險係數", f"{exposure:.1f}x")

            st.markdown("---")
            st.markdown('<div class="section-title">完整推薦清單</div>', unsafe_allow_html=True)

            # ── 計算建議買入比例 ──
            n_stocks  = len(df)
            _exposure = df["breakdown"].iloc[0].get("exposure", 1.0) if not df.empty else 1.0
            _alloc_each = min(1.0 / n_stocks, 0.08) * _exposure  # 等權 + Regime 曝險
            _cash_pct   = 1.0 - _alloc_each * n_stocks

            _hmm_st = df["breakdown"].iloc[0].get("hmm_state") if not df.empty else None
            _state_name = {"bull": "🟢 多頭", "sideways": "🟡 震盪", "bear": "🔴 空頭"}
            regime_text = _state_name.get(_hmm_st, "多頭（滿倉）" if _exposure >= 1.0 else "空頭（半倉）")
            st.caption(
                f"📐 建議配置：每檔 **{_alloc_each:.1%}**（等權重，最高 8%）｜"
                f"大盤：{regime_text}（曝險 {_exposure:.0%}）｜"
                f"{'剩餘現金：' + f'{_cash_pct:.1%}' if _cash_pct > 0.005 else '無剩餘現金（滿倉）'}"
            )

            # 整理顯示用 DataFrame
            display_df = df[["symbol", "score", "breakdown"]].copy()
            display_df["name"]      = df.get("name",      pd.Series([""] * len(df), index=df.index)).fillna("")
            display_df["fri_close"] = df.get("fri_close", pd.Series([None] * len(df), index=df.index))
            display_df["week_high"] = df.get("week_high", pd.Series([None] * len(df), index=df.index))
            display_df["week_low"]  = df.get("week_low",  pd.Series([None] * len(df), index=df.index))
            display_df["momentum"]  = display_df["breakdown"].apply(lambda x: round(x.get("momentum", 0), 3))
            display_df["quality"]   = display_df["breakdown"].apply(lambda x: round(x.get("quality", 0), 3))
            display_df["growth"]    = display_df["breakdown"].apply(lambda x: round(x.get("growth", 0), 3))
            display_df["risk"]      = display_df["breakdown"].apply(lambda x: round(x.get("risk", 0), 3))
            display_df["exposure"]  = display_df["breakdown"].apply(lambda x: x.get("exposure", 1.0))
            display_df["alloc"]     = _alloc_each
            display_df["score"]     = display_df["score"].round(4)
            display_df = display_df.drop(columns=["breakdown"]).rename(columns={
                "symbol": "代號", "name": "名稱", "score": "評分",
                "fri_close": "最新收盤", "week_high": "本週最高", "week_low": "本週最低",
                "momentum": "動能", "quality": "品質",
                "growth": "成長", "risk": "風險",
                "exposure": "曝險", "alloc": "建議比例",
            })
            display_df = display_df[["代號", "名稱", "最新收盤", "本週最高", "本週最低",
                                     "評分", "動能", "品質", "成長", "風險", "曝險", "建議比例"]]
            display_df["建議比例"] = display_df["建議比例"].apply(lambda x: f"{x:.1%}")
            display_df.index = range(1, len(display_df) + 1)

            st.dataframe(
                display_df,
                use_container_width=True,
                height=min(400, 36 * len(display_df) + 38),
            )

            # ── 下載按鈕 ──
            csv_bytes = display_df.to_csv(index=True).encode("utf-8-sig")
            st.download_button(
                label="⬇️ 下載推薦清單 (.csv)",
                data=csv_bytes,
                file_name=f"推薦清單_{reco_date}.csv",
                mime="text/csv",
            )

            # ── 推薦變動追蹤 ─────────────────────────────────────────────────
            st.markdown("---")
            st.markdown('<div class="section-title">📈 與前一交易日比較</div>', unsafe_allow_html=True)

            with st.spinner("載入推薦變動..."):
                changes_data = _fetch_changes(_api_url(), _api_key(), strategy_label, top_n, adv_volume_min, adv_turnover_min)

            if changes_data is None:
                st.info("ℹ️ 無法取得前一日資料（可能是第一天或資料不足）")
            else:
                chg_date     = changes_data.get("date", "")
                chg_prev     = changes_data.get("prev_date", "")
                chg_items    = changes_data.get("changes", [])

                st.caption(f"比較期間：{chg_prev} → {chg_date}")

                _status_icon = {"new": "🆕", "out": "❌", "up": "⬆️", "down": "⬇️", "unchanged": "➡️"}
                _status_label = {"new": "新進榜", "out": "退出榜", "up": "排名上升", "down": "排名下降", "unchanged": "排名不變"}
                _status_color = {"new": "#36d7b7", "out": "#ff6b6b", "up": "#4da6ff", "down": "#f0c040", "unchanged": "#8b92a5"}

                # 過濾選項
                chg_filter = st.radio(
                    "顯示",
                    ["全部", "新進榜", "退出榜", "排名變動"],
                    horizontal=True,
                    key="chg_filter",
                )
                if chg_filter == "新進榜":
                    chg_items = [c for c in chg_items if c["status"] == "new"]
                elif chg_filter == "退出榜":
                    chg_items = [c for c in chg_items if c["status"] == "out"]
                elif chg_filter == "排名變動":
                    chg_items = [c for c in chg_items if c["status"] in ("up", "down")]

                if not chg_items:
                    st.info("此篩選條件下無變動")
                else:
                    chg_rows = []
                    for c in chg_items:
                        icon  = _status_icon.get(c["status"], "")
                        label = _status_label.get(c["status"], c["status"])
                        rank_delta = c.get("rank_delta")
                        rd_str = (f"+{rank_delta}" if rank_delta and rank_delta > 0
                                  else str(rank_delta) if rank_delta is not None else "—")
                        chg_rows.append({
                            "狀態":     f"{icon} {label}",
                            "代號":     c["symbol"],
                            "名稱":     c.get("name", ""),
                            "本日名次": c.get("rank_now") or "—",
                            "前日名次": c.get("rank_prev") or "—",
                            "名次變化": rd_str,
                            "本日評分": f"{c['score_now']:.4f}" if c.get("score_now") is not None else "—",
                        })
                    st.dataframe(
                        pd.DataFrame(chg_rows),
                        use_container_width=True,
                        hide_index=True,
                    )


# ════════════════════════════════════════════════════════════
# TAB 2 – 回測分析
# ════════════════════════════════════════════════════════════
elif active_page == PAGE_LABELS[1]:
    st.markdown('<div class="section-title">回測設定</div>', unsafe_allow_html=True)

    bt_strategy = "tw_multifactor"
    bt_min_date, bt_max_date = _get_backtest_date_bounds()
    bt_default_end = bt_max_date
    bt_default_start = max(bt_min_date, bt_default_end - timedelta(days=365))
    if bt_default_start >= bt_default_end:
        bt_default_start = bt_min_date
    bt_start_value = _coerce_session_date("bt_start_date", bt_default_start, bt_min_date, bt_max_date)
    bt_end_value = _coerce_session_date("bt_end_date", bt_default_end, bt_min_date, bt_max_date)
    if bt_start_value >= bt_end_value:
        bt_start_value = max(bt_min_date, min(bt_default_start, bt_end_value - timedelta(days=1)))
        if bt_start_value >= bt_end_value:
            bt_start_value = bt_min_date
        st.session_state["bt_start_date"] = bt_start_value
    if bt_end_value < bt_start_value:
        bt_end_value = bt_max_date
        st.session_state["bt_end_date"] = bt_end_value
    col_s, col_e, col_n, col_btn = st.columns([2, 2, 1, 1])
    with col_s:
        bt_start = st.date_input("開始日期", value=bt_start_value, min_value=bt_min_date, max_value=bt_max_date, key="bt_start_date")
    with col_e:
        bt_end = st.date_input("結束日期", value=bt_end_value, min_value=bt_min_date, max_value=bt_max_date, key="bt_end_date")
    with col_n:
        bt_top = st.number_input("Top N", min_value=5, max_value=50, value=20, step=5, key="bt_top")
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        run_bt = st.button("▶ 執行回測")

    if run_bt:
        if bt_start >= bt_end:
            st.error("❌ 開始日期必須早於結束日期")
        else:
            with st.spinner("回測計算中，請稍候..."):
                bt_resp = _post("/backtests", {
                    "start": str(bt_start),
                    "end": str(bt_end),
                    "strategy": bt_strategy,
                    "top": bt_top,
                })

            if bt_resp is None or bt_resp.status_code != 200:
                st.error(f"❌ 回測失敗：{bt_resp.text if bt_resp else '連線逾時'}")
            else:
                data = bt_resp.json()
                report = data.get("report", {})
                metrics = report.get("metrics", {})
                equity = data.get("equity_curve", [])

                # ── Metric Cards ──
                st.markdown('<div class="section-title">績效指標</div>', unsafe_allow_html=True)

                m1, m2, m3, m4, m5 = st.columns(5)
                cagr      = metrics.get("cagr", 0)
                sharpe    = metrics.get("sharpe", 0)
                mdd       = metrics.get("max_drawdown", 0)
                ann_vol   = metrics.get("annual_vol", 0)
                worst_mon = metrics.get("worst_month_return", 0)
                avg_turn  = report.get("avg_turnover", 0)

                with m1:
                    st.metric("年化報酬率", f"{cagr:.2%}", delta=f"{'優' if cagr > 0.1 else '普' if cagr > 0 else '差'}")
                with m2:
                    st.metric("Sharpe Ratio", f"{sharpe:.2f}", delta=f"{'優' if sharpe > 1 else '普' if sharpe > 0.5 else '差'}")
                with m3:
                    st.metric("最大回撤", f"{mdd:.2%}", delta=f"{'低風險' if mdd > -0.1 else '中風險' if mdd > -0.2 else '高風險'}", delta_color="inverse")
                with m4:
                    st.metric("年化波動率", f"{ann_vol:.2%}")
                with m5:
                    st.metric("最差月份", f"{worst_mon:.2%}", delta_color="inverse")

                st.markdown("---")
                col_eq, col_stats = st.columns([3, 1])

                with col_eq:
                    # ── 權益曲線 ──
                    st.markdown('<div class="section-title">📈 權益曲線</div>', unsafe_allow_html=True)
                    if equity:
                        eq_df = pd.DataFrame(equity)
                        eq_df["trade_date"] = pd.to_datetime(eq_df["trade_date"])
                        eq_df = eq_df.set_index("trade_date")

                        # 畫出權益曲線（起始=1.0）
                        st.line_chart(eq_df[["equity"]], color="#667eea", height=320)

                        # 曝險比例
                        st.markdown("**持倉曝險比例**")
                        st.area_chart(eq_df[["exposure"]], color="#36d7b7", height=120)
                    else:
                        st.info("無權益曲線資料")

                with col_stats:
                    st.markdown('<div class="section-title">📋 統計摘要</div>', unsafe_allow_html=True)
                    if equity:
                        eq_df2 = pd.DataFrame(equity)
                        start_val = eq_df2["equity"].iloc[0]
                        end_val   = eq_df2["equity"].iloc[-1]
                        total_ret = (end_val / start_val) - 1
                        days = (pd.to_datetime(eq_df2["trade_date"].iloc[-1]) - pd.to_datetime(eq_df2["trade_date"].iloc[0])).days
                        avg_exp   = eq_df2["exposure"].mean()

                        st.metric("期間總報酬", f"{total_ret:.2%}")
                        st.metric("回測天數", f"{days} 天")
                        st.metric("平均曝險", f"{avg_exp:.1%}")
                        st.metric("平均換手率", f"{avg_turn:.1%}")

                    st.markdown("---")
                    st.markdown("**回測設定**")
                    st.markdown(f"- 策略：混合ML")
                    st.markdown(f"- 持股數：Top {bt_top}")
                    st.markdown(f"- 手續費：0.1425%")
                    st.markdown(f"- 交易稅：0.3%")
                    st.markdown(f"- 滑點：5 bps")
                    st.markdown(f"- 停損：-15%")
    else:
        st.markdown("""
        <div style="background:#1e2130;border:1px dashed #2d3348;border-radius:12px;padding:40px;text-align:center;margin-top:20px">
            <div style="font-size:48px">🔄</div>
            <div style="color:#8b92a5;font-size:16px;margin-top:12px">設定好日期和策略後，點擊「執行回測」開始分析</div>
            <div style="color:#667eea;font-size:13px;margin-top:8px">建議回測期間至少 6 個月以上</div>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# TAB 3 – 模擬股市
# ════════════════════════════════════════════════════════════
elif active_page == PAGE_LABELS[2]:
    st.markdown('<div class="section-title">🎮 模擬股市 — 虛擬交易帳戶</div>', unsafe_allow_html=True)
    st.caption("使用真實歷史價格模擬買賣，不花一毛真實資金。手續費/交易稅均照實計算。")

    # ── 載入模擬帳戶資料（10 秒快取，交易後主動清除）─────────────────────────
    with st.spinner("載入模擬帳戶..."):
        port = _fetch_portfolio(_api_url(), _api_key())

    if port is None:
        st.error("❌ 無法連線到 API，請確認服務是否正常運行")
    else:
        total_equity  = port["total_equity"]
        initial_cash  = port["initial_cash"]
        cash          = port["cash"]
        stock_value   = port["stock_value"]
        weekly_baseline_equity = port.get("weekly_baseline_equity", total_equity)
        total_return  = port["total_return"]
        total_pnl     = port["total_pnl"]
        positions     = port["positions"]
        trades        = port["trades"]
        equity_hist   = port["equity_history"]

        # ── 總覽 Metrics ──────────────────────────────────────────────────────
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.metric(
                "💰 總資產",
                f"{total_equity:,.0f} 元",
                delta=f"{total_pnl:+,.0f} 元",
                delta_color="normal",
            )
        with mc2:
            st.metric("🏦 可用現金", f"{cash:,.0f} 元")
        with mc3:
            st.metric("📈 股票市值", f"{stock_value:,.0f} 元")
        with mc4:
            st.metric(
                "📊 累計報酬率",
                f"{total_return:+.2f}%",
                delta=f"相對上週總資產 {weekly_baseline_equity:,.0f} 元",
                delta_color="off",
            )

        st.divider()

        # ── 買入 / 賣出 區塊 ──────────────────────────────────────────────────
        col_buy, col_sell = st.columns(2, gap="large")

        # ── 買入 ──────────────────────────────────────────────────────────────
        with col_buy:
            st.markdown("### 🟢 買入股票")

            buy_mode = st.radio(
                "選股方式",
                ["從推薦清單選", "手動輸入代號"],
                horizontal=True,
                key="buy_mode",
            )

            buy_symbol = ""
            buy_name   = ""
            buy_price_hint = None

            if buy_mode == "從推薦清單選":
                # 共用 Tab 1 同一份快取，不再打第二次 API
                _rec_payload = _fetch_recommendations(_api_url(), _api_key(), "tw_hybrid", top_n, adv_volume_min, adv_turnover_min)
                rec_items = _rec_payload.get("items", []) if _rec_payload else []
                if rec_items:
                    rec_labels = [
                        f"{r['symbol']}  {r.get('name','')}"
                        f"  (最新收盤:{r.get('fri_close','?')})"
                        for r in rec_items
                    ]
                    rec_sel_idx = st.selectbox(
                        "推薦股票", range(len(rec_labels)),
                        format_func=lambda i: rec_labels[i],
                        key="rec_sel",
                    )
                    sel_rec = rec_items[rec_sel_idx]
                    buy_symbol = sel_rec["symbol"]
                    buy_name   = sel_rec.get("name", buy_symbol)
                    buy_price_hint = sel_rec.get("fri_close")
                else:
                    st.info("目前沒有推薦資料，請先確認 API 是否正常")
            else:
                buy_symbol = st.text_input("股票代號", placeholder="例：2330", key="manual_sym").strip()
                # ── Debounce：只有代號變更時才查價，避免每次 rerun 都打 API ──
                _last_sym = st.session_state.get("_price_sym_last", "")
                if buy_symbol and len(buy_symbol) >= 4:
                    if buy_symbol != _last_sym:
                        _pr = _get(f"/simulation/price/{buy_symbol}", timeout=5)
                        if _pr and _pr.status_code == 200:
                            st.session_state["_price_data"] = _pr.json()
                        elif _pr and _pr.status_code == 404:
                            st.session_state["_price_data"] = None
                        else:
                            st.session_state["_price_data"] = None
                        st.session_state["_price_sym_last"] = buy_symbol
                    _pd = st.session_state.get("_price_data")
                    if _pd:
                        buy_name       = _pd.get("name", buy_symbol)
                        buy_price_hint = _pd.get("price")
                        st.caption(f"📌 {buy_name}　最新收盤價：**{buy_price_hint} 元**")
                    elif buy_symbol == _last_sym:
                        st.warning("找不到此代號，請確認是否正確")

            if buy_symbol:
                # 顯示目前收盤價
                if buy_price_hint:
                    st.info(f"📌 {buy_name}　最新收盤價：**{buy_price_hint} 元**")

                # ── 掛單價調整（±%）──────────────────────────────────────────
                price_adj_pct = st.number_input(
                    "掛單價調整（%）",
                    min_value=-9.5,
                    max_value=9.5,
                    value=0.0,
                    step=0.5,
                    format="%.1f",
                    key="price_adj_pct",
                    help="台股漲跌停約 ±9.5%。填正數溢價買入（較易成交），填負數折價掛單（等待更低價格）",
                )

                # 計算實際掛單價
                if buy_price_hint and buy_price_hint > 0:
                    actual_price = round(buy_price_hint * (1 + price_adj_pct / 100), 2)
                    if price_adj_pct != 0:
                        adj_color = "#f0c040" if price_adj_pct > 0 else "#36d7b7"
                        adj_icon  = "📈" if price_adj_pct > 0 else "📉"
                        st.markdown(
                            f"<span style='color:{adj_color};font-weight:700'>"
                            f"{adj_icon} 掛單價：{actual_price} 元"
                            f"（{price_adj_pct:+.1f}%）</span>",
                            unsafe_allow_html=True,
                        )
                else:
                    actual_price = buy_price_hint  # may be None

                # ── 選擇買入方式：股數 or 金額 ──
                buy_input_mode = st.radio(
                    "買入方式",
                    ["按股數輸入", "按金額自動計算"],
                    horizontal=True,
                    key="buy_input_mode",
                )

                buy_shares = 0

                if buy_input_mode == "按股數輸入":
                    buy_shares = st.number_input(
                        "買入股數", min_value=1, max_value=100_000,
                        value=100, step=100, key="buy_shares_manual",
                    )
                    if actual_price:
                        est_cost  = actual_price * buy_shares
                        est_fee   = max(20.0, est_cost * 0.001425)
                        est_total = est_cost + est_fee
                        avail_shares = int(cash / (actual_price * 1.001425))
                        st.caption(
                            f"預估金額：{est_cost:,.0f} 元｜"
                            f"手續費：{est_fee:.0f} 元｜"
                            f"合計：{est_total:,.0f} 元"
                        )
                        st.caption(f"以現有現金最多可買：**{avail_shares} 股**")

                else:  # 按金額自動計算
                    max_budget = max(1000, int(cash))
                    budget = st.number_input(
                        "投入金額（元）",
                        min_value=100,
                        max_value=max_budget,
                        value=min(10_000, max_budget),
                        step=1_000,
                        key="buy_budget",
                    )
                    if actual_price and actual_price > 0:
                        calc_shares = int(budget / (actual_price * 1.001425))
                        while calc_shares > 0:
                            chk_fee  = max(20.0, actual_price * calc_shares * 0.001425)
                            chk_cost = actual_price * calc_shares + chk_fee
                            if chk_cost <= budget:
                                break
                            calc_shares -= 1

                        buy_shares = calc_shares

                        if calc_shares > 0:
                            real_fee   = max(20.0, actual_price * calc_shares * 0.001425)
                            real_total = actual_price * calc_shares + real_fee
                            leftover   = budget - real_total
                            st.success(
                                f"💡 **{budget:,.0f} 元** 可買 **{calc_shares} 股**\n\n"
                                f"掛單價：{actual_price} 元｜"
                                f"實際花費：{real_total:,.0f} 元（含手續費 {real_fee:.0f} 元）｜"
                                f"剩餘：{leftover:,.0f} 元"
                            )
                        else:
                            st.warning(
                                f"⚠️ 預算不足以購買 1 股\n\n"
                                f"買 1 股最少需要：{actual_price * 1.001425 + 20:.0f} 元"
                            )
                    else:
                        st.caption("請先選擇股票以顯示價格")

                if "buy_confirm" not in st.session_state:
                    st.session_state["buy_confirm"] = False

                if not st.session_state["buy_confirm"]:
                    if st.button("🛒 買入", key="btn_buy_go", type="primary",
                                 disabled=(buy_shares <= 0)):
                        st.session_state["buy_confirm"] = True
                        st.rerun()
                else:
                    _price_display = f"{actual_price} 元" if actual_price else "最新市價"
                    st.warning(
                        f"確定買入 **{buy_symbol} {buy_name}** "
                        f"{buy_shares} 股 @ {_price_display}？"
                    )
                    bc1, bc2 = st.columns(2)
                    with bc1:
                        if st.button("✅ 確定買入", key="buy_yes", type="primary"):
                            st.session_state["buy_confirm"] = False
                            buy_payload = {
                                "symbol": buy_symbol,
                                "name":   buy_name,
                                "shares": buy_shares,
                            }
                            if actual_price:
                                buy_payload["price"] = actual_price
                            br = _post("/simulation/buy", buy_payload)
                            if br and br.status_code == 200:
                                st.success(br.json().get("message", "買入成功"))
                            else:
                                err = br.json().get("detail", "未知錯誤") if br else "連線失敗"
                                st.error(f"❌ {err}")
                            _fetch_portfolio.clear()
                            _fetch_performance.clear()
                            _fetch_recommendation_warm_status.clear()
                            st.rerun()
                    with bc2:
                        if st.button("❌ 取消", key="buy_no"):
                            st.session_state["buy_confirm"] = False
                            st.rerun()

        # ── 賣出 ──────────────────────────────────────────────────────────────
        with col_sell:
            st.markdown("### 🔴 賣出股票")

            if not positions:
                st.info("目前沒有持倉，先從左側買入股票 👈")
            else:
                sell_labels = [
                    f"{p['symbol']}  {p['name']}  ({p['shares']}股 | 成本:{p['avg_cost']:.1f} | 現價:{p['current_price']:.1f})"
                    for p in positions
                ]
                sell_idx = st.selectbox(
                    "選擇持倉",
                    range(len(sell_labels)),
                    format_func=lambda i: sell_labels[i],
                    key="sell_sel",
                )
                sel_pos = positions[sell_idx]

                # P&L 展示
                pnl_color = "#36d7b7" if sel_pos["pnl"] >= 0 else "#ff6b6b"
                st.markdown(
                    f"<span style='color:{pnl_color};font-weight:700'>"
                    f"{'📈' if sel_pos['pnl'] >= 0 else '📉'} "
                    f"未實現損益：{sel_pos['pnl']:+,.0f} 元 "
                    f"({sel_pos['pnl_pct']:+.2f}%)</span>",
                    unsafe_allow_html=True,
                )

                sell_shares = st.number_input(
                    "賣出股數",
                    min_value=1,
                    max_value=sel_pos["shares"],
                    value=sel_pos["shares"],
                    step=1,
                    key="sell_shares",
                )

                # 預估賣出回收
                cp = sel_pos["current_price"]
                est_amt  = cp * sell_shares
                est_fee  = max(20.0, est_amt * 0.001425)
                est_tax  = est_amt * 0.003
                est_recv = est_amt - est_fee - est_tax
                st.caption(
                    f"預估回收：{est_recv:,.0f} 元｜"
                    f"手續費：{est_fee:.0f} 元｜"
                    f"證交稅：{est_tax:.0f} 元"
                )

                if "sell_confirm" not in st.session_state:
                    st.session_state["sell_confirm"] = False

                if not st.session_state["sell_confirm"]:
                    if st.button("💸 賣出", key="btn_sell_go", type="primary"):
                        st.session_state["sell_confirm"] = True
                        st.rerun()
                else:
                    st.warning(
                        f"確定賣出 **{sel_pos['symbol']} {sel_pos['name']}** "
                        f"{sell_shares} 股？"
                    )
                    sc1, sc2 = st.columns(2)
                    with sc1:
                        if st.button("✅ 確定賣出", key="sell_yes", type="primary"):
                            st.session_state["sell_confirm"] = False
                            sr = _post("/simulation/sell", {
                                "symbol": sel_pos["symbol"],
                                "shares": sell_shares,
                            })
                            if sr and sr.status_code == 200:
                                st.success(sr.json().get("message", "賣出成功"))
                            else:
                                err = sr.json().get("detail", "未知錯誤") if sr else "連線失敗"
                                st.error(f"❌ {err}")
                            _fetch_portfolio.clear()
                            _fetch_performance.clear()
                            _fetch_recommendation_warm_status.clear()
                            st.rerun()
                    with sc2:
                        if st.button("❌ 取消", key="sell_no"):
                            st.session_state["sell_confirm"] = False
                            st.rerun()

        st.divider()

        # ── 批量買入 ──────────────────────────────────────────────────────────
        with st.expander("📦 批量買入（一次買多支股票）", expanded=False):
            batch_buy_mode = st.radio(
                "選股方式",
                ["從推薦清單多選", "手動輸入代號"],
                horizontal=True,
                key="batch_buy_mode",
            )

            batch_stocks = []  # [{symbol, name, base_price}]

            if batch_buy_mode == "從推薦清單多選":
                # 共用快取，不打額外 API
                _rec_payload_b = _fetch_recommendations(_api_url(), _api_key(), "tw_hybrid", top_n, adv_volume_min, adv_turnover_min)
                rec_items_b = _rec_payload_b.get("items", []) if _rec_payload_b else []
                if rec_items_b:
                    b_opts_keys = [
                        f"{r['symbol']}  {r.get('name','')}（收盤：{r.get('fri_close','?')}）"
                        for r in rec_items_b
                    ]
                    b_opts_map = {k: r for k, r in zip(b_opts_keys, rec_items_b)}
                    b_sel_labels = st.multiselect(
                        "選擇要買入的股票（可多選）",
                        b_opts_keys,
                        default=b_opts_keys[:min(3, len(b_opts_keys))],
                        key="batch_rec_multisel",
                    )
                    for lbl in b_sel_labels:
                        r = b_opts_map[lbl]
                        batch_stocks.append({
                            "symbol":     r["symbol"],
                            "name":       r.get("name", r["symbol"]),
                            "base_price": r.get("fri_close"),
                        })
                else:
                    st.info("目前沒有推薦資料")

            else:  # 手動輸入
                manual_raw = st.text_area(
                    "輸入股票代號（每行一個，或用逗號分隔）",
                    placeholder="例：\n2330\n2317\n2454",
                    height=100,
                    key="batch_manual_raw",
                )
                if "batch_price_cache" not in st.session_state:
                    st.session_state["batch_price_cache"] = {}
                if manual_raw:
                    syms_raw = [
                        s.strip()
                        for s in manual_raw.replace(",", "\n").split("\n")
                        if s.strip()
                    ]
                    syms_raw = list(dict.fromkeys(syms_raw))  # 去重保序
                    for sym in syms_raw:
                        if sym not in st.session_state["batch_price_cache"]:
                            pr = _get(f"/simulation/price/{sym}", timeout=5)
                            st.session_state["batch_price_cache"][sym] = (
                                pr.json() if pr and pr.status_code == 200 else None
                            )
                    for sym in syms_raw:
                        pd_info = st.session_state["batch_price_cache"].get(sym)
                        if pd_info:
                            batch_stocks.append({
                                "symbol":     sym,
                                "name":       pd_info.get("name", sym),
                                "base_price": pd_info.get("price"),
                            })
                        else:
                            st.warning(f"⚠️ 找不到代號：{sym}")

            if batch_stocks:
                st.markdown(f"**已選 {len(batch_stocks)} 支股票**")
                st.markdown("---")

                b_col1, b_col2 = st.columns(2)
                with b_col1:
                    batch_alloc_mode = st.radio(
                        "分配方式",
                        ["等額分配（總金額平均分配）", "統一股數（每支相同股數）"],
                        key="batch_alloc_mode",
                    )
                with b_col2:
                    batch_price_adj_pct = st.number_input(
                        "掛單價調整（%）",
                        min_value=-9.5, max_value=9.5, value=0.0,
                        step=0.5, format="%.1f",
                        key="batch_price_adj",
                        help="對所有選取的股票套用相同的掛單價調整",
                    )

                if batch_alloc_mode == "等額分配（總金額平均分配）":
                    max_batch_budget = max(1000, int(cash))
                    batch_total_budget = st.number_input(
                        "總投入金額（元）",
                        min_value=1000,
                        max_value=max_batch_budget,
                        value=min(100_000, max_batch_budget),
                        step=10_000,
                        key="batch_total_budget",
                    )
                    per_stock_budget = batch_total_budget / len(batch_stocks)
                    st.caption(f"每支股票分配：{per_stock_budget:,.0f} 元")
                else:
                    batch_shares_each = st.number_input(
                        "每支股票買入股數",
                        min_value=1, max_value=100_000, value=100, step=100,
                        key="batch_shares_each",
                    )

                # ── 計算每筆訂單 ──
                batch_orders = []
                for s in batch_stocks:
                    bp = s["base_price"]
                    adj_p = round(bp * (1 + batch_price_adj_pct / 100), 2) if (bp and bp > 0) else None
                    if batch_alloc_mode == "等額分配（總金額平均分配）":
                        if adj_p and adj_p > 0:
                            calc_sh = int(per_stock_budget / (adj_p * 1.001425))
                            while calc_sh > 0:
                                chk_fee = max(20.0, adj_p * calc_sh * 0.001425)
                                if adj_p * calc_sh + chk_fee <= per_stock_budget:
                                    break
                                calc_sh -= 1
                            sh = calc_sh
                        else:
                            sh = 0
                    else:
                        sh = batch_shares_each

                    if adj_p and sh > 0:
                        fee = max(20.0, adj_p * sh * 0.001425)
                        total_ord = adj_p * sh + fee
                    else:
                        fee, total_ord = 0, 0

                    batch_orders.append({
                        "代號":  s["symbol"],
                        "名稱":  s["name"],
                        "收盤價": bp,
                        "掛單價": adj_p,
                        "股數":  sh,
                        "手續費": round(fee),
                        "合計":  round(total_ord),
                    })

                # ── 預覽表格 ──
                batch_prev_df = pd.DataFrame(batch_orders)
                st.dataframe(batch_prev_df, use_container_width=True, hide_index=True)

                valid_orders = [o for o in batch_orders if o["股數"] > 0 and o["合計"] > 0]
                batch_total_cost = sum(o["合計"] for o in valid_orders)

                if batch_total_cost > 0:
                    enough_b = batch_total_cost <= cash
                    c_col_b = "#36d7b7" if enough_b else "#ff6b6b"
                    c_icon_b = "✅" if enough_b else "⚠️"
                    st.markdown(
                        f"<span style='color:{c_col_b};font-weight:700'>"
                        f"{c_icon_b} 預估總花費：{batch_total_cost:,.0f} 元　"
                        f"{'（現金充足）' if enough_b else f'（現金不足！現有 {cash:,.0f} 元）'}"
                        f"</span>",
                        unsafe_allow_html=True,
                    )

                    # ── 兩步確認買入 ──
                    if "batch_confirm" not in st.session_state:
                        st.session_state["batch_confirm"] = False

                    if not st.session_state["batch_confirm"]:
                        if st.button(
                            f"🛒 一次買入全部 {len(valid_orders)} 支股票",
                            key="batch_buy_go",
                            type="primary",
                            disabled=(not valid_orders or not enough_b),
                        ):
                            st.session_state["batch_confirm"] = True
                            st.rerun()
                    else:
                        confirm_txt = "、".join(
                            [f"{o['代號']}{o['名稱']}×{o['股數']}股" for o in valid_orders]
                        )
                        st.warning(f"確定一次買入以下股票？\n\n{confirm_txt}")
                        bb1, bb2 = st.columns(2)
                        with bb1:
                            if st.button("✅ 確定全部買入", key="batch_buy_yes", type="primary"):
                                st.session_state["batch_confirm"] = False
                                success_list, error_list = [], []
                                for o in valid_orders:
                                    bp_payload = {
                                        "symbol": o["代號"],
                                        "name":   o["名稱"],
                                        "shares": o["股數"],
                                    }
                                    if o["掛單價"]:
                                        bp_payload["price"] = o["掛單價"]
                                    br2 = _post("/simulation/buy", bp_payload)
                                    if br2 and br2.status_code == 200:
                                        success_list.append(o["代號"])
                                    else:
                                        err_b = br2.json().get("detail", "未知") if br2 else "連線失敗"
                                        error_list.append(f"{o['代號']}: {err_b}")
                                if success_list:
                                    st.success(f"✅ 成功買入：{', '.join(success_list)}")
                                if error_list:
                                    st.error("❌ 失敗：\n" + "\n".join(error_list))
                                _fetch_portfolio.clear()
                                _fetch_performance.clear()
                                _fetch_recommendation_warm_status.clear()
                                st.rerun()
                        with bb2:
                            if st.button("❌ 取消", key="batch_buy_no"):
                                st.session_state["batch_confirm"] = False
                                st.rerun()

        st.divider()

        # ── 一鍵換股 ─────────────────────────────────────────────────────────
        with st.expander("🔄 一鍵換股（依最新選股訊號自動換倉）", expanded=False):
            st.markdown("""
            <div style="background:#1e2130;border:1px solid #2d3348;border-radius:10px;padding:14px 18px;margin-bottom:12px">
            <b>換股邏輯：</b><br>
            &nbsp;&nbsp;📉 <b>停損賣出</b>：持倉跌幅超過停損線 → 下次換股時賣出<br>
            &nbsp;&nbsp;🚪 <b>訊號換出</b>：持倉不在最新推薦清單 → 賣出<br>
            &nbsp;&nbsp;🔒 <b>繼續持有</b>：持倉仍在推薦清單 → 不動<br>
            &nbsp;&nbsp;🟢 <b>新增買入</b>：推薦清單中尚未持有 → 用賣出所得＋現金等比例買入
            </div>
            """, unsafe_allow_html=True)

            rb_col1, rb_col2, rb_col3 = st.columns([2, 2, 2])
            with rb_col1:
                rb_strategy = st.selectbox(
                    "選股策略",
                    ["tw_hybrid", "tw_multifactor"],
                    format_func=lambda x: "混合策略 (ML + 多因子)" if x == "tw_hybrid" else "多因子策略",
                    key="rb_strategy",
                )
            with rb_col2:
                rb_top_n = st.number_input("推薦持股數", min_value=5, max_value=50, value=20, step=5, key="rb_top_n")
            with rb_col3:
                rb_stop_loss = st.number_input("停損線 (%)", min_value=5, max_value=30, value=15, step=1, key="rb_stop_loss")

            # ── 預覽按鈕 ──────────────────────────────────────────────────────
            if st.button("🔍 預覽換股計畫", key="rb_preview_btn", use_container_width=True):
                with st.spinner("計算換股計畫中..."):
                    rb_resp = _post("/simulation/rebalance", {
                        "strategy": rb_strategy,
                        "top_n": rb_top_n,
                        "stop_loss_pct": rb_stop_loss,
                        "dry_run": True,
                    })
                if rb_resp and rb_resp.status_code == 200:
                    st.session_state["rb_preview"] = rb_resp.json()
                    st.session_state["rb_confirmed"] = False
                elif rb_resp:
                    st.error(f"❌ {rb_resp.json().get('detail', '無法取得換股計畫')}")
                else:
                    st.error("❌ 無法連線到 API")

            # ── 顯示預覽結果 ───────────────────────────────────────────────────
            preview = st.session_state.get("rb_preview")
            if preview and not st.session_state.get("rb_confirmed"):
                plan_date = preview.get("date", "")
                st.markdown(f"#### 📅 換股計畫（訊號日期：{plan_date}）")

                n_sell = preview["n_sell"]
                n_buy  = preview["n_buy"]
                n_keep = preview["n_keep"]

                sm1, sm2, sm3, sm4 = st.columns(4)
                with sm1:
                    st.metric("賣出（停損）", f"{len(preview['to_sell_stop'])} 檔", delta_color="off")
                with sm2:
                    st.metric("賣出（訊號換出）", f"{len(preview['to_sell_exit'])} 檔", delta_color="off")
                with sm3:
                    st.metric("繼續持有", f"{n_keep} 檔", delta_color="off")
                with sm4:
                    st.metric("新增買入", f"{n_buy} 檔", delta_color="off")

                # 停損賣出
                if preview["to_sell_stop"]:
                    st.markdown("##### 📉 停損賣出")
                    stop_df = pd.DataFrame(preview["to_sell_stop"])
                    stop_df["損益(%)"] = stop_df["pnl_pct"].apply(lambda x: f"{x:+.1f}%")
                    stop_df["預估回收"] = stop_df["sell_proceeds"].apply(lambda x: f"{x:,.0f}")
                    st.dataframe(
                        stop_df[["symbol", "name", "shares", "avg_cost", "current_price", "損益(%)", "預估回收", "reason"]].rename(columns={
                            "symbol": "代號", "name": "名稱", "shares": "持股", "avg_cost": "均成本", "current_price": "現價", "reason": "原因"
                        }),
                        use_container_width=True, hide_index=True,
                    )

                # 訊號換出
                if preview["to_sell_exit"]:
                    st.markdown("##### 🚪 訊號換出賣出")
                    exit_df = pd.DataFrame(preview["to_sell_exit"])
                    exit_df["損益(%)"] = exit_df["pnl_pct"].apply(lambda x: f"{x:+.1f}%")
                    exit_df["預估回收"] = exit_df["sell_proceeds"].apply(lambda x: f"{x:,.0f}")
                    st.dataframe(
                        exit_df[["symbol", "name", "shares", "avg_cost", "current_price", "損益(%)", "預估回收"]].rename(columns={
                            "symbol": "代號", "name": "名稱", "shares": "持股", "avg_cost": "均成本", "current_price": "現價"
                        }),
                        use_container_width=True, hide_index=True,
                    )

                # 繼續持有
                if preview["to_keep"]:
                    st.markdown("##### 🔒 繼續持有")
                    keep_df = pd.DataFrame(preview["to_keep"])
                    keep_df["損益(%)"] = keep_df["pnl_pct"].apply(lambda x: f"{x:+.1f}%")
                    st.dataframe(
                        keep_df[["symbol", "name", "shares", "avg_cost", "current_price", "損益(%)", "score"]].rename(columns={
                            "symbol": "代號", "name": "名稱", "shares": "持股", "avg_cost": "均成本", "current_price": "現價", "score": "訊號分數"
                        }),
                        use_container_width=True, hide_index=True,
                    )

                # 新增買入
                if preview["to_buy"]:
                    st.markdown("##### 🟢 新增買入")
                    buy_df = pd.DataFrame(preview["to_buy"])
                    buy_df["預算/檔"] = f"{preview['per_stock_budget']:,.0f}"
                    st.dataframe(
                        buy_df[["symbol", "name", "current_price", "shares", "est_cost", "score"]].rename(columns={
                            "symbol": "代號", "name": "名稱", "current_price": "現價", "shares": "預估股數", "est_cost": "預估成本", "score": "訊號分數"
                        }),
                        use_container_width=True, hide_index=True,
                    )
                else:
                    st.info("✅ 沒有需要新買入的股票")

                # 資金摘要
                st.markdown(f"""
                <div style="background:#1e2130;border:1px solid #2d3348;border-radius:8px;padding:12px 16px;margin-top:8px">
                💵 現有現金 <b>{preview['cash_before']:,.0f}</b> 元　＋
                賣出所得 <b>{preview['sell_proceeds_total']:,.0f}</b> 元　＝
                可用買入資金 <b>{preview['available_for_buy']:,.0f}</b> 元
                （每檔 ≈ <b>{preview['per_stock_budget']:,.0f}</b> 元）
                </div>
                """, unsafe_allow_html=True)

                # 無任何變動
                if n_sell == 0 and n_buy == 0:
                    st.success("✅ 持倉與最新訊號完全一致，無需換股！")
                else:
                    st.warning(f"⚠️ 即將執行：賣出 {n_sell} 檔、買入 {n_buy} 檔，此操作無法復原！")
                    ec1, ec2 = st.columns(2)
                    with ec1:
                        if st.button("✅ 確認執行換股", key="rb_confirm_btn", use_container_width=True, type="primary"):
                            with st.spinner("執行換股中..."):
                                exec_resp = _post("/simulation/rebalance", {
                                    "strategy": rb_strategy,
                                    "top_n": rb_top_n,
                                    "stop_loss_pct": rb_stop_loss,
                                    "dry_run": False,
                                })
                            if exec_resp and exec_resp.status_code == 200:
                                exec_data = exec_resp.json()
                                st.success(f"🎉 {exec_data.get('summary', '換股完成！')}")
                                # 顯示執行結果
                                results = exec_data.get("results", [])
                                if results:
                                    res_df = pd.DataFrame(results)
                                    st.dataframe(
                                        res_df.rename(columns={
                                            "action": "動作", "symbol": "代號", "name": "名稱",
                                            "shares": "股數", "price": "成交價", "status": "狀態", "message": "備註"
                                        }),
                                        use_container_width=True, hide_index=True,
                                    )
                                st.session_state["rb_confirmed"] = True
                                st.session_state["rb_preview"] = None
                                _fetch_portfolio.clear()
                                _fetch_performance.clear()
                                _fetch_recommendation_warm_status.clear()
                                st.rerun()
                            elif exec_resp:
                                st.error(f"❌ {exec_resp.json().get('detail', '換股執行失敗')}")
                            else:
                                st.error("❌ 無法連線到 API")
                    with ec2:
                        if st.button("❌ 取消", key="rb_cancel_btn", use_container_width=True):
                            st.session_state["rb_preview"] = None
                            st.session_state["rb_confirmed"] = False
                            st.rerun()

        st.divider()

        # ── 持倉明細 ─────────────────────────────────────────────────────────
        st.markdown('<div class="section-title">📋 持倉明細</div>', unsafe_allow_html=True)

        if positions:
            pos_df = pd.DataFrame(positions)
            pos_df = pos_df.rename(columns={
                "symbol":        "代號",
                "name":          "名稱",
                "shares":        "持股數",
                "avg_cost":      "平均成本",
                "current_price": "現價",
                "market_value":  "市值",
                "cost_basis":    "成本合計",
                "pnl":           "損益(元)",
                "pnl_pct":       "損益(%)",
            })
            pos_df["損益(%)"] = pos_df["損益(%)"].apply(lambda x: f"{x:+.2f}%")
            pos_df["損益(元)"] = pos_df["損益(元)"].apply(lambda x: f"{x:+,.0f}")
            st.dataframe(
                pos_df[["代號", "名稱", "持股數", "平均成本", "現價", "市值", "成本合計", "損益(元)", "損益(%)"]],
                use_container_width=True,
                height=min(400, 36 * len(pos_df) + 38),
            )
        else:
            st.markdown("""
            <div style="background:#1e2130;border:1px dashed #2d3348;border-radius:12px;
                        padding:30px;text-align:center;margin-top:8px">
                <div style="font-size:40px">📭</div>
                <div style="color:#8b92a5;margin-top:8px">目前沒有持倉，從上方買入股票開始模擬</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # ── 資產走勢圖 ────────────────────────────────────────────────────────
        st.markdown('<div class="section-title">📈 資產走勢</div>', unsafe_allow_html=True)

        if len(equity_hist) >= 2:
            eq_df = pd.DataFrame(equity_hist)
            eq_df["date"] = pd.to_datetime(eq_df["date"])
            eq_df = eq_df.set_index("date")
            # 加入初始基準線
            eq_df["初始資金"] = initial_cash
            st.line_chart(
                eq_df[["equity", "初始資金"]],
                color=["#667eea", "#2d3348"],
                height=280,
            )
        else:
            st.caption("📌 資產走勢將在您有多天交易紀錄後顯示")

        st.divider()

        # ── 交易紀錄 ─────────────────────────────────────────────────────────
        st.markdown('<div class="section-title">📝 交易紀錄</div>', unsafe_allow_html=True)

        if trades:
            tr_df = pd.DataFrame(trades)
            tr_df = tr_df.rename(columns={
                "date":   "時間",
                "symbol": "代號",
                "name":   "名稱",
                "action": "動作",
                "shares": "股數",
                "price":  "成交價",
                "fee":    "手續費",
                "tax":    "交易稅",
                "amount": "成交金額",
                "total":  "實際金額",
            })
            cols_show = ["時間", "代號", "名稱", "動作", "股數", "成交價",
                         "成交金額", "手續費", "交易稅", "實際金額"]
            cols_show = [c for c in cols_show if c in tr_df.columns]
            st.dataframe(tr_df[cols_show], use_container_width=True, height=300)

            # 下載交易紀錄
            csv_trades = tr_df[cols_show].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ 下載交易紀錄 (.csv)",
                data=csv_trades,
                file_name="模擬交易紀錄.csv",
                mime="text/csv",
            )
        else:
            st.info("尚無交易紀錄")

        st.divider()

        # ── 帳戶設定 ─────────────────────────────────────────────────────────
        with st.expander("⚙️ 帳戶設定 / 重置"):
            st.markdown(f"**初始資金**：{initial_cash:,.0f} 元　|　**目前資產**：{total_equity:,.0f} 元")
            new_init_cash = st.number_input(
                "重置時的初始資金（元）",
                min_value=1_000,
                max_value=10_000_000,
                value=int(initial_cash),
                step=10_000,
                key="new_init_cash",
            )
            st.warning("⚠️ 重置後，所有持倉與交易紀錄將永久清除，無法還原！")

            if "sim_reset_confirm" not in st.session_state:
                st.session_state["sim_reset_confirm"] = False

            if not st.session_state["sim_reset_confirm"]:
                if st.button("🔄 重置帳戶", key="sim_reset_btn"):
                    st.session_state["sim_reset_confirm"] = True
                    st.rerun()
            else:
                st.error("🚨 最後確認：真的要清空所有資料並重置帳戶嗎？")
                rs1, rs2 = st.columns(2)
                with rs1:
                    if st.button("✅ 確定重置", key="sim_reset_yes", type="primary"):
                        st.session_state["sim_reset_confirm"] = False
                        rr = _post("/simulation/reset", {"initial_cash": float(new_init_cash)})
                        if rr and rr.status_code == 200:
                            st.success(rr.json().get("message", "重置成功"))
                        else:
                            st.error("❌ 重置失敗")
                        _fetch_portfolio.clear()
                        _fetch_performance.clear()
                        _fetch_recommendation_warm_status.clear()
                        st.rerun()
                with rs2:
                    if st.button("❌ 取消", key="sim_reset_no"):
                        st.session_state["sim_reset_confirm"] = False
                        st.rerun()

            st.markdown("---")
            st.markdown("#### 💾 資料備份 / 還原")
            st.caption(
                "每次買賣操作後自動備份至 `data/simulation_backup.json`（掛載自 host，"
                "重裝 Docker 也不會消失）。"
            )

            # ── 下載完整備份 ──────────────────────────────────────────────
            raw_resp = _get("/simulation/raw_state")
            if raw_resp and raw_resp.status_code == 200:
                raw_json_str = raw_resp.text
                st.download_button(
                    label="⬇️ 下載完整備份（.json）",
                    data=raw_json_str.encode("utf-8"),
                    file_name=f"simulation_backup_{date.today()}.json",
                    mime="application/json",
                    key="dl_sim_backup",
                )
            else:
                st.warning("無法取得目前狀態")

            st.markdown("---")

            # ── 從備份檔還原 ──────────────────────────────────────────────
            uploaded_backup = st.file_uploader(
                "📥 從備份檔還原",
                type=["json"],
                key="restore_upload",
                help="上傳之前下載的 simulation_backup_xxxx-xx-xx.json",
            )
            if uploaded_backup is not None:
                try:
                    restore_data = json.loads(uploaded_backup.read())
                    req_keys = ("cash", "initial_cash", "positions", "trades", "equity_history")
                    if all(k in restore_data for k in req_keys):
                        n_pos = len(restore_data["positions"])
                        n_trades = len(restore_data["trades"])
                        st.info(
                            f"📋 備份內容：現金 {restore_data['cash']:,.0f} 元　"
                            f"持倉 {n_pos} 支　交易紀錄 {n_trades} 筆"
                        )
                        if st.button("📥 確定還原此備份", key="restore_confirm_btn", type="primary"):
                            rr2 = _post("/simulation/restore", {"state": restore_data})
                            if rr2 and rr2.status_code == 200:
                                st.success("✅ 還原成功！")
                                _fetch_portfolio.clear()
                                _fetch_performance.clear()
                                _fetch_recommendation_warm_status.clear()
                                time.sleep(1)
                                st.rerun()
                            else:
                                err2 = rr2.json().get("detail", "未知") if rr2 else "連線失敗"
                                st.error(f"❌ 還原失敗：{err2}")
                    else:
                        st.error("❌ 備份檔格式不正確，缺少必要欄位")
                except Exception as e:
                    st.error(f"❌ 解析備份檔失敗：{e}")

        # ── 績效拆解（FIFO）──────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-title">📊 已結算交易績效拆解</div>', unsafe_allow_html=True)
        st.caption("依 FIFO 配對已結算買賣，含手續費與交易稅。")

        with st.spinner("載入績效資料..."):
            perf = _fetch_performance(_api_url(), _api_key())

        if perf is None:
            st.info("ℹ️ 無法取得績效資料（可能尚未有任何賣出紀錄）")
        elif perf.get("total_trades", 0) == 0:
            st.info("ℹ️ 目前尚無已結算交易")
        else:
            # ── 匯總 metrics ──
            pm1, pm2, pm3, pm4 = st.columns(4)
            with pm1:
                st.metric("📦 已結算筆數", perf["total_trades"])
            with pm2:
                wr = perf.get("win_rate", 0)
                wr_delta = f"{wr:.1f}%" if wr >= 50 else f"{wr:.1f}%"
                st.metric("🎯 勝率", f"{wr:.1f}%", delta_color="off")
            with pm3:
                pf = perf.get("profit_factor")
                st.metric("⚖️ 獲利因子", f"{pf:.2f}" if pf is not None else "∞")
            with pm4:
                total_pnl_r = perf.get("total_realized_pnl", 0)
                st.metric(
                    "💰 已實現損益",
                    f"{total_pnl_r:+,.0f} 元",
                    delta_color="normal",
                )

            pm5, pm6, pm7, pm8 = st.columns(4)
            with pm5:
                st.metric("📈 平均獲利", f"{perf.get('avg_win_pnl', 0):+,.0f} 元")
            with pm6:
                st.metric("📉 平均虧損", f"{perf.get('avg_loss_pnl', 0):+,.0f} 元")
            with pm7:
                st.metric("🏆 最大獲利", f"{perf.get('max_win_pnl', 0):+,.0f} 元")
            with pm8:
                st.metric("⏱️ 平均持有天數", f"{perf.get('avg_holding_days', 0):.1f} 天")

            # ── by_sell_reason 分群 ──
            by_reason = perf.get("by_sell_reason", {})
            if by_reason:
                st.markdown("**依賣出原因分析**")
                _reason_label = {
                    "manual_sell": "手動賣出",
                    "stop_loss": "停損",
                    "rebalance_exit": "換股移除",
                    "rebalance_rotate": "換股輪換",
                }
                reason_rows = []
                for k, v in by_reason.items():
                    reason_rows.append({
                        "原因":     _reason_label.get(k, k),
                        "筆數":     v["count"],
                        "勝率":     f"{v['win_rate']:.1f}%",
                        "總損益":   f"{v['total_pnl']:+,.0f} 元",
                    })
                st.dataframe(pd.DataFrame(reason_rows), use_container_width=True, hide_index=True)

            # ── 已結算明細 ──
            with st.expander("📋 已結算交易明細", expanded=False):
                closed = perf.get("closed_trades", [])
                if closed:
                    cdf = pd.DataFrame(closed)
                    display_cols = ["sell_date", "symbol", "name", "shares", "sell_price",
                                    "sell_proceeds", "cost_basis", "realized_pnl", "pnl_pct",
                                    "holding_days", "sell_reason"]
                    cdf = cdf[[c for c in display_cols if c in cdf.columns]]
                    cdf.columns = ["賣出日期", "代號", "名稱", "股數", "賣出價",
                                   "實收金額", "成本", "已實現損益", "損益%",
                                   "持有天數", "賣出原因"][:len(cdf.columns)]
                    st.dataframe(cdf, use_container_width=True, hide_index=True)

                    csv_perf = cdf.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "⬇️ 下載績效明細 (.csv)",
                        data=csv_perf,
                        file_name=f"績效明細_{date.today()}.csv",
                        mime="text/csv",
                        key="dl_perf_csv",
                    )


# ════════════════════════════════════════════════════════════
# TAB 4 – 自選股清單
# ════════════════════════════════════════════════════════════
elif active_page == PAGE_LABELS[3]:
    st.markdown('<div class="section-title">⭐ 自選股清單</div>', unsafe_allow_html=True)
    st.caption("追蹤感興趣的股票，可標記備註與標籤，並即時查看是否在推薦清單或模擬持倉中。")

    # ── 取得自選股清單 ────────────────────────────────────────────────────────
    with st.spinner("載入自選股..."):
        wl_data = _fetch_watchlist(_api_url(), _api_key())

    wl_items = wl_data.get("items", []) if wl_data else []

    # ── 新增自選股 ────────────────────────────────────────────────────────────
    with st.expander("➕ 新增 / 更新自選股", expanded=(len(wl_items) == 0)):
        wl_col1, wl_col2 = st.columns([1, 2])
        with wl_col1:
            new_sym  = st.text_input("股票代號", placeholder="例如：2330", key="wl_new_sym")
            new_name = st.text_input("名稱（選填）", placeholder="例如：台積電", key="wl_new_name")
        with wl_col2:
            new_note = st.text_area("備註（選填）", placeholder="投資原因、觀察重點...", key="wl_new_note", height=80)
            new_tags_str = st.text_input(
                "標籤（用逗號分隔，選填）",
                placeholder="科技, 半導體, AI",
                key="wl_new_tags",
            )

        if st.button("✅ 加入自選股", type="primary", key="wl_add_btn"):
            sym = new_sym.strip()
            if not sym:
                st.error("請輸入股票代號")
            else:
                tags_list = [t.strip() for t in new_tags_str.split(",") if t.strip()]
                add_resp = _post("/watchlist", {
                    "symbol": sym,
                    "name":   new_name.strip() or None,
                    "note":   new_note.strip() or None,
                    "tags":   tags_list,
                })
                if add_resp and add_resp.status_code == 200:
                    st.success(f"✅ 已加入 {sym}")
                    _fetch_watchlist.clear()
                    st.rerun()
                else:
                    err = add_resp.json().get("detail", "未知") if add_resp else "連線失敗"
                    st.error(f"❌ 新增失敗：{err}")

    st.markdown("---")

    # ── 自選股列表 ────────────────────────────────────────────────────────────
    if not wl_items:
        st.markdown("""
        <div style="background:#1e2130;border:1px dashed #2d3348;border-radius:12px;
                    padding:40px;text-align:center;margin-top:20px">
            <div style="font-size:48px">⭐</div>
            <div style="color:#8b92a5;font-size:16px;margin-top:12px">自選股清單為空</div>
            <div style="color:#667eea;font-size:13px;margin-top:8px">使用上方表單新增感興趣的股票</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # 篩選選項
        wl_view = st.radio(
            "顯示",
            ["全部", "已入選推薦", "已持有"],
            horizontal=True,
            key="wl_view",
        )
        if wl_view == "已入選推薦":
            show_items = [i for i in wl_items if i.get("in_latest_recommendations")]
        elif wl_view == "已持有":
            show_items = [i for i in wl_items if i.get("is_held")]
        else:
            show_items = wl_items

        st.caption(f"共 {len(wl_items)} 支自選股，顯示 {len(show_items)} 支")

        for item in show_items:
            sym  = item["symbol"]
            name = item.get("name") or ""
            note = item.get("note") or ""
            tags = item.get("tags") or []
            price_val = item.get("latest_price")
            in_rec   = item.get("in_latest_recommendations", False)
            is_held  = item.get("is_held", False)

            # 狀態 badge
            badges = ""
            if in_rec:
                badges += "<span style='background:#1e3a5f;color:#4da6ff;padding:2px 8px;border-radius:12px;font-size:11px;margin-right:4px'>📊 推薦中</span>"
            if is_held:
                badges += "<span style='background:#1e3a2f;color:#36d7b7;padding:2px 8px;border-radius:12px;font-size:11px;margin-right:4px'>💼 持倉中</span>"

            title_str = f"**{sym}**" + (f"　{name}" if name else "")
            price_str = f"　　最新收盤：{price_val:,.2f} 元" if price_val else ""

            with st.container():
                ic1, ic2 = st.columns([5, 1])
                with ic1:
                    st.markdown(
                        f"{title_str}{price_str}<br>{badges}",
                        unsafe_allow_html=True,
                    )
                    if note:
                        st.caption(f"備註：{note}")
                    if tags:
                        tag_html = " ".join(
                            f"<span style='background:#2d3348;color:#8b92a5;padding:2px 6px;"
                            f"border-radius:8px;font-size:11px'>{t}</span>"
                            for t in tags
                        )
                        st.markdown(tag_html, unsafe_allow_html=True)
                with ic2:
                    if st.button("🗑️ 移除", key=f"wl_del_{sym}"):
                        del_resp = _post.__class__  # placeholder
                        # Use httpx directly (no body needed for DELETE)
                        try:
                            _url = _api_url()
                            _key = _api_key()
                            with httpx.Client(timeout=10) as hc:
                                dr = hc.delete(f"{_url}/watchlist/{sym}", headers={"X-API-Key": _key})
                            if dr.status_code == 200:
                                st.success(f"已移除 {sym}")
                                _fetch_watchlist.clear()
                                st.rerun()
                            else:
                                st.error("移除失敗")
                        except Exception as ex:
                            st.error(f"連線失敗：{ex}")

            st.markdown("<hr style='margin:6px 0;border-color:#2d3348'>", unsafe_allow_html=True)
