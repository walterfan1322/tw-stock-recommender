"""
app/sentiment.py
================
新聞情緒分析模組。

爬取來源:
  - PTT Stock 板（大盤整體情緒，選配）
  - Yahoo Finance Taiwan RSS（個股新聞）

打分方法（優先順序，自動降級）:
  1. Ollama LLM（DGX 本地模型，透過 SSH tunnel localhost:11434）
  2. FinBERT（transformers 選裝）： P(positive) − P(negative) ∈ [−1, 1]
  3. 關鍵字詞典（無外部依賴，永遠可用）

Ollama 設定（環境變數）:
  OLLAMA_HOST    Ollama API 位址，預設 http://localhost:11434
  OLLAMA_MODEL   使用的模型，預設 qwen3:14b
  USE_OLLAMA     設為 "0" 可停用，預設啟用

情緒分數 sent_score_5d ∈ [−1, 1]:
  +1 = 極度樂觀（positive）
   0 = 中性（neutral）
  −1 = 極度悲觀（negative）

選裝依賴 (pip install 'tw-stock-recommender[sentiment]'):
  beautifulsoup4, transformers>=4.30, torch>=2.0

若未安裝依賴或 HTTP 失敗，所有函式均 graceful degradation → 回傳 0.0。
"""
from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Optional

import numpy as np
from loguru import logger
from sqlalchemy import text

from app.db import get_engine

# ── 可選依賴偵測 ──────────────────────────────────────────────────────
_BS4_AVAILABLE          = importlib.util.find_spec("bs4") is not None
_TRANSFORMERS_AVAILABLE = importlib.util.find_spec("transformers") is not None

# ── 常數 ─────────────────────────────────────────────────────────────
PTT_STOCK_URL   = "https://www.ptt.cc/bbs/Stock/index.html"
YAHOO_RSS_URL   = "https://tw.stock.yahoo.com/rss?s={symbol}"
DEFAULT_FINBERT = "ProsusAI/finbert"   # English FinBERT（Prosus AI）
_HTTP_TIMEOUT   = 8                    # seconds
_CACHE_TTL      = 3600                 # 1 hour（秒）

# ── Ollama 設定（可由環境變數覆寫）──────────────────────────────────
OLLAMA_HOST  = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:14b")
_USE_OLLAMA  = os.environ.get("USE_OLLAMA", "1") != "0"

_OLLAMA_SENTIMENT_PROMPT = """\
你是一位台灣股市分析師。請根據以下新聞標題，判斷對該股票的整體情緒。

新聞標題：
{headlines}

請只回答一個介於 -1.0 到 1.0 之間的數字（不要任何說明）：
- 1.0 表示非常正面/看漲
- 0.0 表示中性
- -1.0 表示非常負面/看跌"""

# ── 關鍵字情緒詞典（繁體中文 + 英文）────────────────────────────────
_POSITIVE_KEYWORDS: list[str] = [
    "漲", "突破", "創高", "買超", "強勢", "利多", "看好", "上攻",
    "獲利", "亮眼", "超預期", "轉機", "回購", "配息", "法說",
    "rally", "breakout", "bullish", "surge", "beat", "upgrade", "buy",
]
_NEGATIVE_KEYWORDS: list[str] = [
    "跌", "破底", "賣超", "弱勢", "利空", "看壞", "下殺", "崩",
    "虧損", "衰退", "停損", "爆量", "減資", "警示",
    "dump", "bearish", "selloff", "downgrade", "miss", "warning", "sell",
]

# ── Process-level 快取（key: "{symbol}:{date}" → (score, expire_monotonic)）
_sentiment_cache: dict[str, tuple[float, float]] = {}
_cache_lock = threading.Lock()

# FinBERT pipeline（lazy init，避免啟動時占用記憶體）
_finbert_pipeline: Optional[object] = None
_finbert_lock = threading.Lock()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Ollama LLM 打分（透過 DGX SSH tunnel）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _ollama_available() -> bool:
    """檢查 Ollama API 是否可連線。"""
    if not _USE_OLLAMA:
        return False
    try:
        import httpx
        r = httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def score_texts_ollama(
    texts: list[str],
    model: str = OLLAMA_MODEL,
    timeout: int = 60,
) -> float:
    """
    以 Ollama LLM 計算情緒分數 ∈ [−1, 1]。

    每批最多 20 則標題送給 LLM，請它回傳單一數字。
    失敗時拋出 Exception（由 score_texts 捕捉並降級）。
    """
    if not texts:
        return 0.0
    import httpx
    headlines = "\n".join(f"- {t}" for t in texts[:20])
    prompt = _OLLAMA_SENTIMENT_PROMPT.format(headlines=headlines)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0},
    }
    resp = httpx.post(
        f"{OLLAMA_HOST}/api/chat",
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["message"]["content"].strip()
    # 從回應中提取數字（防止 LLM 多說廢話）
    import re
    match = re.search(r"-?\d+(?:\.\d+)?", content)
    if not match:
        raise ValueError(f"Ollama 回傳非數字: {content!r}")
    score = float(match.group())
    return float(np.clip(score, -1.0, 1.0))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 關鍵字打分
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def score_texts_keyword(texts: list[str]) -> float:
    """
    以正/負關鍵字計算情緒分數 ∈ [−1, 1]。

    回傳值 = (pos_count − neg_count) / (pos_count + neg_count)；
    無任何關鍵字命中 → 0.0（中性）。
    """
    if not texts:
        return 0.0
    pos = neg = 0
    for t in texts:
        tl = t.lower()
        pos += sum(1 for kw in _POSITIVE_KEYWORDS if kw in tl)
        neg += sum(1 for kw in _NEGATIVE_KEYWORDS if kw in tl)
    total = pos + neg
    return 0.0 if total == 0 else float(pos - neg) / total


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FinBERT 打分（需 transformers + torch）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _get_finbert_pipeline(model_name: str = DEFAULT_FINBERT) -> object:
    """Lazy-load FinBERT pipeline（執行緒安全，只初始化一次）。"""
    global _finbert_pipeline
    with _finbert_lock:
        if _finbert_pipeline is None:
            from transformers import pipeline as hf_pipeline
            logger.info("載入 FinBERT 模型：{}", model_name)
            _finbert_pipeline = hf_pipeline(
                "text-classification",
                model=model_name,
                top_k=None,      # 回傳所有 label 分數
                truncation=True,
                max_length=512,
            )
    return _finbert_pipeline


def score_texts_finbert(
    texts: list[str],
    model_name: str = DEFAULT_FINBERT,
    batch_size: int = 32,
) -> float:
    """
    以 FinBERT 計算平均情緒分數 ∈ [−1, 1]。

    回傳值 = mean( P(positive) − P(negative) ) across texts。
    """
    if not texts:
        return 0.0
    pipe = _get_finbert_pipeline(model_name)
    scores: list[float] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        results = pipe(batch)
        for item in results:
            # top_k=None → item 為 list[dict]；top_k=1 → item 為 dict
            if isinstance(item, dict):
                item = [item]
            label_scores = {d["label"].lower(): d["score"] for d in item}
            pos = label_scores.get("positive", 0.0)
            neg = label_scores.get("negative", 0.0)
            scores.append(pos - neg)
    return float(np.mean(scores)) if scores else 0.0


def score_texts(texts: list[str], use_finbert: bool = True) -> float:
    """
    情緒打分分發器（優先順序：Ollama LLM → FinBERT → 關鍵字）。

    任何例外都 graceful degradation，自動退回下一層。
    """
    if not texts:
        return 0.0
    # 1. Ollama LLM（DGX）
    if _USE_OLLAMA:
        try:
            score = score_texts_ollama(texts)
            logger.debug("Ollama 情緒分數: {:.3f} (model={})", score, OLLAMA_MODEL)
            return score
        except Exception as exc:
            logger.debug("Ollama 打分失敗，退回 FinBERT/關鍵字: {}", exc)
    # 2. FinBERT
    try:
        if use_finbert and _TRANSFORMERS_AVAILABLE:
            return score_texts_finbert(texts)
    except Exception as exc:
        logger.debug("FinBERT 打分失敗: {}", exc)
    # 3. 關鍵字（永遠可用）
    return score_texts_keyword(texts)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PTT Stock 板爬蟲
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _parse_ptt_html(html: str) -> tuple[list[str], Optional[str]]:
    """
    解析 PTT Stock 板 HTML，回傳 (文章標題清單, 上頁 URL | None)。

    需要 beautifulsoup4；未安裝時回傳 ([], None)。
    此函式與 HTTP 層解耦，方便單元測試。
    """
    if not _BS4_AVAILABLE:
        return [], None
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    titles = [
        a.get_text(strip=True)
        for a in soup.select("div.r-ent div.title a")
        if a.get_text(strip=True)
    ]
    next_url: Optional[str] = None
    for a in soup.select("a.btn.wide"):
        if "上頁" in a.get_text():
            href = a.get("href", "")
            if href:
                next_url = "https://www.ptt.cc" + href
            break
    return titles, next_url


def fetch_ptt_titles(pages: int = 3, timeout: int = _HTTP_TIMEOUT) -> list[str]:
    """
    爬取 PTT Stock 板最新 N 頁的文章標題。

    需要 beautifulsoup4；未安裝或 HTTP 失敗 → 回傳空清單。
    使用 httpx（已在主要依賴中）。
    """
    if not _BS4_AVAILABLE:
        return []
    try:
        import httpx
        titles: list[str] = []
        url: Optional[str] = PTT_STOCK_URL
        with httpx.Client(cookies={"over18": "1"}, timeout=timeout) as client:
            for _ in range(pages):
                if url is None:
                    break
                resp = client.get(url)
                resp.raise_for_status()
                page_titles, next_url = _parse_ptt_html(resp.text)
                titles.extend(page_titles)
                url = next_url
        return titles
    except Exception as exc:
        logger.debug("PTT 爬蟲失敗: {}", exc)
        return []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Yahoo Finance Taiwan RSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fetch_yahoo_news_titles(
    symbol: str,
    max_items: int = 20,
    timeout: int = _HTTP_TIMEOUT,
) -> list[str]:
    """
    從 Yahoo Finance Taiwan RSS 取得個股新聞標題。

    HTTP 失敗或 XML 解析失敗 → 回傳空清單（graceful degradation）。
    """
    try:
        import httpx
        url  = YAHOO_RSS_URL.format(symbol=symbol)
        resp = httpx.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (compatible; tw-stock-bot/1.0)"},
        )
        resp.raise_for_status()
        root   = ET.fromstring(resp.content)
        titles = []
        for item in root.iter("item"):
            el = item.find("title")
            if el is not None and el.text:
                titles.append(el.text.strip())
            if len(titles) >= max_items:
                break
        return titles
    except Exception as exc:
        logger.debug("Yahoo RSS ({}) 爬蟲失敗: {}", symbol, exc)
        return []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Process-level 快取輔助
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _cache_key(symbol: str, trade_date: str) -> str:
    return f"{symbol}:{trade_date}"


def _get_cached(key: str) -> Optional[float]:
    with _cache_lock:
        entry = _sentiment_cache.get(key)
        if entry is not None and time.monotonic() < entry[1]:
            return entry[0]
    return None


def _set_cache(key: str, score: float) -> None:
    with _cache_lock:
        _sentiment_cache[key] = (score, time.monotonic() + _CACHE_TTL)


def _compute_symbol_sentiment(
    symbol: str,
    trade_date: str,
    use_finbert: bool = True,
) -> float:
    """計算單一股票的情緒分數（帶 TTL 快取）。"""
    key    = _cache_key(symbol, trade_date)
    cached = _get_cached(key)
    if cached is not None:
        return cached
    titles = fetch_yahoo_news_titles(symbol)
    score  = score_texts(titles, use_finbert=use_finbert)
    _set_cache(key, score)
    return score


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 對外主介面
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_sentiment_features(
    symbols: list[str],
    trade_date: str,
    days_back: int = 5,
    use_finbert: bool = True,
    ptt_pages: int = 0,
) -> "pd.DataFrame":
    """
    為多支股票建立情緒特徵 DataFrame。

    情緒分數計算方式：
      個股分數 = score_texts(Yahoo RSS 標題)
      大盤分數 = score_texts(PTT Stock 標題)  [ptt_pages > 0 時才爬取]
      blended  = clip(個股 × 0.7 + 大盤 × 0.3, −1, 1)

    Args:
        symbols:     股票代碼清單
        trade_date:  目標日期（YYYY-MM-DD），用作快取 key
        days_back:   保留欄位，供未來擴充（目前 RSS 不支援歷史）
        use_finbert: 是否嘗試使用 FinBERT（需 transformers+torch 選裝）
        ptt_pages:   爬取 PTT 的頁數（0 = 不爬 PTT）

    Returns:
        DataFrame，欄位：[symbol, trade_date, sent_score_5d]
        sent_score_5d ∈ [−1, 1]
    """
    import pandas as pd

    # PTT 大盤情緒（可選）
    ptt_bias = 0.0
    if ptt_pages > 0:
        ptt_titles = fetch_ptt_titles(pages=ptt_pages)
        ptt_bias   = score_texts(ptt_titles, use_finbert=use_finbert) * 0.3

    records = []
    for sym in symbols:
        stock_score = _compute_symbol_sentiment(sym, trade_date, use_finbert)
        blended     = float(np.clip(stock_score * 0.7 + ptt_bias, -1.0, 1.0))
        records.append({
            "symbol":        sym,
            "trade_date":    trade_date,
            "sent_score_5d": blended,
        })

    if not records:
        return pd.DataFrame(columns=["symbol", "trade_date", "sent_score_5d"])
    return pd.DataFrame(records)


def clear_sentiment_cache() -> None:
    """清除情緒快取（測試 / 手動刷新用）。"""
    with _cache_lock:
        _sentiment_cache.clear()


def ensure_sentiment_tables(engine=None) -> None:
    engine = engine or get_engine()
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS daily_sentiment_features (
                trade_date DATE NOT NULL,
                symbol TEXT NOT NULL,
                sent_score_5d DOUBLE PRECISION NOT NULL,
                source_count INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (trade_date, symbol)
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS market_sentiment_daily (
                trade_date DATE PRIMARY KEY,
                market_sent_score DOUBLE PRECISION NOT NULL,
                article_count INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))


def get_latest_sentiment_date(engine=None):
    engine = engine or get_engine()
    ensure_sentiment_tables(engine)
    with engine.begin() as conn:
        return conn.execute(text("SELECT MAX(trade_date) FROM daily_sentiment_features")).scalar()


def _compute_market_sentiment(
    use_finbert: bool = False,
    ptt_pages: int = 1,
) -> tuple[float, int]:
    titles = fetch_ptt_titles(pages=ptt_pages) if ptt_pages > 0 else []
    return score_texts(titles, use_finbert=use_finbert), len(titles)


def materialize_sentiment_features(
    start_date: str,
    end_date: str,
    symbol_limit: int = 300,
    use_finbert: bool = False,
    ptt_pages: int = 1,
    engine=None,
) -> dict:
    engine = engine or get_engine()
    ensure_sentiment_tables(engine)
    with engine.begin() as conn:
        rows = conn.execute(
            text("""
                SELECT trade_date, symbol
                FROM (
                    SELECT
                        trade_date,
                        symbol,
                        turnover,
                        ROW_NUMBER() OVER (
                            PARTITION BY trade_date
                            ORDER BY turnover DESC, symbol
                        ) AS rn
                    FROM eod_prices
                    WHERE trade_date BETWEEN :start_date AND :end_date
                ) ranked
                WHERE rn <= :symbol_limit
                ORDER BY trade_date, symbol
            """),
            {
                "start_date": start_date,
                "end_date": end_date,
                "symbol_limit": symbol_limit,
            },
        ).mappings().all()

    if not rows:
        return {"status": "ok", "dates_materialized": 0, "symbols_materialized": 0}

    by_date: dict[str, list[str]] = {}
    for row in rows:
        trade_date = str(row["trade_date"])
        by_date.setdefault(trade_date, []).append(str(row["symbol"]))

    total_symbols = 0
    with engine.begin() as conn:
        for trade_date, symbols in by_date.items():
            market_score, article_count = _compute_market_sentiment(
                use_finbert=use_finbert,
                ptt_pages=ptt_pages,
            )
            df = build_sentiment_features(
                symbols,
                trade_date,
                use_finbert=use_finbert,
                ptt_pages=0,
            )
            total_symbols += len(df)
            conn.execute(
                text("DELETE FROM daily_sentiment_features WHERE trade_date = :trade_date"),
                {"trade_date": trade_date},
            )
            conn.execute(
                text("DELETE FROM market_sentiment_daily WHERE trade_date = :trade_date"),
                {"trade_date": trade_date},
            )
            if not df.empty:
                conn.execute(
                    text("""
                        INSERT INTO daily_sentiment_features (
                            trade_date, symbol, sent_score_5d, source_count, updated_at
                        )
                        VALUES (
                            :trade_date, :symbol, :sent_score_5d, :source_count, CURRENT_TIMESTAMP
                        )
                    """),
                    [
                        {
                            "trade_date": trade_date,
                            "symbol": str(item["symbol"]),
                            "sent_score_5d": float(item["sent_score_5d"]),
                            "source_count": 1,
                        }
                        for item in df.to_dict(orient="records")
                    ],
                )
            conn.execute(
                text("""
                    INSERT INTO market_sentiment_daily (
                        trade_date, market_sent_score, article_count, updated_at
                    )
                    VALUES (
                        :trade_date, :market_sent_score, :article_count, CURRENT_TIMESTAMP
                    )
                """),
                {
                    "trade_date": trade_date,
                    "market_sent_score": float(market_score),
                    "article_count": int(article_count),
                },
            )

    return {
        "status": "ok",
        "dates_materialized": len(by_date),
        "symbols_materialized": total_symbols,
        "symbol_limit": symbol_limit,
        "updated_at": datetime.utcnow().isoformat(),
    }
