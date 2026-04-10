# TW Stock Recommender

台股 EOD（收盤後）推薦系統，結合多因子分析與可選的機器學習模型，提供選股推薦、回測與報表功能。

---

## 前置需求

- **Docker Desktop**（已安裝並啟動）
- **Python 3.11+**（用於資料抓取腳本）
- **pip install requests**（資料抓取腳本用的套件）

---

## 第一步：抓取台股歷史資料

程式需要台股歷史行情、加權指數、基本面三種資料。使用 `data_fetcher.py` 自動從 FinMind API 下載。

```bash
# 安裝依賴
pip install requests

# 一次抓取全部（行情 + 指數 + 基本面），約需 6-10 小時
python data_fetcher.py --start 2024-01-01 --end 2026-02-14

# 或分開執行（支援斷點續傳，中斷後重跑會自動跳過已完成的部分）
python data_fetcher.py --only prices --start 2024-01-01 --end 2026-02-14
python data_fetcher.py --only index --start 2024-01-01 --end 2026-02-14
python data_fetcher.py --only fundamentals --start 2024-01-01 --end 2026-02-14
```

> **提示**：免費 API 限制 300 次/小時。如果有 FinMind token 可以加 `--token YOUR_TOKEN` 提升到 600 次/小時。
>
> **背景執行**（關掉終端機也不會中斷）：
> ```bash
> nohup python3 -u data_fetcher.py --start 2024-01-01 --end 2026-02-14 > data_fetch_all.log 2>&1 &
> tail -f data_fetch_all.log  # 查看進度
> ```

抓取完成後，資料會存在以下目錄：
```
data/ingest/twse/2024-01-02.csv      # 上市股票每日行情
data/ingest/tpex/2024-01-02.csv      # 上櫃股票每日行情
data/ingest/index/taiex/2024-01-02.csv  # TAIEX 加權指數
data/ingest/fundamentals.csv         # 基本面（ROE, EPS, 營收年增率）
```

---

## 第二步：啟動服務

### 方法 A：一鍵啟動（推薦）

```bash
./setup_and_run.sh
```

這個腳本會自動：
1. 建立 `.env` 檔案（設定 API_KEY）
2. `docker compose up --build` 啟動 PostgreSQL + API + Dashboard
3. 執行資料庫 migration
4. 匯入所有行情/指數資料到資料庫
5. 建立特徵（feature engineering）
6. 產生推薦結果

### 方法 B：手動一步一步執行

```bash
# 1. 設定環境變數
export API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"

# 2. 啟動 Docker 服務
docker compose up --build -d

# 3. 等待服務啟動
sleep 10

# 4. 執行資料庫 migration
docker compose exec api alembic upgrade head

# 5. 匯入行情資料（對每個交易日執行）
docker compose exec api python -m app.cli ingest --date 2024-01-02 --source twse
docker compose exec api python -m app.cli ingest --date 2024-01-02 --source tpex

# 6. 匯入指數
docker compose exec api python -m app.cli ingest-index --date 2024-01-02 --index TAIEX

# 7. 建立特徵
docker compose exec api python -m app.cli build-features --start 2024-01-01 --end 2026-02-14

# 8. 產生推薦
docker compose exec api python -m app.cli recommend --date 2026-02-14 --strategy tw_multifactor --top 20
```

---

## 第三步：使用系統

### 網頁 Dashboard（Streamlit）

開啟瀏覽器到 **http://localhost:8501**

功能：
- 查看最新推薦股票列表
- 選擇策略（`tw_multifactor` 或 `tw_hybrid`）
- 設定推薦檔數（Top N）
- 查看個股因子分解（Momentum, Quality, Growth, Risk）
- 執行回測 & 查看績效指標與權益曲線

### REST API

API 文件：**http://localhost:8000/docs**（Swagger UI）

所有非 health 端點都需要 API Key，放在 Header：
```
X-API-Key: <YOUR_API_KEY>
```

| 端點 | 方法 | 說明 |
|------|------|------|
| `/health` | GET | 健康檢查（不需 API Key） |
| `/recommendations/latest` | GET | 取得最新推薦 |
| `/recommendations/{date}` | GET | 取得指定日期推薦 |
| `/backtests` | POST | 執行回測 |
| `/backtests/{id}` | GET | 查詢回測結果 |
| `/reports/{date}` | GET | 產生投資人報告 |

**範例：**
```bash
# 健康檢查
curl http://localhost:8000/health

# 取得最新推薦（前 10 檔）
curl -H "X-API-Key: <YOUR_API_KEY>" \
  "http://localhost:8000/recommendations/latest?strategy=tw_multifactor&top=10"

# 執行回測
curl -X POST -H "X-API-Key: <YOUR_API_KEY>" -H "Content-Type: application/json" \
  -d '{"start":"2024-06-01","end":"2025-06-01","strategy":"tw_multifactor","top":20}' \
  http://localhost:8000/backtests
```

### CLI 工具

在 API container 裡面可以直接使用 CLI：

```bash
# 進入 container
docker compose exec api bash

# 產生推薦
python -m app.cli recommend --date 2026-02-14 --strategy tw_multifactor --top 20

# 執行回測
python -m app.cli backtest --start 2024-06-01 --end 2025-06-01 --strategy tw_multifactor --top 20

# 產生投資人報告（Markdown + JSON）
python -m app.cli report --date 2026-02-14 --strategy tw_multifactor

# 訓練混合 ML 模型（可選）
python -m app.cli train-hybrid --start 2024-01-01 --end 2025-12-31 --horizon 20 --train 252 --test 63 --step 63

# 策略比較
python -m app.cli backtest-compare --start 2024-06-01 --end 2025-06-01 --strategies tw_multifactor,tw_hybrid
```

---

## 策略說明

### tw_multifactor（多因子策略）
根據四個因子對股票評分排名：
| 因子 | 權重 | 說明 |
|------|------|------|
| Momentum | 45% | 120 日報酬率 |
| Quality | 25% | ROE（股東權益報酬率） |
| Growth | 20% | 營收年增率 |
| Risk | -10% | 20 日波動率（負權重 = 偏好低波動） |

另外會根據大盤 regime（TAIEX vs 200 日均線）調整曝險。

### tw_hybrid（混合策略，可選）
在多因子基礎上加入 Ridge 迴歸 ML 模型：
- factor_score 權重 70% + ml_score 權重 30%
- 需先執行 `train-hybrid` 訓練模型
- 如果沒有訓練過，會自動退回純多因子

---

## 常用指令

```bash
# 查看服務狀態
docker compose ps

# 查看 API log
docker compose logs -f api

# 停止服務
docker compose down

# 停止服務並清除資料庫
docker compose down -v

# 重新啟動
docker compose up -d
```

---

## 本地開發快速上手

```bash
# 建立虛擬環境並安裝依賴
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # 或 pip install -e .

# 執行測試（不需要 DB / Docker）
python -m pytest

# 帶覆蓋率
python -m pytest --tb=short -q
```

> **注意**：需要 Python 3.11+。測試預設使用 SQLite in-memory，不需啟動 PostgreSQL。

---

## 專案結構

```
tw-stock-recommender/
├── app/                    # 核心程式碼
│   ├── api.py             # FastAPI REST 端點
│   ├── strategy.py        # 多因子排名策略
│   ├── hybrid_strategy.py # 混合 ML 策略
│   ├── backtest.py        # 回測引擎
│   ├── features.py        # 特徵工程
│   ├── ingest.py          # 資料匯入
│   ├── report.py          # 報表產生
│   └── cli.py             # 命令列工具
├── data_fetcher.py        # 台股資料抓取腳本
├── setup_and_run.sh       # 一鍵設定與啟動
├── streamlit_app.py       # 網頁 Dashboard
├── docker-compose.yml     # Docker 服務編排
├── config/config.yaml     # 設定檔
└── tests/                 # 測試
```
