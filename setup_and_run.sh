#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "=== TW Stock Recommender 設定與啟動 ==="
echo ""

# ── 1. 建立 .env 檔案 ──
if [ ! -f .env ]; then
    if [ -f .env.example ]; then
        cp .env.example .env
    else
        touch .env
    fi
    # 確保有 API_KEY
    if ! grep -q "^API_KEY=" .env 2>/dev/null; then
        echo "API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" >> .env
    fi
    echo "[OK] 已建立 .env 檔案"
else
    echo "[OK] .env 已存在，跳過"
fi

# ── 2. 檢查 Docker ──
if ! command -v docker &>/dev/null; then
    echo "[ERROR] 請先安裝 Docker Desktop"
    exit 1
fi
if ! docker info &>/dev/null 2>&1; then
    echo "[ERROR] Docker 未啟動，請先開啟 Docker Desktop"
    exit 1
fi
echo "[OK] Docker 已就緒"

# ── 3. 檢查資料是否已下載 ──
TWSE_DIR="$PROJECT_DIR/data/ingest/twse"
INDEX_DIR="$PROJECT_DIR/data/ingest/index/taiex"

if [ ! -d "$TWSE_DIR" ] || [ -z "$(ls -A "$TWSE_DIR" 2>/dev/null)" ]; then
    echo ""
    echo "=========================================="
    echo "  [注意] 尚未下載台股資料！"
    echo "  請先執行以下指令抓取資料："
    echo ""
    echo "    pip install requests"
    echo "    python data_fetcher.py --start 2024-01-01 --end 2026-02-14"
    echo ""
    echo "  抓取約需數小時（免費 API 有頻率限制）"
    echo "  可分段執行，支援斷點續傳："
    echo "    python data_fetcher.py --only prices --start 2024-01-01 --end 2026-02-14"
    echo "    python data_fetcher.py --only index --start 2024-01-01 --end 2026-02-14"
    echo "    python data_fetcher.py --only fundamentals --start 2024-01-01 --end 2026-02-14"
    echo "=========================================="
    echo ""
    read -p "資料已下載完成了嗎？(y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "請先下載資料後再執行此腳本"
        exit 0
    fi
fi

# ── 4. 啟動 Docker 服務 ──
echo ""
echo "[啟動] docker compose up --build ..."
if [ -z "${API_KEY}" ]; then
    export API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
fi
docker compose up --build -d

echo "[等待] 等待服務啟動 ..."
sleep 10

# ── 5. 執行資料庫 migration ──
echo ""
echo "[Migration] alembic upgrade head ..."
docker compose exec api alembic upgrade head

# ── 6. 匯入資料 ──
echo ""
echo "[匯入] 開始匯入行情資料 ..."

# 匯入 TWSE 行情
if [ -d "$TWSE_DIR" ]; then
    for csv_file in "$TWSE_DIR"/*.csv; do
        trade_date=$(basename "$csv_file" .csv)
        echo "  匯入 TWSE $trade_date ..."
        docker compose exec api python -m app.cli ingest --date "$trade_date" --source twse || true
    done
fi

# 匯入 TPEX 行情
TPEX_DIR="$PROJECT_DIR/data/ingest/tpex"
if [ -d "$TPEX_DIR" ]; then
    for csv_file in "$TPEX_DIR"/*.csv; do
        trade_date=$(basename "$csv_file" .csv)
        echo "  匯入 TPEX $trade_date ..."
        docker compose exec api python -m app.cli ingest --date "$trade_date" --source tpex || true
    done
fi

# 匯入 TAIEX 指數
if [ -d "$INDEX_DIR" ]; then
    for csv_file in "$INDEX_DIR"/*.csv; do
        trade_date=$(basename "$csv_file" .csv)
        echo "  匯入 TAIEX $trade_date ..."
        docker compose exec api python -m app.cli ingest-index --date "$trade_date" --index TAIEX || true
    done
fi

echo ""
echo "[OK] 資料匯入完成"

# ── 7. 建立特徵 ──
echo ""
echo "[特徵] 建立特徵資料 ..."
docker compose exec api python -m app.cli build-features --start 2024-01-01 --end 2026-02-14

# ── 8. 產生推薦 ──
echo ""
echo "[推薦] 產生最新推薦 ..."
# 找最新的交易日
LATEST_DATE=$(ls "$TWSE_DIR"/*.csv 2>/dev/null | sort | tail -1 | xargs basename 2>/dev/null | sed 's/.csv//')
if [ -n "$LATEST_DATE" ]; then
    docker compose exec api python -m app.cli recommend --date "$LATEST_DATE" --strategy tw_multifactor --top 20
    echo "[OK] 推薦已產生"
else
    echo "[WARN] 找不到行情資料，跳過推薦"
fi

# ── 完成 ──
echo ""
echo "=========================================="
echo "  啟動完成！"
echo ""
echo "  API:       http://localhost:8000/health"
echo "  Dashboard: http://localhost:8501"
echo "  API Key:   $API_KEY"
echo "=========================================="
