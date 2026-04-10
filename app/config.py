"""
設定載入。

公開介面
--------
load_settings(path)          從 YAML 檔案（含環境變數覆寫）建立 Settings 並快取。
get_settings(path)           回傳已快取的 Settings；若尚未載入則先 load_settings()。
reset_settings_for_tests()   清除快取，讓下一次 get_settings() 重新載入（僅供測試用）。
"""

import os
from pathlib import Path

import yaml
from pydantic import BaseModel


class Settings(BaseModel):
    app_name: str
    env: str
    database_url: str
    feature_cache_dir: str
    api_key: str | None = None
    dagster_enabled: bool = False
    dagster_url: str = "http://localhost:3000/graphql"
    feature_store_repo_path: str = "feast_repo"
    feature_store_name: str = "tw_stock"


_settings: Settings | None = None


def load_settings(path: str | Path = "config/config.yaml") -> Settings:
    """從 YAML 檔案讀取設定，允許環境變數覆寫指定欄位，並更新快取。"""
    global _settings
    with open(path, encoding="utf-8") as f:
        data: dict = yaml.safe_load(f) or {}

    env_overrides = {
        "database_url": "DATABASE_URL",
        "feature_cache_dir": "FEATURE_CACHE_DIR",
        "api_key": "API_KEY",
        "dagster_url": "DAGSTER_URL",
        "feature_store_repo_path": "FEATURE_STORE_REPO_PATH",
        "feature_store_name": "FEATURE_STORE_NAME",
    }
    for field, env_var in env_overrides.items():
        val = os.environ.get(env_var)
        if val is not None:
            data[field] = val

    dagster_enabled = os.environ.get("DAGSTER_ENABLED")
    if dagster_enabled is not None:
        data["dagster_enabled"] = dagster_enabled.strip().lower() in {"1", "true", "yes", "on"}

    _settings = Settings(**data)
    return _settings


def get_settings(path: str | Path = "config/config.yaml") -> Settings:
    """回傳快取的 Settings；若尚未載入則呼叫 load_settings()。"""
    global _settings
    if _settings is None:
        load_settings(path)
    return _settings  # type: ignore[return-value]


def reset_settings_for_tests() -> None:
    """清除設定快取，讓測試可以注入自訂設定。"""
    global _settings
    _settings = None
