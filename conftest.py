"""
根目錄 conftest.py — 所有測試的共用 fixture。

確保：
1. 每個測試 session 開始時都使用 SQLite in-memory 設定。
2. config / db 快取在每個測試後都被清除，避免狀態洩漏。
"""

import pytest

import app.config as config_module
import app.db as db_module
from app.config import Settings

_SQLITE_SETTINGS = Settings(
    app_name="test",
    env="test",
    database_url="sqlite:///:memory:",
    feature_cache_dir="/tmp/feature_cache_test",
    api_key="test-secret",
)


@pytest.fixture(autouse=True)
def _isolate_config_and_db():
    """每個測試前後重置 config 與 db 快取，注入 SQLite 設定。"""
    config_module._settings = _SQLITE_SETTINGS
    db_module.reset_engine()
    yield
    db_module.reset_engine()
    config_module.reset_settings_for_tests()
