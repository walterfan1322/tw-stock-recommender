"""
資料庫引擎與 Session 工廠。

設計原則
--------
- engine 以 lazy 方式建立（第一次呼叫 get_engine() 時才初始化）。
- 設定變更後可呼叫 reset_engine() 強制重建 engine，供測試或動態切換 DB 使用。
- import 此模組不會觸發任何資料庫連線。
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """
    回傳（並於首次呼叫時建立）SQLAlchemy Engine。

    SQLite 使用 StaticPool + check_same_thread=False，
    使單一 in-memory DB 可跨執行緒共享（供 FastAPI TestClient 測試使用）。
    """
    global _engine
    if _engine is None:
        settings = get_settings()
        url = settings.database_url
        if url.startswith("sqlite"):
            from sqlalchemy.pool import StaticPool
            _engine = create_engine(
                url,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        else:
            _engine = create_engine(url, pool_pre_ping=True)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """回傳（並於首次呼叫時建立）SessionLocal factory。"""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=get_engine()
        )
    return _SessionLocal


def get_session() -> Session:
    """建立並回傳新的 DB Session。呼叫端負責關閉。"""
    return get_session_factory()()


def reset_engine() -> None:
    """
    清除 engine 與 session factory 快取。
    下次呼叫 get_engine() 時會依當前設定重新建立。
    主要供測試或設定變更後使用。
    """
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
