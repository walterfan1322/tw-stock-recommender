from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from app.config import get_settings

_REPOSITORY_NAME = "__repository__"
_REPOSITORY_LOCATION = "dagster_defs.py"
_TRACKER_FILENAME = "orchestrator_tracker.json"
_RUNNING_STATUSES = {"QUEUED", "NOT_STARTED", "STARTING", "STARTED", "CANCELING"}
_DONE_STATUSES = {"SUCCESS", "FAILURE", "CANCELED", "CANCELLED"}


def _tracker_path() -> Path:
    for base in (Path("/app/data/dagster"), Path("data/dagster")):
        if base.exists():
            base.mkdir(parents=True, exist_ok=True)
            return base / _TRACKER_FILENAME
    base = Path("data/dagster")
    base.mkdir(parents=True, exist_ok=True)
    return base / _TRACKER_FILENAME


def _read_tracker() -> dict[str, Any]:
    path = _tracker_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Dagster tracker 讀取失敗，忽略舊資料")
        return {}


def _write_tracker(data: dict[str, Any]) -> None:
    path = _tracker_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _graph_ql(query: str, variables: dict[str, Any] | None = None, timeout: float = 8.0) -> dict[str, Any]:
    settings = get_settings()
    payload: dict[str, Any] = {"query": query}
    if variables:
        payload["variables"] = variables

    with httpx.Client(timeout=timeout) as client:
        response = client.post(settings.dagster_url, json=payload)
        response.raise_for_status()
        body = response.json()

    if body.get("errors"):
        raise RuntimeError(body["errors"][0].get("message", "dagster_graphql_error"))

    return body.get("data") or {}


def dagster_is_enabled() -> bool:
    return bool(get_settings().dagster_enabled)


def dagster_is_available() -> bool:
    if not dagster_is_enabled():
        return False
    try:
        data = _graph_ql("{ version }", timeout=4.0)
        return bool(data.get("version"))
    except Exception as exc:
        logger.info("Dagster 尚不可用，將使用 fallback: {}", exc)
        return False


def launch_job(job_name: str, tracker_key: str, tags: dict[str, str] | None = None) -> dict[str, Any]:
    launch_mutation = """
    mutation Launch($params: ExecutionParams!) {
      launchPipelineExecution(executionParams: $params) {
        __typename
        ... on LaunchRunSuccess {
          run { runId status pipelineName }
        }
        ... on PythonError { message }
        ... on PresetNotFoundError { message }
        ... on PipelineNotFoundError { message }
        ... on InvalidSubsetError { message }
        ... on RunConfigValidationInvalid {
          errors { message }
        }
      }
    }
    """
    variables = {
        "params": {
            "selector": {
                "repositoryLocationName": _REPOSITORY_LOCATION,
                "repositoryName": _REPOSITORY_NAME,
                "jobName": job_name,
            },
            "runConfigData": {},
            "executionMetadata": {
                "tags": [
                    {"key": "trigger", "value": "api"},
                    {"key": "tracker_key", "value": tracker_key},
                    *[
                        {"key": str(key), "value": str(value)}
                        for key, value in (tags or {}).items()
                    ],
                ]
            },
        }
    }
    data = _graph_ql(launch_mutation, variables)
    payload = data.get("launchPipelineExecution") or {}
    typename = payload.get("__typename")
    if typename != "LaunchRunSuccess":
        if typename == "RunConfigValidationInvalid":
            messages = [err.get("message", "") for err in payload.get("errors", [])]
            raise RuntimeError("; ".join(m for m in messages if m) or "dagster_run_config_invalid")
        raise RuntimeError(payload.get("message") or f"dagster_launch_failed:{typename}")

    run = payload["run"]
    tracker = _read_tracker()
    tracker[tracker_key] = {
        "job_name": job_name,
        "run_id": run["runId"],
        "launched_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_tracker(tracker)
    return run


def get_tracked_run(tracker_key: str) -> dict[str, Any] | None:
    tracker = _read_tracker()
    entry = tracker.get(tracker_key)
    if not isinstance(entry, dict):
        return None
    return entry


def get_run_status(run_id: str) -> dict[str, Any]:
    query = """
    query Run($runId: ID!) {
      runOrError(runId: $runId) {
        __typename
        ... on Run {
          runId
          status
          pipelineName
          startTime
          endTime
        }
        ... on RunNotFoundError {
          runId
        }
        ... on PythonError {
          message
        }
      }
    }
    """
    data = _graph_ql(query, {"runId": run_id})
    payload = data.get("runOrError") or {}
    typename = payload.get("__typename")
    if typename == "Run":
        return payload
    if typename == "RunNotFoundError":
        raise RuntimeError(f"dagster_run_not_found:{run_id}")
    raise RuntimeError(payload.get("message") or f"dagster_run_status_failed:{typename}")


def get_job_progress(tracker_key: str, pending_message: str) -> dict[str, Any] | None:
    tracked = get_tracked_run(tracker_key)
    if not tracked:
        return None

    run_id = tracked.get("run_id")
    if not run_id:
        return None

    try:
        run = get_run_status(str(run_id))
    except Exception as exc:
        return {
            "running": False,
            "done": True,
            "error": str(exc),
            "percent": 100,
            "message": f"❌ Dagster 查詢失敗: {exc}",
            "result": {"run_id": run_id},
        }

    status = str(run.get("status", "")).upper()
    if status == "QUEUED":
        return {
            "running": True,
            "done": False,
            "error": None,
            "percent": 5,
            "message": f"Dagster 已排入佇列：{pending_message}",
            "result": {"run_id": run_id, "status": status},
        }
    if status in {"NOT_STARTED", "STARTING"}:
        return {
            "running": True,
            "done": False,
            "error": None,
            "percent": 15,
            "message": f"Dagster 啟動中：{pending_message}",
            "result": {"run_id": run_id, "status": status},
        }
    if status == "STARTED":
        return {
            "running": True,
            "done": False,
            "error": None,
            "percent": 60,
            "message": pending_message,
            "result": {"run_id": run_id, "status": status},
        }
    if status == "SUCCESS":
        return {
            "running": False,
            "done": True,
            "error": None,
            "percent": 100,
            "message": "✅ Dagster 任務完成",
            "result": {"run_id": run_id, "status": status},
        }
    if status in {"FAILURE", "CANCELED", "CANCELLED"}:
        return {
            "running": False,
            "done": True,
            "error": f"dagster_run_{status.lower()}",
            "percent": 100,
            "message": f"❌ Dagster 任務失敗：{status}",
            "result": {"run_id": run_id, "status": status},
        }

    return {
        "running": status in _RUNNING_STATUSES,
        "done": status in _DONE_STATUSES,
        "error": None,
        "percent": 50 if status in _RUNNING_STATUSES else 100,
        "message": f"Dagster 狀態：{status}",
        "result": {"run_id": run_id, "status": status},
    }
