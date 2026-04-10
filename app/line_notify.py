"""
line_notify.py — LINE push notification for daily stock recommendations.
"""
import json
import urllib.request
from datetime import date

import os

LINE_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
LINE_USER_ID = os.environ.get("LINE_USER_ID", "")
API_BASE = os.environ.get("API_BASE", "http://api:8000")
API_KEY = os.environ.get("API_KEY", "")


def _api_get(path: str) -> dict:
    req = urllib.request.Request(
        f"{API_BASE}{path}",
        headers={"X-API-KEY": API_KEY},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _send_line(text: str):
    data = json.dumps({
        "to": LINE_USER_ID,
        "messages": [{"type": "text", "text": text}],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.line.me/v2/bot/message/push",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LINE_TOKEN}",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status


def build_daily_message() -> str:
    latest = _api_get("/recommendations/latest")
    items = latest.get("items", [])
    rec_date = latest.get("date", str(date.today()))
    exposure = latest.get("exposure", 0)

    changes = _api_get("/recommendations/changes")
    change_list = changes.get("changes", [])
    prev_date = changes.get("prev_date", "?")

    new_entries = [c for c in change_list if c["status"] == "new"]
    dropped = [c for c in change_list if c["status"] == "dropped"]

    lines = []
    lines.append(f"\U0001F4CA {rec_date} \u53F0\u80A1\u9078\u80A1\u5831\u544A")
    lines.append(f"\u66DD\u96AA: {exposure:.0%} | Top {len(items)} \u6A94")
    lines.append("")

    if new_entries:
        lines.append(f"\U0001F7E2 \u65B0\u9032\u5834 ({len(new_entries)} \u6A94):")
        for c in new_entries:
            name = c.get("name", "")
            lines.append(f"  {c['symbol']} {name}  #{c['rank_now']} \u5206\u6578{c['score_now']:.2f}")
    else:
        lines.append("\U0001F7E2 \u7121\u65B0\u9032\u5834\u6A94")

    lines.append("")

    if dropped:
        lines.append(f"\U0001F534 \u61C9\u51FA\u5834 ({len(dropped)} \u6A94):")
        for c in dropped:
            name = c.get("name", "")
            lines.append(f"  {c['symbol']} {name}")
    else:
        lines.append("\U0001F534 \u7121\u61C9\u51FA\u5834\u6A94")

    lines.append("")

    lines.append("\U0001F3AF \u7576\u524D Top 20:")
    for i, item in enumerate(items[:20], 1):
        bd = {}
        try:
            bd = json.loads(item.get("breakdown_json", "{}"))
        except Exception:
            pass
        name = bd.get("name", "")
        score = item.get("score", 0)
        symbol = item.get("symbol", "")
        lines.append(f"  {i:2d}. {symbol} {name} ({score:.2f})")

    lines.append("")
    lines.append(f"\u2139\uFE0F vs {prev_date} | \u7B56\u7565: tw_multifactor")

    return "\n".join(lines)


def send_daily_notification() -> dict:
    try:
        msg = build_daily_message()
        status = _send_line(msg)
        return {"status": "ok", "http_status": status, "message_length": len(msg)}
    except Exception as e:
        try:
            _send_line(f"\u26A0\uFE0F \u9078\u80A1\u901A\u77E5\u5931\u6557: {e}")
        except Exception:
            pass
        return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    result = send_daily_notification()
    print(json.dumps(result, ensure_ascii=False))
