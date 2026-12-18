"""Shrink raw MCP data into small, simple rows (like view.js in the video)."""
from datetime import datetime


def _proc_row(p: dict) -> dict:
    return {
        "pid": p["pid"],
        "name": p["name"],
        "user": p.get("username"),
        "memory_percent": round(p.get("memory_percent") or 0, 1),
        "status": p.get("status"),
        "started": datetime.fromtimestamp(p["create_time"]).strftime("%Y-%m-%d %H:%M")
        if p.get("create_time") else None,
    }


def to_view(source: str, raw: dict) -> list[dict]:
    if source == "overview":
        return [raw]
    if source == "processes":
        return [_proc_row(p) for p in raw["rows"]]
    return raw["rows"]  # metrics, disks, network are already small
