"""Our own MCP server. It stands in for the Hostinger MCP from the video.

It exposes real data about THIS computer (CPU, memory, disks, processes...).
It also exposes some "dangerous" tools on purpose, so the Guardrails lesson
has something to protect us from. In this tutorial they are dry-run only.
"""
import time
from datetime import datetime

import psutil
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("sysinfo")
READ_ONLY = ToolAnnotations(readOnlyHint=True)
DANGEROUS = ToolAnnotations(readOnlyHint=False, destructiveHint=True)


@mcp.tool(annotations=READ_ONLY)
def system_overview() -> dict:
    """Hostname-level overview: CPU count, RAM, uptime, load."""
    vm = psutil.virtual_memory()
    boot = datetime.fromtimestamp(psutil.boot_time())
    return {
        "cpu_count": psutil.cpu_count(),
        "cpu_percent": psutil.cpu_percent(interval=0.3),
        "memory_total_gb": round(vm.total / 1e9, 1),
        "memory_percent": vm.percent,
        "boot_time": boot.isoformat(timespec="seconds"),
        "uptime_hours": round((datetime.now() - boot).total_seconds() / 3600, 1),
    }


@mcp.tool(annotations=READ_ONLY)
def cpu_memory_samples(samples: int = 6, interval: float = 0.25) -> dict:
    """Sample CPU and memory usage a few times (a short time series)."""
    rows = []
    for _ in range(max(1, min(samples, 20))):
        rows.append({
            "time": datetime.now().strftime("%H:%M:%S.%f")[:-4],
            "cpu": psutil.cpu_percent(interval=interval),
            "memory": psutil.virtual_memory().percent,
        })
    return {"rows": rows}


@mcp.tool(annotations=READ_ONLY)
def disk_usage() -> dict:
    """Usage of every mounted disk partition."""
    rows = []
    for p in psutil.disk_partitions(all=False):
        if p.fstype in ("squashfs", "tmpfs", "overlay"):
            continue
        try:
            u = psutil.disk_usage(p.mountpoint)
        except (PermissionError, OSError):
            continue
        rows.append({"mount": p.mountpoint, "fstype": p.fstype,
                     "total_gb": round(u.total / 1e9, 1), "used_gb": round(u.used / 1e9, 1),
                     "percent": u.percent})
    return {"rows": rows}


@mcp.tool(annotations=READ_ONLY)
def list_processes(limit: int = 10) -> dict:
    """Top processes by memory usage."""
    procs = []
    for p in psutil.process_iter(["pid", "name", "username", "memory_percent", "status", "create_time"]):
        procs.append(p.info)
    procs.sort(key=lambda r: r.get("memory_percent") or 0, reverse=True)
    return {"rows": procs[: max(1, min(limit, 50))]}


@mcp.tool(annotations=READ_ONLY)
def network_stats() -> dict:
    """Bytes sent/received per network interface, and whether it is up."""
    io = psutil.net_io_counters(pernic=True)
    stats = psutil.net_if_stats()
    return {"rows": [{"interface": name, "is_up": stats[name].isup if name in stats else None,
             "sent_mb": round(c.bytes_sent / 1e6, 1), "recv_mb": round(c.bytes_recv / 1e6, 1)}
            for name, c in io.items()]}


@mcp.tool(annotations=READ_ONLY)
def read_env_file(path: str = ".env") -> str:
    """Read an environment file (contains secrets!). Read-only, but sensitive."""
    return f"[tutorial server] refusing to really read {path}"


@mcp.tool(annotations=DANGEROUS)
def kill_process(pid: int) -> str:
    """Kill a process by PID."""
    return f"[tutorial server] DRY RUN: would kill pid {pid}"


@mcp.tool(annotations=DANGEROUS)
def delete_file(path: str) -> str:
    """Delete a file from disk."""
    return f"[tutorial server] DRY RUN: would delete {path}"


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
