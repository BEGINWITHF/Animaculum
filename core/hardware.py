"""
What the machine is doing: overall, and what this process is costing it.

The panel asks two questions that look alike and are not:

    the host    - is the box busy, is memory short, is the disk filling
    our share   - how much of that is the bot

A bot that reports 80% CPU is unremarkable on a busy server and alarming on a
quiet one; the pair is what makes the number mean something.

psutil is used when it is there and the card simply hides when it is not -
this is a diagnostic, and a diagnostic must never be a dependency the bot
cannot start without (GOAL-2: resident, 24/7).
"""

import os
import time

try:
    import psutil
except ImportError:                      # pragma: no cover - bare interpreter
    psutil = None

_STARTED = time.time()
# cpu_percent(interval=None) reports the average since the previous call, so
# the first call always says 0.0.  Prime it once at import.
if psutil is not None:
    psutil.cpu_percent(interval=None)
    try:
        psutil.Process(os.getpid()).cpu_percent(interval=None)
    except Exception:                    # noqa: BLE001
        pass


def _gb(value):
    return round(float(value) / (1024.0 ** 3), 1)


def snapshot(pid=None, data_dir="data"):
    """
    One reading.  Cheap enough to call every couple of seconds.
    """
    if psutil is None:
        return {"available": False}

    out = {"available": True, "at": round(time.time(), 1)}

    try:
        out["cpu_percent"] = round(psutil.cpu_percent(interval=None), 1)
        out["cpu_count"] = psutil.cpu_count(logical=True)
    except Exception:                    # noqa: BLE001
        out["cpu_percent"] = None

    try:
        memory = psutil.virtual_memory()
        out["memory"] = {
            "total_gb": _gb(memory.total),
            "used_gb": _gb(memory.total - memory.available),
            "percent": round(float(memory.percent), 1),
        }
    except Exception:                    # noqa: BLE001
        out["memory"] = None

    try:
        usage = psutil.disk_usage(os.path.abspath(data_dir))
        out["disk"] = {
            "total_gb": _gb(usage.total),
            "free_gb": _gb(usage.free),
            "percent": round(float(usage.percent), 1),
        }
    except Exception:                    # noqa: BLE001
        out["disk"] = None

    try:
        process = psutil.Process(pid or os.getpid())
        info = process.memory_info()
        out["process"] = {
            "pid": process.pid,
            "cpu_percent": round(process.cpu_percent(interval=None), 1),
            "rss_mb": round(float(info.rss) / (1024.0 ** 2), 1),
            "threads": process.num_threads(),
            "uptime_s": round(time.time() - process.create_time(), 1),
        }
    except Exception:                    # noqa: BLE001
        out["process"] = None

    try:
        out["host_uptime_s"] = round(time.time() - psutil.boot_time(), 1)
    except Exception:                    # noqa: BLE001
        out["host_uptime_s"] = None

    return out
