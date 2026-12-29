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
import threading
import time

try:
    import psutil
except ImportError:                      # pragma: no cover - bare interpreter
    psutil = None

_STARTED = time.time()
# cpu_percent(interval=None) reports the average since the previous call *on
# the same object*.  A fresh psutil.Process() every poll therefore reports
# 0.0 forever - the first reading of a new object is always zero.  So the
# objects are kept, one per pid.
_PROCESSES = {}

if psutil is not None:
    psutil.cpu_percent(interval=None)

# The same trap, one level up: psutil's own cpu_percent(interval=None) keeps
# its last sample per *thread*, and every HTTP request here is a new thread,
# so it reported 0.0 forever.  The delta is computed here instead, under a
# lock, from the machine's own cpu_times.
_LAST_TIMES = None
_TIMES_LOCK = threading.Lock()


def system_cpu_percent():
    global _LAST_TIMES
    if psutil is None:
        return None
    now = psutil.cpu_times()
    with _TIMES_LOCK:
        previous, _LAST_TIMES = _LAST_TIMES, now
    if previous is None:
        return 0.0
    busy_now = (now.user + now.system + getattr(now, "interrupt", 0.0)
                + getattr(now, "dpc", 0.0))
    busy_then = (previous.user + previous.system
                 + getattr(previous, "interrupt", 0.0)
                 + getattr(previous, "dpc", 0.0))
    idle_now = getattr(now, "idle", 0.0)
    idle_then = getattr(previous, "idle", 0.0)
    total = (busy_now - busy_then) + (idle_now - idle_then)
    if total <= 0:
        return 0.0
    return round(100.0 * (busy_now - busy_then) / total, 1)


def _process_for(pid):
    """The same Process object across calls, primed once."""
    process = _PROCESSES.get(pid)
    if process is None:
        process = psutil.Process(pid)
        process.cpu_percent(interval=None)
        _PROCESSES[pid] = process
    return process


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
        out["cpu_percent"] = system_cpu_percent()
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
        process = _process_for(pid or os.getpid())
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
