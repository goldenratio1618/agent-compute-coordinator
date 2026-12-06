"""The registry: agents, their allocations, policy, pause snapshot and event log.

One JSON file guarded by an flock, so the CLI and the monitor can both write.
Location: $ACC_STATE_DIR, else $XDG_STATE_HOME/acc, else ~/.local/state/acc.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

DEFAULT_POLICY = {
    "pause_keep_cores": 5,      # cores agents keep in total while paused
    "gpu_grace_seconds": 20,    # SIGTERM -> SIGKILL delay when GPU access is revoked
    "monitor_interval": 5,      # seconds between monitor passes
    "gpu_pool_mib": 5120,       # VRAM split by weight on `rebalance --gpu` (rest is left for the desktop)
    "desktop_cpus": "",         # CPUs (cpulist) kept free of agents while the user is at the desktop
    "desktop_idle_minutes": 30.0,  # no input for this long = user away (monitor restart applies changes)
    "game_names": "Wow.exe,SlayTheSpire2",  # games pinned to agent-free CPUs while paused (plus Lutris/Steam game trees)
}


def state_dir() -> Path:
    if os.environ.get("ACC_STATE_DIR"):
        return Path(os.environ["ACC_STATE_DIR"])
    base = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
    return Path(base) / "acc"


def empty() -> dict:
    return {"version": 1, "policy": dict(DEFAULT_POLICY), "agents": {}, "paused": None, "loans": [],
            "desktop": {"active": False, "since": None}}


def load() -> dict:
    path = state_dir() / "state.json"
    if not path.exists():
        return empty()
    data = json.loads(path.read_text())
    data["policy"] = {**DEFAULT_POLICY, **data.get("policy", {})}
    data.setdefault("loans", [])
    data.setdefault("desktop", {"active": False, "since": None})
    return data


@contextmanager
def locked():
    """Yield the state for modification; it is saved atomically on clean exit."""
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "state.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = load()
        yield data
        tmp = d / "state.json.tmp"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(d / "state.json")


def new_agent(title: str, weight: float, session: str | None) -> dict:
    return {"title": title, "weight": weight, "session": session,
            "cores": [], "gpu_mib": 0, "applied_cpus": None}


def log_event(kind: str, **fields) -> None:
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True)
    rec = {"t": round(time.time(), 3), "kind": kind, **fields}
    with open(d / "events.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def read_jsonl(name: str, limit: int | None = None) -> list[dict]:
    path = state_dir() / name
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    if limit:
        lines = lines[-limit:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def append_usage(sample: dict, keep_seconds: int = 86400) -> None:
    """Append one usage sample; trim the file to `keep_seconds` now and then."""
    d = state_dir()
    path = d / "usage.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(sample) + "\n")
    if path.stat().st_size > 4_000_000:
        cutoff = time.time() - keep_seconds
        kept = [r for r in read_jsonl("usage.jsonl") if r.get("t", 0) >= cutoff]
        tmp = d / "usage.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in kept))
        tmp.replace(path)
