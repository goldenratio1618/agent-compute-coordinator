"""Everything that touches the machine: CPU topology, /proc, cgroups,
systemd (user manager over D-Bus) and nvidia-smi."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

SESSION_ENV = b"CLAUDE_CODE_HOST_SESSION_ID="
UID = os.getuid()


# ---------------------------------------------------------------- topology

@cache
def core_map() -> list[list[int]]:
    """Core index -> sorted CPU (hardware thread) ids, ordered by lowest CPU id."""
    groups: dict[tuple[int, int], list[int]] = {}
    for d in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        topo = d / "topology"
        if not (topo / "core_id").exists():
            continue
        online = d / "online"
        if online.exists() and online.read_text().strip() == "0":
            continue
        key = (int((topo / "physical_package_id").read_text()), int((topo / "core_id").read_text()))
        groups.setdefault(key, []).append(int(d.name[3:]))
    return [sorted(v) for v in sorted(groups.values(), key=min)]


def cpus_of(cores) -> set[int]:
    cmap = core_map()
    return {cpu for c in cores for cpu in cmap[c]}


def all_cpus() -> set[int]:
    return {cpu for group in core_map() for cpu in group}


# ---------------------------------------------------------------- cgroups

@cache
def manager_cgroup() -> Path:
    return Path(f"/sys/fs/cgroup/user.slice/user-{UID}.slice/user@{UID}.service")


def slice_name(agent: str) -> str:
    return f"acc-{agent}.slice"


def slice_cgroup(agent: str) -> Path:
    return manager_cgroup() / "acc.slice" / slice_name(agent)


def agent_of_pid(pid: int) -> str | None:
    """Agent whose acc slice contains `pid`, if any."""
    try:
        line = Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return None
    for part in line.strip().split("/"):
        if part.startswith("acc-") and part.endswith(".slice"):
            return part[4:-6]
    return None


def cgroup_pids(path: Path) -> set[int]:
    pids: set[int] = set()
    if not path.exists():
        return pids
    for procs in path.rglob("cgroup.procs"):
        try:
            pids.update(int(x) for x in procs.read_text().split())
        except OSError:
            pass
    return pids


def cpu_usage_usec(path: Path) -> int | None:
    try:
        for line in (path / "cpu.stat").read_text().splitlines():
            key, val = line.split()
            if key == "usage_usec":
                return int(val)
    except OSError:
        return None
    return None


def session_unit(agent: str) -> str:
    return f"acc-{agent}-session.scope"


def job_unit(agent: str, job_id: str, on_pause: str) -> str:
    return f"acc-{agent}-job{job_id}-{on_pause}.scope"


def job_scopes(agent: str) -> list[tuple[str, str, Path]]:
    """(unit, on_pause policy, cgroup path) for every `acc run` job of an agent."""
    out = []
    base = slice_cgroup(agent)
    if base.exists():
        for d in base.glob(f"acc-{agent}-job*-*.scope"):
            policy = d.name[:-len(".scope")].rsplit("-", 1)[1]
            out.append((d.name, policy, d))
    return out


def is_frozen(path: Path) -> bool:
    try:
        return "frozen 1" in (path / "cgroup.events").read_text()
    except OSError:
        return False


# ---------------------------------------------------------------- processes

def tasks(pid: int) -> list[int]:
    try:
        return [int(t) for t in os.listdir(f"/proc/{pid}/task")]
    except OSError:
        return []


def process_table() -> dict[int, tuple[int, bytes | None]]:
    """pid -> (ppid, value of the Claude host-session env var or None), own processes only."""
    table: dict[int, tuple[int, bytes | None]] = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            # /proc/<pid> of non-dumpable processes (e.g. inside a bwrap sandbox) is
            # owned by root, so check the real uid instead of the directory owner
            status = Path(f"/proc/{pid}/status").read_text()
            uid = int(status.split("\nUid:", 1)[1].split()[0])
            if uid != UID:
                continue
            stat = Path(f"/proc/{pid}/stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            env = b""  # unreadable: found through its ancestors instead
        sid = None
        i = env.find(SESSION_ENV)
        if i == 0 or (i > 0 and env[i - 1] == 0):
            sid = env[i + len(SESSION_ENV):].split(b"\0", 1)[0]
        table[pid] = (ppid, sid)
    return table


GAME_LAUNCHERS = ("lutris-wrapper", "reaper")  # Lutris games; Steam games (reaper SteamLaunch ...)


def game_pids(names: set[str]) -> set[int]:
    """Own processes that are games: any process whose name is in `names`, and
    every descendant of a Lutris or Steam game launcher."""
    procs: dict[int, tuple[int, str]] = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            status = Path(f"/proc/{entry.name}/status").read_text()  # real uid; see process_table
            if int(status.split("\nUid:", 1)[1].split()[0]) != UID:
                continue
            stat = Path(f"/proc/{entry.name}/stat").read_text()
            comm, rest = stat.split("(", 1)[1].rsplit(")", 1)
            procs[int(entry.name)] = (int(rest.split()[1]), comm)
        except (OSError, ValueError, IndexError):
            continue
    found: set[int] = set()
    children: dict[int, list[int]] = {}
    for pid, (ppid, comm) in procs.items():
        children.setdefault(ppid, []).append(pid)
        if comm in names:
            found.add(pid)
    for pid, (_, comm) in procs.items():
        if comm.startswith("lutris-wrapper") or (comm == "reaper" and _is_steam_launch(pid)):
            stack = list(children.get(pid, []))
            while stack:
                p = stack.pop()
                if p not in found:
                    found.add(p)
                    stack.extend(children.get(p, []))
    return found


def _is_steam_launch(pid: int) -> bool:
    try:
        return b"SteamLaunch" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def session_trees(sessions: dict[str, str]) -> dict[str, set[int]]:
    """agent -> pids belonging to its Claude session (by host-session env var,
    plus all descendants in case a sandbox scrubbed the environment)."""
    wanted = {sid.encode(): agent for agent, sid in sessions.items() if sid}
    out: dict[str, set[int]] = {agent: set() for agent in sessions}
    if not wanted:
        return out
    table = process_table()
    children: dict[int, list[int]] = {}
    for pid, (ppid, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    for pid, (_, sid) in table.items():
        agent = wanted.get(sid) if sid else None
        if agent is None:
            continue
        stack = [pid]
        while stack:
            p = stack.pop()
            if p in out[agent]:
                continue
            out[agent].add(p)
            stack.extend(children.get(p, []))
    return out


def own_session_id() -> str | None:
    return os.environ.get("CLAUDE_CODE_HOST_SESSION_ID")


# ---------------------------------------------------------------- systemd

def _bus(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["busctl", "--user", "call", "org.freedesktop.systemd1",
                           "/org/freedesktop/systemd1", "org.freedesktop.systemd1.Manager", *args],
                          capture_output=True, text=True)


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)


def move_pids(agent: str, unit: str, pids: list[int]) -> str | None:
    """Put `pids` into scope `unit` inside the agent's slice. Returns an error string or None."""
    if not pids:
        return None
    pid_args = [str(len(pids)), *map(str, pids)]
    if (slice_cgroup(agent) / unit).exists():
        r = _bus("AttachProcessesToUnit", "ssau", unit, "", *pid_args)
    else:
        r = _bus("StartTransientUnit", "ssa(sv)a(sa(sv))", unit, "fail", "4",
                 "Slice", "s", slice_name(agent),
                 "Description", "s", f"acc: processes of agent {agent}",
                 "Delegate", "b", "true",
                 "PIDs", "au", *pid_args, "0")
    return r.stderr.strip() or None if r.returncode else None


def set_idle(agent: str, idle: bool) -> None:
    path = slice_cgroup(agent) / "cpu.idle"
    try:
        if path.read_text().strip() == ("1" if idle else "0"):
            return
    except OSError:
        return  # slice not created yet; nothing runs in it
    _systemctl("set-property", "--runtime", slice_name(agent), f"CPUWeight={'idle' if idle else 100}")


def freeze(unit: str, frozen: bool) -> str | None:
    r = _systemctl("freeze" if frozen else "thaw", unit)
    return r.stderr.strip() or None if r.returncode else None


def unit_active(unit: str) -> bool:
    return _systemctl("is-active", "--quiet", unit).returncode == 0


# ---------------------------------------------------------------- GPU

def gpu_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def gpu_total_mib() -> int | None:
    if not gpu_available():
        return None
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.split()[0])
    except (IndexError, ValueError):
        return None


def gpu_processes() -> list[tuple[int, int]]:
    """(pid, used MiB) of every compute process on the GPU."""
    if not gpu_available():
        return []
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        try:
            pid, mib = (int(x) for x in line.split(","))
        except ValueError:
            continue
        out.append((pid, mib))
    return out
