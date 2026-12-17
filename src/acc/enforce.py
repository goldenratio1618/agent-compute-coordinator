"""Reconcile the machine with the registry. Idempotent; run by the monitor
every few seconds and by every CLI command that changes allocations."""

from __future__ import annotations

import os
import signal
import time

from . import state as st
from . import system
from .plan import affinity_target, format_cpulist, parse_cpulist


def desktop_reserve(data: dict) -> set[int]:
    """CPUs kept free of agents right now: policy desktop_cpus while the user is active."""
    if not data["desktop"]["active"]:
        return set()
    return set(parse_cpulist(data["policy"]["desktop_cpus"])) & system.all_cpus()


def effective_cpus(data: dict, agent: str) -> set[int]:
    """CPUs an agent may run on, minus the desktop reserve. An agent holding no
    cores runs at idle priority on unallocated cores (or anywhere if every core
    is allocated). An agent never loses its last CPU to the reserve."""
    cores = data["agents"][agent]["cores"]
    if cores:
        cpus = system.cpus_of(cores)
    else:
        allocated = {c for a in data["agents"].values() for c in a["cores"]}
        spare = [c for c in range(len(system.core_map())) if c not in allocated]
        cpus = system.cpus_of(spare) if spare else system.all_cpus()
    return (cpus - desktop_reserve(data)) or cpus


def adopt_sessions(data: dict) -> list[str]:
    """Move each agent's Claude session process tree into its slice."""
    notes = []
    sessions = {n: a["session"] for n, a in data["agents"].items() if a.get("session")}
    for agent, pids in system.session_trees(sessions).items():
        loose = sorted(p for p in pids if system.agent_of_pid(p) is None)
        if not loose:
            continue
        err = system.move_pids(agent, system.session_unit(agent), loose)
        if err and "No such process" in err:  # one exited meanwhile; retry with the survivors
            loose = [p for p in loose if os.path.exists(f"/proc/{p}")]
            err = system.move_pids(agent, system.session_unit(agent), loose) if loose else None
        if not loose:
            continue
        if err:
            notes.append(f"{agent}: could not adopt {len(loose)} processes: {err}")
        else:
            # systemd moves processes asynchronously; wait so pinning sees them
            deadline = time.time() + 2
            while time.time() < deadline and any(system.agent_of_pid(p) is None and
                                                 os.path.exists(f"/proc/{p}") for p in loose):
                time.sleep(0.05)
            st.log_event("adopt", agent=agent, pids=len(loose))
            notes.append(f"{agent}: adopted {len(loose)} session processes")
    return notes


def apply_affinity(data: dict) -> int:
    """Pin every thread in each agent's slice to that agent's CPUs. Returns threads changed."""
    everything = system.all_cpus()
    changed = 0
    for agent, a in data["agents"].items():
        allowed = effective_cpus(data, agent)
        previous = set(a["applied_cpus"]) if a.get("applied_cpus") is not None else None
        for pid in system.cgroup_pids(system.slice_cgroup(agent)):
            for tid in system.tasks(pid):
                try:
                    target = affinity_target(os.sched_getaffinity(tid), allowed, previous, everything)
                    if target is not None:
                        os.sched_setaffinity(tid, target)
                        changed += 1
                except OSError:
                    pass  # thread exited
        a["applied_cpus"] = sorted(allowed)
        system.set_idle(agent, not a["cores"])
    return changed


def apply_freezing(data: dict, gpu_pids: set[int]) -> list[str]:
    """While paused, freeze every agent's whole slice (sessions and jobs) once
    its GPU processes are gone, so revoked GPU work can still take SIGTERM and
    checkpoint. Otherwise thaw the slices, and freeze `--on-pause freeze` jobs
    of agents holding no cores."""
    notes = []

    def set_frozen(agent: str, unit: str, path, want: bool) -> None:
        if want != system.is_frozen(path):
            err = system.freeze(unit, want)
            verb = "freeze" if want else "thaw"
            st.log_event(verb, agent=agent, unit=unit, error=err)
            notes.append(f"{agent}: {verb} {unit}" + (f" failed: {err}" if err else ""))

    for agent, a in data["agents"].items():
        path = system.slice_cgroup(agent)
        if not path.exists():
            continue
        if data["paused"]:
            if not system.cgroup_pids(path) & gpu_pids:
                set_frozen(agent, system.slice_name(agent), path, True)
            continue
        set_frozen(agent, system.slice_name(agent), path, False)
        for unit, policy, job in system.job_scopes(agent):
            set_frozen(agent, unit, job, policy == "freeze" and not a["cores"])
    return notes


POWER_MODES = ("default", "away", "agent-gpu", "gaming")


def power_mode(data: dict, gpu_procs: list[tuple[int, int]]) -> str:
    """gaming while paused, agent-gpu while an agent runs GPU processes,
    otherwise default or away depending on desktop activity."""
    if data["paused"]:
        return "gaming"
    if gpu_usage(data, gpu_procs):
        return "agent-gpu"
    return "default" if data["desktop"]["active"] else "away"


def apply_power_mode(data: dict, gpu_procs: list[tuple[int, int]]) -> list[str]:
    """Run policy power_mode_cmd with the mode when it changes; retried each pass until it succeeds."""
    cmd = data["policy"]["power_mode_cmd"]
    mode = power_mode(data, gpu_procs)
    if not cmd or data.get("power_mode") == mode:
        return []
    err = system.run_power_cmd(cmd, mode)
    st.log_event("power_mode", mode=mode, previous=data.get("power_mode"), error=err)
    if err:
        return [f"power mode {mode} failed: {err}"]
    previous, data["power_mode"] = data.get("power_mode"), mode
    return [f"power mode {previous} -> {mode}"]


def gpu_usage(data: dict, procs: list[tuple[int, int]]) -> dict[str, list[tuple[int, int]]]:
    """agent -> [(pid, MiB)] for GPU processes inside agent slices."""
    out: dict[str, list[tuple[int, int]]] = {}
    for pid, mib in procs:
        agent = system.agent_of_pid(pid)
        if agent in data["agents"]:
            out.setdefault(agent, []).append((pid, mib))
    return out


class GpuEnforcer:
    """Terminates GPU processes of agents whose VRAM budget is 0 (SIGTERM,
    then SIGKILL after the grace period) and logs agents over budget."""

    def __init__(self):
        self.pending: dict[int, float] = {}   # pid -> SIGKILL deadline
        self.warned: dict[str, float] = {}    # agent -> last over-budget warning

    def step(self, data: dict, procs: list[tuple[int, int]], grace: float) -> list[str]:
        notes, now = [], time.time()
        live = {pid for pid, _ in procs}
        self.pending = {p: d for p, d in self.pending.items() if p in live}
        for agent, items in gpu_usage(data, procs).items():
            budget = data["agents"][agent]["gpu_mib"]
            used = sum(m for _, m in items)
            if budget > 0:
                if used > budget and now - self.warned.get(agent, 0) > 600:
                    self.warned[agent] = now
                    st.log_event("gpu_over_budget", agent=agent, used_mib=used, budget_mib=budget)
                    notes.append(f"{agent}: using {used} MiB VRAM, budget {budget} MiB")
                continue
            for pid, _ in items:
                sig = None
                if pid not in self.pending:
                    sig, self.pending[pid] = signal.SIGTERM, now + grace
                elif now >= self.pending[pid]:
                    sig = signal.SIGKILL
                if sig is not None:
                    try:
                        os.kill(pid, sig)
                    except OSError:
                        continue
                    st.log_event("gpu_signal", agent=agent, pid=pid, signal=sig.name)
                    notes.append(f"{agent}: sent {sig.name} to GPU process {pid}")
        return notes


def end_loan(data: dict, loan: dict, reason: str) -> str:
    """Give a lent core back to its lender."""
    core, lender, borrower = loan["core"], loan["lender"], loan["borrower"]
    agents = data["agents"]
    if borrower in agents and core in agents[borrower]["cores"]:
        agents[borrower]["cores"].remove(core)
    if lender in agents and not any(core in a["cores"] for a in agents.values()):
        agents[lender]["cores"] = sorted(agents[lender]["cores"] + [core])
    data["loans"].remove(loan)
    st.log_event("loan_end", core=core, lender=lender, borrower=borrower, reason=reason)
    return f"core {core} returned from {borrower} to {lender} ({reason})"


def expire_loans(data: dict) -> list[str]:
    now = time.time()
    return [end_loan(data, loan, "expired") for loan in list(data.get("loans", []))
            if loan["until"] <= now]


def reconcile(data: dict, gpu_procs: list[tuple[int, int]] | None = None) -> list[str]:
    """One full pass except GPU termination (see GpuEnforcer)."""
    if gpu_procs is None:
        gpu_procs = system.gpu_processes()
    notes = expire_loans(data)
    notes += adopt_sessions(data)
    apply_affinity(data)
    notes += apply_freezing(data, {p for p, _ in gpu_procs})
    notes += apply_power_mode(data, gpu_procs)
    return notes
