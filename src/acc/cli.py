"""acc: coordinate CPU cores and GPU memory between agents on one machine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import enforce, idle
from . import state as st
from . import system
from .plan import PlanError, assign, format_cpulist, parse_cpulist, pause_targets, proportional

REPO = Path(__file__).resolve().parents[2]
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class Fail(Exception):
    pass


def by_priority(data: dict) -> list[str]:
    return sorted(data["agents"], key=lambda n: (-data["agents"][n]["weight"], n))


def ncores() -> int:
    return len(system.core_map())


def need_agent(data: dict, name: str) -> dict:
    if name not in data["agents"]:
        raise Fail(f"unknown agent {name!r}; known: {', '.join(data['agents']) or 'none'}")
    return data["agents"][name]


def reallocate(data: dict, targets: dict[str, int]) -> dict[str, tuple[list, list]]:
    """Apply new core counts; returns {agent: (old, new)} for agents that changed."""
    ordered = {n: targets[n] for n in by_priority(data)}
    try:
        new = assign({n: a["cores"] for n, a in data["agents"].items()}, ordered, ncores())
    except PlanError as e:
        raise Fail(str(e)) from None
    changed = {}
    for n, cores in new.items():
        old = data["agents"][n]["cores"]
        if cores != old:
            changed[n] = (old, cores)
            data["agents"][n]["cores"] = cores
    return changed


def report_changes(changed: dict, reason: str) -> None:
    for n, (old, new) in changed.items():
        st.log_event("allocate", agent=n, old=old, new=new, reason=reason)
        print(f"{n}: cores {format_cpulist(old)} -> {format_cpulist(new)} "
              f"(cpus {format_cpulist(system.cpus_of(new))})")
    if not changed:
        print("no allocation changes")


def finish(data: dict) -> None:
    """Enforce immediately rather than waiting for the monitor's next pass."""
    for note in enforce.reconcile(data):
        print(note)


# ---------------------------------------------------------------- agents

def cmd_agent(args) -> None:
    with st.locked() as data:
        agents = data["agents"]
        if args.action == "add":
            if not st.NAME_RE.match(args.name):
                raise Fail("agent names: lowercase letters, digits and underscores, starting with a letter")
            if args.name in agents:
                raise Fail(f"agent {args.name!r} already exists")
            agents[args.name] = st.new_agent(args.title or args.name, args.weight or 0, args.session)
            st.log_event("agent_add", agent=args.name, weight=args.weight, session=args.session)
            print(f"added {args.name}; it holds no cores until `acc set` or `acc rebalance`")
        elif args.action == "set":
            a = need_agent(data, args.name)
            for key in ("title", "weight", "session"):
                val = getattr(args, key)
                if val is not None:
                    a[key] = val or None if key == "session" else val
            st.log_event("agent_set", agent=args.name, title=a["title"], weight=a["weight"], session=a["session"])
        elif args.action == "remove":
            need_agent(data, args.name)
            for loan in [x for x in data["loans"] if args.name in (x["lender"], x["borrower"])]:
                print(enforce.end_loan(data, loan, f"agent {args.name} removed"))
            for pid in system.cgroup_pids(system.slice_cgroup(args.name)):
                for tid in system.tasks(pid):
                    try:
                        os.sched_setaffinity(tid, system.all_cpus())
                    except OSError:
                        pass
            system.set_idle(args.name, False)
            del agents[args.name]
            st.log_event("agent_remove", agent=args.name)
            print(f"removed {args.name}; its processes are no longer pinned")
            return
        if args.session:
            dup = [n for n, a in agents.items() if a["session"] == args.session and n != args.name]
            if dup:
                raise Fail(f"session already belongs to {dup[0]}")
        finish(data)


def cmd_set(args) -> None:
    with st.locked() as data:
        need_agent(data, args.name)
        if data["paused"] and not args.force:
            raise Fail("paused: `acc resume` first (or --force to change the paused allocation)")
        if args.cores is not None:
            want = parse_cpulist(args.cores)
            if any(c >= ncores() for c in want):
                raise Fail(f"core indices run 0..{ncores() - 1}")
            clash = {n: sorted(set(a["cores"]) & set(want)) for n, a in data["agents"].items()
                     if n != args.name and set(a["cores"]) & set(want)}
            if clash:
                raise Fail(f"cores held by others: {clash}")
            old = data["agents"][args.name]["cores"]
            data["agents"][args.name]["cores"] = want
            changed = {args.name: (old, want)} if want != old else {}
        else:
            targets = {n: len(a["cores"]) for n, a in data["agents"].items()}
            targets[args.name] = args.count
            free = ncores() - sum(targets.values())
            if free < 0:
                raise Fail(f"not enough free cores ({-free} short); shrink another agent first")
            changed = reallocate(data, targets)
        report_changes(changed, args.reason or "set")
        finish(data)


def cmd_rebalance(args) -> None:
    if args.dry_run:
        data = st.load()
        weights = {n: data["agents"][n]["weight"] for n in by_priority(data)}
        for n, t in proportional(ncores(), weights).items():
            print(f"{n}: {t} cores (now {len(data['agents'][n]['cores'])})")
        return
    with st.locked() as data:
        if data["paused"]:
            raise Fail("paused: `acc resume` first")
        weights = {n: data["agents"][n]["weight"] for n in by_priority(data)}
        report_changes(reallocate(data, proportional(ncores(), weights)), "rebalance")
        if args.gpu:
            pool = data["policy"]["gpu_pool_mib"]
            for n, mib in proportional(pool, weights).items():
                data["agents"][n]["gpu_mib"] = mib
                st.log_event("gpu_budget", agent=n, mib=mib, reason="rebalance")
                print(f"{n}: GPU budget {mib} MiB")
        finish(data)


def cmd_gpu(args) -> None:
    with st.locked() as data:
        a = need_agent(data, args.name)
        if data["paused"] and not args.force:
            raise Fail("paused: GPU access is revoked until `acc resume`")
        a["gpu_mib"] = args.mib
        st.log_event("gpu_budget", agent=args.name, mib=args.mib, reason=args.reason or "set")
        total = sum(x["gpu_mib"] for x in data["agents"].values())
        cap = system.gpu_total_mib()
        print(f"{args.name}: GPU budget {args.mib} MiB (all budgets: {total} MiB"
              + (f" of {cap} MiB)" if cap else ")"))
        if cap and total > cap:
            print("warning: budgets exceed the card's memory")


def parse_until(text: str) -> float:
    """'HH:MM' (next occurrence, local time) or '+90m' / '+2h' -> epoch seconds."""
    if text.startswith("+"):
        unit = {"m": 60, "h": 3600}.get(text[-1])
        if unit is None:
            raise Fail("relative times look like +45m or +2h")
        return time.time() + float(text[1:-1]) * unit
    try:
        hh, mm = (int(x) for x in text.split(":"))
    except ValueError:
        raise Fail("times look like 02:35, +45m or +2h") from None
    now = time.localtime()
    target = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, hh, mm, 0, 0, 0, -1))
    return target if target > time.time() else target + 86400


def fmt_time(ts: float) -> str:
    return time.strftime("%H:%M", time.localtime(ts))


def cmd_lend(args) -> None:
    with st.locked() as data:
        lender = need_agent(data, args.lender)
        need_agent(data, args.borrower)
        if data["paused"]:
            raise Fail("paused: `acc resume` first")
        if args.core not in lender["cores"]:
            raise Fail(f"{args.lender} does not hold core {args.core}")
        until = parse_until(args.until)
        lender["cores"].remove(args.core)
        borrower = data["agents"][args.borrower]
        borrower["cores"] = sorted(borrower["cores"] + [args.core])
        data["loans"].append({"core": args.core, "lender": args.lender,
                              "borrower": args.borrower, "until": until})
        st.log_event("loan", core=args.core, lender=args.lender, borrower=args.borrower, until=until)
        print(f"core {args.core} lent by {args.lender} to {args.borrower} until {fmt_time(until)}")
        finish(data)


def cmd_return(args) -> None:
    with st.locked() as data:
        loan = next((x for x in data["loans"] if x["core"] == args.core), None)
        if loan is None:
            raise Fail(f"core {args.core} is not on loan")
        print(enforce.end_loan(data, loan, "returned early"))
        finish(data)


# ---------------------------------------------------------------- pause

def cmd_pause(args) -> None:
    with st.locked() as data:
        if data["paused"]:
            print("already paused")
            return
        keep = data["policy"]["pause_keep_cores"] if args.keep is None else args.keep
        current = {n: a["cores"] for n, a in data["agents"].items()}
        before = {c for cores in current.values() for c in cores}
        data["paused"] = {"since": time.time(), "keep": keep,
                          "snapshot": {n: {"cores": a["cores"], "gpu_mib": a["gpu_mib"]}
                                       for n, a in data["agents"].items()}}
        targets = pause_targets(current, {n: a["weight"] for n, a in data["agents"].items()}, keep)
        changed = reallocate(data, targets)
        for a in data["agents"].values():
            a["gpu_mib"] = 0
        procs = system.gpu_processes()
        notes = enforce.reconcile(data, procs)
        after = {c for a in data["agents"].values() for c in a["cores"]}
    freed = sorted(before - after)
    st.log_event("pause", keep=keep, freed=freed)
    report_changes(changed, "pause")
    print(f"PAUSED: freed cores {format_cpulist(freed)} (cpus {format_cpulist(system.cpus_of(freed))})")
    for note in notes:
        print(note)
    grace = data["policy"]["gpu_grace_seconds"] if args.grace is None else args.grace
    gpu = enforce.GpuEnforcer()
    deadline = time.time() + grace + 5
    while True:
        procs = system.gpu_processes()
        for note in gpu.step(data, procs, grace):
            print(note)
        if not enforce.gpu_usage(data, procs) or time.time() > deadline:
            break
        time.sleep(0.5)
    left = enforce.gpu_usage(data, system.gpu_processes())
    print("GPU: no agent processes left" if not left else f"GPU: still running: {left}")


def cmd_resume(args) -> None:
    with st.locked() as data:
        if not data["paused"]:
            print("not paused")
            return
        snap = data["paused"]["snapshot"]
        changed = {}
        restored = {c for n in snap if n in data["agents"] for c in snap[n]["cores"]}
        for n, a in data["agents"].items():
            if n in snap:
                new, a["gpu_mib"] = snap[n]["cores"], snap[n]["gpu_mib"]
            else:  # added during the pause
                new = [c for c in a["cores"] if c not in restored]
            if new != a["cores"]:
                changed[n] = (a["cores"], new)
                a["cores"] = new
        data["paused"] = None
        report_changes(changed, "resume")
        finish(data)
    st.log_event("resume")
    print("RESUMED")


# ---------------------------------------------------------------- jobs

def detect_agent(data: dict, explicit: str | None) -> str:
    if explicit:
        need_agent(data, explicit)
        return explicit
    sid = system.own_session_id()
    for n, a in data["agents"].items():
        if sid and a.get("session") == sid:
            return n
    n = system.agent_of_pid(os.getpid())
    if n in data["agents"]:
        return n
    raise Fail("cannot tell which agent you are; pass --agent NAME")


def cmd_mine(args) -> None:
    data = st.load()
    n = detect_agent(data, args.agent)
    a = data["agents"][n]
    cpus = enforce.effective_cpus(data, n)
    loans = [x for x in data["loans"] if n in (x["lender"], x["borrower"])]
    info = {"agent": n, "cores": a["cores"], "cpus": sorted(cpus), "threads": len(cpus),
            "idle_priority": not a["cores"], "gpu_mib": a["gpu_mib"], "paused": bool(data["paused"]),
            "loans": loans}
    if args.threads:
        print(len(cpus))
    elif args.json:
        print(json.dumps(info))
    else:
        print(f"agent {n}: cores {format_cpulist(a['cores'])} = cpus {format_cpulist(cpus)} "
              f"({len(cpus)} threads{', idle priority' if not a['cores'] else ''}); "
              f"GPU budget {a['gpu_mib']} MiB; {'PAUSED' if data['paused'] else 'not paused'}")
        for x in loans:
            print(f"  core {x['core']} lent by {x['lender']} to {x['borrower']} until {fmt_time(x['until'])}")


def cmd_run(args) -> None:
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        raise Fail("usage: acc run [--agent NAME] [--on-pause freeze|squeeze] -- COMMAND...")
    data = st.load()
    n = detect_agent(data, args.agent)
    cpus = enforce.effective_cpus(data, n)
    env = dict(os.environ, ACC_AGENT=n, ACC_CPUS=format_cpulist(cpus), ACC_THREADS=str(len(cpus)),
               ACC_GPU_MIB=str(data["agents"][n]["gpu_mib"]))
    for var in THREAD_VARS:
        env.setdefault(var, str(len(cpus)))
    os.sched_setaffinity(0, cpus)
    unit = system.job_unit(n, str(os.getpid()), args.on_pause)
    os.execvpe("systemd-run", ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                               f"--slice={system.slice_name(n)}", f"--unit={unit}", "--", *cmd], env)


# ---------------------------------------------------------------- observe

def utilization(samples: list[dict], agent: str, window: float, threads: int) -> float | None:
    pts = [(s["t"], s["cpu"][agent]) for s in samples if s.get("cpu", {}).get(agent) is not None]
    if len(pts) < 2 or not threads:
        return None
    t1, u1 = pts[-1]
    t0, u0 = next(((t, u) for t, u in pts if t >= t1 - window), pts[0])
    if t1 - t0 < 1 or u1 < u0:
        return None
    return (u1 - u0) / 1e6 / (t1 - t0) / threads


def cmd_status(args) -> None:
    data = st.load()
    samples = st.read_jsonl("usage.jsonl", limit=200)
    gpu = enforce.gpu_usage(data, system.gpu_processes())
    monitor = system.unit_active("acc-monitor.service")
    rows = []
    for n in by_priority(data):
        a = data["agents"][n]
        cpus = enforce.effective_cpus(data, n)
        rows.append({
            "agent": n, "title": a["title"], "weight": a["weight"], "cores": a["cores"],
            "cpus": sorted(cpus), "idle_priority": not a["cores"],
            "util_1m": utilization(samples, n, 60, len(cpus)),
            "util_10m": utilization(samples, n, 600, len(cpus)),
            "gpu_used_mib": sum(m for _, m in gpu.get(n, [])), "gpu_mib": a["gpu_mib"],
            "procs": len(system.cgroup_pids(system.slice_cgroup(n))), "session": a.get("session"),
        })
    allocated = {c for a in data["agents"].values() for c in a["cores"]}
    free = [c for c in range(ncores()) if c not in allocated]
    if args.json:
        print(json.dumps({"paused": data["paused"], "monitor_active": monitor, "free_cores": free,
                          "desktop": data["desktop"], "desktop_reserve": sorted(enforce.desktop_reserve(data)),
                          "agents": rows, "policy": data["policy"]}, indent=2))
        return
    pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"
    print(f"cores: {ncores()} x {len(system.core_map()[0])} threads; monitor: "
          f"{'running' if monitor else 'NOT RUNNING'}; "
          + (f"PAUSED since {time.strftime('%H:%M:%S', time.localtime(data['paused']['since']))}"
             if data["paused"] else "not paused"))
    print(f"{'AGENT':<16}{'WT':>4}  {'CORES':<10}{'CPUS':<16}{'CPU 1m':>7}{'10m':>6}  {'GPU MiB':<12}{'PROCS':>6}  TITLE")
    for r in rows:
        cores = format_cpulist(r["cores"]) if r["cores"] else "idle-prio"
        print(f"{r['agent']:<16}{r['weight']:>4g}  {cores:<10}{format_cpulist(r['cpus']):<16}"
              f"{pct(r['util_1m']):>7}{pct(r['util_10m']):>6}  {r['gpu_used_mib']:>5}/{r['gpu_mib']:<6}"
              f"{r['procs']:>6}  {r['title']}")
    print(f"free cores: {format_cpulist(free)}")
    desk = data["desktop"]
    if desk["since"] is not None:
        reserve = enforce.desktop_reserve(data)
        print(f"desktop: user {'active' if desk['active'] else 'away'} since "
              f"{time.strftime('%H:%M', time.localtime(desk['since']))}"
              + (f"; cpus {format_cpulist(reserve)} kept free of agents" if reserve else ""))
    for x in data["loans"]:
        print(f"loan: core {x['core']} {x['lender']} -> {x['borrower']} until {fmt_time(x['until'])}")


def proc_times() -> dict[int, tuple[int, str]]:
    out = {}
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            try:
                stat = Path(f"/proc/{entry.name}/stat").read_text()
                head, tail = stat.rsplit(")", 1)
                fields = tail.split()
                out[int(entry.name)] = (int(fields[11]) + int(fields[12]), head.split("(", 1)[1])
            except (OSError, ValueError, IndexError):
                pass
    return out


def cmd_top(args) -> None:
    a = proc_times()
    time.sleep(args.seconds)
    b = proc_times()
    hz = os.sysconf("SC_CLK_TCK")
    data = st.load()
    per_agent: dict[str, float] = {}
    unmanaged = []
    for pid, (ticks, comm) in b.items():
        if pid not in a:
            continue
        cpu = (ticks - a[pid][0]) / hz / args.seconds
        if cpu <= 0:
            continue
        agent = system.agent_of_pid(pid)
        if agent in data["agents"]:
            per_agent[agent] = per_agent.get(agent, 0) + cpu
        else:
            unmanaged.append((cpu, pid, comm))
    print("threads busy per agent (1.0 = one hardware thread):")
    for n in by_priority(data):
        print(f"  {n:<12}{per_agent.get(n, 0):6.2f} of {len(enforce.effective_cpus(data, n))}")
    unmanaged.sort(reverse=True)
    print(f"unmanaged: {sum(c for c, _, _ in unmanaged):.2f} threads busy; top:")
    for cpu, pid, comm in unmanaged[:args.limit]:
        print(f"  {cpu:6.2f}  {pid:>8}  {comm}")


def cmd_log(args) -> None:
    for e in st.read_jsonl("events.jsonl", limit=None if args.agent else args.n):
        if args.agent and e.get("agent") != args.agent:
            continue
        stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(e.pop("t")))
        print(stamp, e.pop("kind"), " ".join(f"{k}={v}" for k, v in e.items()))


def cmd_policy(args) -> None:
    if args.key is None:
        for k, v in st.load()["policy"].items():
            print(f"{k} = {v}")
        return
    with st.locked() as data:
        if args.key not in st.DEFAULT_POLICY:
            raise Fail(f"unknown policy key; known: {', '.join(st.DEFAULT_POLICY)}")
        data["policy"][args.key] = type(st.DEFAULT_POLICY[args.key])(args.value)
        st.log_event("policy", key=args.key, value=data["policy"][args.key])


def cmd_enforce(args) -> None:
    with st.locked() as data:
        finish(data)


def set_desktop_active(active: bool) -> None:
    with st.locked() as data:
        if data["desktop"]["active"] == active:
            return
        data["desktop"] = {"active": active, "since": round(time.time(), 1)}
        enforce.apply_affinity(data)
        reserve = data["policy"]["desktop_cpus"]
    st.log_event("desktop", active=active, reserve=reserve)
    print(f"desktop user {'active' if active else 'away'}"
          + (f"; cpus {reserve} {'reserved' if active else 'released'}" if reserve else ""), flush=True)


def watch_desktop() -> None:
    """Thread: track keyboard/mouse activity through the Wayland compositor.
    Without a compositor (logged out) the user counts as away."""
    timeout_ms = int(st.load()["policy"]["desktop_idle_minutes"] * 60_000)
    while True:
        try:
            idle.watch(timeout_ms, set_desktop_active)
        except Exception as e:
            print(f"desktop watcher: {e!r}; retrying in 30 s", file=sys.stderr, flush=True)
        try:
            set_desktop_active(False)
        except Exception:
            pass
        time.sleep(30)


def cmd_monitor(args) -> None:
    gpu = enforce.GpuEnforcer()
    print("acc monitor started", flush=True)
    threading.Thread(target=watch_desktop, daemon=True).start()
    while True:
        try:
            procs = system.gpu_processes()
            with st.locked() as data:
                notes = enforce.reconcile(data, procs)
            notes += gpu.step(data, procs, data["policy"]["gpu_grace_seconds"])
            usage = enforce.gpu_usage(data, procs)
            st.append_usage({"t": round(time.time(), 2),
                             "cpu": {n: system.cpu_usage_usec(system.slice_cgroup(n)) for n in data["agents"]},
                             "gpu": {n: sum(m for _, m in usage.get(n, [])) for n in data["agents"]}})
            for note in notes:
                print(note, flush=True)
            interval = data["policy"]["monitor_interval"]
        except Exception as e:  # keep enforcing whatever goes wrong in one pass
            print(f"monitor error: {e!r}", file=sys.stderr, flush=True)
            interval = 5
        time.sleep(interval)


def cmd_install(args) -> None:
    bindir = Path.home() / ".local/bin"
    bindir.mkdir(parents=True, exist_ok=True)
    link = bindir / "acc"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(REPO / "bin/acc")
    unit_dir = Path.home() / ".config/systemd/user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    (unit_dir / "acc-monitor.service").write_text(f"""[Unit]
Description=acc: agent compute coordinator monitor

[Service]
ExecStart={REPO / 'bin/acc'} monitor
Restart=always
RestartSec=2

[Install]
WantedBy=default.target
""")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "acc-monitor.service"], check=True)
    subprocess.run(["systemctl", "--user", "restart", "acc-monitor.service"], check=True)
    print(f"installed {link} and acc-monitor.service (running)")


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="acc", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="allocations, utilization and GPU use")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("mine", help="what the calling agent may use")
    s.add_argument("--agent")
    s.add_argument("--json", action="store_true")
    s.add_argument("--threads", action="store_true", help="print only the thread count")
    s.set_defaults(fn=cmd_mine)

    s = sub.add_parser("agent", help="register, edit or remove an agent")
    s.add_argument("action", choices=["add", "set", "remove"])
    s.add_argument("name")
    s.add_argument("--title")
    s.add_argument("--weight", type=float)
    s.add_argument("--session", help="Claude host session id (local_...); '' to clear")
    s.set_defaults(fn=cmd_agent)

    s = sub.add_parser("set", help="give an agent N cores, or specific cores")
    s.add_argument("name")
    s.add_argument("count", type=int, nargs="?")
    s.add_argument("--cores", help="explicit core indices, e.g. 0-5")
    s.add_argument("--reason")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_set)

    s = sub.add_parser("rebalance", help="split all cores by weight")
    s.add_argument("--gpu", action="store_true", help="also split the GPU pool by weight")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_rebalance)

    s = sub.add_parser("lend", help="move one core to another agent until a deadline, then back automatically")
    s.add_argument("lender")
    s.add_argument("borrower")
    s.add_argument("core", type=int)
    s.add_argument("until", help="HH:MM local time, or +45m / +2h")
    s.set_defaults(fn=cmd_lend)

    s = sub.add_parser("return", help="end a loan now")
    s.add_argument("core", type=int)
    s.set_defaults(fn=cmd_return)

    s = sub.add_parser("gpu", help="set an agent's VRAM budget in MiB (0 revokes GPU access)")
    s.add_argument("name")
    s.add_argument("mib", type=int)
    s.add_argument("--reason")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_gpu)

    s = sub.add_parser("pause", help="free cores for the user and stop all agent GPU work")
    s.add_argument("--keep", type=int, help="cores agents keep (default: policy pause_keep_cores)")
    s.add_argument("--grace", type=float, help="seconds between SIGTERM and SIGKILL for GPU processes")
    s.set_defaults(fn=cmd_pause)

    s = sub.add_parser("resume", help="restore the allocation from before the pause")
    s.set_defaults(fn=cmd_resume)

    s = sub.add_parser("run", help="run a command as a job of an agent")
    s.add_argument("--agent")
    s.add_argument("--on-pause", choices=["squeeze", "freeze"], default="squeeze")
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("top", help="live CPU use per agent and top unmanaged processes")
    s.add_argument("--seconds", type=float, default=1.0)
    s.add_argument("--limit", type=int, default=10)
    s.set_defaults(fn=cmd_top)

    s = sub.add_parser("log", help="recent events")
    s.add_argument("-n", type=int, default=30)
    s.add_argument("--agent")
    s.set_defaults(fn=cmd_log)

    s = sub.add_parser("policy", help="show or set a policy value")
    s.add_argument("key", nargs="?")
    s.add_argument("value", nargs="?")
    s.set_defaults(fn=cmd_policy)

    for name, fn, text in [("enforce", cmd_enforce, "run one enforcement pass now"),
                           ("monitor", cmd_monitor, "enforcement loop (run by acc-monitor.service)"),
                           ("install", cmd_install, "install the `acc` command and the monitor service")]:
        sub.add_parser(name, help=text).set_defaults(fn=fn)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "set" and (args.count is None) == (args.cores is None):
        print("acc set: give either COUNT or --cores", file=sys.stderr)
        return 2
    try:
        args.fn(args)
    except Fail as e:
        print(f"acc: {e}", file=sys.stderr)
        return 1
    return 0
