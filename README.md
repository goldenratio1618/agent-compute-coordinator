# acc — agent compute coordinator

A small, dependency-free tool that shares one Linux machine's CPU cores and
GPU memory between several coding agents (Claude Code sessions or any other
process trees), with priorities, live reallocation and an instant `pause`.

It exists because a batch scheduler such as Slurm is a poor fit for agents:
agents run interactive commands rather than submitted jobs, running jobs
cannot be resized, and "pause" means *give the machine back to the human
now*, from every agent at once. `acc` does the mechanical part (pinning, freezing,
revoking the GPU, measuring use); deciding who gets what and talking to the
agents is left to a coordinator (a human or a coordinating agent).

## Model

- **Agents** are registered by name with a **weight** (priority) and,
  optionally, a **session id**: the value of `CLAUDE_CODE_HOST_SESSION_ID` in
  that Claude session's environment. Every process carrying that id, plus all
  descendants, is moved into the agent's systemd slice `acc-<name>.slice`
  automatically, including processes started later or after a session restart.
- **Cores, not threads.** An agent always holds whole physical cores, i.e.
  every hardware thread (hyperthread sibling) of each core. Core indices come
  from `/sys/devices/system/cpu/*/topology`.
- **Pinning** uses CPU affinity on every thread in the agent's slice, so
  agents never share cores. This needs no root. A process an agent pins to a
  *subset* of its own CPUs keeps that pinning.
- An agent holding **0 cores** runs at idle priority (`CPUWeight=idle`) on
  unallocated cores, or on all cores if none are free.
- **GPU** memory is a per-agent budget in MiB. GPU processes of an agent whose
  budget is 0 receive SIGTERM, then SIGKILL after a grace period. Exceeding a
  non-zero budget is logged, not punished (consumer GPUs cannot enforce
  VRAM limits).
- **Pause** revokes all GPU budgets (GPU processes get SIGTERM, then SIGKILL
  after the grace period), then freezes every agent's whole slice: sessions
  and jobs alike stop using CPU. Allocations are left as they are. **Resume**
  thaws the slices and restores the GPU budgets.
- Jobs started with `acc run --on-pause freeze` are also frozen whenever their
  agent holds no cores (for example after lending them all); other jobs keep
  running at idle priority.
- A **monitor** (`acc-monitor.service`, a systemd user service) re-applies
  everything every few seconds and records CPU and GPU use per agent.

State lives in `~/.local/state/acc/` (`state.json`, `events.jsonl`,
`usage.jsonl`); override it with `ACC_STATE_DIR`.

## Install

Requirements: Linux with cgroup v2 and systemd (user manager), Python 3.11+.
`nvidia-smi` is optional and enables the GPU features.

```bash
git clone https://github.com/goldenratio1618/agent-compute-coordinator
cd agent-compute-coordinator
bin/acc install          # links ~/.local/bin/acc and starts acc-monitor.service
python3 -m unittest discover -s tests
```

## Coordinator commands

```bash
acc agent add research --title "Research runs" --weight 60 --session local_...
acc agent add game --title "Game dev" --weight 20 --session local_...
acc rebalance --gpu      # split all cores (and the GPU pool) by weight
acc status               # allocation, 1 min / 10 min utilization, GPU use
acc top                  # live per-agent use plus the busiest unmanaged processes
acc set game 1         # resize (shrink one agent before growing another)
acc set training --cores 7-9
acc lend research game 2 02:35   # core 2 goes to game, back to research at 02:35 (or +45m)
acc return 2             # end a loan early
acc gpu training 4096     # VRAM budget in MiB; 0 revokes GPU access
acc pause                # the human takes the machine: stop agent GPU work, freeze all agents
acc resume
acc log -n 50            # allocation, pause, adoption and GPU events
acc policy gpu_grace_seconds 40
acc agent set game --weight 30
acc agent remove game
```

Reallocation is deliberately manual: a coordinator should check with the
affected agents before shrinking them and tell them their new allocation.
`acc status` and `acc top` show who is leaving compute idle.

## Agent commands

```bash
acc mine                 # my cores, CPU ids, thread count, GPU budget, pause state
acc mine --threads       # just the number, for sizing worker pools
acc run --on-pause freeze -- python bench.py   # a job that should stop, not crawl, when I hold no cores
```

`acc run` puts the command in its own scope in the agent's slice, pins it,
and sets `ACC_AGENT`, `ACC_CPUS`, `ACC_THREADS`, `ACC_GPU_MIB` and (unless
already set) `OMP_NUM_THREADS` and similar variables. A job gets SIGTERM
before losing GPU access, so long GPU jobs should checkpoint on SIGTERM.

Thread-count variables are read once at start-up, so a job started before an
allocation change keeps its old pool size. It still runs only on the new
CPUs; restart it to resize the pool.

## Desktop reserve

While someone is using the desktop, the monitor can keep a few CPUs free of
agents so the desktop stays responsive:

```bash
acc policy desktop_cpus 14            # cpulist; empty disables the reserve
acc policy desktop_idle_minutes 30    # restart acc-monitor.service to apply
```

The monitor learns about keyboard, mouse and touch input from the Wayland
compositor's `ext_idle_notifier_v1` protocol (KWin, sway, Hyprland and others;
no extra permissions needed). On any input the reserved CPUs are removed from
every agent's allocation at once. After `desktop_idle_minutes` without input
they are given back. Desktop processes are not pinned there: they keep running
anywhere, and the reserve only guarantees that agents leave those CPUs idle.
An agent never loses its last CPU to the reserve. `acc status` shows the
state, and `acc mine` reports CPUs without the reserve, so agents that size
pools from it see the change.

## Power modes

On machines whose power draw has to be limited, the monitor can switch a
power profile as the situation changes. It picks one of four modes:

| Mode | When |
|---|---|
| `gaming` | paused (the human has the machine) |
| `agent-gpu` | an agent has a process on the GPU |
| `default` | the desktop user is active (see the desktop reserve) |
| `away` | otherwise |

and runs `power_mode_cmd` with the mode name appended whenever the mode
changes (retrying each pass until the command succeeds):

```bash
acc policy power_mode_cmd "/usr/local/bin/set-power-profile"   # empty disables
```

`acc status` shows the current mode; `acc log` records each switch.

## Claude plan usage

`tools/claude_usage_wait.py` waits for Claude plan usage to cross a
threshold, using the samples the Claude desktop app records about every 15
minutes in `~/.config/Claude/plan-usage-history.json`. It prints one line and
exits, so a coordinating agent can run it in the background and be woken only
when it matters:

```bash
tools/claude_usage_wait.py --above 99   # exits once any limit window is >= 99%
tools/claude_usage_wait.py --below 90   # exits once usage has reset
tools/claude_usage_wait.py --show
```

The app sometimes stops recording for hours. With `--above`, such a gap is
tolerated until usage, rising at the fastest rate seen so far (`--max-rate`,
12 percentage points per hour), could have reached the threshold; then the
watcher exits with status 2 so usage can be checked another way.
`--checked PCT` gives it a figure just read elsewhere (for example the app's
usage card), which counts as a sample taken at start-up. It does not track
per-model weekly limits, which the app does not record in that file.

## Limits

- Only processes in agent slices are pinned. Other software (desktop, browser,
  games) can still run on any core; `acc top` shows how much.
- Freezing stops a job but not the wall clock: any timing that spans a pause is
  invalid either way. A frozen Claude session cannot answer messages until it
  is thawed; they are delivered afterwards.
- If your systemd delegates the `cpuset` controller to user managers, kernel
  cpusets (`AllowedCPUs=`) would be a stricter alternative to affinity; most
  distributions do not delegate it by default, and `acc` does not use it.

## License

MIT
