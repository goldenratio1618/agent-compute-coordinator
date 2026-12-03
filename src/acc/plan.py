"""Pure allocation arithmetic: no I/O, fully unit-tested.

Cores are identified by *core index* (0..N-1, see topology.core_map); an
agent always receives every hardware thread of each core it holds.
"""

from __future__ import annotations


class PlanError(ValueError):
    pass


def proportional(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Split `total` whole cores across agents in proportion to `weights`.

    Largest-remainder rounding; every agent with a positive weight gets at
    least one core when `total` allows it. Agents with weight <= 0 get 0.
    """
    names = [n for n, w in weights.items() if w > 0]
    counts = {n: 0 for n in weights}
    if total <= 0 or not names:
        return counts
    wsum = sum(weights[n] for n in names)
    exact = {n: total * weights[n] / wsum for n in names}
    for n in names:
        counts[n] = int(exact[n])
    leftover = total - sum(counts.values())
    by_remainder = sorted(names, key=lambda n: (-(exact[n] - counts[n]), -weights[n], n))
    for n in by_remainder[:leftover]:
        counts[n] += 1
    if total >= len(names):
        for n in names:
            if counts[n] == 0:
                donor = max((m for m in names if counts[m] > 1),
                            key=lambda m: (counts[m] - exact[m], counts[m]))
                counts[donor] -= 1
                counts[n] = 1
    return counts


def assign(current: dict[str, list[int]], targets: dict[str, int], ncores: int) -> dict[str, list[int]]:
    """Choose concrete cores for each agent, moving as few as possible.

    Shrinking agents keep their lowest-numbered cores; growing agents take the
    free cores nearest to the ones they already hold. Agents are served in the
    iteration order of `targets` (callers pass highest priority first).
    """
    if any(t < 0 for t in targets.values()):
        raise PlanError("negative core count")
    if sum(targets.values()) > ncores:
        raise PlanError(f"requested {sum(targets.values())} cores but only {ncores} exist")
    result: dict[str, list[int]] = {}
    used: set[int] = set()
    for name, t in targets.items():
        keep = [c for c in sorted(current.get(name, [])) if c < ncores and c not in used][:t]
        result[name] = keep
        used.update(keep)
    free = [c for c in range(ncores) if c not in used]
    for name, t in targets.items():
        held = result[name]
        while len(held) < t:
            pick = min(free, key=lambda c: (min((abs(c - h) for h in held), default=0), c))
            free.remove(pick)
            held.append(pick)
        held.sort()
    return result


def pause_targets(current: dict[str, list[int]], weights: dict[str, float], keep: int) -> dict[str, int]:
    """Core counts while paused: `keep` cores in total, split by weight among
    agents that currently hold cores, never more than an agent already has."""
    holders = {n: weights.get(n, 0) or 1 for n, cores in current.items() if cores}
    counts = proportional(min(keep, sum(len(c) for c in current.values())), holders)
    return {n: min(counts.get(n, 0), len(current.get(n, []))) for n in current}


def affinity_target(cur: set[int], allowed: set[int], previous: set[int] | None, all_cpus: set[int]) -> set[int] | None:
    """Decide the affinity for one thread; None means leave it alone.

    A thread whose affinity is the machine default, or what acc last applied,
    follows the allocation exactly. A thread an agent deliberately pinned to a
    subset of its allocation keeps that pinning; if the allocation shrank under
    it, it keeps whatever part survives. Any other pin (made outside acc's
    allocation, e.g. under older manual rules) is replaced by the allocation.
    """
    if cur == allowed:
        return None
    inherited = cur == all_cpus or (previous is not None and cur == previous)
    if inherited:
        return set(allowed)
    if cur <= allowed:
        return None
    if previous is not None and cur <= previous:
        return (cur & allowed) or set(allowed)
    return set(allowed)


def parse_cpulist(text: str) -> list[int]:
    out: list[int] = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def format_cpulist(items) -> str:
    vals = sorted(set(items))
    if not vals:
        return "-"
    runs, start, prev = [], vals[0], vals[0]
    for v in vals[1:]:
        if v == prev + 1:
            prev = v
            continue
        runs.append((start, prev))
        start = prev = v
    runs.append((start, prev))
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)
