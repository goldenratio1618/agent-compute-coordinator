import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from acc import enforce, idle, state, system  # noqa: E402


def make(active: bool, reserve: str) -> dict:
    data = state.empty()
    data["agents"] = {"a": state.new_agent("A", 60, None), "b": state.new_agent("B", 20, None)}
    data["agents"]["a"]["cores"] = [0, 1]
    data["agents"]["b"]["cores"] = [2]
    data["policy"]["desktop_cpus"] = reserve
    data["desktop"]["active"] = active
    return data


class DesktopReserve(unittest.TestCase):
    def setUp(self):
        self.a_cpus = system.cpus_of([0, 1])
        self.b_cpus = system.cpus_of([2])
        self.spare = min(system.cpus_of([1]))

    def test_reserve_only_while_active(self):
        data = make(False, str(self.spare))
        self.assertEqual(enforce.effective_cpus(data, "a"), self.a_cpus)
        data["desktop"]["active"] = True
        self.assertEqual(enforce.effective_cpus(data, "a"), self.a_cpus - {self.spare})
        self.assertEqual(enforce.effective_cpus(data, "b"), self.b_cpus)

    def test_never_takes_last_cpu(self):
        data = make(True, ",".join(map(str, self.b_cpus)))
        self.assertEqual(enforce.effective_cpus(data, "b"), self.b_cpus)

    def test_empty_policy(self):
        self.assertEqual(enforce.effective_cpus(make(True, ""), "a"), self.a_cpus)


class GameTarget(unittest.TestCase):
    def test_only_while_paused(self):
        data = make(False, "")
        self.assertIsNone(enforce.game_target(data))
        data["paused"] = {"since": 0, "keep": 3, "snapshot": {}}
        held = system.cpus_of([0, 1, 2])
        self.assertEqual(enforce.game_target(data), system.all_cpus() - held)

    def test_idle_agents_do_not_hold_cpus(self):
        data = make(False, "")
        data["agents"]["b"]["cores"] = []
        data["paused"] = {"since": 0, "keep": 2, "snapshot": {}}
        self.assertEqual(enforce.game_target(data), system.all_cpus() - system.cpus_of([0, 1]))

    def test_includes_desktop_reserve(self):
        spare = min(system.cpus_of([1]))
        data = make(True, str(spare))
        data["paused"] = {"since": 0, "keep": 3, "snapshot": {}}
        self.assertIn(spare, enforce.game_target(data))


class WireFormat(unittest.TestCase):
    def test_string_round_trip(self):
        raw = idle._string("wl_seat")
        self.assertEqual(len(raw) % 4, 0)
        self.assertEqual(idle._read_string(raw + b"tail", 0), ("wl_seat", len(raw)))


if __name__ == "__main__":
    unittest.main()
