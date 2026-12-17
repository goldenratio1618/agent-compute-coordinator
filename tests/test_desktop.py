import os
import sys
import tempfile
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


class PowerMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["ACC_STATE_DIR"] = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_modes(self):
        data = make(True, "")
        self.assertEqual(enforce.power_mode(data, []), "default")
        data["desktop"]["active"] = False
        self.assertEqual(enforce.power_mode(data, []), "away")
        data["paused"] = {"since": 0, "gpu_mib": {}}
        self.assertEqual(enforce.power_mode(data, []), "gaming")

    def test_agent_gpu_only_for_agent_processes(self):
        data = make(True, "")
        self.assertEqual(enforce.power_mode(data, [(os.getpid(), 100)]), "default")  # not in an agent slice
        orig = system.agent_of_pid
        system.agent_of_pid = lambda pid: "a"
        try:
            self.assertEqual(enforce.power_mode(data, [(1234, 100)]), "agent-gpu")
            data["paused"] = {"since": 0, "gpu_mib": {}}
            self.assertEqual(enforce.power_mode(data, [(1234, 100)]), "gaming")
        finally:
            system.agent_of_pid = orig

    def test_command_runs_only_on_change(self):
        data = make(True, "")
        calls = []
        orig = system.run_power_cmd
        system.run_power_cmd = lambda cmd, mode: calls.append(mode)
        try:
            self.assertEqual(enforce.apply_power_mode(data, []), [])  # no command configured
            data["policy"]["power_mode_cmd"] = "set-mode"
            enforce.apply_power_mode(data, [])
            enforce.apply_power_mode(data, [])
            data["desktop"]["active"] = False
            enforce.apply_power_mode(data, [])
        finally:
            system.run_power_cmd = orig
        self.assertEqual(calls, ["default", "away"])
        self.assertEqual(data["power_mode"], "away")


class WireFormat(unittest.TestCase):
    def test_string_round_trip(self):
        raw = idle._string("wl_seat")
        self.assertEqual(len(raw) % 4, 0)
        self.assertEqual(idle._read_string(raw + b"tail", 0), ("wl_seat", len(raw)))


if __name__ == "__main__":
    unittest.main()
