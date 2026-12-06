import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from acc import enforce, state  # noqa: E402


def make(paused=False):
    data = state.empty()
    data["agents"] = {"a": state.new_agent("A", 60, None), "b": state.new_agent("B", 20, None)}
    data["agents"]["a"]["cores"] = [0, 1]
    data["agents"]["b"]["cores"] = [3, 4, 5]          # core 5 is on loan from a
    data["loans"] = [{"core": 5, "lender": "a", "borrower": "b", "until": time.time() - 1}]
    if paused:
        data["paused"] = {"since": 0, "keep": 2, "snapshot": {
            "a": {"cores": [0, 1], "gpu_mib": 0}, "b": {"cores": [3, 4, 5], "gpu_mib": 0}}}
        data["agents"]["b"]["cores"] = [3]
    return data


class Loans(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["ACC_STATE_DIR"] = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_expired_loan_returns_core(self):
        data = make()
        enforce.expire_loans(data)
        self.assertEqual(data["agents"]["a"]["cores"], [0, 1, 5])
        self.assertEqual(data["agents"]["b"]["cores"], [3, 4])
        self.assertEqual(data["loans"], [])

    def test_unexpired_loan_kept(self):
        data = make()
        data["loans"][0]["until"] = time.time() + 60
        self.assertEqual(enforce.expire_loans(data), [])
        self.assertEqual(len(data["loans"]), 1)

    def test_expiry_during_pause_goes_to_snapshot(self):
        data = make(paused=True)
        data["agents"]["b"]["cores"] = [5]                 # paused on the lent core
        enforce.expire_loans(data)
        snap = data["paused"]["snapshot"]
        self.assertEqual(snap["a"]["cores"], [0, 1, 5])
        self.assertEqual(snap["b"]["cores"], [3, 4])
        self.assertEqual(data["agents"]["a"]["cores"], [0, 1])  # no growth while paused
        self.assertEqual(data["agents"]["b"]["cores"], [5])  # paused layout kept


if __name__ == "__main__":
    unittest.main()
