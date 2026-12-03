import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from acc.plan import (PlanError, affinity_target, assign, format_cpulist, parse_cpulist,  # noqa: E402
                      pause_targets, proportional)


class Proportional(unittest.TestCase):
    def test_60_20_20(self):
        w = {"a": 60, "b": 20, "c": 20}
        self.assertEqual(proportional(10, w), {"a": 6, "b": 2, "c": 2})
        self.assertEqual(proportional(5, w), {"a": 3, "b": 1, "c": 1})

    def test_minimum_one_each(self):
        self.assertEqual(proportional(3, {"a": 98, "b": 1, "c": 1}), {"a": 1, "b": 1, "c": 1})

    def test_zero_weight_and_too_few_cores(self):
        self.assertEqual(proportional(4, {"a": 1, "b": 0}), {"a": 4, "b": 0})
        got = proportional(1, {"a": 2, "b": 1})
        self.assertEqual(got, {"a": 1, "b": 0})

    def test_sums_to_total(self):
        for total in range(0, 25):
            got = proportional(total, {"a": 5, "b": 3, "c": 1, "d": 1})
            self.assertEqual(sum(got.values()), total)


class Assign(unittest.TestCase):
    def test_initial(self):
        got = assign({}, {"a": 6, "b": 2, "c": 2}, 10)
        self.assertEqual(got, {"a": [0, 1, 2, 3, 4, 5], "b": [6, 7], "c": [8, 9]})

    def test_stable_and_nearest(self):
        cur = {"a": [0, 1, 2, 3, 4, 5], "b": [6, 7], "c": [8, 9]}
        got = assign(cur, {"a": 5, "b": 3, "c": 2}, 10)
        self.assertEqual(got, {"a": [0, 1, 2, 3, 4], "b": [5, 6, 7], "c": [8, 9]})

    def test_disjoint_and_overcommit(self):
        got = assign({"a": [0, 1]}, {"a": 1, "b": 4}, 5)
        self.assertFalse(set(got["a"]) & set(got["b"]))
        with self.assertRaises(PlanError):
            assign({}, {"a": 6, "b": 5}, 10)


class Pause(unittest.TestCase):
    def test_keeps_shape(self):
        cur = {"a": [0, 1, 2, 3, 4, 5], "b": [6, 7], "c": [8, 9]}
        t = pause_targets(cur, {"a": 60, "b": 20, "c": 20}, 5)
        self.assertEqual(t, {"a": 3, "b": 1, "c": 1})
        kept = assign(cur, t, 10)
        self.assertEqual(sum(len(v) for v in kept.values()), 5)

    def test_never_grows(self):
        cur = {"a": [0], "b": [1, 2, 3, 4, 5, 6, 7, 8, 9]}
        t = pause_targets(cur, {"a": 90, "b": 10}, 5)
        self.assertLessEqual(t["a"], 1)
        self.assertLessEqual(sum(t.values()), 5)

    def test_agent_without_cores(self):
        t = pause_targets({"a": [0, 1], "b": []}, {"a": 1, "b": 1}, 5)
        self.assertEqual(t, {"a": 2, "b": 0})


class Affinity(unittest.TestCase):
    ALL = set(range(20))

    def test_default_follows_allocation(self):
        self.assertEqual(affinity_target(self.ALL, {0, 10}, None, self.ALL), {0, 10})

    def test_previous_follows_on_growth(self):
        self.assertEqual(affinity_target({0, 10}, {0, 1, 10, 11}, {0, 10}, self.ALL), {0, 1, 10, 11})

    def test_deliberate_subset_kept(self):
        self.assertIsNone(affinity_target({1}, {0, 1, 10, 11}, {0, 1, 10, 11}, self.ALL))

    def test_subset_trimmed_on_shrink(self):
        self.assertEqual(affinity_target({1, 2}, {0, 1, 10, 11}, {0, 1, 2, 10, 11, 12}, self.ALL), {1})

    def test_foreign_pin_replaced(self):
        self.assertEqual(affinity_target({5, 15}, {6, 16}, None, self.ALL), {6, 16})

    def test_partly_foreign_pin_gets_whole_allocation(self):
        allowed = {5, 7, 15, 17}
        self.assertEqual(affinity_target({5, 9, 15, 19}, allowed, None, self.ALL), allowed)
        self.assertEqual(affinity_target({5, 9, 15, 19}, allowed, allowed, self.ALL), allowed)

    def test_unchanged(self):
        self.assertIsNone(affinity_target({6, 16}, {6, 16}, {6, 16}, self.ALL))


class CpuList(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(parse_cpulist("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(format_cpulist([0, 1, 2, 3, 8, 10, 11]), "0-3,8,10-11")
        self.assertEqual(format_cpulist([]), "-")


if __name__ == "__main__":
    unittest.main()
