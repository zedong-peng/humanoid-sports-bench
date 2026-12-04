import time
import unittest

from sports_bench.runner import DEFAULT_POLICY, run


def slow_policy(obs, info):
    time.sleep(20)
    return obs["target"]


class RunnerTests(unittest.TestCase):
    def test_slow_policy_does_not_pause_physics_or_partner(self):
        record = run("table_tennis", __name__ + ":slow_policy", DEFAULT_POLICY,
                     vision=False, seed=5, realtime=True, seconds=.16)
        self.assertEqual(record["status"], "diagnostic")
        self.assertEqual(record["sim_seconds"], .16)
        self.assertEqual(record["actions_applied"]["athlete_1"], 0)
        self.assertGreater(record["actions_applied"]["athlete_2"], 0)
        self.assertFalse(record["physical_complete"])
        self.assertEqual(record["rally"]["returns"], 0)
        self.assertTrue(record["rally"]["courtside_start"])
