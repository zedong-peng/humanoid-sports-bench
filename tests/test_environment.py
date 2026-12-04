import unittest

import numpy as np
from pettingzoo.test import parallel_api_test

from sports_bench import parallel_env
from sports_bench.env import SEATS


class ParkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = parallel_env("table_tennis")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_two_simultaneous_actions_and_same_seed_reset(self):
        obs, info = self.env.reset(seed=7)
        start = self.env.data.qpos.copy()
        self.assertTrue(self.env.report()["entrance"])
        self.assertEqual(set(obs), set(SEATS))
        actions = {s: obs[s]["target"] for s in SEATS}
        self.env.step(actions)
        once = self.env.data.qpos.copy()
        self.env.reset(seed=7)
        np.testing.assert_array_equal(start, self.env.data.qpos)
        self.env.step(actions)
        np.testing.assert_array_equal(once, self.env.data.qpos)
        self.assertTrue(self.env.report()["rally"]["courtside_start"])
        self.assertFalse(self.env.report()["physical_complete"])
        self.assertEqual(self.env.report()["rally"]["returns"], 0)
        self.assertEqual(len(info[SEATS[0]]["joint_names"]), 31)

    def test_invalid_player_two_action_leaves_both_unchanged(self):
        obs, _ = self.env.reset(seed=1)
        prior = self.env.data.ctrl.copy()
        bad = {s: obs[s]["target"].copy() for s in SEATS}
        bad[SEATS[0]][0] = .14
        bad[SEATS[1]][-1] = np.nan
        with self.assertRaises(ValueError):
            self.env.step(bad)
        self.assertEqual(self.env.data.time, 0)
        np.testing.assert_array_equal(prior, self.env.data.ctrl)

    def test_equipment_requires_physical_pickup_and_return(self):
        e = parallel_env("racket_check")
        try:
            obs, _ = e.reset()
            for _ in range(12):
                obs, *_ = e.step({s: obs[s]["target"] for s in SEATS})
            self.assertEqual(e.report()["picked_up"], [False, False])
            self.assertEqual(e.report()["returned"], [False, False])
            self.assertFalse(e.report()["physical_complete"])
        finally:
            e.close()

    def test_standard_pettingzoo_parallel_api(self):
        parallel_api_test(self.env, num_cycles=4)
