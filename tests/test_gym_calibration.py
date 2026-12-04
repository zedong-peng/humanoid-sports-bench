import unittest

import gymnasium as gym
import mujoco
import numpy as np

from sports_bench.gym.env import EmbodiedGym
from sports_bench.gym.pickup import PickupReturn
from sports_bench.gym.weights import DUMBBELL_MM, dumbbell_name
from tools.compare_rigid import measure, mujoco_rig


class CalibrationTests(unittest.TestCase):
    def test_compiled_geometry_and_adjustment(self):
        env = EmbodiedGym()
        self.addCleanup(env.close)
        m, d = env.model, env.data
        _, defaults = env.reset()
        for kg, (length_mm, height_mm) in DUMBBELL_MM.items():
            name = dumbbell_name(kg, "left")
            heads = []
            for side in (-1, 1):
                geom = m.geom(f"{name}_head_{side}")
                mesh = geom.dataid[0]
                first = m.mesh_vertadr[mesh]
                points = m.mesh_vert[first : first + m.mesh_vertnum[mesh]]
                heads.extend(
                    points @ d.geom(geom.id).xmat.reshape(3, 3).T + d.geom(geom.id).xpos
                )
            span = np.ptp(heads, axis=0) * 1000
            np.testing.assert_allclose(span[[0, 2]], [length_mm, height_mm], atol=0.01)
            self.assertAlmostEqual(2 * m.geom(name + "_grip").size[1], 0.115)
        self.assertAlmostEqual(
            d.geom("bench_pad").xpos[2] + m.geom("bench_pad").size[2], 0.44
        )
        for rest in (0.75, 1.10):
            env.reset(
                options={
                    "bench_rest_m": rest,
                    "contact_mu": {
                        "dumbbell_floor": 0.4,
                        "finger_pad": 0.86,
                        "bar_sleeve": 0.13,
                    },
                }
            )
            self.assertAlmostEqual(
                d.geom("bench_hook_left_bed").xpos[2]
                + m.geom("bench_hook_left_bed").size[2],
                rest,
            )
            self.assertAlmostEqual(d.body("bench_bar").xpos[2], rest + 0.015)
            self.assertEqual(len(env._floor_pairs), 40)
            self.assertEqual(len(env._sleeves), 8)
            np.testing.assert_allclose(m.pair_friction[env._floor_pairs, :2], 0.4)
            np.testing.assert_allclose(m.geom_friction[env.fingers, 0], 0.86)
            np.testing.assert_allclose(m.geom_friction[env._sleeves, 0], 0.13)
        self.assertEqual(env.reset()[1], defaults)
        for invalid in (
            {"bench_rest_m": 0.78},
            {"contact_mu": {"finger_pad": -1}},
            {"contact_mu": {"unknown": 1}},
        ):
            with self.assertRaises(ValueError):
                env.reset(options=invalid)
        left, right = d.geom("cable_base_left"), d.geom("cable_base_right")
        self.assertAlmostEqual(
            right.xpos[0] - left.xpos[0] + 2 * m.geom("cable_base_right").size[0], 1.42
        )
        self.assertAlmostEqual(2 * m.geom("cable_base_right").size[1], 1.40)
        self.assertAlmostEqual(
            d.geom("cable_cap_left").xpos[2] + m.geom("cable_cap_left").size[2], 2.20
        )
        self.assertAlmostEqual(
            d.geom("smith_crosshead").xpos[2] + m.geom("smith_crosshead").size[2], 2.357
        )
        self.assertAlmostEqual(2 * m.geom("smith_base_1").size[1], 1.26)
        self.assertEqual(
            sum(m.geom(i).name.startswith("smith_peg_") for i in range(m.ngeom)), 26
        )

    def test_rigid_body_drop_force_and_slip(self):
        for mu in (0.4, 0.8):
            with mujoco_rig(mu) as rig:
                trial = measure(rig)
            self.assertAlmostEqual(trial["mass_from_impulse_kg"], 5, places=5)
            self.assertAlmostEqual(trial["drop_in_100ms_m"], 0.04905, delta=0.0015)
            self.assertAlmostEqual(trial["rest_center_height_m"], 0.05, delta=0.001)
            low, high = trial["breakaway_bracket_N"]
            self.assertAlmostEqual((low + high) / 2, 5 * 9.81 * mu, delta=0.5)

    def test_pickup_task_entry_and_timeout(self):
        env = gym.make(
            "sports_bench:EmbodiedGym-PickupReturn-v0", max_steps=3, side="right"
        )
        self.addCleanup(env.close)
        obs, info = env.reset(seed=5)
        self.assertEqual(info["target_dumbbell"], "dumbbell_2p5kg_right")
        for _ in range(3):
            obs, reward, term, trunc, info = env.step(obs["target"])
        self.assertEqual(
            (reward, term, trunc, info["outcome"]), (0, False, True, "timeout")
        )
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(obs["target"])

    def test_hold_transfer_then_release_and_drop_rejection(self):
        env = PickupReturn()
        self.addCleanup(env.close)
        judge = env
        env.reset()
        mujoco.mj_step(env.model, env.data, nstep=1500)
        self.assertAlmostEqual(judge._contacts()[3], judge.weight, delta=0.15)
        raised = np.array([0, 0, 0.12])
        at_home = np.zeros(3)

        def sample(pos, grasp, jaw_contact, support, rail):
            judge._score(True, pos, grasp, jaw_contact, support, rail, 0.0, 0.0)

        for _ in range(50):
            sample(raised, True, True, judge.weight, 0.0)
        self.assertEqual(judge.phase, "return")
        sample(at_home, False, False, 0.0, judge.weight)
        self.assertEqual(judge.outcome, "released_early")
        env.reset()
        for _ in range(50):
            sample(raised, True, True, judge.weight, 0.0)
        sample(at_home, True, True, 0.0, judge.weight)
        for _ in range(25):
            sample(at_home, False, False, 0.0, judge.weight)
        self.assertEqual(judge.outcome, "success")
