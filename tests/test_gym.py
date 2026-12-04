import unittest
from unittest.mock import patch

import gymnasium as gym
import mujoco
import numpy as np

from sports_bench.gym.build import ENTRANCE, STATIONS
from sports_bench.gym.env import EmbodiedGym
from sports_bench.gym.weights import (
    COLLAR_MASS,
    DUMBBELL_KG,
    PLATE_KG,
    dumbbell_name,
    kg_id,
)
from tools.measure_equipment import (
    Trial,
    collar_cycle,
    move_pin,
    pull_and_return,
    selector_cycle,
)
from tools.measure_gym import (
    approach_routes,
    bench_loading,
    cable_pull,
    dumbbell_cycle,
    smith_cycle,
)


class GymRoom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = EmbodiedGym()
        cls.addClassCleanup(cls.env.close)

    def test_registered_robot_stands_at_the_entrance(self):
        env = gym.make("sports_bench:EmbodiedGym-v0", max_steps=200)
        self.addCleanup(env.close)
        obs, info = env.reset(seed=4)
        self.assertEqual(len(info["joint_names"]), 43)
        self.assertEqual(len(info["finger_indices"]), 14)
        self.assertTrue(env.observation_space.contains(obs))
        e = env.unwrapped
        pelvis = e.robot.pelvis
        np.testing.assert_allclose(e.data.xpos[pelvis, :2], ENTRANCE, atol=0.005)
        target = obs["target"]
        for _ in range(200):
            obs, reward, terminated, truncated, info = env.step(target)
        self.assertTrue(info["upright"])
        self.assertTrue(truncated)
        self.assertFalse(terminated)
        self.assertEqual(reward, 0)
        self.assertGreater(e.data.xmat[pelvis, 8], 0.99)
        np.testing.assert_allclose(e.data.xpos[pelvis, :2], ENTRANCE, atol=0.02)
        self.assertAlmostEqual(e.data.time, 4.0)
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(target)

    def test_station_approaches_clear_robot_envelope(self):
        self.assertEqual(set(approach_routes(self.env)), set(STATIONS) - {"entrance"})

    def test_free_weight_inventory(self):
        e = self.env
        e.reset()
        m = e.model

        def check_free_body(name, kg):
            self.assertEqual(m.joint(name).type[0], mujoco.mjtJoint.mjJNT_FREE)
            self.assertAlmostEqual(m.body(name).mass[0], kg, places=5)

        for side in ("left", "right"):
            self.assertEqual(
                m.joint("collar_" + side).type[0], mujoco.mjtJoint.mjJNT_FREE
            )
            self.assertAlmostEqual(m.body("collar_" + side).subtreemass[0], COLLAR_MASS)
            for kg in DUMBBELL_KG:
                check_free_body(dumbbell_name(kg, side), kg)
            for kg in PLATE_KG:
                check_free_body("plate_" + kg_id(kg) + "kg_" + side, kg)
        for name in ("bench_bar", "squat_bar", "deadlift_bar"):
            check_free_body(name, 20)
        self.assertAlmostEqual(m.body("smith_carriage").subtreemass[0], 13.6)

    def test_reset_settings_are_independent_and_reversible(self):
        e = self.env
        obs, original = e.reset()
        m, d = e.model, e.data
        rest = m.tendon_range.copy()
        base = d.qpos.copy()
        _, info = e.reset(
            options={
                "stack_kg": {"left": 5, "right": 75},
                "pulley_height_m": {"left": 0.40, "right": 1.95},
                "bench_angle_deg": 75,
                "collar_stiffness_N_per_m": 120000,
                "contact_mu": {"collar_cam": 0.4},
            }
        )
        self.assertEqual(info["stack_kg"], {"left": 5, "right": 75})
        self.assertAlmostEqual(d.joint("incline_angle").qpos[0], np.deg2rad(75))
        for side, row in (("left", 1), ("right", 15)):
            self.assertAlmostEqual(
                d.body(f"cable_{side}_pin").xpos[2],
                d.body(f"cable_{side}_plate_{row}").xpos[2],
            )
            for axis in ("out", "z"):
                self.assertEqual(
                    m.joint(f"cable_{side}_pin_{axis}").type[0],
                    mujoco.mjtJoint.mjJNT_SLIDE,
                )
            self.assertEqual(m.joint(f"collar_{side}_compression").stiffness[0], 120000)
            self.assertEqual(m.geom(f"collar_{side}_cam").friction[0], 0.4)
        _, restored = e.reset()
        self.assertEqual(restored, original)
        np.testing.assert_allclose(m.tendon_range, rest)
        np.testing.assert_array_equal(base, d.qpos)
        for settings in (
            {"stack_kg": {"right": 7.5}},
            {"pulley_height_m": {"left": 2.3}},
            {"bench_angle_deg": float("nan")},
            {"collar_stiffness_N_per_m": float("inf")},
            {"contact_mu": {"collar_cam": -0.1}},
        ):
            with self.assertRaises(ValueError):
                e.reset(options=settings)
        action = obs["target"].copy()
        action[-1] = np.nan
        with self.assertRaises(ValueError):
            e.step(action)
        self.assertEqual(d.time, 0)
        np.testing.assert_array_equal(base, d.qpos)

    def test_dumbbell_return_transfers_load_to_shelf(self):
        result = dumbbell_cycle(self.env)
        self.assertGreater(result["lift_m"], 0.18)
        self.assertGreater(result["outward_m"], 0.27)
        self.assertAlmostEqual(result["jaw_support_N"], 5 * 9.81, delta=1.0)
        self.assertAlmostEqual(result["shelf_support_at_top_N"], 0.0, delta=0.05)
        self.assertLess(result["return_error_m"], 0.01)
        self.assertAlmostEqual(
            result["shelf_support_after_release_N"], 5 * 9.81, delta=1.0
        )
        self.assertAlmostEqual(result["jaw_support_after_release_N"], 0.0, delta=0.05)

    def test_loading_and_unloading_both_sleeves(self):
        result = bench_loading(self.env)
        for key, kg in (
            ("empty_support_N", 20),
            ("loaded_support_N", 40),
            ("unloaded_support_N", 20),
        ):
            self.assertAlmostEqual(result[key], kg * 9.81, delta=2)
        self.assertTrue(all(0.68 < x < 0.85 for x in result["loaded_plate_offsets_m"]))
        self.assertTrue(all(x > 1.15 for x in result["unloaded_plate_offsets_m"]))

    def test_independent_two_to_one_pulleys(self):
        for side, kg, outlet in (("left", 20, 1.30), ("right", 40, 1.45)):
            result = cable_pull(self.env, side, kg, outlet)
            self.assertGreater(result["handle_travel_m"], 0.35)
            self.assertAlmostEqual(
                result["handle_travel_m"] / result["stack_rise_m"], 2.0, delta=0.025
            )
            self.assertAlmostEqual(result["tension_N"], kg * 9.81 / 2, delta=1.2)
            self.assertLess(abs(result["unselected_motion_m"]), 0.001)
            self.assertLess(abs(result["other_stack_motion_m"]), 0.001)

    def test_collar_retains_then_releases_the_loaded_plate(self):
        with gym.make("sports_bench:EmbodiedGym-v0") as env:
            opened = collar_cycle(env, False)
            closed = collar_cycle(env, True)
        self.assertEqual(opened["axial_load_N"], closed["axial_load_N"])
        self.assertEqual(opened["load_duration_s"], closed["load_duration_s"])
        for trial in (opened, closed):
            np.testing.assert_allclose(
                trial["start_offsets_m"], [0.671, 0.711], atol=0.002
            )
            self.assertGreater(trial["collar_clearance_after_removal_m"], 0.05)
            self.assertGreater(trial["plate_clearance_after_removal_m"], 0.05)
            self.assertLess(trial["plate_return_error_m"], 0.005)
            self.assertLess(trial["collar_return_error_m"], 0.005)
            self.assertAlmostEqual(trial["plate_peg_support_N"], 10 * 9.81, delta=2)
            self.assertAlmostEqual(
                trial["collar_peg_support_N"], COLLAR_MASS * 9.81, delta=0.6
            )
        self.assertLess(opened["lever_before_rad"], 0.4)
        self.assertGreater(closed["lever_after_rad"], 2.1)
        self.assertLess(closed["released_lever_rad"], 0.3)
        self.assertLess(opened["mean_cam_normal_N"], 3)
        self.assertGreater(closed["mean_cam_normal_N"], 45)
        for key in ("plate_shift_m", "collar_shift_m"):
            self.assertGreater(opened[key], 0.06)
        self.assertLess(max(closed["peak_abs_shift_m"]), 0.003)

    def test_operate_selector_and_pull_both_sides_without_reset(self):
        with (
            gym.make("sports_bench:EmbodiedGym-v0") as env,
            patch.object(env, "reset", wraps=env.reset) as reset,
        ):
            result = selector_cycle(env)
            reset.assert_called_once()
        strokes = result["pin_motion"]
        self.assertEqual([s["stack_kg"]["left"] for s in strokes], [None, None, 40])
        self.assertTrue(all(s["stack_kg"]["right"] == 30 for s in strokes))
        self.assertGreater(strokes[0]["out_m"], 0.11)
        self.assertGreater(strokes[1]["out_m"], 0.11)
        self.assertLess(abs(strokes[2]["out_m"]), 0.003)
        self.assertAlmostEqual(
            strokes[0]["height_m"] - strokes[1]["height_m"], 4 * 0.043, delta=0.002
        )
        for key, kg in (
            ("initial_pull", 20),
            ("second_pull", 40),
            ("opposite_pull", 30),
        ):
            trial = result[key]
            self.assertEqual(trial["selected_kg"], kg)
            self.assertAlmostEqual(trial["tendon_tension_N"], kg * 9.81 / 2, delta=1.5)
            self.assertAlmostEqual(
                trial["handle_force_N"], kg * 9.81 / 2 - 0.35 * 9.81, delta=1.5
            )
            self.assertGreater(trial["handle_travel_m"], 0.3)
            self.assertAlmostEqual(trial["travel_ratio"], 2, delta=0.02)
            self.assertAlmostEqual(
                trial["head_rise_m"], trial["selected_row_rise_m"], delta=0.002
            )
            for field in (
                "max_other_stack_motion_m",
                "max_other_handle_motion_m",
                "max_unselected_motion_m",
                "max_return_error_m",
            ):
                self.assertLess(trial[field], 0.001)
        self.assertEqual(result["final_stack_kg"], {"left": 40, "right": 30})
        self.assertGreater(result["elapsed_s"], strokes[-1]["time_s"])

    def test_right_pin_at_both_end_rows(self):
        with gym.make("sports_bench:EmbodiedGym-v0") as env:
            t = Trial(env, {"stack_kg": {"right": 75}})
            t.settle(0.3)
            heavy = pull_and_return(t, "right")
            pin = t.d.body("cable_right_pin")
            z = pin.xpos[2]
            pin.xfrc_applied[2] = -8
            t.settle(0.3)
            self.assertLess(abs(z - pin.xpos[2]), 0.002)
            pin.xfrc_applied[:] = 0
            move_pin(t, "right", 5)
            light = pull_and_return(t, "right")
        for trial, kg in ((heavy, 75), (light, 5)):
            self.assertEqual(trial["selected_kg"], kg)
            self.assertAlmostEqual(trial["tendon_tension_N"], kg * 9.81 / 2, delta=2)
            self.assertAlmostEqual(trial["travel_ratio"], 2, delta=0.025)

    def test_free_selector_accepts_alignment_and_obstructs_an_offset_pin(self):
        from tools.measure_pin import insertion

        with gym.make("sports_bench:EmbodiedGym-v0", selector_guidance="free") as env:
            self.assertEqual(
                env.unwrapped.model.joint("cable_left_pin").type[0],
                mujoco.mjtJoint.mjJNT_FREE,
            )
            seated = insertion(env)
            offset = insertion(env, lateral_mm=2)
        self.assertTrue(seated["seated_after_release"])
        self.assertAlmostEqual(
            seated["pull"]["tendon_tension_N"], 40 * 9.81 / 2, delta=2
        )
        self.assertFalse(offset["seated_after_release"])
        self.assertGreater(offset["insertion_end_depth_shortfall_mm"], 100)
        self.assertEqual(offset["opposite_kg"], 30)

    def test_smith_guide_rerack_and_stops(self):
        result = smith_cycle(self.env)
        self.assertGreater(result["free_travel_m"], 0.22)
        self.assertAlmostEqual(result["guide_angle_deg"], 7, places=4)
        self.assertAlmostEqual(result["rerack_spacing_m"], 0.15, delta=0.005)
        self.assertAlmostEqual(result["rest_on_stops_height_m"], 0.3485, delta=0.005)
        self.assertAlmostEqual(result["stop_support_N"], 13.6 * 9.81, delta=2.0)
