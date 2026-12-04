import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import mujoco
import numpy as np

from sports_bench.gym.strength import STATIONS
from sports_bench.gym.weights import COLLAR_MASS
from tools.strength_scorecard import scorecard

TASK = "sports_bench:EmbodiedGym-StrengthStation-v0"


class StrengthStations(unittest.TestCase):
    def test_station_starts_empty_handed_with_native_equipment(self):
        for exercise in STATIONS:
            with (
                self.subTest(exercise=exercise),
                gym.make(TASK, exercise=exercise, max_steps=1) as env,
            ):
                obs, info = env.reset(seed=0)
                room = env.unwrapped
                self.assertEqual(info["attempt_kg"], 2.5 if room.hand else 20)
                self.assertFalse(room.evidence()["robot_contact"])
                self.assertLess(room.evidence()["grip_site_to_implement_centre_m"], 1.0)
                _, _, _, truncated, _ = env.step(obs["target"])
                self.assertTrue(truncated)
                with self.assertRaises(gym.error.ResetNeeded):
                    env.step(obs["target"])
                env.reset(seed=0)
                self.assertEqual(room.evidence()["height_change_m"], 0)

    def test_matched_plates_and_collars_physically_stay_on_each_bar(self):
        for exercise in ("bench_press", "back_squat", "deadlift"):
            with (
                self.subTest(exercise=exercise),
                gym.make(TASK, exercise=exercise, plates_per_side=[10]) as env,
            ):
                obs, info = env.reset()
                room = env.unwrapped
                self.assertAlmostEqual(info["attempt_kg"], 40 + 2 * COLLAR_MASS)
                for _ in range(30):
                    env.step(obs["target"])
                    self.assertTrue(room.load_intact())
                room.data.joint("plate_10kg_left").qpos[2] += 0.10
                mujoco.mj_forward(room.model, room.data)
                self.assertFalse(room.load_intact())
                env.reset()
                self.assertTrue(room.load_intact())
        for exercise, settings in (
            ("curl_left", {"plates_per_side": [5]}),
            ("bench_press", {"plates_per_side": [5, 5]}),
            ("back_squat", {"mass_kg": 42}),
        ):
            with self.assertRaises(ValueError):
                gym.make(TASK, exercise=exercise, **settings)

    def test_fingers_on_designated_handle_and_hand(self):
        from sports_bench.gym.dex3 import DIGITS, CLOSE
        with gym.make(TASK, exercise="curl_left") as env:
            room = env.unwrapped
            for side,sign in (("right",-1),("left",1)):
                env.reset()
                m,d = room.model,room.data
                wrist=m.body(f"c1/{side}_wrist_yaw_link").id
                fingers=[m.joint(f"c1/{side}_hand_{n}_joint").qposadr[0] for n in DIGITS]
                d.qpos[fingers]=sign*CLOSE*.75
                mujoco.mj_forward(m,d)
                rot = d.xmat[wrist].reshape(3,3)
                obj = d.joint(room.name).qpos
                # The free handle's cylinder axis is local +y. Align it across the hand.
                obj[:3]=d.xpos[wrist]+rot@np.array([.11,-sign*.030,0.])
                orient=rot@np.array([[1.,0,0],[0,0,-1],[0,1,0]])
                mujoco.mju_mat2Quat(obj[3:], orient.flatten())
                mujoco.mj_forward(m,d)
                self.assertTrue(room.evidence()["robot_contact"])
                self.assertEqual(room.evidence()["gripped"],side=="left")
                obj[2]+=1.
                mujoco.mj_forward(m,d)
                self.assertFalse(room.evidence()["gripped"])


    def test_only_reviewed_supported_repetitions_contribute_mass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "test-trial.json")
            worker = dict.fromkeys(
                (
                    "model",
                    "checkpoint_revision",
                    "device",
                    "dtype",
                    "worker_sha256",
                    "versions",
                ),
                "fixture",
            )
            record = dict.fromkeys(
                (
                    "entry_point",
                    "scene_sha256",
                    "station_sha256",
                    "adapter_sha256",
                    "control_hz",
                    "homie_sha256",
                    "runner_sha256",
                    "simulation_versions",
                ),
                "fixture",
            )
            episode = {
                "exercise": "curl_left",
                "opening_mass_kg": 2.5,
                "seed": 0,
                "steps": 50,
                "chunks": [{"action_sha256": "a"}],
                "status": "requires_rep_adjudication",
                "replay": {"sha256": "b"},
            }
            record.update(worker=worker, episodes=[episode])
            path.write_text(json.dumps(record))
            self.assertIsNone(
                scorecard([path])["exercises"]["curl_left"]["best_validated_kg"]
            )
            review = {
                "exercise": "curl_left",
                "replay_sha256": "b",
                "verdict": "valid",
                "rep_start_step": 1,
                "rep_end_step": 50,
                "rationale": "test fixture",
            }
            with patch(
                "tools.strength_scorecard.replay",
                return_value={
                    "load_intact_in_interval": True,
                    "supported_steps_in_interval": 15,
                },
            ):
                self.assertEqual(
                    scorecard([path], [review])["exercises"]["curl_left"][
                        "best_validated_kg"
                    ],
                    2.5,
                )
            episode["status"] = "no_qualifying_grip"
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                scorecard([path], [review])
