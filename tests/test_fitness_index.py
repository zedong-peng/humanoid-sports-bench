"""Verify three-suite main-index aggregation, profile matching, and archived Dex3-1 baselines."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.fitness_index import CONTROLLERS, DEFAULT_RECORDS, report, report_directory

BASELINES = Path(__file__).resolve().parents[1] / "notes/2026-12-02-dex3/baselines"


def _copy_completed_records(directory, scores):
    paths = {}
    for suite, score in scores.items():
        record = json.loads((BASELINES / DEFAULT_RECORDS[suite, "pd"]).read_bytes())
        card = record["scorecard"]
        if score is not None:
            card["complete"] = True
            card["returned"] = True
            card["normalized"] = score
            card["ended"] = "returned"
        target = directory / f"{suite}.json"
        target.write_text(json.dumps(record), encoding="utf-8")
        paths[suite] = target
    return paths


class FitnessIndexTests(unittest.TestCase):
    def test_archived_dex3_baselines_match_main_index(self):
        result = report_directory(BASELINES)
        self.assertEqual(result["suites"], ["nfl", "aft", "nba"])
        self.assertEqual(result["robot"], "unitree-g1-edu-29-dex3-1-v1")
        self.assertEqual(result["sensor_profile"], "g1-29dof-d435i-usb3-mid360-v1")
        self.assertEqual(set(result["controllers"]), set(CONTROLLERS))
        for name in CONTROLLERS:
            entry = result["controllers"][name]
            self.assertEqual(entry["coverage"], 0)
            self.assertEqual(entry["required"], 3)
            self.assertIsNone(entry["index"])
            self.assertEqual(set(entry["records"]), {"nfl", "aft", "nba"})
        self.assertEqual(result["controllers"]["groot17"]["records"]["nfl"]["record_type"], "observation_window")
        self.assertIn("vertical", result["controllers"]["groot17"]["records"]["nfl"]["arrivals_s"])
        self.assertIsNotNone(result["controllers"]["pi05"]["controller_profile"]["checkpoint_sha256"])
        archived = BASELINES / "main-index.json"
        if archived.exists():
            self.assertEqual(json.loads(archived.read_bytes()), result)

    def test_complete_and_partial_three_suite_aggregation(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            full = report(_copy_completed_records(directory, {"nfl": 45.0, "aft": 60.0, "nba": 75.0}))
            self.assertEqual(full["coverage"], 3)
            self.assertEqual(full["required"], 3)
            self.assertAlmostEqual(full["index"], 60.0)
            self.assertEqual(full["suites"], {"nfl": 45.0, "aft": 60.0, "nba": 75.0})

            partial = report(_copy_completed_records(directory, {"nfl": 45.0, "aft": 60.0, "nba": None}))
            self.assertEqual(partial["coverage"], 2)
            self.assertIsNone(partial["index"])
            self.assertEqual(partial["suites"], {"nfl": 45.0, "aft": 60.0})

    def test_rejects_mismatched_profile_wrong_suite_and_invalid_window(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            paths = _copy_completed_records(directory, {"nfl": 50.0, "aft": 50.0, "nba": 50.0})

            # Wrong suite passed to NFL slot.
            with self.assertRaisesRegex(ValueError, "different suite"):
                report({"nfl": paths["nba"]})

            # Mismatched controller profile across suites.
            altered = json.loads(paths["aft"].read_bytes())
            altered["scorecard"]["robot"] = "other-robot"
            bad_robot = directory / "bad-robot.json"
            bad_robot.write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs"):
                report({"nfl": paths["nfl"], "aft": bad_robot})

            # Observation window claiming a final complete score.
            window = json.loads(paths["nfl"].read_bytes())
            window["record_type"] = "observation_window"
            bad_window = directory / "bad-window.json"
            bad_window.write_text(json.dumps(window), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "observation window"):
                report({"nfl": bad_window})

            # Unknown record_type.
            unknown = json.loads(paths["nfl"].read_bytes())
            unknown["record_type"] = "synthetic"
            bad_kind = directory / "bad-kind.json"
            bad_kind.write_text(json.dumps(unknown), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown record_type"):
                report({"nfl": bad_kind})
