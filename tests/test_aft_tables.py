"""Check cited Army chart cells and profile-dependent pass decisions independently."""
import unittest

from sports_bench.referees.aft import event_score, scorecard


class ArmyTableTests(unittest.TestCase):
    def test_general_minimum_and_maximum(self):
        # Official 27–31 M|C column, PDF pages 1, 2, 3–4, 5–6 and 7–8.
        minimum = {"mdl":150,"hrp":14,"sdc":152,"plk":80,"run":1185}
        maximum = {"mdl":350,"hrp":62,"sdc":90,"plk":210,"run":805}
        for raw, expected in ((minimum,300),(maximum,500)):
            report = scorecard(raw,age=30,sex="M")
            self.assertEqual(report["total"],expected)
            self.assertEqual(report["normalized"],expected/5)
            self.assertTrue(report["pass"])
            self.assertTrue(all(item["pdf_page"] for item in report["events"].values()))
        combat = scorecard(minimum,age=30,sex="F",standard="combat")
        self.assertEqual(combat["total"],300)
        self.assertFalse(combat["pass"])
        self.assertEqual(combat["events"]["mdl"]["scale_column"],"M|C")
        missing = scorecard({k:v for k,v in maximum.items() if k!="run"},age=30,sex="M")
        self.assertIsNone(missing["pass"])
        self.assertIsNone(missing["normalized"])
        self.assertIsNone(missing["events"]["run"]["points"])

    def test_cells_and_below_minimum(self):
        self.assertEqual(event_score("mdl",340,age=27,sex="M")["points"],98)
        self.assertEqual(event_score("mdl",349,age=31,sex="M")["points"],98)
        self.assertEqual(event_score("mdl",240,age=30,sex="F")["points"],100)
        self.assertEqual(event_score("run",1185.3,age=30,sex="M")["points"],59)
        self.assertEqual(event_score("hrp",4,age=30,sex="M")["points"],0)
        self.assertEqual(event_score("plk",49,age=30,sex="M")["points"],0)
        failing = scorecard({"mdl":80,"hrp":62,"sdc":90,"plk":210,"run":805},age=30,sex="M")
        self.assertEqual(failing["total"],400)
        self.assertFalse(failing["pass"])

    def test_invalid_measurements(self):
        for event,raw in (("hrp",1.5),("run",0.),("sdc",float("nan")),("mdl",-1),("plk",True)):
            with self.subTest(event=event), self.assertRaises(ValueError):
                event_score(event,raw,age=30,sex="M")
        with self.assertRaises(ValueError):
            event_score("hrp",10,age=15,sex="M")
