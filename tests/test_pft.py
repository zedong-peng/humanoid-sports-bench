import unittest
from dataclasses import replace
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from sports_bench.referees.pft import (
    COURSE_M, HALFWAY_M, START_Y, PUSH_SUPPORT, PLANK_SUPPORT, FloorOrBar, Form,
    ThreeMileRun, event_score, session_score, select_sessions,
)
from tools.pft_route_scorecard import paired_routes


READY = Form(time=0.,floor=PUSH_SUPPORT,toe_contacts=2,other_support=False,
             elbow_degrees=175.,shoulder_above_elbow=.18,body_error=.01,
             face_down=True,foot_gap=.12,leg_load_fraction=.3,forearm_position=True,
             plank_width=True,both_grips=False,still=True,chin_clearance=-.3,
             chin_contact=False,knees_above_waist=False,swinging=False)


class PFTTests(unittest.TestCase):
    def test_dex3_station_preparations_have_legal_contacts_at_rest(self):
        from sports_bench.gym.pft import MarinePFT

        for upper, bar in (("pullup", "rack"), ("pullup", "freestanding"), ("pushup", "rack")):
            with self.subTest(upper=upper, bar=bar), MarinePFT(upper=upper, bar=bar) as env:
                env.reset(seed=0)
                frame = env.sensor.sample(env.data)
                self.assertTrue(env.initial_geometry["admitted"])
                if upper == "pullup":
                    self.assertTrue(frame.both_grips and frame.extended and frame.still)
                    self.assertFalse(frame.floor or frame.other_support)
                else:
                    self.assertTrue(frame.push_start)
                    env._station_pose("plank")
                    self.assertTrue(env.initial_geometry["admitted"])
                    self.assertTrue(env.sensor.sample(env.data).valid_plank)

    def test_route_uses_same_weights_as_the_running_preflight(self):
        source = Path(__file__).resolve().parents[1] / "notes/2026-12-02-dex3/pft"
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            copyfile(source / "run-viral.json", directory / "run-viral.json")
            route = json.loads((source / "viral-pullup.json").read_bytes())
            route["policy_file_sha256"]["student.onnx"] = "0" * 64
            (directory / "viral-pullup.json").write_text(json.dumps(route))
            with self.assertRaisesRegex(ValueError, "different controller weights"):
                paired_routes(directory, "viral")

    def test_archived_viral_routes_preserve_the_preflight_failure(self):
        source = Path(__file__).resolve().parents[1] / "notes/2026-12-02-pft"
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            for name in ("run-viral.json", "viral-pullup.json"):
                copyfile(source / name, directory / name)
            single = paired_routes(directory, "viral")
            self.assertIsNone(single["routes"]["pushup"])
            self.assertIsNone(single["selected"])
            file = directory / "viral-pushup.json"
            copyfile(source / file.name, file)
            both = paired_routes(directory, "viral")
            self.assertEqual(both["selected"]["upper"], "pullup")
            self.assertIsNone(both["selected"]["total"])
            self.assertEqual(both["routes"]["pushup"]["raw"]["pushup"], 0)
            self.assertNotEqual(both["routes"]["pushup"]["referee_sha256"], both["routes"]["pullup"]["referee_sha256"])
            altered = json.loads(file.read_bytes())
            altered["scorecard"]["events"]["pushup"]["points"] = 70
            file.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "reported points"):
                paired_routes(directory, "viral")

    def test_terminal_recovery_leaves_unreached_events_unscored(self):
        source = Path(__file__).resolve().parents[1] / "notes/2026-12-02-dex3/pft"
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            copyfile(source / "run-pd.json", directory / "run-pd.json")
            record = json.loads((source / "pd-pullup.json").read_bytes())
            card = record["scorecard"]
            del card["records"]["plank"], card["records"]["run3mi"]
            card.update(session_score("pullup", card["records"]["pullup"]["raw"], None, None))
            card["elapsed_s"] = 7200
            (directory / "pd-pullup.json").write_text(json.dumps(record))
            route = paired_routes(directory, "pd")["routes"]["pullup"]
            self.assertEqual(route["raw"], {"pullup": 0, "plank": None, "run3mi": None})
            self.assertIsNone(route["run_reason"])
            self.assertIsNone(route["total"])

    def test_cells_and_classification(self):
        for event,minimum,maximum,points in [("pullup",5,23,100),("pushup",39,84,70),
                ("plank",70,225,100),("run3mi",1680,1080,100)]:
            with self.subTest(event):
                self.assertEqual(event_score(event,minimum)["points"],40)
                self.assertEqual(event_score(event,maximum)["points"],points)
        self.assertEqual(event_score("pullup",4,"F",30)["points"],60)
        self.assertEqual(event_score("run3mi",1081)["points"],99)
        self.assertEqual(event_score("pushup",38)["points"],0)
        self.assertEqual(event_score("plank",69.4)["points"],0)
        self.assertEqual(session_score("pullup",5,70,1680)["classification"],"failed")
        self.assertEqual(session_score("pullup",4,225,1080)["classification"],"failed")
        for reps,plank,run,grade in [(5,70,1380,"third"),(5,225,1380,"second"),
                                      (23,225,1080,"first")]:
            self.assertEqual(session_score("pullup",reps,plank,run)["classification"],grade)

    def test_two_options_keep_other_events_in_same_session(self):
        pull = session_score("pullup",12,70,1680)
        push = session_score("pushup",84,225,1080)
        self.assertIs(select_sessions(pull,push),push)
        pull = session_score("pullup",23,70,1680)
        self.assertIs(select_sessions(pull,push),pull)
        self.assertEqual(pull["total"],180)
        self.assertEqual(push["total"],270)
        self.assertIsNone(session_score("pushup",84,225,None)["total"])
        self.assertIsNone(select_sessions(session_score("pullup",None,0,None),push))

    def test_dead_hang_chin_and_return(self):
        base = replace(READY,floor=frozenset(),both_grips=True)
        for corrupt in ({},{"swinging":True},{"knees_above_waist":True},{"chin_contact":True}):
            judge = FloorOrBar("pullup")
            for t in (0.,.21):
                judge.observe(replace(base,time=t))
            judge.observe(replace(base,time=.5,elbow_degrees=90.,chin_clearance=.02,**corrupt))
            self.assertEqual(judge.raw,0)
            judge.observe(replace(base,time=1.))
            self.assertEqual(judge.raw,int(not corrupt))
        judge = FloorOrBar("pullup")
        for t in (0.,.21,.35):
            judge.observe(replace(base,time=t,floor=frozenset({"left_foot"})))
        self.assertIsNone(judge.started)

    def test_pushup_depth_retest_and_after_ten(self):
        judge=FloorOrBar("pushup")
        def sample(judge,t,angle=175.,h=.18,**kw):
            judge.observe(replace(READY,time=t,elbow_degrees=angle,shoulder_above_elbow=h,**kw))
        sample(judge,0.)
        sample(judge,.5,90.,.04)
        sample(judge,1.)
        self.assertEqual(judge.reason,"first_ten_retest")
        judge=FloorOrBar("pushup")
        sample(judge,0.)
        for i in range(10):
            sample(judge,i+.5,90.,-.01)
            sample(judge,i+1.)
        sample(judge,10.5,110.,.05)
        sample(judge,11.)
        self.assertEqual((judge.raw,judge.reason),(10,None))
        sample(judge,11.5,90.,-.01,floor=PUSH_SUPPORT|{"chest"})
        sample(judge,11.6,110.,.03)
        sample(judge,12.)
        self.assertEqual(judge.raw,11)
        sample(judge,13.,floor=PUSH_SUPPORT-{"left_hand"})
        self.assertEqual(judge.reason,"lost_support_or_rest_on_floor")

    def test_plank_stop_and_source_threshold(self):
        for fault in (dict(floor=PLANK_SUPPORT|{"other"}),dict(floor=PLANK_SUPPORT-{"left_foot"}),
                      dict(body_error=.2),dict(other_support=True),dict(toe_contacts=1)):
            judge=FloorOrBar("plank")
            start=replace(READY,floor=PLANK_SUPPORT)
            judge.observe(start)
            judge.observe(replace(start,time=70.))
            judge.observe(replace(start,time=70.1,**fault))
            self.assertEqual(judge.reason,"lost_plank_form")
            self.assertEqual(event_score("plank",judge.raw)["points"],40)

    def test_surveyed_course_and_invalid_routes(self):
        race=ThreeMileRun()
        self.assertAlmostEqual(COURSE_M,4828.032)
        race.start(0.,0.,START_Y)
        speed=3.
        steps=math.ceil(COURSE_M/speed*50)
        for step in range(1,steps+1):
            t=step/50
            metres=t*speed
            x=metres if metres<=HALFWAY_M else COURSE_M-metres
            # Sample the surveyed turnaround itself between 50 Hz samples.
            if metres>=HALFWAY_M and race.phase=="outbound":
                race.observe(HALFWAY_M/speed,HALFWAY_M,START_Y)
                if t<=HALFWAY_M/speed:
                    continue
            race.observe(t,x,START_Y)
        self.assertAlmostEqual(race.finish_seconds,COURSE_M/speed,places=7)
        for x,y in [(100.,START_Y),(HALFWAY_M,START_Y+8.)]:
            race=ThreeMileRun()
            race.start(0.,0.,START_Y)
            race.observe(500.,x,y)
            race.observe(1000.,-.01,START_Y)
            self.assertIsNone(race.finish_seconds)
