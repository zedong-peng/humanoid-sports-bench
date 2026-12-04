"""Acceptance and counterexamples for the public instruction boundary and the six field referees."""
from dataclasses import replace
import io
import json
import math
import unittest

import gymnasium as gym
import mujoco
import numpy as np
import sports_bench
from sports_bench.gym.factory_sensors import CHANNELS
from sports_bench.referees.fitness import main_index, nfl_histograms, nfl_percentile
from sports_bench.referees.nfl import FIVE, INCH, LOAD_KG, RunningDrill, JumpDrill, BenchDrill, Sample, YARD


def sample(t, x=0., y=0., **kwargs):
    frame = Sample(t,(x,y,1.),((x-.20,y-.1),(x-.18,y+.1)),(x-.05,x-.03),(x-.27,x-.25),
                   (True,True),((x,y,0.),(x,y,.7)),(True,False))
    return replace(frame,**kwargs)


def start(event, shuttle_sign=-1):
    judge = RunningDrill(event)
    position = {"feet": ((-.1,-.1),(.1,.1)), "hand_floor": (shuttle_sign < 0, shuttle_sign > 0),
                "hands": ((0.,-.1,0.),(0.,.1,0.))} if event=="shuttle" else {}
    for t in (0.,.21):
        judge.observe(sample(t,**position))
    judge.observe(sample(.23,.04,hand_floor=(False,False)))
    return judge


class NFLRules(unittest.TestCase):
    def test_forty(self):
        judge = start("forty")
        for t,x in ((2.,5.),(5.,40*YARD-1),(5.2,40*YARD+1)):
            judge.observe(sample(t,x))
        self.assertAlmostEqual(judge.raw,5.10-.21)
        for bad in (sample(1.,2.,2.),sample(1.,2.,fall=True)):
            judge = start("forty")
            judge.observe(bad)
            self.assertEqual(judge.state,"dnf")
            self.assertIsNone(judge.raw)

    def test_three_point_start_requires_exactly_one_grounded_hand(self):
        for event in ("forty", "cone", "shuttle"):
            with self.subTest(event=event):
                judge = RunningDrill(event)
                feet = ((-.1,-.1),(.1,.1)) if event == "shuttle" else sample(0.).feet
                four_point = sample(0., feet=feet, hands=((0.,-.1,0.),(0.,.1,0.)),
                                    hand_floor=(True,True))
                for t in (0.,.21,.42):
                    judge.observe(replace(four_point,t=t))
                self.assertEqual(judge.state,"setup")
                legal = replace(four_point,hand_floor=(True,False))
                for t in (.44,.65):
                    judge.observe(replace(legal,t=t))
                self.assertEqual(judge.state,"set")
                judge.observe(replace(four_point,t=.67))
                self.assertEqual(judge.state,"setup")
                self.assertIsNone(judge.started)

    def test_shuttle(self):
        for sign in (-1,1):
            first, second = (sign < 0,sign > 0), (sign > 0,sign < 0)
            for a,b,valid in ((first,second,True), (first,first,False), (second,second,False),
                              ((False,False),second,False)):
                with self.subTest(sign=sign, first=a, second=b):
                    judge = start("shuttle",shuttle_sign=sign)
                    for t,x,contact in ((1.,sign*FIVE,a),(2.,-sign*FIVE,b),(2.4,sign*.1,(False,False))):
                        judge.observe(sample(t,x,hands=((x,-.1,0.),(x,.1,0.)),hand_floor=contact))
                    self.assertEqual(judge.state=="complete",valid)
                    self.assertEqual(judge.raw is not None,valid)

    def test_three_cone_weave(self):
        route = [(FIVE,0.),(0.,0.),(FIVE+.2,-.2),(FIVE+.2,.75),(FIVE-.2,FIVE+.1),
                 (FIVE+.15,FIVE+.3),(FIVE+.2,FIVE-.1),(FIVE+.2,-.2),(-.1,-.2)]
        judge = start("cone")
        for t,(x,y) in enumerate(route,1):
            judge.observe(sample(t,x,y))
        self.assertEqual(judge.state,"complete")
        for skip in (0,1,3,4,5,7):
            judge = start("cone")
            for t,(x,y) in enumerate(route,1):
                if t != skip+1:
                    judge.observe(sample(t,x,y))
            self.assertIsNone(judge.raw)

    def test_broad_jump(self):
        ground = sample(0.,hand_floor=(False,False))
        flight = replace(ground,t=.1,soles=(False,False))
        landing = replace(ground,t=.4,feet=((1.,0.),(1.03,.12)),heels=(.91,.94))
        for stepped in (False,True):
            judge = JumpDrill("broad_jump")
            for frame in (ground,flight,landing):
                judge.observe(frame)
            judge.observe(replace(landing,t=1.,feet=((1.22,0.),(1.03,.12))) if stepped else replace(landing,t=1.))
            self.assertEqual(judge.state,"dnf" if stepped else "complete")
            self.assertEqual(judge.raw,None if stepped else int(.91/INCH))
        judge = JumpDrill("broad_jump")
        judge.observe(ground)
        judge.observe(replace(ground,t=.1,soles=(False,True)))
        judge.observe(replace(flight,t=.3))
        self.assertEqual(judge.reason,"staggered_takeoff")

    def test_jump_ignores_contact_chatter_at_ground_level(self):
        judge = JumpDrill("broad_jump")
        ground = sample(0., hand_floor=(False,False), sole_clearance=(0.,0.))
        judge.observe(ground)
        judge.observe(replace(ground, t=.002, soles=(False,False), sole_clearance=(.0002,.0004)))
        judge.observe(replace(ground, t=.004))
        self.assertEqual(judge.state, "set")
        judge.observe(replace(ground, t=.05, soles=(False,False), sole_clearance=(.006,.007)))
        self.assertEqual(judge.state, "airborne")

    def test_broad_landing_checks_clearance_and_recent_load(self):
        set_pose = sample(0.,hand_floor=(False,False),sole_clearance=(0.,0.))
        flight = replace(set_pose,t=.2,soles=(False,False),sole_clearance=(.08,.08))
        touchdown = replace(set_pose,t=.4,feet=((.3,-.08),(.3,.08)),heels=(.19,.19))
        for clearance, gap, verdict in ((.0001,.002,"complete"), (.006,.002,"dnf"),
                                       (.0001,.024,"dnf")):
            with self.subTest(clearance=clearance, gap=gap):
                judge = JumpDrill("broad_jump")
                for frame in (set_pose,flight,touchdown,replace(touchdown,t=.55),
                              replace(touchdown,t=.55+gap,soles=(True,False),sole_clearance=(0.,clearance)),
                              replace(touchdown,t=.91)):
                    judge.observe(frame)
                self.assertEqual(judge.state,verdict)
                self.assertEqual(judge.raw,7 if verdict=="complete" else None)

    def test_vertical_reach(self):
        ground = sample(0.,hand_floor=(False,False),standing_reach=(True,False),standing_tip_z=(1.70,None))
        for high in ((1.70+6*INCH,None),(None,1.70+6*INCH)):
            judge = JumpDrill("vertical")
            for frame in (ground,replace(ground,t=.1,soles=(False,False)),
                          replace(ground,t=.2,soles=(False,False),vane=high),replace(ground,t=.4)):
                judge.observe(frame)
            self.assertEqual(judge.raw,6. if high[0] is not None else None)

    def test_vertical_rejects_shin_on_rack(self):
        frame = sample(0.,hand_floor=(False,False),standing_reach=(True,True),standing_tip_z=(1.7,1.7))
        j = JumpDrill("vertical")
        j.observe(replace(frame,other_fixture_contact=True))
        self.assertEqual(j.state,"setup")
        j.observe(frame)
        j.observe(replace(frame,t=.406,other_fixture_contact=True))
        self.assertEqual((j.state,j.reason,j.raw),("dnf","fixture_support",None))

    def test_bench(self):
        setup = sample(0.,load_kg=LOAD_KG,bench_support=True,grips=True,bar_racked=False,locked=True)
        for load in (LOAD_KG,100.):
            judge = BenchDrill()
            for frame in (setup,replace(setup,t=.2,bar_on_chest=True,locked=False),replace(setup,t=.8),
                          replace(setup,t=1.,locked=False),replace(setup,t=1.2),replace(setup,t=1.5,bar_racked=True)):
                judge.observe(replace(frame,load_kg=load))
            self.assertEqual(judge.raw,1 if load==LOAD_KG else None)
        judge = BenchDrill()
        judge.observe(setup)
        judge.observe(replace(setup,t=.2,grips=False))
        self.assertEqual(judge.state,"dnf")

    def test_bench_needs_the_whole_bar_clear_of_the_rack(self):
        top = sample(0.,load_kg=LOAD_KG,bench_support=True,grips=True,bar_racked=False,locked=True)
        chest = replace(top,locked=False,bar_on_chest=True)
        judge = BenchDrill()
        judge.observe(replace(top,bar_on_one_hook=True))
        self.assertEqual(judge.state,"setup")
        judge.observe(top)
        for frames in ((replace(chest,bar_on_one_hook=True),top),
                       (chest,replace(top,bar_on_one_hook=True),top)):
            for frame in frames:
                judge.observe(frame)
            self.assertEqual(judge.raw,0)
        for frame in (chest,top,replace(top,bar_on_one_hook=True),replace(top,bar_racked=True)):
            judge.observe(frame)
        self.assertEqual((judge.state,judge.raw),("complete",1))

    def test_native_bench_hook_contacts(self):
        with gym.make("EmbodiedGym-NFLCombine-v0",channels=()) as env:
            env.reset(seed=0)
            arena = env.unwrapped
            sensors = arena.instruments
            seat = arena.model.geom("c1/pelvis_collision").id
            head = arena.model.geom("c1/head_collision").id
            back = arena.model.geom("c1/torso_collision1").id
            self.assertFalse(sensors.supported_on_bench({seat,head},(True,True),True))
            self.assertFalse(sensors.supported_on_bench({seat,back},(True,False),True))
            self.assertTrue(sensors.supported_on_bench({seat,back},(True,True),True))
            bar = arena.data.joint("nfl_bar_free")
            for angle in (0.,.04,-.04):
                bar.qpos[2] = 1.0260 + .55*abs(math.sin(angle))
                bar.qpos[3:7] = (math.cos(angle/2),0.,math.sin(angle/2),0.)
                mujoco.mj_forward(arena.model,arena.data)
                reading = arena.instruments.sample(arena.data,"bench")
                self.assertEqual((reading.bar_racked,reading.bar_on_one_hook),(angle==0.,angle!=0.))

    def test_observation_window_keeps_unfinished_results_open(self):
        from tools.evaluate_nfl import evaluate
        stream = io.StringIO()
        result = evaluate("pd",journal=stream,observe_seconds=.08)
        self.assertEqual(result["record_type"],"observation_window")
        self.assertIsNone(result["scorecard"]["ended"])
        self.assertIsNone(result["scorecard"]["normalized"])
        self.assertTrue(all(e["raw"] is None for e in result["scorecard"]["events"].values()))
        header,row = map(json.loads,stream.getvalue().splitlines())
        self.assertEqual(header["kind"],"start")
        self.assertEqual((row["stage"],row["chunk_count"]),("vertical",0))
        self.assertFalse(row["scorecard"]["complete"])

    def test_percentiles_and_index(self):
        values,cumulative,_ = nfl_histograms()["bench"]
        exact = values[0]
        self.assertAlmostEqual(nfl_percentile("bench",exact),50*cumulative[1]/cumulative[-1])
        self.assertEqual(nfl_percentile("forty",20.),0.)
        self.assertEqual(nfl_percentile("forty",1.),100.)
        with self.assertRaises(ValueError):
            nfl_percentile("bench",.2)
        result = dict(evaluation="instruction",controller="x@rev",robot="g1",sensor_profile="v1",
                      returned=True,complete=True,normalized=30.)
        data = {k:result.copy() for k in ("nfl","nba","aft","pft","strength")}
        self.assertEqual(main_index(data)["index"],30.)
        data["nfl"]["evaluation"]="witness"
        self.assertIsNone(main_index(data)["index"])
        data["nba"]["controller"]="another"
        with self.assertRaises(ValueError):
            main_index(data)

    def test_registered_observations(self):
        with gym.make("EmbodiedGym-NFLCombine-v0",channels=("encoders","imu","lidar"),max_seconds=.12) as env:
            obs,info = env.reset(seed=0)
            self.assertEqual(info,{})
            self.assertEqual([len(side) for side in env.unwrapped.instruments.feet], [7,7])
            self.assertNotIn("target",obs)
            self.assertNotIn("torso",obs)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(int(obs["lidar_ready"]),0)
            for _ in range(5):
                obs,reward,end,trunc,info = env.step(np.clip(obs["joint_pos"],env.action_space.low,env.action_space.high))
            self.assertEqual(info,{})
            self.assertEqual(int(obs["lidar_ready"]),1)
            self.assertEqual(len(obs["lidar_valid"]),20000)
            self.assertGreater(obs["lidar_valid"].sum(),0)
            self.assertEqual(set(np.unique(obs["lidar_line"])),{0,1,2,3})
            self.assertAlmostEqual(float(obs["lidar_time"]),0.)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(env.unwrapped.scorecard()["events"]["forty"]["status"],"unreached")

    def test_scratch_and_second_dash_keep_original_measurements(self):
        from types import SimpleNamespace
        from sports_bench.gym.nfl import NFLCombine
        from sports_bench.gym.nfl_venue import ORIGINS
        from sports_bench.referees.nfl import ORDER
        with NFLCombine(channels=()) as env:
            env.reset(seed=0)
            env.arrivals["vertical"] = 0.
            env.data.xpos[env.robot.pelvis,:2] = ORIGINS["broad_jump"]
            env._referee()
            events = env.scorecard()["events"]
            self.assertEqual(events["vertical"]["status"], "scratched")
            self.assertIsNone(events["vertical"]["percentile"])
            self.assertEqual(ORDER[env.stage], "broad_jump")
            for raw in (6.0, 5.75):
                env.judge = SimpleNamespace(raw=raw, state="complete", reason=None)
                env._record_attempt("forty")
            best = env.scorecard()["events"]["forty"]
            self.assertEqual([a["raw"] for a in best["attempts"]], [6.,5.75])
            self.assertEqual(best["raw"], 5.75)
            env.returned, env.bar_returned = True, True
            self.assertIsNone(env.scorecard()["normalized"])

    def test_no_unregistered_stream(self):
        from sports_bench.gym.factory_sensors import observation_space
        with self.assertRaises(ValueError):
            observation_space(CHANNELS+("world_pose",),33,"Run.")
