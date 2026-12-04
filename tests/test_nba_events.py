"""NBA court, movement rules and deliberately invalid attempts."""
from dataclasses import replace
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import sports_bench
from sports_bench.referees.nba import APPROACH, CORNERS, CourtRun, FT, LANE, MaxJump, NoStepJump, ORDER, SPRINT
from sports_bench.referees.nfl import Sample


def sample(t,x=0.,y=0.,**kwargs):
    f = Sample(t,(x,y,1.),((x,y-.10),(x,y+.10)),(x+.09,x+.09),(x-.11,x-.11),
               (True,True),((x,y,1.),(x,y,1.)),(False,False))
    return replace(f,**kwargs)


class NBAEventTests(unittest.TestCase):
    def test_physical_jump_reference_rejects_the_intersecting_hand_start(self):
        from tools.nba_approach_replay import evaluate as approach
        from tools.nfl_jump_witness import evaluate as standing

        rejected = standing("nba", (-.04, .42))
        self.assertGreater(rejected["initial_geometry"]["max_overlap_m"], .010)
        self.assertIsNone(rejected["raw_in"])
        folder = Path(__file__).resolve().parents[1] / "notes/2026-12-02-dex3/nba"
        with self.assertRaises(ValueError):
            approach(folder / "approach-complete.npz", folder / "standing-overlap.json")
        accepted = approach(folder / "approach-complete.npz", folder / "standing-verified.json")
        self.assertTrue(accepted["initial_geometry"]["admitted"])
        self.assertEqual(accepted["raw_in"], 2.)
        self.assertGreater(accepted["single_foot_step"]["distance_m"], .07)
        self.assertEqual(accepted["disallowed_fixture_contacts"], [])
        self.assertEqual(accepted["max_external_input"], 0.)

    def test_standing_reach_is_bilateral_flat_and_not_arm_specific(self):
        j = NoStepJump()
        j.observe(sample(0.,standing_reach=(True,False),standing_tip_z=(1.8,1.5)))
        self.assertEqual(j.state,"setup")
        j.observe(sample(.1,standing_reach=(True,True),standing_tip_z=(1.8,1.90)))
        j.observe(sample(.2,soles=(False,False),sole_clearance=(.01,.01)))
        j.observe(sample(.3,soles=(False,False),vane=(2.154,None)))
        j.observe(sample(.4))
        self.assertEqual((j.state,j.raw),("complete",10.))
        j = NoStepJump()
        j.observe(sample(0.,standing_reach=(True,True),standing_tip_z=(1.8,1.8)))
        j.observe(sample(.2,.10))
        self.assertEqual(j.reason,"approach_step")

    def test_max_jump_accepts_running_one_foot_and_rejects_missing_vane(self):
        for landed_hit in (True,False):
            j = MaxJump(1.8)
            j.observe(sample(0.,2.))
            j.observe(sample(.3,1.,soles=(True,False)))
            j.observe(sample(.35,.8))
            j.observe(sample(.5,.4,soles=(False,False),standing_tip_z=(1.9,1.3),
                             vane=(2.054 if landed_hit else None,None)))
            j.observe(sample(.7,.25))
            self.assertEqual(j.raw,10. if landed_hit else None)
            self.assertEqual(j.state,"complete" if landed_hit else "dnf")
        j = MaxJump(1.8)
        j.observe(sample(0.,2.))
        j.observe(sample(.4,APPROACH+.12))
        self.assertEqual(j.reason,"outside_15_ft_approach")

    def test_max_jump_allows_flight_during_approach_and_rejects_planted_slide(self):
        j = MaxJump(1.7)
        for f in (sample(0.,1.1),sample(.2,.95),sample(.3,.8)):
            j.observe(f)
        self.assertFalse(j.stepped)
        j.observe(sample(.4,.79,soles=(True,False)))
        j.observe(sample(.5,.73))
        self.assertTrue(j.stepped)
        j.observe(sample(.6,.69,soles=(False,False),sole_clearance=(.022,.006),
                         standing_tip_z=(1.29,1.33)))
        j.observe(sample(.62,.68))
        self.assertEqual(j.state,"approach")

    def test_vane_rack_support_invalidates_both_jumps(self):
        start = sample(.01,.2,standing_reach=(True,True),standing_tip_z=(1.7,1.7))
        for judge in (NoStepJump(), MaxJump(1.7)):
            judge.observe(replace(start,other_fixture_contact=True))
            self.assertEqual(judge.state,"setup")
            judge.observe(start)
            judge.observe(replace(start,t=.406,other_fixture_contact=True))
            self.assertEqual((judge.reason,judge.raw),("fixture_support",None))

    def test_lane_runs_the_reverse_loop_and_rejects_wrong_gait(self):
        for bad in (False,True):
            j = CourtRun(ORDER[2])
            for t,x in ((0.,.12),(.21,.12),(.3,-.12)):
                j.observe(sample(t,x),(-1.,0.))
            for i,(a,b) in enumerate(zip(CORNERS,CORNERS[1:])):
                mid = ((a[0]+b[0])/2,(a[1]+b[1])/2)
                j.observe(sample(.5+i,*mid),(-1.,0.),not(bad and i==1))
                j.observe(sample(1.+i,*b),(-1.,0.))
            self.assertEqual(j.state,"dnf" if bad else "complete")
            if not bad:
                self.assertEqual(len(j.gates),8)
                self.assertAlmostEqual(j.raw,8.-.255)
        cut = CourtRun(ORDER[2])
        for t,x,y in ((0.,.15,0.),(.22,.15,0.),(.3,-.10,0.),(1.,-2.,2.)):
            cut.observe(sample(t,x,y),(-1.,0.))
        self.assertEqual(cut.reason,"cut_or_left_lane_interval")

    def test_sprint_beams_measure_75_feet(self):
        j = CourtRun(ORDER[3])
        for t,x in ((0.,-.2),(.25,-.2),(.75,.2),(4.,SPRINT-.5),(4.4,SPRINT+.5)):
            j.observe(sample(t,x),(1.,0.))
        self.assertAlmostEqual(SPRINT,22.86)
        self.assertEqual(j.state,"complete")
        self.assertAlmostEqual(j.raw,3.70)

    def test_reactive_cue_includes_reaction_and_needs_two_grounded_side_contacts(self):
        for side in (-1,1):
            j = CourtRun(ORDER[4],cue_side=side,cue_delay=1.)
            for t in (0.,.25,1.26):
                j.observe(sample(t),(1.,0.))
            j.observe(sample(2.,0.,side*LANE/2,soles=(False,False)),(1.,0.))
            self.assertEqual(j.leg,0)
            for t,y in ((2.2,side*LANE/2),(3.,-side*LANE/2),(4.,0.)):
                j.observe(sample(t,0.,y),(1.,0.))
            self.assertEqual((j.state,j.raw,len(j.gates)),("complete",2.75,2))
        for t,y,reason in ((.5,.3,"moved_before_light"),(1.5,-LANE/2,"wrong_first_light")):
            j = CourtRun(ORDER[4],cue_side=1,cue_delay=1.)
            j.observe(sample(0.),(1.,0.))
            j.observe(sample(.25),(1.,0.))
            j.observe(sample(t,0.,y),(1.,0.))
            self.assertEqual(j.reason,reason)

    def test_factory_only_entry_open_warmup_and_seeded_lights(self):
        with gym.make("EmbodiedGym-NBADraftCombine-v0",channels=("encoders",),max_seconds=.06) as env:
            packet,info = env.reset(seed=0)
            self.assertEqual((set(packet),info),({"instruction","joint_pos","joint_vel","encoder_time"},{}))
            a = env.unwrapped
            for _ in range(3):
                packet,_,_,done,info = env.step(np.clip(packet["joint_pos"],env.action_space.low,env.action_space.high))
            self.assertTrue(done)
            card = a.scorecard()
            self.assertEqual((card["current_stage"],card["complete"],card["normalized"]),("warmup",False,None))
            self.assertTrue(all(row["raw"] is None for row in card["events"].values()))
            a._light(1)
            self.assertEqual(float(a.model.geom_rgba[a.lamps[1],0]),1.)
            a.reset(seed=0)
            self.assertLess(float(a.model.geom_rgba[a.lamps[1],0]),.5)
            with self.assertRaises(ValueError):
                a.reset(options={"station":"jump"})

    def test_surveyed_sprint_strip_is_clear_of_hardware(self):
        with gym.make("EmbodiedGym-NBADraftCombine-v0",channels=()) as wrapped:
            wrapped.reset(seed=0)
            arena = wrapped.unwrapped
            model,data = arena.model,arena.data
            for g in range(model.ngeom):
                name = model.geom(g).name or ""
                if g==arena.instruments.floor or g in arena.instruments.robot_geoms:
                    continue
                if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                    continue
                x,y = data.geom_xpos[g,:2]
                # Every court fixture is a box, an upright cone/pole or a spherical lamp.
                extent = np.abs(data.geom_xmat[g].reshape(3,3))@model.geom_size[g]
                if model.geom_size[g,2]==0:
                    extent[:2] = model.geom_size[g,0]
                in_length = x+extent[0]>=-.65 and x-extent[0]<=SPRINT+1.
                self.assertFalse(in_length and abs(y)-extent[1]<LANE/2+.10,name)
