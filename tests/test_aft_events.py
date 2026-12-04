"""Army event acceptance cases and counterexamples, independent of the native observer."""
from dataclasses import replace
import unittest
import numpy as np

import gymnasium as gym
import mujoco
import sports_bench
from sports_bench.gym.aft_venue import ORIGINS
from sports_bench.referees.aft_events import Deadlift, FloorFrame, HandRelease, LiftFrame, Plank, ShuttleFrame, SprintDragCarry

FEET = ((0.,-.10),(0.,.10))
BASE_LIFT = LiftFrame(0.,150,True,True,True,False,.225,0.,FEET)
BODY = frozenset(("chest","hips","left_thigh","right_thigh"))
PRONE = FloorFrame(0.,True,True,True,True,True,True,False,False,True,False,False,False,True,
                   ((0.,0.),)*4,(0.,0.,.10),BODY,flat_hands_inside_shoulders=True)
TOP = replace(PRONE,bottom=False,extended=True,forbidden_plank=False,bottom_contacts=frozenset())
SHUTTLE = ShuttleFrame(0.,-.15,True,True,False,False,-1.,-.5,False,1.,False,0.,False,False,True,False)


def lift_cycle(judge,t,w=150):
    for dt,kw in ((.04,dict(grounded=False,height=.35)),(.4,dict(grounded=False,height=.65,locked=True)),
                  (.8,dict(height=.225,descent_speed=.12))):
        judge.observe(replace(BASE_LIFT,t=t+dt,lb=w,**kw))


def hand_cycle(judge,t, *, full_t=True, legal=True):
    for dt,frame in ((.1,replace(TOP,extended=False,aligned=legal)),(.3,TOP),
                     (.5,replace(TOP,extended=False)),(.6,PRONE),
                     (.8,replace(PRONE,arms_t=full_t,hands_under_shoulders=False)),(1.,PRONE)):
        judge.observe(replace(frame,t=t+dt))


class ArmyEventTests(unittest.TestCase):
    def test_departing_prone_uses_body_clearance_and_preserves_snaking_error(self):
        partial=replace(TOP,extended=False,bottom_contacts=frozenset({"chest"}))
        judge=HandRelease()
        judge.observe(PRONE)
        for t in (.002,.060,.180):
            judge.observe(replace(partial,t=t,prone_clearance=(-.0001,.0002,.0003,.0003)))
        self.assertFalse(judge.bad)
        for t in (.2,.36):
            judge.observe(replace(partial,t=t,prone_clearance=(-.0001,.025,.012,.012)))
        self.assertTrue(judge.bad)

    def test_hand_offsets_respect_the_corresponding_shoulder(self):
        with gym.make("EmbodiedGym-ArmyAFT-v0",channels=()) as env:
            env.reset()
            a=env.unwrapped
            o,d=a.observer,a.data
            shoulders=d.xpos[o.bodies["shoulder_pitch"]]
            center=shoulders.mean(axis=0)
            lateral=d.xmat[a.robot.torso].reshape(3,3)[:,1]
            for gap,legal in ((.08,True),(-.08,False),(.24,False)):
                d.site_xpos[o.palm_sites]=[center+gap*lateral,center-gap*lateral]
                frame=o.floor_frame(d,({}, {},set(),False))
                self.assertEqual(frame.hands_under_shoulders,legal)

    def test_hrp_needs_flat_hands_at_start_and_return(self):
        folded = replace(PRONE,flat_hands_inside_shoulders=False)
        judge = HandRelease()
        judge.observe(folded)
        self.assertIsNone(judge.started)
        judge.observe(replace(PRONE,t=.01))
        for t,frame in ((.1,TOP),(.2,replace(TOP,extended=False)),(.3,PRONE),
                        (.4,replace(PRONE,arms_t=True)),(.5,folded)):
            judge.observe(replace(frame,t=t))
        self.assertEqual((judge.phase,judge.raw),("return",0))
        judge.observe(replace(PRONE,t=.6))
        self.assertEqual(judge.raw,1)

    def test_deadlift_three_reps_and_a_heavier_second_attempt(self):
        judge = Deadlift()
        judge.observe(BASE_LIFT)
        for i in range(3):
            lift_cycle(judge,i)
        self.assertEqual(judge.raw,150)
        judge.observe(replace(BASE_LIFT,t=3.,grasp=False))
        judge.observe(replace(BASE_LIFT,t=3.1,lb=120))
        self.assertEqual(judge.phase,"setup")
        judge.observe(replace(BASE_LIFT,t=3.2,lb=160))
        for i in range(3):
            lift_cycle(judge,3.2+i,160)
        self.assertEqual((judge.phase,judge.raw),("complete",160))
        self.assertEqual([r["lb"] for r in judge.attempts],[150,160])

    def test_safety_stop_on_first_rep_and_dropped_bar_after_lockout(self):
        judge = Deadlift()
        judge.observe(BASE_LIFT)
        judge.observe(replace(BASE_LIFT,t=.2,safety="knees_collapsed"))
        self.assertEqual((len(judge.attempts),len(judge.safety_stops)),(0,1))
        judge.observe(replace(BASE_LIFT,t=.3,grasp=False))
        judge.observe(replace(BASE_LIFT,t=.4))
        judge.observe(replace(BASE_LIFT,t=.7,height=.65,grounded=False,locked=True))
        judge.observe(replace(BASE_LIFT,t=.9,height=.26,grounded=False,descent_speed=.9))
        judge.observe(replace(BASE_LIFT,t=1.))
        self.assertEqual((judge.raw,judge.attempts[0]["reason"]),(0,"dropped_bar"))
        judge.observe(replace(BASE_LIFT,t=1.1,grasp=False))
        judge.observe(replace(BASE_LIFT,t=1.2,lb=160))
        self.assertEqual(judge.phase,"setup")
        judge.observe(replace(BASE_LIFT,t=1.3,lb=140))
        lift_cycle(judge,1.3,140)
        judge.observe(replace(BASE_LIFT,t=2.2,lb=140,safety="lost_balance"))
        self.assertEqual((judge.phase,judge.attempts[-1]["reps"]),("complete",1))

    def test_hand_release_needs_full_cycle_and_both_arms(self):
        for good,straight,expected in ((True,True,1),(False,True,0),(True,False,0)):
            j = HandRelease()
            j.observe(PRONE)
            hand_cycle(j,0.,full_t=good,legal=straight)
            self.assertEqual(j.raw,expected)
        j = HandRelease()
        j.observe(PRONE)
        hand_cycle(j,0.)
        j.observe(replace(PRONE,t=1.2,arms_t=True,hands_under_shoulders=False))
        self.assertEqual((j.raw,j.reason),(1,"repeated_arm_release"))
        j = HandRelease()
        j.observe(PRONE)
        j.observe(replace(TOP,t=.3))
        j.observe(replace(TOP,t=.5,hands=False))
        self.assertEqual(j.reason,"lost_front_rest")
        j = HandRelease()
        j.observe(PRONE)
        hand_cycle(j,119.05)
        self.assertEqual((j.ended,j.raw),(120.,0))

    def test_hrp_distinguishes_release_of_force_from_lifting_a_shoe(self):
        def unloaded(when,left_gap=.000004,right_gap=.000004):
            return replace(TOP,t=when,toes=False,shoe_support=(False,False),shoe_clearance=(left_gap,right_gap))

        j = HandRelease()
        j.observe(replace(PRONE,toes=False,shoe_support=(True,True),shoe_clearance=(0.,0.)))
        self.assertEqual(j.phase,"setup")
        j.observe(PRONE)
        j.observe(unloaded(.002))
        j.observe(replace(TOP,t=.004,toes=False,shoe_support=(True,True),shoe_clearance=(0.,0.)))
        self.assertEqual(j.phase,"front_rest")
        j.observe(unloaded(.006,right_gap=.003))
        self.assertEqual(j.reason,"lost_foot_or_external_support")

        j = HandRelease()
        j.observe(PRONE)
        for tick in range(1,7):
            j.observe(replace(unloaded(tick*.002),shoe_support=(True,False)))
        self.assertEqual(j.ended,.012)

    def test_plank_warning_recovery_repeat_and_hard_support_stop(self):
        form = replace(TOP,forearms=True,plank_shape=True)
        j = Plank()
        j.observe(form)
        j.observe(replace(form,t=8.,aligned=False))
        self.assertIsNone(j.raw)
        j.observe(replace(form,t=8.3))
        j.observe(replace(form,t=9.,plank_shape=False))
        self.assertEqual((j.raw,j.warning),(9.,8.))
        j = Plank()
        j.observe(form)
        j.observe(replace(form,t=12.,toes=False))
        self.assertEqual((j.reason,j.raw),("lost_support",12.))

    def test_shallow_push_can_be_retried_and_repeating_a_release_stops(self):
        j = HandRelease()
        j.observe(PRONE)
        j.observe(replace(TOP,t=.2,extended=False))
        j.observe(replace(PRONE,t=.6))
        hand_cycle(j,.6)
        self.assertEqual(j.raw,1)
        j = HandRelease()
        j.observe(PRONE)
        j.observe(replace(PRONE,t=.2,arms_t=True))
        j.observe(replace(PRONE,t=.3,arms_t=True))
        self.assertIsNone(j.reason)
        j.observe(replace(PRONE,t=.4))
        j.observe(replace(PRONE,t=.5,arms_t=True))
        self.assertEqual((j.raw,j.reason),(0,"repeated_arm_release"))

    def test_sdc_requires_ordered_full_sled_and_carry_return(self):
        j = SprintDragCarry()
        j.observe(SHUTTLE)
        t = 0
        def frame(x,**kw):
            nonlocal t
            t += 1
            j.observe(replace(SHUTTLE,t=t,x=x,prone_start=False,**kw))
        frame(25.,foot_touch=True)
        self.assertEqual(j.phase,"sprint_out")
        frame(25.,foot_touch=True,hand_touch=True)
        frame(-.1)
        frame(25.,two_handles=True,facing_x=-1.,sled_min_x=24.99,sled_max_x=25.55)
        self.assertEqual(j.phase,"drag_out")
        frame(26.,two_handles=True,facing_x=-1.,sled_min_x=25.,sled_max_x=25.56)
        frame(-1.,two_handles=True,facing_x=1.,sled_min_x=-.56,sled_max_x=0.)
        frame(25.,lateral_form=True,facing_y=1.,foot_touch=True,hand_touch=True)
        frame(-.1,lateral_form=True,facing_y=1.)
        frame(25.,two_bells=True,bells_upright_at_sides=True,foot_touch=True)
        frame(-.1,two_bells=True,bells_upright_at_sides=True)
        frame(-.1,bells_home=True,placed_bells=False)
        self.assertEqual(j.phase,"replace_bells")
        frame(-.1,bells_home=True,placed_bells=True)
        frame(25.,foot_touch=True,hand_touch=True)
        frame(-.1)
        self.assertEqual((j.phase,len(j.visited)),("complete",11))
        self.assertAlmostEqual(j.raw,13+25/25.1)

    def test_registered_entrance_and_original_recovery_windows(self):
        with gym.make("EmbodiedGym-ArmyAFT-v0",channels=("encoders","imu"),max_seconds=.12) as env:
            obs,info = env.reset(seed=0)
            arena = env.unwrapped
            self.assertEqual(info,{})
            self.assertEqual(set(obs),{"instruction","joint_pos","joint_vel","encoder_time","gyro",
                                       "accelerometer","gravity_estimate","imu_time"})
            for _ in range(6):
                obs,_,_,cut,info = env.step(np.clip(obs["joint_pos"],env.action_space.low,env.action_space.high))
            self.assertTrue(cut)
            self.assertIsNone(arena.scorecard()["total"])
            self.assertTrue(all(e["status"]=="unreached" for e in arena.scorecard()["events"].values()))
            for e,following,recovery in (("mdl","hrp",300.),("hrp","sdc",300.),("sdc","plk",300.),("plk","run",600.)):
                arena._finish_event(e,0 if e!="sdc" else None,100., "fixture")
                self.assertEqual((arena.stage,arena.deadline),(following,100.+recovery))

    def test_slow_ungrasped_drag_cannot_be_redeemed_at_far_line(self):
        j = SprintDragCarry()
        j.observe(SHUTTLE)
        j.observe(replace(SHUTTLE,t=1.,x=25.,foot_touch=True))
        j.observe(replace(SHUTTLE,t=1.1,x=25.,hand_touch=True))
        j.observe(replace(SHUTTLE,t=2.,x=-.1))
        self.assertEqual(j.phase,"drag_out")
        for i in range(4000):
            x = i*.0004
            j.observe(replace(SHUTTLE,t=2.1+i*.002,x=x,sled_min_x=x-.3,sled_max_x=x+.3))
        j.observe(replace(SHUTTLE,t=15.,x=26.,two_handles=True,facing_x=-1.,sled_min_x=25.,sled_max_x=25.6))
        self.assertEqual((j.phase,j.illegal_leg),("drag_out",True))

    def test_delayed_staging_does_not_reset_the_two_mile_clock(self):
        with gym.make("EmbodiedGym-ArmyAFT-v0",channels=()) as env:
            env.reset()
            a = env.unwrapped
            a._finish_event("plk",100.,100.,"fixture")
            a.data.time = 700.
            a._referee()
            self.assertEqual(a.run_signal,700.)
            self.assertNotIn("run",a.starts)
            root = a.data.joint("c1/floating_base_joint").qpos
            root[:2] = (ORIGINS["run"][0]-.3,ORIGINS["run"][1])
            mujoco.mj_forward(a.model,a.data)
            a.data.time = 730.
            a._referee()
            self.assertEqual((a.judges["run"].signal,a.starts["run"]),(700.,730.))
