"""Army course and administrative-clock rulings from ATP 7-22.01 §§2-34, 2-78."""
import unittest

from sports_bench.referees.aft import RUN_M, TwoMileRun, administration_on_time, event_score


class ArmyCourseTests(unittest.TestCase):
    def test_full_surveyed_run_includes_pauses_and_uses_start_command(self):
        race = TwoMileRun()
        race.start(7200., 0., 0.)
        race.observe(7205., 0., 0.)
        race.observe(7775., RUN_M / 2, .1)
        race.observe(7785., RUN_M / 2, .1)
        race.observe(8384., 1., 0.)
        race.observe(8386., -1., 0.)
        self.assertEqual((race.phase,race.finish_seconds,race.distance_m),("finished",1185.,3218.688))
        self.assertTrue(administration_on_time(0.,race.signal))
        self.assertEqual(event_score("run",race.finish_seconds,age=30,sex="M")["points"],60)
        self.assertFalse(administration_on_time(0.,7200.01))
        self.assertIsNone(administration_on_time(0.,None))
        with self.assertRaises(ValueError):
            administration_on_time(5.,4.)

    def test_early_turn_and_repeated_partial_distances_never_complete(self):
        race = TwoMileRun()
        race.start(10., -.2, 0.)
        for t,x in ((100.,1000.),(200.,0.),(300.,1609.),(400.,0.)):
            race.observe(t,x,0.)
        self.assertEqual((race.phase,race.distance_m),("outbound",1609.))
        self.assertIsNone(race.finish_seconds)

    def test_departure_or_help_terminates_even_if_the_runner_reenters(self):
        for x,y,assisted,reason in ((500.,3.001,False,"left_course"),
                                    (200.,0.,True,"outside_support"),
                                    (RUN_M/2+3.1,0.,False,"left_course")):
            with self.subTest(reason=reason,x=x):
                race = TwoMileRun()
                race.start(0.,0.,0.)
                race.observe(600.,x,y,external_support=assisted)
                race.observe(900.,RUN_M/2,0.)
                race.observe(1200.,-.1,0.)
                self.assertEqual(race.phase,reason)
                self.assertIsNone(race.finish_seconds)
