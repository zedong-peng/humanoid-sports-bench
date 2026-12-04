"""Exercise NBA draft-year percentiles against counted NBA Stats ties and missing drills."""
import unittest

from sports_bench.referees.fitness import NBA_EVENTS, nba_histograms, nba_percentile


class DraftYearTests(unittest.TestCase):
    def test_2026_ties_and_directions(self):
        cohort = nba_histograms()
        self.assertEqual(set(cohort),set(NBA_EVENTS))
        for _,cumulative,_ in cohort.values():
            self.assertEqual(cumulative[-1],71)
        # One result below 25.5 inches and two equal. Two players tied at the quickest sprint.
        self.assertAlmostEqual(nba_percentile("standing_vertical_leap",25.5),100*2/71)
        self.assertAlmostEqual(nba_percentile("three_quarter_sprint",3.06),100*70/71)
        self.assertEqual(nba_percentile("lane_agility_time",12),0.)
        self.assertEqual(nba_percentile("modified_lane_agility_time",2.4),100.)

    def test_year_specific_absence(self):
        self.assertAlmostEqual(nba_percentile("standing_vertical_leap",25.5,draft_year=2000),100*6.5/59)
        self.assertIsNone(nba_percentile("modified_lane_agility_time",3.,draft_year=2000))
        for event,raw,year in (("bench",1,2026),("three_quarter_sprint",0,2026),
                               ("max_vertical_leap",32,1900),("lane_agility_time",float("nan"),2026)):
            with self.subTest(event=event), self.assertRaises(ValueError):
                nba_percentile(event,raw,draft_year=year)
