from types import SimpleNamespace
import unittest

from qibusha.timing import remaining_seconds, stage_estimates


class DurationEstimateTests(unittest.TestCase):
    def test_unsampled_levels_use_historical_seconds_per_step(self):
        recipes = {
            451: SimpleNamespace(actions=[None] * 20),
            535: SimpleNamespace(actions=[None] * 30),
        }
        self.assertEqual(stage_estimates(recipes, {"451": {"seconds": 30}}), {451: 30, 535: 45})

    def test_exact_remaining_list_eliminates_previously_cleared_levels(self):
        estimates = {445: 50, 451: 70, 499: 60, 535: 40}
        plan = {"stage": 451, "count": 2, "started_at": 100, "visible": [451, 535]}
        self.assertEqual(remaining_seconds(plan, estimates, 119), 91)
        self.assertEqual(remaining_seconds(plan, estimates, 190), 40)

    def test_sequential_unknown_remaining_count_uses_later_levels_only(self):
        estimates = {1: 35, 2: 30, 3: 90, 4: 60, 5: 45}
        plan = {"stage": 2, "count": 3, "started_at": 100, "visible": [2, 5]}
        self.assertEqual(remaining_seconds(plan, estimates, 115), 135)
