from unittest import TestCase
from SpineML.GlobalEvaluation.TotalCost import total_cost, terminal_reward, aggregate


class CostTests(TestCase):
    def test_production_scale(self):
        m = dict(completed_jobs=24, unfinished_jobs=0)
        self.assertAlmostEqual(total_cost(15, m, True, 350, 800), 15.4375)
        self.assertAlmostEqual(total_cost(20, m, True, 100, 800), 20.125)
        self.assertEqual(total_cost(15, m, True, 0, 0), 15)
        m.update(completed_jobs=12, unfinished_jobs=12)
        self.assertEqual(total_cost(2, m, False, 2, 4), 42.5)
        with self.assertRaises(ValueError):
            total_cost(2, m, False, 3, 2)

    def test_training_cost(self):
        from SpineML.GlobalEvaluation.TotalCost import cost_reward
        for weight in (1, 0.1, 0):
            cost, reward = cost_reward(15, dict(completed_jobs=24, unfinished_jobs=0),
                                       True, 350, 800, weight)
            self.assertAlmostEqual(cost, 15 + weight * 350/800)
            self.assertAlmostEqual(reward, 1/(1+cost))
        self.assertAlmostEqual(cost_reward(2, dict(completed_jobs=12, unfinished_jobs=12),
                                           False, 2, 4, 1)[1], 1/43.5)

    def test_completion(self):
        self.assertAlmostEqual(terminal_reward(19, 24, 0, True), 0.05)
        self.assertEqual(terminal_reward(1, 0, 24, False), -1)
        self.assertEqual(terminal_reward(1, 12, 12, False), -0.75)
        self.assertLess(terminal_reward(0, 23, 1, False), 0)

    def test_wait_and_failure(self):
        m = dict(completed_jobs=24, unfinished_jobs=0)
        self.assertAlmostEqual(total_cost(19, m, True, 20, version="completion_v2"), 0.952)
        rows = [dict(total_cost=0.95, cost_complete=True),
                dict(total_cost=1.75, cost_complete=False)]
        self.assertEqual(aggregate(rows), dict(mean_total_cost=1.35, success_rate=0.5))
        self.assertIsNone(aggregate([])["mean_total_cost"])
