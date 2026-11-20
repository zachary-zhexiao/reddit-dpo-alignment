import unittest

from evaluation.skywork import select_validation_checkpoint, summarize_final_scores


class SkyworkMetricsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"post_id": "p1", "model": "vanilla", "checkpoint": "step-100", "skywork_reward": 1.0, "skywork_margin_vs_chosen": -0.2},
            {"post_id": "p2", "model": "vanilla", "checkpoint": "step-100", "skywork_reward": 3.0, "skywork_margin_vs_chosen": 0.4},
            {"post_id": "p1", "model": "vanilla", "checkpoint": "step-200", "skywork_reward": 4.0},
            {"post_id": "p2", "model": "vanilla", "checkpoint": "step-200", "skywork_reward": 2.0},
        ]

    def test_validation_selection_uses_highest_mean_reward(self):
        result = select_validation_checkpoint(self.rows)
        self.assertEqual(result["selected_checkpoint"], "step-200")
        self.assertEqual(result["ranked_checkpoints"][0]["mean_skywork_reward"], 3.0)

    def test_final_summary_groups_models_and_reports_reference_metrics(self):
        result = summarize_final_scores(self.rows[:2])
        metrics = result["models"][0]
        self.assertEqual(result["purpose"], "final_test_reporting_only")
        self.assertEqual(metrics["mean_skywork_reward"], 2.0)
        self.assertEqual(metrics["generated_vs_chosen_win_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
