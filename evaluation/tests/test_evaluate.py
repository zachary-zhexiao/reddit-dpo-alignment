import unittest

from evaluation.evaluate import make_comparisons, summarize


class EvaluationPipelineTest(unittest.TestCase):
    def test_blind_mapping_and_summary(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = root / "a.jsonl"
            b = root / "b.jsonl"
            a.write_text("\n".join(json.dumps(x) for x in [
                {"post_id": "p1", "post": "post one", "response": "short answer", "response_tokens": 2},
                {"post_id": "p2", "post": "post two", "response": "another useful answer", "response_tokens": 3},
            ]) + "\n")
            b.write_text("\n".join(json.dumps(x) for x in [
                {"post_id": "p1", "post": "post one", "response": "longer alternate response", "response_tokens": 3},
                {"post_id": "p2", "post": "post two", "response": "different response", "response_tokens": 2},
            ]) + "\n")
            comparisons = make_comparisons(a, b, "base", "vanilla", seed=7)
            judgments = []
            for row in comparisons:
                # Pick the slot occupied by model A; the summary must map it back correctly.
                verdict = "A" if row["display_order"] == ["A", "B"] else "B"
                judgments.append({"comparison_id": row["comparison_id"], "verdict": verdict})
            result = summarize(comparisons, judgments, seed=0, bootstrap_samples=100, length_match_relative=0.5)
            self.assertEqual(result["metrics"]["n_posts"], 2)
            self.assertEqual(result["metrics"]["win_rate_base"], 1.0)
            self.assertEqual(result["metrics"]["tie_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
