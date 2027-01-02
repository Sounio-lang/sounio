import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "dev"))

from sounio_ai_eval import record_behavior_pass, summarize


def rec(prompt_id, sample_index, check_pass, run_attempted=False, run_pass=None, output_match=None):
    return {
        "model_key": "base",
        "prompt_id": prompt_id,
        "sample_index": sample_index,
        "category": "basic_syntax",
        "check_pass": check_pass,
        "run_attempted": run_attempted,
        "run_pass": run_pass,
        "output_match": output_match,
        "syntax_pure": True,
        "candidate_syntax_pure": True,
        "hallucinated_api_clean": True,
        "candidate_hallucinated_api_clean": True,
    }


class SummarizeBehaviorTests(unittest.TestCase):
    def test_selector_false_green_counts_output_and_exit_divergences(self):
        records = [
            # p1: selected check-pass sample runs cleanly and matches stdout -> behavior ok
            rec("p1", 0, True, True, True, True),
            # p2: selected sample compiles and exits 0, but prints wrong text (output_match False)
            rec("p2", 0, True, True, True, False),
            # p3: selected sample compiles, fails at runtime (run_pass False)
            rec("p3", 0, True, True, False, None),
            # p4: no sample passes check -> not in selector_records
            rec("p4", 0, False, False, None, None),
        ]
        summary = summarize(records)["base"]
        # Existing compile-only metric is unchanged by the new fields.
        self.assertEqual(summary["selector_compile_count"], 3)
        self.assertEqual(summary["compile_at_1"], 0.75)
        # New behavior metrics expose the two false greens on p2 and p3.
        self.assertEqual(summary["selector_behavior_verified_count"], 1)
        self.assertEqual(summary["selector_check_false_green_count"], 2)
        self.assertAlmostEqual(summary["selector_behavior_rate"], 1.0 / 3.0)
        self.assertEqual(summary["behavior_at_1"], 1)

    def test_record_behavior_pass_predicate(self):
        self.assertTrue(record_behavior_pass(rec("a", 0, True, True, True, None)))
        self.assertFalse(record_behavior_pass(rec("a", 0, True, False, None, None)))
        self.assertFalse(record_behavior_pass(rec("a", 0, True, True, True, False)))
        self.assertFalse(record_behavior_pass(rec("a", 0, True, True, False, True)))


if __name__ == "__main__":
    unittest.main()
