import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "dev"))

from sounio_repair_dataset_audit import should_keep_repair_record


class ShouldKeepRepairRecordTests(unittest.TestCase):
    def test_drops_non_runnable_good_reference(self):
        keep, why = should_keep_repair_record(False, False, True, True)
        self.assertFalse(keep)
        self.assertEqual(why, "good_reference_not_runnable")
        keep, why = should_keep_repair_record(True, False, True, False)
        self.assertFalse(keep)
        self.assertEqual(why, "good_reference_not_runnable")

    def test_drops_already_equivalent_bad(self):
        keep, why = should_keep_repair_record(True, True, True, True)
        self.assertFalse(keep)
        self.assertEqual(why, "bad_already_equivalent")

    def test_keeps_compile_failure_and_behavior_divergence(self):
        self.assertEqual(should_keep_repair_record(True, True, False, None), (True, ""))
        self.assertEqual(should_keep_repair_record(True, True, True, False), (True, ""))


if __name__ == "__main__":
    unittest.main()
