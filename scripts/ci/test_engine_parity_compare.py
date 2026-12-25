import tempfile
import unittest
from pathlib import Path

from engine_parity_compare import FAILURES, compare


class ParityComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.selection, self.results, self.baseline = [
            Path(tmp.name) / name for name in ("paths", "results", "baseline")
        ]
        self.selection.write_text("a\nb\n")
        self.baseline.write_text("NEITHER\ta\n")

    def check(self, text, **options):
        self.results.write_text(text)
        return compare(self.selection, self.results, self.baseline, **options)

    def test_all_new_nonagreements_still_fail(self):
        for verdict in FAILURES:
            with self.subTest(verdict=verdict):
                _, unexpected, _ = self.check(f"NEITHER\ta\n{verdict}\tb\n")
                self.assertEqual(unexpected, [("b", "UNLISTED", verdict)])

    def test_changed_verdict_is_only_counted_once(self):
        self.assertEqual(self.check("AGREE\tb\nMADAROS-ONLY\ta\n"),
                         ([], [("a", "NEITHER", "MADAROS-ONLY")], []))

    def test_only_measured_agreement_is_a_fix(self):
        self.assertEqual(self.check("AGREE\tb\nAGREE\ta\n"), ([("a", "NEITHER")], [], []))
        self.selection.write_text("b\n")
        self.assertEqual(self.check("AGREE\tb\n"), ([], [], ["a"]))
        self.assertEqual(self.check("AGREE\tb\n", scoped=True), ([], [], []))

    def test_incomplete_or_malformed_observations(self):
        for other in ["", "AGREE\ta", "AGREE\tc", "UNKNOWN\tb", "AGREE\tb\tmore"]:
            with self.subTest(other=other), self.assertRaises(ValueError):
                self.check("AGREE\ta\n" + other)

    def test_duplicate_baseline(self):
        self.baseline.write_text("NEITHER\ta\nDIVERGE\ta\n")
        with self.assertRaises(ValueError):
            self.check("AGREE\ta\nAGREE\tb\n")


if __name__ == "__main__":
    unittest.main()
