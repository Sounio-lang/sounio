"""Run with python3 scripts/ci/test_ontology_cli_inventory.py."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CI = Path(__file__).resolve().parent
GATE = "ontology_cli_smoke_gate.sh"


class OntologyInventoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        ci = self.root / "scripts/ci"
        ci.mkdir(parents=True)
        (ci / "fixtures").mkdir()
        for path in ("ontology_cli_inventory.py", "fixtures/ontology_cli_cases.sha256"):
            shutil.copy(CI / path, ci / path)
        self.debt = ci / "fixtures/vacuous_gate_debt.txt"
        self.debt.write_text(f"scripts/ci/{GATE}\tontology_run_cli\n")
        (self.root / "self-hosted").symlink_to(CI.parents[1] / "self-hosted")
        self.gate = ci / GATE
        self.source = (CI / GATE).read_text()
        self.summary = self.root / "summary"
        self.compiler = self.root / "compiler"
        self.compiler.write_text("""#!/bin/bash
if [[ "$1" == --help ]]; then exit 1; fi
echo 'error[E200]: undefined identifier `ontology_run_cli` at <main>:1'
exit 1
""")
        self.compiler.chmod(0o755)

    def run_gate(self, source):
        self.gate.write_text(source)
        return subprocess.run(
            ["bash", str(self.gate)], cwd=self.root, capture_output=True, text=True,
            env=dict(os.environ, SOUC_BIN=str(self.compiler), GITHUB_STEP_SUMMARY=str(self.summary)),
        )

    def test_inventoried_absence_is_not_a_pass(self):
        result = self.run_gate(self.source.replace("resolve CURIE", "resolve identifier"))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root / "artifacts/gates/ontology_cli_smoke.json").read_text())
        self.assertEqual(report["status"], "not_run")
        self.assertEqual(report["metrics"], dict(total=18, not_run=18, failed=0, passed=0))
        self.assertIn("NOT RUN", self.summary.read_text())

    def test_unlisted_absence_fails(self):
        self.debt.unlink()
        result = self.run_gate(self.source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not inventoried", result.stderr)
        self.assertFalse(self.summary.exists())

    def test_case_drift_fails_before_known_debt(self):
        for old, new in [
            ("\ntest_unresolved\n", "\n"),
            ("\ntest_unresolved\n", "\ntest_batch\n"),
            ("cases=(", "test_forgotten() { :; }\ncases=("),
            ('ok "resolve CURIE"', 'ok "resolve CURIE $n"'),
            ("NONEXISTENT:999", "ALG:0000001"),
            ("grep -q 'unresolved'", "grep -q 'resolved'"),
        ]:
            with self.subTest(change=(old, new)):
                self.assertEqual(self.source.count(old), 1)
                result = self.run_gate(self.source.replace(old, new))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ontology CLI:", result.stderr)
                self.assertFalse(self.summary.exists())

    def test_other_diagnostics_are_not_debt(self):
        original = self.compiler.read_text()
        for altered in (
            original.replace("ontology_run_cli", "ontology_run_cli_v2"),
            original.replace("exit 1\n", "echo 'error: unrelated failure'\nexit 1\n"),
        ):
            with self.subTest(compiler=altered):
                self.compiler.write_text(altered)
                result = self.run_gate(self.source)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("did not build", result.stderr)
                self.assertFalse(self.summary.exists())


if __name__ == "__main__":
    unittest.main()
