import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from engine_parity_compare import FAILURES, compare, partition


class ParityComparison(unittest.TestCase):
    def test_bootstrap_uses_the_same_binary128_parser(self):
        root = Path(__file__).resolve().parents[2] / "self-hosted"
        parser = (root / "parser/f128_literal.sio").read_text()
        body = parser[parser.index("pub struct F128Lit {"):]
        expected = body.replace("pub ", "").replace("cursor_source_byte(", "quad_byte(")
        bootstrap = (root / "compiler/lean_single.sio").read_text()
        self.assertEqual(bootstrap.count(expected), 1)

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

    def test_absolute_rejects_even_unchanged_historical_failures(self):
        for verdict in FAILURES:
            with self.subTest(verdict=verdict):
                self.baseline.write_text(f"{verdict}\ta\n")
                text = f"{verdict}\ta\nAGREE\tb\n"
                self.assertEqual(self.check(text), ([], [], []))
                self.assertEqual(self.check(text, absolute=True),
                                 ([], [("a", verdict, verdict)], []))
                self.assertEqual(self.check("AGREE\ta\nAGREE\tb\n", absolute=True),
                                 ([("a", verdict)], [], []))
        self.selection.write_text("b\n")
        self.assertEqual(self.check("AGREE\tb\n", absolute=True), ([], [], ["a"]))

    def test_absolute_cannot_be_scoped_or_retire_rows(self):
        gate = Path(__file__).with_name("engine_parity_gate.sh")
        for opts in (["--only", "x"], ["--update-baseline"]):
            result = subprocess.run(["bash", gate, "--absolute", *opts],
                                    capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"entire corpus", result.stderr)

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

    def test_retirement_requires_complete_clean_evidence(self):
        cmd = [sys.executable, Path(__file__).with_name("engine_parity_compare.py"),
               "retire", self.selection, self.results, self.baseline]
        for rows in ("AGREE\ta\n", "AGREE\ta\nTIMEOUT\tb\n",
                     "LEAN-ONLY\ta\nAGREE\tb\n"):
            self.results.write_text(rows)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(self.baseline.read_text(), "NEITHER\ta\n")
        self.results.write_text("AGREE\ta\nAGREE\tb\n")
        subprocess.run(cmd, check=True, capture_output=True)
        self.assertEqual(self.baseline.read_text(), "")

    def test_subset_cannot_retire_or_lose_its_filter(self):
        gate = Path(__file__).with_name("engine_parity_gate.sh")
        for args in (["--only"], ["--only", ""], ["--only", "--update-baseline"],
                     ["--only", "some", "--only", "other"],
                     ["--only", "some", "--update-baseline"]):
            with self.subTest(args=args):
                result = subprocess.run(["bash", gate, *args], timeout=5, capture_output=True)
                self.assertEqual(result.returncode, 2)

    def test_same_engine_is_refused(self):
        gate = Path(__file__).with_name("engine_parity_gate.sh")
        env = {"SOUNIO_PARITY_MADAROS": sys.executable,
               "SOUNIO_PARITY_LEAN": sys.executable}
        result = subprocess.run(["bash", gate], env=env, timeout=5, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"independent compilers", result.stderr)

    def test_scheduling_never_drops_paths_or_reads_body_comments(self):
        headers = ["", "//@ timeout: 119", "//@ timeout: 120", "//@ timeout: 900",
                   "\n" * 8 + "//@ timeout: 300"]
        paths = [self.selection.with_name(str(i)) for i in range(len(headers))]
        for path, header in zip(paths, headers):
            path.write_text(header)
        self.selection.write_text("".join(f"{p}\n" for p in paths))
        partition(self.selection, self.results, self.baseline)
        self.assertEqual(self.results.read_text().splitlines(), list(map(str, paths[2:4])))
        self.assertEqual(self.baseline.read_text().splitlines(),
                         list(map(str, paths[:2] + paths[4:])))

    def test_duplicate_baseline(self):
        self.baseline.write_text("NEITHER\ta\nDIVERGE\ta\n")
        with self.assertRaises(ValueError):
            self.check("AGREE\ta\nAGREE\tb\n")


class PairedControls(unittest.TestCase):
    def test_original_and_partner_are_both_required(self):
        import engine_parity_pairs as pairs
        rows = {str(Path("tests/run-pass") / path.name): "AGREE"
                for path in pairs.PASS.glob("*.sio")}
        rows.update(pairs.read_rows(pairs.ROOT / "tests/engine_parity_baseline.txt", baseline=True))
        self.assertEqual(pairs.check_inventory(rows), 539)
        for path in ("tests/run-pass/ns_source_cap_unknown_trace.sio",
                     "tests/run-pass/parity_pair_ns_source_cap_unknown_trace.sio"):
            with self.assertRaises(ValueError):
                pairs.check_inventory({k: v for k, v in rows.items() if k != path})
        with self.assertRaises(ValueError):
            pairs.check_inventory({**rows, "tests/run-pass/parity_pair_ns_source_cap_unknown_trace.sio": "NEITHER"})

    def test_indirect_call_cannot_inherit_direct_projection(self):
        from engine_parity_pairs import check_trace
        trace = "NS_TRACE measure=3\nNS_TRACE measure=1\nNS_TRACE call=1\nNS_TRACE call=-1\nNS_TRACE call=-1"
        check_trace("ns_indirect_call_top_trace", trace)
        with self.assertRaises(ValueError):
            check_trace("ns_indirect_call_top_trace", trace.replace("call=-1", "call=1", 1))

    def test_mpfr_payload_sources_match_generator(self):
        import runpy
        root = Path(__file__).resolve().parents[2]
        render = runpy.run_path(str(root / "scripts/dev/emit_parity_limb_pairs.py"))["render"]
        for width, name in ((128, "f128_v0b_literal_smoke"), (256, "f256_v0b_literal_forms")):
            path = root / f"tests/run-pass/parity_pair_{name}.sio"
            self.assertEqual(render(width, name), path.read_text())


class ParityWorker(unittest.TestCase):
    """Exercise the actual nightly worker with independent compiler stubs."""

    def verdict(self, mad, lean, source="case.sio"):
        gate = Path(__file__).with_name("engine_parity_gate.sh").read_text()
        worker = gate.split("<<'WORKER'\n", 1)[1].split("\nWORKER\n", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for engine, body in (("lean", lean), ("mad", mad)):
                compiler = root / engine
                compiler.write_text("#!/bin/bash\nout=${!#}\n" + body + "\n")
                compiler.chmod(0o755)
            result = subprocess.run(
                ["bash", "-c", worker, "worker", source, str(root / "mad"),
                 str(root / "lean"), tmp, "2"], capture_output=True, text=True,
                check=True, timeout=12,
            )
            self.assertEqual(result.stderr.count("unbound variable"), 0)
            return result.stdout

    def test_dlopen_requires_success_even_when_both_engines_agree(self):
        source = "tests/run-pass/kl14d_dlopen.sio"
        ok = """printf '#!/bin/sh\\necho kl14d_dlopen: PASS\\nexit 0\\n' >"$out" """
        self.assertEqual(self.verdict(ok, ok, source), f"AGREE\t{source}\n")
        for failure in (ok.replace("PASS", "FAIL open"), ok.replace("exit 0", "exit 1")):
            with self.assertRaises(subprocess.CalledProcessError) as err:
                self.verdict(failure, failure, source)
            self.assertIn("failed dlopen witness", err.exception.stderr)

    def test_worker_observations(self):
        good = """printf '#!/bin/sh\\necho ok\\nexit 0\\n' >"$out" """
        nonzero = good.replace("exit 0", "exit 1")
        again = 'if [ -e "$0.seen" ]; then %s; else touch "$0.seen"; %s; fi'
        for expected, left, right in (
            ("AGREE", good, good),
            ("AGREE", nonzero, nonzero),
            ("DIVERGE", good, nonzero),
            ("DIVERGE", good.replace("ok", "other"), good),
            ("NONDETERMINISTIC", good, again % (nonzero, good)),
            ("NONDETERMINISTIC", again % ("exit 1", good), good),
            ("NONDETERMINISTIC", good, again % (good.replace("ok", "other"), good)),
            ("TIMEOUT", good, "exit 124"),
            ("TIMEOUT", again % ("exit 124", good), good),
            ("LEAN-ONLY", good + "; exit 1", good),
            ("MADAROS-ONLY", good, good.replace("exit 0", "exit 139")),
            ("NEITHER", "exit 1", "exit 1"),
        ):
            with self.subTest(expected=expected, left=left, right=right):
                self.assertEqual(self.verdict(left, right), expected + "\tcase.sio\n")


if __name__ == "__main__":
    unittest.main()
