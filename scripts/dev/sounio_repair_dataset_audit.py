#!/usr/bin/env python3
"""Audit Sounio repair datasets with the live compiler as the oracle.

Measures, for each repair dataset JSONL:
  1. good reference validity: fraction of `good` ground-truth programs that pass
     `souc check`, and run cleanly (rc == 0);
  2. false-bad rate: fraction of `bad` records that already pass `check` (and
     already match the `good` behavior on run-pass programs);
  3. official harness extraction: what `sounio_ai_eval.extract_candidate_source`
     judges for a completion equal to `bad`;
  4. blind surface-repair tiers on that extracted source, using a fixed cleaner
     that sees only the source text (never `good`, `repair_kind`, or labels):
       - check_pass: candidate passes `souc check`;
       - behavior_match: candidate passes `souc run` with exact rc and stdout
         equal to the `good` reference run;
       - false_green: candidate passes `check` while its behavior differs.

Each distinct source string is checked/run once (cached by sha256) and weighted
back to dataset records. No model API is called.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "dev"))

import sounio_ai_eval as ev  # noqa: E402


ERROR_CODE_RE = re.compile(r"\bE\d{3}\b")


def clean_surface_rust(text: str) -> str:
    """Generic text-only cleanup for common Rust surface syntax in Sounio."""
    out_lines = []
    for line in text.splitlines():
        line = re.sub(r"\blet\s+mut\b", "var", line)
        line = re.sub(r"&\s*mut\b", "&!", line)
        line = re.sub(r"\bprintln!\s*\(", "println(", line)
        line = re.sub(r"\bprint!\s*\(", "print(", line)
        stripped = line.rstrip()
        if stripped.endswith(";"):
            line = stripped[:-1]
        out_lines.append(line)
    return "\n".join(out_lines).strip() + "\n"


def has_main(source: str) -> bool:
    return re.search(r"\bfn\s+main\b", source) is not None


def should_keep_repair_record(
    good_check_pass: bool,
    good_run_ok: bool,
    bad_check_pass: bool,
    bad_behavior_match: bool | None,
) -> tuple[bool, str]:
    """Decide whether a (bad, good) pair is a genuine repair target.

    Returns (keep, drop_reason). Drops pairs whose `good` reference does not run
    cleanly today (target unverifiable) and pairs whose `bad` already compiles
    and already behaves like `good` (nothing to repair).
    """
    if not good_check_pass or not good_run_ok:
        return (False, "good_reference_not_runnable")
    if bad_check_pass and bad_behavior_match is True:
        return (False, "bad_already_equivalent")
    return (True, "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=Path,
        default=[
            REPO_ROOT / "datasets/sounio-ai-repair/repair.v1.jsonl",
            REPO_ROOT / "datasets/sounio-ai-repair/repair.v2-heldout.jsonl",
        ],
    )
    parser.add_argument("--souc", type=Path, default=None, help="souc binary/wrapper (default: SOUC_BIN or bin/souc)")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--out", type=Path, default=None, help="write full JSON report here")
    parser.add_argument(
        "--filter-dir",
        type=Path,
        default=None,
        help=(
            "also write sanitized dataset JSONLs into this directory, dropping "
            "records with non-runnable `good` references and records whose raw "
            "`bad` already compiles and already matches `good` behavior"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["SOUNIO_RUN_PROGRAM_STDOUT_ONLY"] = "1"
    souc = ev.resolve_souc(args.souc)

    datasets_rows: dict[str, list[dict]] = {}
    texts: dict[str, str] = {}
    text_roles: dict[str, set[str]] = collections.defaultdict(set)

    def key_of(src: str) -> str:
        return hashlib.sha256(src.encode("utf-8")).hexdigest()[:20]

    def intern(src: str, role: str) -> str:
        k = key_of(src)
        texts[k] = src
        text_roles[k].add(role)
        return k

    for ds in args.datasets:
        rows = []
        with ds.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                good_key = intern(r["good"], "good")
                raw_bad_key = intern(r["bad"], "bad_raw")
                extracted_bad, _meta = ev.extract_candidate_source(r["bad"])
                ext_bad_key = intern(extracted_bad, "bad_extracted")
                cleaned = clean_surface_rust(extracted_bad)
                cleaned_key = intern(cleaned, "cleaned")
                rows.append(
                    {
                        "id": r.get("id", ""),
                        "repair_kind": r["repair_kind"],
                        "source_path": r.get("source_path", ""),
                        "good_key": good_key,
                        "bad_raw_key": raw_bad_key,
                        "bad_ext_key": ext_bad_key,
                        "cleaned_key": cleaned_key,
                        "cleaned_eq_good_text": cleaned == r["good"],
                        "raw_bad_eq_good_text": r["bad"] == r["good"],
                        "record": r,
                    }
                )
        datasets_rows[str(ds)] = rows

    import tempfile

    tmpdir = Path(tempfile.mkdtemp(prefix="sounio-repair-audit-"))
    results: dict[str, dict] = {}

    def judge_one(k: str) -> tuple[str, dict]:
        fdir = tmpdir / k
        fdir.mkdir(parents=True, exist_ok=True)
        src_path = fdir / "program.sio"
        src_path.write_text(texts[k], encoding="utf-8")
        crc, cout, cerr, _ = ev.run_subprocess(
            [str(souc), "check", str(src_path)], cwd=REPO_ROOT, timeout=args.timeout
        )
        rec: dict = {
            "check_rc": crc,
            "check_pass": crc == 0,
            "check_codes": sorted(set(ERROR_CODE_RE.findall(cerr + "\n" + cout))),
        }
        if crc == 0 and has_main(texts[k]):
            rrc, rout, rerr, _ = ev.run_subprocess(
                [str(souc), "run", str(src_path)], cwd=REPO_ROOT, timeout=args.timeout
            )
            rec.update({"run_attempted": True, "run_rc": rrc, "run_stdout": rout})
        else:
            rec.update({"run_attempted": False, "run_rc": None, "run_stdout": ""})
        return k, rec

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(judge_one, k) for k in sorted(texts)]
            for fut in concurrent.futures.as_completed(futs):
                k, rec = fut.result()
                results[k] = rec
    finally:
        import shutil

        shutil.rmtree(tmpdir, ignore_errors=True)

    def run_ok(k: str) -> bool:
        r = results[k]
        return r["check_pass"] and r["run_attempted"] and r["run_rc"] == 0

    def behavior_matches(cand_key: str, ref_key: str) -> bool | None:
        ref = results[ref_key]
        if not run_ok(ref_key):
            return None
        cand = results[cand_key]
        if not cand["check_pass"] or not cand["run_attempted"]:
            return False
        return cand["run_rc"] == ref["run_rc"] and cand["run_stdout"] == ref["run_stdout"]

    def pct(n: int, d: int) -> float | None:
        return round(100.0 * n / d, 2) if d else None

    vrc, vout, verr, _ = ev.run_subprocess([str(souc), "--version"], cwd=REPO_ROOT, timeout=20)
    summary: dict = {
        "compiler_entrypoint": str(souc),
        "compiler_version_probe": [ln for ln in vout.splitlines() if "Madaros" in ln or "souc" in ln][:2],
        "madaros_raw_bin_env": os.environ.get("MADAROS_RAW_BIN", ""),
        "compiler_sha256": hashlib.sha256(Path(souc).read_bytes()).hexdigest() if Path(souc).is_file() and not str(souc).endswith("bin/souc") else os.environ.get("AUDIT_COMPILER_SHA256", ""),
        "unique_sources_judged": len(texts),
        "datasets": {},
    }

    for ds_name, rows in datasets_rows.items():
        kinds = sorted(set(r["repair_kind"] for r in rows))
        good_keys = {r["good_key"] for r in rows}
        good_check_ok = sum(1 for k in good_keys if results[k]["check_pass"])
        good_run_ok = sum(1 for k in good_keys if run_ok(k))

        totals = {
            "records": len(rows),
            "unique_good": len(good_keys),
            "unique_good_check_pass": good_check_ok,
            "unique_good_run_pass": good_run_ok,
            "raw_bad_eq_good_text": sum(1 for r in rows if r["raw_bad_eq_good_text"]),
            "raw_bad_check_pass": sum(1 for r in rows if results[r["bad_raw_key"]]["check_pass"]),
            "bad_ext_check_pass": sum(1 for r in rows if results[r["bad_ext_key"]]["check_pass"]),
            "cleaned_check_pass": sum(1 for r in rows if results[r["cleaned_key"]]["check_pass"]),
            "cleaned_text_equals_good": sum(1 for r in rows if r["cleaned_eq_good_text"]),
        }
        # Behavior comparison is restricted to rows whose `good` reference runs cleanly.
        ref_ok_rows = [r for r in rows if run_ok(r["good_key"])]
        totals["rows_with_runnable_good_ref"] = len(ref_ok_rows)
        totals["excluded_rows_good_not_runnable"] = len(rows) - len(ref_ok_rows)
        for prefix, field in (
            ("bad_raw", "bad_raw_key"),
            ("bad_ext", "bad_ext_key"),
            ("cleaned", "cleaned_key"),
        ):
            bm = [behavior_matches(r[field], r["good_key"]) for r in ref_ok_rows]
            totals[f"{prefix}_behavior_match_vs_good"] = sum(1 for x in bm if x is True)
            totals[f"{prefix}_behavior_mismatch_vs_good"] = sum(1 for x in bm if x is False)
        totals["cleaned_false_green_check_ok_behavior_wrong"] = sum(
            1
            for r in ref_ok_rows
            if results[r["cleaned_key"]]["check_pass"]
            and behavior_matches(r["cleaned_key"], r["good_key"]) is False
        )
        # Among bad that pass check, how many already behave identically to good.
        totals["bad_ext_check_ok_behavior_match"] = sum(
            1 for r in ref_ok_rows if behavior_matches(r["bad_ext_key"], r["good_key"]) is True
        )
        totals["bad_ext_check_ok_behavior_differs"] = sum(
            1 for r in ref_ok_rows if behavior_matches(r["bad_ext_key"], r["good_key"]) is False
        )

        by_kind = {}
        for kind in kinds:
            krows = [r for r in rows if r["repair_kind"] == kind]
            kref = [r for r in krows if run_ok(r["good_key"])]
            kclean_ok = sum(1 for r in krows if results[r["cleaned_key"]]["check_pass"])
            kclean_bm = sum(1 for r in kref if behavior_matches(r["cleaned_key"], r["good_key"]) is True)
            kbad_ext_ok = sum(1 for r in krows if results[r["bad_ext_key"]]["check_pass"])
            by_kind[kind] = {
                "records": len(krows),
                "raw_bad_check_pass": sum(1 for r in krows if results[r["bad_raw_key"]]["check_pass"]),
                "bad_ext_check_pass": kbad_ext_ok,
                "cleaned_check_pass": kclean_ok,
                "cleaned_check_pass_pct": pct(kclean_ok, len(krows)),
                "cleaned_behavior_match_rows": kclean_bm,
                "cleaned_behavior_match_pct_of_runnable_ref": pct(kclean_bm, len(kref)),
                "cleaned_false_green": sum(
                    1
                    for r in kref
                    if results[r["cleaned_key"]]["check_pass"]
                    and behavior_matches(r["cleaned_key"], r["good_key"]) is False
                ),
                "top_cleaned_fail_codes": dict(
                    collections.Counter(
                        c for r in krows if not results[r["cleaned_key"]]["check_pass"] for c in results[r["cleaned_key"]]["check_codes"]
                    ).most_common(5)
                ),
            }

        totals["rates_pct"] = {
            "raw_bad_already_check_pass": pct(totals["raw_bad_check_pass"], len(rows)),
            "bad_ext_check_pass": pct(totals["bad_ext_check_pass"], len(rows)),
            "bad_ext_already_good_behavior_of_runnable_ref": pct(totals["bad_ext_check_ok_behavior_match"], len(ref_ok_rows)),
            "cleaned_check_pass": pct(totals["cleaned_check_pass"], len(rows)),
            "cleaned_behavior_match_of_runnable_ref": pct(totals["cleaned_behavior_match_vs_good"], len(ref_ok_rows)),
            "unique_good_check_pass": pct(good_check_ok, len(good_keys)),
            "unique_good_run_pass": pct(good_run_ok, len(good_keys)),
        }
        summary["datasets"][ds_name] = {"totals": totals, "by_repair_kind": by_kind}

    if args.filter_dir is not None:
        args.filter_dir.mkdir(parents=True, exist_ok=True)
        filter_summary: dict = {}
        for ds_name, rows in datasets_rows.items():
            kept_records = []
            reasons: dict[str, int] = {}
            for r in rows:
                good_check = results[r["good_key"]]["check_pass"]
                good_ok = run_ok(r["good_key"])
                bad_check = results[r["bad_raw_key"]]["check_pass"]
                bad_bm = behavior_matches(r["bad_raw_key"], r["good_key"])
                keep, why = should_keep_repair_record(good_check, good_ok, bad_check, bad_bm)
                if keep:
                    kept_records.append(r["record"])
                else:
                    reasons[why] = reasons.get(why, 0) + 1
            base_name = Path(ds_name).name
            out_jsonl = args.filter_dir / base_name
            with out_jsonl.open("w", encoding="utf-8") as fh:
                for rec in kept_records:
                    fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            manifest = {
                "source_dataset": ds_name,
                "input_records": len(rows),
                "kept_records": len(kept_records),
                "dropped_by_reason": dict(sorted(reasons.items())),
            }
            manifest_path = args.filter_dir / (base_name + ".filter-manifest.json")
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            filter_summary[ds_name] = manifest
        summary["sanitized_filter"] = filter_summary

    out_json = json.dumps(summary, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out_json + "\n", encoding="utf-8")
    print(out_json)


if __name__ == "__main__":
    main()
