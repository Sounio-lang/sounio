#!/usr/bin/env python3
"""
Closed-loop evolutionary synthesis with Sovereign LLMs filtered by Madaros (E345/E346).

1. Polls `squeue` until zero `w8-souni` jobs exist (protecting Track 1's bake-off on spark-3c59).
2. Queries live Sounio-RLVR-v1 (spark-3c59, model sounio-coder-v13) and Qwen4-35B
   (spark-8e54, model qwen4-35b-a3b) to propose candidate Sounio operator mutations
   for `natr_step_forward_i64`.
3. Tests controlled negative mutations ((1,2,3) associative -> E345; (e6+e15) leaky -> E346)
   and every LLM-proposed mutation through real `madaros_gen1 check`, feeding compiler
   diagnostics back if needed in a repair round.
4. Compiles the LLM-synthesized Madaros-certified survivor with `madaros_gen1 build`
   and saves all raw LLM responses, compiler logs, and summary JSON under
   /home/devsounio/projects/sounio/evals/2026-12-10-morning/autopoietic_loop/.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_EVAL_DIR = Path("/home/devsounio/projects/sounio/evals/2026-12-10-morning/autopoietic_loop")
REPO_ROOT = Path(__file__).resolve().parents[2]

ENDPOINTS = [
    {
        "name": "sounio-rlvr-v1",
        "url": "http://10.100.100.59:18200/v1/chat/completions",
        "model": "sounio-coder-v13",
        "requires_w8_clear": True,
    },
    {
        "name": "qwen4-35b",
        "url": "http://10.100.100.54:18200/v1/chat/completions",
        "model": "qwen4-35b-a3b",
        "requires_w8_clear": False,
    },
]

CANDIDATE_TEMPLATE = """\
use ssm::natr_sedenion::{{NatrStateI64, natr_step_forward_i64}}
use ssm::autopoietic_neuro_jit::{{run_autopoietic_hotswap_certified, anj_print_hex64}}

fn main() -> i32 with IO, Mut, Panic, Div, Alloc {{
    var h_cert = NatrStateI64 {{ c: [0; 16] }}
    // Candidate mutation under Madaros E345/E346 compile-time certification:
    if !natr_step_forward_i64(&!h_cert, 3, 5, 1, {zp}, {zn}, {vp}, {vn}, {dp}, {dn}, {ta}, {tb}, {tc}) {{
        return 1
    }}
    let r = run_autopoietic_hotswap_certified({zp}, {zn}, {vp}, {vn}, {dp}, {dn}, {ta}, {tb}, {tc})
    print("SURVIVOR_PARAMS={zp},{zn},{vp},{vn},{dp},{dn},{ta},{tb},{tc}\\n")
    print("GPU_ACTIVE="); print_int(r.gpu_active); println("")
    print("PERSISTENT_PTR_MATCH="); print_int(r.persistent_ptr_match); println("")
    print("GEN0_REGIME2_ACC="); print_f64(r.gen0_regime2_acc); println("")
    print("STRUCTURAL_PLATEAU_DETECTED="); print_int(r.structural_plateau_detected); println("")
    print("TRIGGER_NEURO_JIT="); print_int(r.trigger_neuro_jit); println("")
    print("GEN1_REGIME2_ACC="); print_f64(r.gen1_regime2_acc); println("")
    print("DARK_PLANE_ANNIHILATED="); print_int(r.dark_plane_annihilated); println("")
    print("SKILL1_RETENTION_DRIFT="); print_f64(r.skill1_retention_drift); println("")
    print("TIME_REVERSAL_BIT_ERROR="); print_int(r.time_reversal_bit_error); println("")
    print("STATE_HASH_HEX="); anj_print_hex64(r.state_hash_i64); println("")
    if r.persistent_ptr_match != 1 {{ return 2 }}
    if r.gen1_regime2_acc < 99.9 {{ return 3 }}
    if r.skill1_retention_drift != 0.0 {{ return 4 }}
    if r.time_reversal_bit_error != 0 {{ return 5 }}
    println("PASS: LLM-synthesized Madaros-certified Neuro-JIT survivor")
    0
}}
"""


def wait_for_w8_sounio_clear(poll_interval: int = 20, timeout_s: int = 3600) -> list[str]:
    """Poll squeue until zero w8-souni jobs are active or pending."""
    deadline = time.time() + timeout_s
    waited_logs = []
    while True:
        res = subprocess.run(
            ["squeue", "-h", "-o", "%i %j %t %R"],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if "w8-souni" in ln]
        if not lines:
            return waited_logs
        msg = f"[{time.strftime('%H:%M:%SZ', time.gmtime())}] waiting for {len(lines)} w8-souni jobs to clear"
        print(msg, flush=True)
        waited_logs.append(msg)
        if time.time() >= deadline:
            raise TimeoutError(f"Timed out waiting for w8-souni jobs to clear: {lines}")
        time.sleep(poll_interval)


def query_llm(url: str, model: str, prompt: str, max_tokens: int = 512) -> dict:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a Sounio systems algebraist designing non-associative 16D sedenion "
                    "NATR-SSM operators certified by Madaros E345/E346. Always return valid JSON "
                    "with keys: zp, zn, vp, vn, dp, dn, ta, tb, tc, rationale."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    if "qwen" in model.lower():
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.time() - t0
    parsed = json.loads(raw)
    msg = parsed["choices"][0]["message"]
    content = msg.get("content") or msg.get("reasoning") or ""
    return {"latency_s": round(dt, 3), "raw": parsed, "content": content}


def parse_mutation_params(text: str) -> dict | None:
    """Extract 9 integer parameters (zp, zn, vp, vn, dp, dn, ta, tb, tc) from LLM text."""
    keys = ("zp", "zn", "vp", "vn", "dp", "dn", "ta", "tb", "tc")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped).strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict) and all(k in obj for k in keys):
            return {k: int(obj[k]) for k in keys}
    except (json.JSONDecodeError, TypeError, ValueError):
        # Parse/coercion failure is expected for free-form rationales; fall back to brace scan below.
        pass
    # Balanced-brace scan across any embedded JSON object (handles nested braces in rationale)
    for start in [i for i, ch in enumerate(text) if ch == "{"]:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : idx + 1])
                        if isinstance(obj, dict) and all(k in obj for k in keys):
                            return {k: int(obj[k]) for k in keys}
                    except Exception:
                        break
    # Fallback: extract natr_step_forward_i64(..., zp, zn, vp, vn, dp, dn, ta, tb, tc)
    m_call = re.search(
        r"natr_step_forward_i64\s*\([^)]*?,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*"
        r"(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
        text,
    )
    if m_call:
        vals = [int(m_call.group(i)) for i in range(1, 10)]
        return dict(zip(keys, vals))
    return None


def run_madaros_check(compiler: str, src_path: Path, log_path: Path) -> tuple[int, str]:
    env = os.environ.copy()
    env["SOUNIO_STDLIB_PATH"] = str(REPO_ROOT / "stdlib")
    res = subprocess.run(
        [compiler, "check", str(src_path)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = res.stdout + res.stderr
    log_path.write_text(out, encoding="utf-8")
    return res.returncode, out


def run_madaros_build(compiler: str, src_path: Path, elf_path: Path, log_path: Path) -> tuple[int, str]:
    env = os.environ.copy()
    env["SOUNIO_STDLIB_PATH"] = str(REPO_ROOT / "stdlib")
    res = subprocess.run(
        [compiler, "build", str(src_path), "-o", str(elf_path)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = res.stdout + res.stderr
    log_path.write_text(out, encoding="utf-8")
    if res.returncode == 0 and elf_path.exists():
        elf_path.chmod(0o755)
    return res.returncode, out


def evaluate_candidate(compiler: str, label: str, params: dict, out_dir: Path) -> dict:
    src_path = out_dir / f"{label}.sio"
    log_path = out_dir / f"{label}_check.log"
    src_path.write_text(CANDIDATE_TEMPLATE.format(**params), encoding="utf-8")
    rc, log = run_madaros_check(compiler, src_path, log_path)
    e345 = ("E345" in log) or ("sedenion associator vanished" in log)
    e346 = ("E346" in log) or ("reversible dark-forgetting leak" in log)
    return {
        "label": label,
        "params": params,
        "src_path": str(src_path),
        "check_log_path": str(log_path),
        "check_rc": rc,
        "certified": rc == 0,
        "e345_rejected": e345,
        "e346_rejected": e346,
        "diagnostic_tail": "\n".join(log.strip().splitlines()[-6:]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--compiler",
        default=str(REPO_ROOT / "artifacts/self-hosted/madaros_gen1"),
        help="Path to unified madaros_gen1 compiler ELF",
    )
    ap.add_argument(
        "--out-dir",
        default=str(DEFAULT_EVAL_DIR),
        help="Directory for raw LLM responses, compiler logs, and survivor ELF",
    )
    ap.add_argument("--skip-squeue-wait", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    compiler = args.compiler

    if not Path(compiler).is_file():
        print(f"ERROR: compiler not found: {compiler}", file=sys.stderr)
        return 2

    if not args.skip_squeue_wait:
        wait_for_w8_sounio_clear()

    records = {"controlled_negatives": [], "llm_candidates": [], "survivor": None}

    # 1. Controlled negative mutations proving Madaros E345 and E346 gates
    neg_e345 = {
        "zp": 1032, "zn": 0,
        "vp": 32832, "vn": 0,
        "dp": 64, "dn": 32768,
        "ta": 1, "tb": 2, "tc": 3,  # associative quaternion triad -> E345
    }
    neg_e346 = {
        "zp": 1032, "zn": 0,
        "vp": 64, "vn": 32768,
        "dp": 32832, "dn": 0,  # leaky d = e6 + e15 on z = e3 + e10 -> E346 (e5 = 2)
        "ta": 1, "tb": 2, "tc": 4,
    }
    res_e345 = evaluate_candidate(compiler, "ctrl_neg_e345_associative", neg_e345, out_dir)
    res_e346 = evaluate_candidate(compiler, "ctrl_neg_e346_leaky_mask", neg_e346, out_dir)
    records["controlled_negatives"].extend([res_e345, res_e346])
    print(f"[ctrl E345] rc={res_e345['check_rc']} e345={res_e345['e345_rejected']}", flush=True)
    print(f"[ctrl E346] rc={res_e346['check_rc']} e346={res_e346['e346_rejected']}", flush=True)

    if not res_e345["e345_rejected"] or not res_e346["e346_rejected"]:
        print("ERROR: controlled negative mutations failed to trigger E345/E346", file=sys.stderr)
        return 3

    # 2. Query both Sovereign LLMs for NATR operator mutations
    base_prompt = (
        "Gen0 associative kernel collapsed to 50.0% accuracy on Regime 2 parenthesis-tree dynamics.\n"
        "Propose a 16D sedenion mutation for:\n"
        "  natr_step_forward_i64(&!h, 3, 5, 1, zp, zn, vp, vn, dp, dn, ta, tb, tc)\n"
        "Constraints:\n"
        "  - Protected Skill 1 readout operator is z_+ = e3 + e10, so zp=1032, zn=0.\n"
        "  - Visible mode v = e6 + e15 has vp=32832, vn=0 and orthogonal dark annihilator "
        "d = e6 - e15 in ker(L_{z_+}) has dp=64, dn=32768 (or propose another orthogonal pair in ker(L_{e3+e10})).\n"
        "  - Choose a non-associative sedenion triad (ta, tb, tc) in 0..15 with [e_ta, e_tb, e_tc] != 0 "
        "(for example, avoid associative quaternion triads like (1,2,3); non-associative triads cross octonion/sedenion "
        "halves such as ta=1, tb=2, tc=8 or ta=2, tb=5, tc=9 or ta=1, tb=2, tc=4).\n"
        "Return ONLY one JSON object with integer fields zp, zn, vp, vn, dp, dn, ta, tb, tc and string rationale."
    )

    survivor_info = None
    for ep in ENDPOINTS:
        name = ep["name"]
        try:
            resp = query_llm(ep["url"], ep["model"], base_prompt, max_tokens=512)
        except Exception as exc:
            err_entry = {"endpoint": name, "round": 1, "error": str(exc)}
            records["llm_candidates"].append(err_entry)
            print(f"[{name}] HTTP error: {exc}", flush=True)
            continue

        raw_path = out_dir / f"{name}_round1_raw.json"
        raw_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        params = parse_mutation_params(resp["content"])
        if params is None:
            records["llm_candidates"].append({
                "endpoint": name, "round": 1, "parse_error": True,
                "raw_path": str(raw_path), "content": resp["content"],
            })
            print(f"[{name}] round1 parse failed", flush=True)
            continue

        ev = evaluate_candidate(compiler, f"llm_{name}_round1", params, out_dir)
        ev["endpoint"] = name
        ev["round"] = 1
        ev["latency_s"] = resp["latency_s"]
        ev["raw_path"] = str(raw_path)
        records["llm_candidates"].append(ev)
        print(
            f"[{name} r1] params={params} rc={ev['check_rc']} cert={ev['certified']} "
            f"e345={ev['e345_rejected']} e346={ev['e346_rejected']}",
            flush=True,
        )

        if ev["certified"] and survivor_info is None:
            survivor_info = ev
        elif not ev["certified"]:
            # Closed-loop compiler feedback round 2!
            repair_prompt = (
                f"Your previous proposal {json.dumps(params)} was REJECTED by Madaros compiler:\n"
                f"{ev['diagnostic_tail']}\n\n"
                "Fix the proposal so that zp=1032, zn=0, vp=32832, vn=0, dp=64, dn=32768, "
                "and (ta, tb, tc) is a genuine non-associative 16D sedenion triad with [e_ta, e_tb, e_tc] != 0 "
                "(e.g. ta=1, tb=2, tc=8 or ta=1, tb=2, tc=4). Return ONLY JSON."
            )
            try:
                resp2 = query_llm(ep["url"], ep["model"], repair_prompt, max_tokens=512)
                raw2 = out_dir / f"{name}_round2_raw.json"
                raw2.write_text(json.dumps(resp2, indent=2), encoding="utf-8")
                params2 = parse_mutation_params(resp2["content"])
                if params2 is not None:
                    ev2 = evaluate_candidate(compiler, f"llm_{name}_round2", params2, out_dir)
                    ev2["endpoint"] = name
                    ev2["round"] = 2
                    ev2["latency_s"] = resp2["latency_s"]
                    ev2["raw_path"] = str(raw2)
                    records["llm_candidates"].append(ev2)
                    print(
                        f"[{name} r2] params={params2} rc={ev2['check_rc']} cert={ev2['certified']}",
                        flush=True,
                    )
                    if ev2["certified"] and survivor_info is None:
                        survivor_info = ev2
            except Exception as exc2:
                records["llm_candidates"].append({"endpoint": name, "round": 2, "error": str(exc2)})

    if survivor_info is None:
        print("ERROR: no LLM proposal passed Madaros certification!", file=sys.stderr)
        (out_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        return 4

    # 3. Compile the LLM-synthesized Madaros-certified survivor into a native ELF
    survivor_elf = out_dir / "survivor_hotswap.elf"
    build_log = out_dir / "survivor_build.log"
    b_rc, _ = run_madaros_build(compiler, Path(survivor_info["src_path"]), survivor_elf, build_log)
    survivor_info["build_rc"] = b_rc
    survivor_info["survivor_elf"] = str(survivor_elf)
    survivor_info["build_log_path"] = str(build_log)
    records["survivor"] = survivor_info

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"SURVIVOR_BUILD_RC={b_rc} ELF={survivor_elf} SUMMARY={summary_path}", flush=True)
    return 0 if b_rc == 0 else 5


if __name__ == "__main__":
    raise SystemExit(main())
