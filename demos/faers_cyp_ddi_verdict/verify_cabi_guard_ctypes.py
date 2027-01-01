#!/usr/bin/env python3
"""Verify boundary-attested Tacrolimus DDI shared library via Python ctypes."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_receipt_before_load(so_path: Path, receipt: dict) -> int:
    if receipt.get("schema") != "sounio.package-boundary-receipt.v1":
        raise AssertionError(f"bad schema: {receipt.get('schema')}")
    if receipt.get("mode") != "strict" or receipt.get("verdict") != "OK":
        raise AssertionError(f"receipt is not strict OK: {receipt.get('mode')}/{receipt.get('verdict')}")
    engine = receipt.get("engine", {})
    if engine.get("boundary_collector") != "madaros-raw-ast-v1":
        raise AssertionError(f"unexpected collector: {engine.get('boundary_collector')}")
    nodes = receipt.get("graph", {}).get("nodes", [])
    if len(nodes) != 2:
        raise AssertionError(f"expected 2 nodes in closure graph, got {len(nodes)}")
    actual_sha = sha256_file(so_path)
    expected_sha = receipt.get("hashes", {}).get("elf_sha256", "")
    if actual_sha != expected_sha:
        raise AssertionError(f"ELF SHA-256 mismatch: actual={actual_sha} receipt={expected_sha}")
    return len(nodes)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <libtacrolimus_ddi_guard.so> <receipt.json>")
    so_path = Path(sys.argv[1]).resolve()
    receipt_path = Path(sys.argv[2]).resolve()
    receipt = json.loads(receipt_path.read_text(encoding="ascii"))

    # Fail-closed check: tampered digest must be refused before ctypes.CDLL.
    tampered = json.loads(json.dumps(receipt))
    tampered["hashes"]["elf_sha256"] = "0" * 64
    try:
        verify_receipt_before_load(so_path, tampered)
    except AssertionError:
        pass
    else:
        raise AssertionError("tampered receipt digest was not refused")

    node_count = verify_receipt_before_load(so_path, receipt)

    lib = ctypes.CDLL(str(so_path))
    lib.sounio_tac_pbox_lo_ng_ml.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.sounio_tac_pbox_lo_ng_ml.restype = ctypes.c_double
    lib.sounio_tac_pbox_hi_ng_ml.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.sounio_tac_pbox_hi_ng_ml.restype = ctypes.c_double
    lib.sounio_tac_guardrail_verdict.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.sounio_tac_guardrail_verdict.restype = ctypes.c_int64
    lib.sounio_tac_pbpk28_anchor_tag.argtypes = []
    lib.sounio_tac_pbpk28_anchor_tag.restype = ctypes.c_int64
    lib.sounio_tac_sporos_prov_tag.argtypes = []
    lib.sounio_tac_sporos_prov_tag.restype = ctypes.c_int64

    boost6 = 1.0 + (0.45 * 6.0) / 16.0
    lo6 = lib.sounio_tac_pbox_lo_ng_ml(7.5, 11.2, 6.0, 1.0)
    hi6 = lib.sounio_tac_pbox_hi_ng_ml(7.5, 11.2, 6.0, 1.0)
    assert abs(lo6 - 7.5 * boost6) < 1e-12, f"lo6 mismatch: {lo6}"
    assert abs(hi6 - 11.2 * boost6) < 1e-12, f"hi6 mismatch: {hi6}"
    assert lib.sounio_tac_guardrail_verdict(7.5, 11.2, 6.0, 1.0, 1.0) == 0
    assert lib.sounio_tac_guardrail_verdict(8.5, 12.5, 12.0, 1.0, 1.0) == 2
    assert lib.sounio_tac_guardrail_verdict(7.5, 11.2, 40.0, 1.0, 1.0) == 2
    assert lib.sounio_tac_guardrail_verdict(6.0, 8.0, 0.0, 1.8, 2.4) == 2
    assert lib.sounio_tac_guardrail_verdict(3.2, 7.0, 0.0, 1.0, 1.0) == 3
    assert lib.sounio_tac_guardrail_verdict(5.1, 14.5, 0.0, 1.0, 1.0) == 4
    assert lib.sounio_tac_guardrail_verdict(math.nan, 10.0, 6.0, 1.0, 1.0) == -1
    assert lib.sounio_tac_guardrail_verdict(6.0, 9.0, 6.0, 2.0, 1.5) == -1
    assert lib.sounio_tac_pbpk28_anchor_tag() == 20815064
    assert lib.sounio_tac_sporos_prov_tag() == 6401329534552970379

    print(f"TACROLIMUS_CABI_CTYPES_PASS nodes={node_count}")


if __name__ == "__main__":
    main()
