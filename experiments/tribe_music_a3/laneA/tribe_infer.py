#!/usr/bin/env python3
"""[Sato] A3 Q1 — Lane A, Item 3: TRIBE v2 audio-only inference driver.

Runs inside the Slurm GPU job environment initialized by a3_q1_laneA_infer.sbatch:
- Strictly uses get_audio_and_text_events(..., audio_only=True); monkey-patches
  TribeModel.get_events_dataframe to forbid any accidental call.
- Evaluates all 18 stimulus WAVs ({true,wrongtrack,indexplus1}-run-0{1..6}.wav)
  from BASE/restricted/a3-q1-stim/, plus true-run-01.wav a second time with a
  fresh model instance and a brand-new empty feature cache directory.
- Extracts the time axis directly from the returned neuralset Segment objects,
  verifies strict 1 s spacing starting at 0.0 s, fails if > 2 rows are missing
  or any interior row is missing, and fills at most 2 missing rows at the END
  by repeating the last row (recording and logging every padded count).
- Writes vertex-major little-endian float32 [20484][615] .f32 files (no header,
  50,390,640 bytes each) and meta.json under BASE/a3-q1/preds/.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import pathlib
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import torch


TARGET_ROWS = 615
TARGET_VERTICES = 20484
MAX_MISSING_END_ROWS = 2
MAX_REPEAT_DIFF = 1.0e-4
MAX_PEAK_GPU_BYTES = 8 * (1024 ** 3)  # 8 GiB


def validate_and_align_segments(
    preds: np.ndarray,
    segments: list[Any],
    run_label: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate segment time axis (1 s spacing from 0) and pad <= 2 end rows."""
    if preds.ndim != 2 or preds.shape[1] != TARGET_VERTICES:
        raise RuntimeError(
            f"{run_label}: unexpected preds shape {preds.shape}, expected (~615, {TARGET_VERTICES})"
        )
    if len(segments) != preds.shape[0]:
        raise RuntimeError(
            f"{run_label}: len(segments)={len(segments)} != preds.shape[0]={preds.shape[0]}"
        )
    if not bool(np.isfinite(preds).all()):
        n_bad = int(np.size(preds) - np.count_nonzero(np.isfinite(preds)))
        raise RuntimeError(f"{run_label}: non-finite prediction values ({n_bad})")

    n_raw = int(preds.shape[0])
    n_missing = TARGET_ROWS - n_raw
    if n_missing < 0:
        raise RuntimeError(
            f"{run_label}: received {n_raw} rows (> {TARGET_ROWS} expected seconds)"
        )
    if n_missing > MAX_MISSING_END_ROWS:
        raise RuntimeError(
            f"{run_label}: {n_missing} missing rows (> {MAX_MISSING_END_ROWS} allowed); raw={n_raw}"
        )

    starts = np.array([float(s.start) for s in segments], dtype=np.float64)
    durations = np.array([float(s.duration) for s in segments], dtype=np.float64)
    expected_starts = np.arange(n_raw, dtype=np.float64)

    max_start_err = float(np.max(np.abs(starts - expected_starts))) if n_raw > 0 else 0.0
    if not np.allclose(starts, expected_starts, atol=1.0e-4, rtol=0.0):
        raise RuntimeError(
            f"{run_label}: segment starts do not follow 1 s spacing from 0 "
            f"(max_err={max_start_err:.6g}, first5={starts[:5].tolist()}, last5={starts[-5:].tolist()})"
        )
    max_dur_err = float(np.max(np.abs(durations - 1.0))) if n_raw > 0 else 0.0
    if not np.allclose(durations, 1.0, atol=1.0e-4, rtol=0.0):
        raise RuntimeError(
            f"{run_label}: segment durations deviate from 1.0 s (max_err={max_dur_err:.6g})"
        )

    preds_f32 = np.asarray(preds, dtype=np.float32)
    if n_missing > 0:
        tail = np.repeat(preds_f32[-1:, :], n_missing, axis=0)
        preds_aligned = np.concatenate([preds_f32, tail], axis=0)
        pad_note = (
            f"filled {n_missing} missing row(s) at END (seconds {n_raw}..{TARGET_ROWS - 1}) "
            f"by repeating last row (second {n_raw - 1})"
        )
    else:
        preds_aligned = preds_f32
        pad_note = "0 missing rows; no end padding required"

    if preds_aligned.shape != (TARGET_ROWS, TARGET_VERTICES):
        raise RuntimeError(f"{run_label}: post-pad shape {preds_aligned.shape} invalid")

    info = {
        "raw_rows": n_raw,
        "missing_end_rows_filled": n_missing,
        "padding_note": pad_note,
        "segment_start_first": float(starts[0]),
        "segment_start_last": float(starts[-1]),
        "max_start_grid_error_sec": max_start_err,
        "max_duration_error_sec": max_dur_err,
    }
    return preds_aligned, info


def to_contract_vertex_major_bytes(preds_time_major: np.ndarray) -> bytes:
    """Convert (615, 20484) time-major array to [20484][615] little-endian float32 bytes."""
    if preds_time_major.shape != (TARGET_ROWS, TARGET_VERTICES):
        raise RuntimeError(f"Expected ({TARGET_ROWS}, {TARGET_VERTICES}), got {preds_time_major.shape}")
    vm = np.ascontiguousarray(preds_time_major.T, dtype="<f4")
    if vm.shape != (TARGET_VERTICES, TARGET_ROWS):
        raise RuntimeError(f"Unexpected transposed shape {vm.shape}")
    raw = vm.tobytes(order="C")
    if len(raw) != TARGET_VERTICES * TARGET_ROWS * 4:
        raise RuntimeError(f"Unexpected byte count {len(raw)}")
    return raw


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def run_inference(args: argparse.Namespace) -> int:
    from tribev2.demo_utils import TribeModel, get_audio_and_text_events

    def _forbidden_get_events_dataframe(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("FORBIDDEN: TribeModel.get_events_dataframe must never be called")

    TribeModel.get_events_dataframe = _forbidden_get_events_dataframe  # type: ignore[assignment]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for TRIBE v2 inference")

    stim_dir = pathlib.Path(args.stim_dir)
    out_dir = pathlib.Path(args.out_dir)
    checkpoint_dir = pathlib.Path(args.checkpoint_dir)
    hf_home = pathlib.Path(os.environ["HF_HOME"])
    xdg_cache = pathlib.Path(os.environ.get("XDG_CACHE_HOME", str(hf_home)))
    out_dir.mkdir(parents=True, exist_ok=True)

    main_cache = hf_home / "feature-cache-main"
    repeat_cache = hf_home / "feature-cache-repeat-empty"
    if repeat_cache.exists():
        raise RuntimeError(f"Repeat cache directory already exists: {repeat_cache}")

    t_job_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    model = TribeModel.from_pretrained(
        checkpoint_dir,
        cache_folder=main_cache,
        device="cuda",
        config_update={"data.audio_feature.model_name": "facebook/w2v-bert-2.0"},
    )

    set_names = ("true", "wrongtrack", "indexplus1")
    run_records: list[dict[str, Any]] = []
    true_run01_aligned: np.ndarray | None = None

    for set_name in set_names:
        for run_idx in range(1, 7):
            tag = f"{set_name}-run-0{run_idx}"
            wav_path = stim_dir / f"{tag}.wav"
            if not wav_path.is_file():
                raise FileNotFoundError(f"Missing stimulus WAV: {wav_path}")

            t0 = time.monotonic()
            event_df = pd.DataFrame(
                [
                    {
                        "type": "Audio",
                        "filepath": str(wav_path),
                        "start": 0,
                        "timeline": "default",
                        "subject": "default",
                    }
                ]
            )
            events = get_audio_and_text_events(event_df, audio_only=True)
            event_types = sorted(str(x) for x in events["type"].unique())
            if event_types != ["Audio"]:
                raise RuntimeError(f"{tag}: unexpected event types {event_types}")

            preds, segments = model.predict(events=events, verbose=False)
            elapsed_run = time.monotonic() - t0

            aligned, seg_info = validate_and_align_segments(preds, segments, tag)
            if tag == "true-run-01":
                true_run01_aligned = aligned.copy()

            out_f32 = out_dir / f"{tag}.f32"
            out_f32.write_bytes(to_contract_vertex_major_bytes(aligned))

            peak_alloc = int(torch.cuda.max_memory_allocated())
            print(
                f"[tribe_infer] {tag}: raw_shape={list(preds.shape)} "
                f"filled_end_rows={seg_info['missing_end_rows_filled']} "
                f"elapsed={elapsed_run:.2f}s peak_alloc_mib={peak_alloc / (1024**2):.1f} "
                f"({seg_info['padding_note']})",
                flush=True,
            )

            run_records.append(
                {
                    "run_tag": tag,
                    "output_file": out_f32.name,
                    "output_bytes": TARGET_VERTICES * TARGET_ROWS * 4,
                    "output_layout": "little-endian float32 vertex-major [20484][615]",
                    "events_rows": int(len(events)),
                    "events_types": event_types,
                    "raw_preds_shape": list(preds.shape),
                    "preds_dtype": str(preds.dtype),
                    "preds_finite": True,
                    "elapsed_seconds": elapsed_run,
                    **seg_info,
                }
            )

    if true_run01_aligned is None:
        raise RuntimeError("true-run-01 was not evaluated")

    # Release first model instance before instantiating empty-cache repeat model so peak VRAM
    # reflects single-model execution (< 8 GiB).
    del model
    gc.collect()
    torch.cuda.empty_cache()

    if repeat_cache.exists() and any(repeat_cache.iterdir()):
        raise RuntimeError("repeat_cache is not empty prior to repeat check")

    t_rep0 = time.monotonic()
    model_repeat = TribeModel.from_pretrained(
        checkpoint_dir,
        cache_folder=repeat_cache,
        device="cuda",
        config_update={"data.audio_feature.model_name": "facebook/w2v-bert-2.0"},
    )
    wav_run01 = stim_dir / "true-run-01.wav"
    event_df_rep = pd.DataFrame(
        [
            {
                "type": "Audio",
                "filepath": str(wav_run01),
                "start": 0,
                "timeline": "default",
                "subject": "default",
            }
        ]
    )
    events_rep = get_audio_and_text_events(event_df_rep, audio_only=True)
    preds_rep, segments_rep = model_repeat.predict(events=events_rep, verbose=False)
    elapsed_rep = time.monotonic() - t_rep0
    aligned_rep, seg_info_rep = validate_and_align_segments(
        preds_rep, segments_rep, "true-run-01-repeat-empty-cache"
    )

    repeat_max_abs_diff = float(np.max(np.abs(aligned_rep - true_run01_aligned)))
    repeat_mean_abs_diff = float(np.mean(np.abs(aligned_rep - true_run01_aligned)))
    print(
        f"[tribe_infer] true-run-01 repeat (empty cache): max_abs_diff={repeat_max_abs_diff:.6e} "
        f"mean_abs_diff={repeat_mean_abs_diff:.6e} elapsed={elapsed_rep:.2f}s "
        f"({seg_info_rep['padding_note']})",
        flush=True,
    )
    if repeat_max_abs_diff > MAX_REPEAT_DIFF:
        raise RuntimeError(
            f"Repeat difference max {repeat_max_abs_diff:.6e} exceeds {MAX_REPEAT_DIFF:.1e}"
        )

    total_wall = time.monotonic() - t_job_start
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    if peak_allocated_bytes >= MAX_PEAK_GPU_BYTES:
        raise RuntimeError(
            f"Peak GPU allocated memory {peak_allocated_bytes} >= 8 GiB ({MAX_PEAK_GPU_BYTES})"
        )

    # Audit HF_HOME and XDG_CACHE_HOME for any forbidden Llama or V-JEPA2 files
    cache_roots = [hf_home]
    if xdg_cache != hf_home and xdg_cache.exists():
        cache_roots.append(xdg_cache)
    cache_files: list[str] = []
    for croot in cache_roots:
        for p in sorted(croot.rglob("*")):
            if p.is_file():
                cache_files.append(f"{croot.name}/{p.relative_to(croot).as_posix()}")
    forbidden = [
        p for p in cache_files if any(tok in p.lower() for tok in ("llama", "vjepa", "jepa2"))
    ]
    if forbidden:
        raise RuntimeError(f"Forbidden Llama/V-JEPA2 cache files detected: {forbidden}")

    dev_props = torch.cuda.get_device_properties(0)
    total_padded_runs = sum(1 for r in run_records if r["missing_end_rows_filled"] > 0)

    meta = {
        "status": "ESTABLISHED",
        "station": "[Sato] A3 Q1 Lane A",
        "revisions": {
            "sounio_branch": "research/sato-a3-q1",
            "sounio_commit": args.sounio_commit,
            "tribev2_source_repo": "https://github.com/facebookresearch/tribev2.git",
            "tribev2_source_commit": args.tribev2_commit,
            "tribev2_weights": f"facebook/tribev2@{args.weights_commit}",
            "audio_weights": f"facebook/w2v-bert-2.0@{args.w2v_commit}",
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "transformers": pkg_version("transformers"),
            "neuralset": pkg_version("neuralset"),
            "neuraltrain": pkg_version("neuraltrain"),
            "exca": pkg_version("exca"),
            "x_transformers": pkg_version("x-transformers"),
            "soundfile": pkg_version("soundfile"),
        },
        "gpu": {
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{dev_props.major}.{dev_props.minor}",
            "total_vram_bytes": int(dev_props.total_memory),
            "total_vram_mib": dev_props.total_memory / (1024 ** 2),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
            "slurm_node": os.environ.get("SLURMD_NODENAME", platform.node()),
        },
        "wall_time_seconds": total_wall,
        "peak_memory": {
            "torch_cuda_peak_allocated_bytes": peak_allocated_bytes,
            "torch_cuda_peak_allocated_mib": peak_allocated_bytes / (1024 ** 2),
            "torch_cuda_peak_allocated_gib": peak_allocated_bytes / (1024 ** 3),
            "torch_cuda_peak_reserved_bytes": peak_reserved_bytes,
            "torch_cuda_peak_reserved_mib": peak_reserved_bytes / (1024 ** 2),
            "torch_cuda_peak_reserved_gib": peak_reserved_bytes / (1024 ** 3),
        },
        "call_audit": {
            "audio_only": True,
            "get_events_dataframe_called": False,
            "llama_vjepa_cache_files": forbidden,
            "cache_file_count": len(cache_files),
        },
        "repeat_empty_cache_check": {
            "run_tag": "true-run-01",
            "empty_cache_verified": True,
            "elapsed_seconds": elapsed_rep,
            "max_abs_diff": repeat_max_abs_diff,
            "mean_abs_diff": repeat_mean_abs_diff,
            "threshold": MAX_REPEAT_DIFF,
            "held": repeat_max_abs_diff <= MAX_REPEAT_DIFF,
            **seg_info_rep,
        },
        "padding_summary": {
            "runs_evaluated": len(run_records),
            "runs_with_end_rows_filled": total_padded_runs,
            "max_missing_end_rows_filled": max(r["missing_end_rows_filled"] for r in run_records),
        },
        "runs": run_records,
    }

    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[tribe_infer] Wrote {meta_path} (total_wall={total_wall:.2f}s)", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TRIBE v2 audio-only inference for A3 Q1 Lane A")
    p.add_argument("--stim-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--sounio-commit", required=True)
    p.add_argument("--tribev2-commit", required=True)
    p.add_argument("--weights-commit", required=True)
    p.add_argument("--w2v-commit", required=True)
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_inference(parse_args()))
