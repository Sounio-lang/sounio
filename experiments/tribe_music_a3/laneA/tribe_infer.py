#!/usr/bin/env python3
"""[Sato] A3 Q1 — Lane A, Item 3: TRIBE v2 audio-only inference driver (CUDA & CPU).

Supports `--device {cuda,cpu}` and `--mode {full,pilot}`:
- Strictly uses `get_audio_and_text_events(..., audio_only=True)`; monkey-patches
  `TribeModel.get_events_dataframe` to forbid any accidental call.
- With `--device cpu`:
  * Makes zero `torch.cuda.*` calls anywhere and monkey-patches `torch.cuda.init` /
    `torch.cuda._lazy_init` to fail immediately if any library attempts CUDA init.
  * Forces `data.audio_feature.device = "cpu"` (plus unused modality extractors and
    `accelerator = "cpu"`) via `config_update`, keeping all weights, pins, and
    float32 precision settings identical.
  * Verifies all loaded model parameters and buffers reside on `cpu` in `torch.float32`.
- `--mode pilot`: runs the 30 s synthetic WAV of Slurm 36736 (comparing its shape
  against the `(30, 20484)` smoke baseline) and then `true-run-01.wav` only,
  writing diagnostics only to `--pilot-out` and never touching `preds/`.
- `--mode full`: evaluates all 18 stimulus WAVs (`{true,wrongtrack,indexplus1}-run-0{1..6}.wav`)
  plus `true-run-01.wav` a second time with a fresh model instance and a brand-new
  empty feature cache, writing `[20484][615]` little-endian float32 `.f32` files
  and `meta.json` under `--out-dir` (`BASE/a3-q1/preds/`).
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import pathlib
import platform
import resource
import time
from typing import Any

import numpy as np
import pandas as pd
import torch


TARGET_ROWS = 615
SMOKE_ROWS = 30
TARGET_VERTICES = 20484
MAX_MISSING_END_ROWS = 2
MAX_REPEAT_DIFF = 1.0e-4
MAX_PEAK_GPU_BYTES = 8 * (1024 ** 3)  # 8 GiB (CUDA mode only)


def read_cpu_model_name() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        # /proc/cpuinfo may be missing; the platform fallback below is used.
        pass
    return platform.processor() or "unknown"


def read_peak_rss_kib() -> dict[str, int]:
    """Return process and child peak RSS in KiB from getrusage and /proc/self/status."""
    ru_self = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    ru_children = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    vm_hwm_kib = 0
    try:
        for line in pathlib.Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    vm_hwm_kib = int(parts[1])
                break
    except OSError:
        # /proc/self/status may be missing; the getrusage value is used.
        pass
    return {
        "ru_maxrss_self_kib": ru_self,
        "ru_maxrss_children_kib": ru_children,
        "proc_vmhwm_self_kib": vm_hwm_kib,
        "max_observed_process_kib": max(ru_self, ru_children, vm_hwm_kib),
    }


def read_wheel_record(dist_name: str) -> dict[str, Any]:
    """Inspect dist-info metadata (WHEEL, direct_url.json) for provenance recording."""
    try:
        dist = importlib.metadata.distribution(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return {"version": "not_installed"}
    info: dict[str, Any] = {"version": dist.version}
    wheel_txt = dist.read_text("WHEEL")
    if wheel_txt:
        tags = [
            line.split(":", 1)[1].strip()
            for line in wheel_txt.splitlines()
            if line.startswith("Tag:")
        ]
        info["wheel_tags"] = tags
    direct_txt = dist.read_text("direct_url.json")
    if direct_txt:
        try:
            info["direct_url"] = json.loads(direct_txt)
        except json.JSONDecodeError:
            # A malformed direct_url.json only leaves this provenance field out.
            pass
    return info


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def enforce_cpu_no_cuda_guard() -> None:
    """Block any CUDA runtime initialization while leaving is_available() query-safe."""
    def _forbidden_cuda_init(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("FORBIDDEN: CUDA initialization attempted while --device=cpu")

    if hasattr(torch.cuda, "init"):
        torch.cuda.init = _forbidden_cuda_init  # type: ignore[assignment]
    if hasattr(torch.cuda, "_lazy_init"):
        torch.cuda._lazy_init = _forbidden_cuda_init  # type: ignore[assignment]


def build_config_update(device: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "data.audio_feature.model_name": "facebook/w2v-bert-2.0",
    }
    if device == "cpu":
        cfg.update(
            {
                "data.audio_feature.device": "cpu",
                "data.text_feature.device": "cpu",
                "data.image_feature.image.device": "cpu",
                "data.video_feature.image.device": "cpu",
                "accelerator": "cpu",
            }
        )
    return cfg


def verify_model_device_and_dtype(xp: Any, expected_device: str) -> dict[str, Any]:
    """Verify brain model and audio extractor device placement and float32 parameter dtypes."""
    brain_model = xp._model
    if brain_model is None:
        raise RuntimeError("TribeModel._model is None after from_pretrained")
    param_devices = sorted({p.device.type for p in brain_model.parameters()})
    buffer_devices = sorted({b.device.type for b in brain_model.buffers()})
    float_dtypes = sorted(
        {str(p.dtype) for p in brain_model.parameters() if p.is_floating_point()}
        | {str(b.dtype) for b in brain_model.buffers() if b.is_floating_point()}
    )
    if param_devices != [expected_device]:
        raise RuntimeError(f"Expected parameter devices [{expected_device}], got {param_devices}")
    if buffer_devices and any(d != expected_device for d in buffer_devices):
        raise RuntimeError(f"Unexpected buffer devices {buffer_devices} for {expected_device}")
    if float_dtypes != ["torch.float32"]:
        raise RuntimeError(f"Expected pure torch.float32 model parameters, got {float_dtypes}")
    audio_ext_device = str(getattr(xp.data.audio_feature, "device", "unknown"))
    if audio_ext_device != expected_device:
        raise RuntimeError(
            f"Expected data.audio_feature.device == {expected_device!r}, got {audio_ext_device!r}"
        )
    return {
        "brain_model_param_devices": param_devices,
        "brain_model_buffer_devices": buffer_devices,
        "brain_model_float_dtypes": float_dtypes,
        "audio_extractor_device": audio_ext_device,
        "torch_default_dtype": str(torch.get_default_dtype()),
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def validate_and_align_segments(
    preds: np.ndarray,
    segments: list[Any],
    run_label: str,
    target_rows: int = TARGET_ROWS,
    max_missing_end_rows: int = MAX_MISSING_END_ROWS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate segment time axis (1 s spacing from 0) and pad <= max_missing_end_rows end rows."""
    if preds.ndim != 2 or preds.shape[1] != TARGET_VERTICES:
        raise RuntimeError(
            f"{run_label}: unexpected preds shape {preds.shape}, expected (~{target_rows}, {TARGET_VERTICES})"
        )
    if len(segments) != preds.shape[0]:
        raise RuntimeError(
            f"{run_label}: len(segments)={len(segments)} != preds.shape[0]={preds.shape[0]}"
        )
    if not bool(np.isfinite(preds).all()):
        n_bad = int(np.size(preds) - np.count_nonzero(np.isfinite(preds)))
        raise RuntimeError(f"{run_label}: non-finite prediction values ({n_bad})")

    n_raw = int(preds.shape[0])
    n_missing = target_rows - n_raw
    if n_missing < 0:
        raise RuntimeError(
            f"{run_label}: received {n_raw} rows (> {target_rows} expected seconds)"
        )
    if n_missing > max_missing_end_rows:
        raise RuntimeError(
            f"{run_label}: {n_missing} missing rows (> {max_missing_end_rows} allowed); raw={n_raw}"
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
            f"filled {n_missing} missing row(s) at END (seconds {n_raw}..{target_rows - 1}) "
            f"by repeating last row (second {n_raw - 1})"
        )
    else:
        preds_aligned = preds_f32
        pad_note = "0 missing rows; no end padding required"

    if preds_aligned.shape != (target_rows, TARGET_VERTICES):
        raise RuntimeError(f"{run_label}: post-pad shape {preds_aligned.shape} invalid")

    info = {
        "raw_rows": n_raw,
        "target_rows": target_rows,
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


def audit_cache_no_llama_vjepa(hf_home: pathlib.Path, xdg_cache: pathlib.Path) -> tuple[list[str], list[str]]:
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
    return cache_files, forbidden


def predict_single_wav(
    model: Any,
    get_audio_and_text_events_fn: Any,
    wav_path: pathlib.Path,
    tag: str,
    target_rows: int,
    max_missing_end_rows: int,
) -> tuple[np.ndarray, list[int], dict[str, Any]]:
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing WAV input: {wav_path}")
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
    events = get_audio_and_text_events_fn(event_df, audio_only=True)
    event_types = sorted(str(x) for x in events["type"].unique())
    if event_types != ["Audio"]:
        raise RuntimeError(f"{tag}: unexpected event types {event_types}")

    preds, segments = model.predict(events=events, verbose=False)
    elapsed_run = time.monotonic() - t0
    raw_shape = [int(x) for x in preds.shape]
    aligned, seg_info = validate_and_align_segments(
        preds,
        segments,
        tag,
        target_rows=target_rows,
        max_missing_end_rows=max_missing_end_rows,
    )
    rec = {
        "run_tag": tag,
        "events_rows": int(len(events)),
        "events_types": event_types,
        "raw_preds_shape": raw_shape,
        "preds_dtype": str(preds.dtype),
        "preds_finite": True,
        "elapsed_seconds": elapsed_run,
        **seg_info,
    }
    return aligned, raw_shape, rec


def collect_wheel_manifest(wheels_dir: str | None) -> list[dict[str, str]]:
    if not wheels_dir:
        return []
    wpath = pathlib.Path(wheels_dir)
    if not wpath.is_dir():
        return []
    import hashlib

    entries: list[dict[str, str]] = []
    for whl in sorted(wpath.glob("*.whl")):
        h = hashlib.sha256(whl.read_bytes()).hexdigest()
        entries.append({"filename": whl.name, "sha256": h})
    return entries


def run_inference(args: argparse.Namespace) -> int:
    device = args.device
    if device == "cpu":
        enforce_cpu_no_cuda_guard()
        if args.threads > 0:
            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(min(4, max(1, args.threads // 8)))

    from tribev2.demo_utils import TribeModel, get_audio_and_text_events

    def _forbidden_get_events_dataframe(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("FORBIDDEN: TribeModel.get_events_dataframe must never be called")

    TribeModel.get_events_dataframe = _forbidden_get_events_dataframe  # type: ignore[assignment]

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required when --device=cuda")
        torch.cuda.reset_peak_memory_stats()

    stim_dir = pathlib.Path(args.stim_dir)
    checkpoint_dir = pathlib.Path(args.checkpoint_dir)
    hf_home = pathlib.Path(os.environ["HF_HOME"])
    xdg_cache = pathlib.Path(os.environ.get("XDG_CACHE_HOME", str(hf_home)))
    cfg_update = build_config_update(device)

    t_job_start = time.monotonic()

    if args.mode == "pilot":
        if not args.smoke_wav or not args.pilot_out:
            raise RuntimeError("--mode=pilot requires --smoke-wav and --pilot-out")
        if args.out_dir:
            raise RuntimeError("--mode=pilot must NOT receive --out-dir (writes to preds/ forbidden in pilot)")

        pilot_cache = hf_home / "feature-cache-pilot"
        model = TribeModel.from_pretrained(
            checkpoint_dir,
            cache_folder=pilot_cache,
            device=device,
            config_update=cfg_update,
        )
        dtype_audit = verify_model_device_and_dtype(model, device)

        # 1. 30 s synthetic WAV from Slurm 36736 smoke
        smoke_wav = pathlib.Path(args.smoke_wav)
        _smoke_aligned, smoke_raw_shape, smoke_rec = predict_single_wav(
            model,
            get_audio_and_text_events,
            smoke_wav,
            "smoke-synthetic-30s",
            target_rows=SMOKE_ROWS,
            max_missing_end_rows=0,
        )
        smoke_matches_36736 = smoke_raw_shape == [30, 20484]
        if not smoke_matches_36736:
            raise RuntimeError(
                f"30s smoke shape {smoke_raw_shape} does not match Slurm 36736 [30, 20484]"
            )
        print(
            f"[tribe_infer][pilot] smoke-synthetic-30s: shape={smoke_raw_shape} "
            f"matches_slurm_36736={smoke_matches_36736} elapsed={smoke_rec['elapsed_seconds']:.2f}s",
            flush=True,
        )
        gc.collect()

        # 2. true-run-01.wav only
        _r01_aligned, r01_raw_shape, r01_rec = predict_single_wav(
            model,
            get_audio_and_text_events,
            stim_dir / "true-run-01.wav",
            "true-run-01",
            target_rows=TARGET_ROWS,
            max_missing_end_rows=MAX_MISSING_END_ROWS,
        )
        rss_info = read_peak_rss_kib()
        print(
            f"[tribe_infer][pilot] true-run-01: raw_shape={r01_raw_shape} "
            f"filled_end_rows={r01_rec['missing_end_rows_filled']} "
            f"elapsed={r01_rec['elapsed_seconds']:.2f}s "
            f"max_rss_mib={rss_info['max_observed_process_kib'] / 1024.0:.1f} "
            f"({r01_rec['padding_note']})",
            flush=True,
        )

        cache_files, forbidden = audit_cache_no_llama_vjepa(hf_home, xdg_cache)
        total_wall = time.monotonic() - t_job_start

        pilot_report = {
            "status": "ESTABLISHED",
            "mode": "pilot",
            "device": device,
            "preds_dir_touched": False,
            "revisions": {
                "sounio_commit": args.sounio_commit,
                "tribev2_source_commit": args.tribev2_commit,
                "tribev2_weights": f"facebook/tribev2@{args.weights_commit}",
                "audio_weights": f"facebook/w2v-bert-2.0@{args.w2v_commit}",
            },
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_wheel": read_wheel_record("torch"),
                "torchvision_wheel": read_wheel_record("torchvision"),
                "downloaded_wheels": collect_wheel_manifest(args.wheels_dir),
                "numpy": np.__version__,
                "transformers": pkg_version("transformers"),
                "neuralset": pkg_version("neuralset"),
                "neuraltrain": pkg_version("neuraltrain"),
                "exca": pkg_version("exca"),
                "x_transformers": pkg_version("x-transformers"),
            },
            "compute": {
                "cpu_model": read_cpu_model_name(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
                "slurm_node": os.environ.get("SLURMD_NODENAME", platform.node()),
                "torch_num_threads": torch.get_num_threads(),
                "torch_num_interop_threads": torch.get_num_interop_threads(),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
                "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
                "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
            },
            "dtype_and_device_audit": dtype_audit,
            "smoke_30s_comparison": {
                "slurm_36736_gpu_shape": [30, 20484],
                "cpu_pilot_shape": smoke_raw_shape,
                "shape_exact_match": smoke_matches_36736,
                **smoke_rec,
            },
            "true_run_01_pilot": r01_rec,
            "wall_time_seconds": total_wall,
            "peak_rss": {
                **rss_info,
                "max_observed_process_gib": rss_info["max_observed_process_kib"] / (1024.0 ** 2),
            },
            "call_audit": {
                "audio_only": True,
                "get_events_dataframe_called": False,
                "cuda_calls_made": False if device == "cpu" else True,
                "llama_vjepa_cache_files": forbidden,
                "cache_file_count": len(cache_files),
            },
        }
        pilot_out_path = pathlib.Path(args.pilot_out)
        pilot_out_path.parent.mkdir(parents=True, exist_ok=True)
        pilot_out_path.write_text(
            json.dumps(pilot_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"[tribe_infer][pilot] Wrote {pilot_out_path} (total_wall={total_wall:.2f}s)", flush=True)
        return 0

    # Full mode: 18 runs + empty-cache repeat of true-run-01, writing to --out-dir (preds/)
    if not args.out_dir:
        raise RuntimeError("--mode=full requires --out-dir")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    main_cache = hf_home / "feature-cache-main"
    repeat_cache = hf_home / "feature-cache-repeat-empty"
    if repeat_cache.exists():
        raise RuntimeError(f"Repeat cache directory already exists: {repeat_cache}")

    model = TribeModel.from_pretrained(
        checkpoint_dir,
        cache_folder=main_cache,
        device=device,
        config_update=cfg_update,
    )
    dtype_audit = verify_model_device_and_dtype(model, device)

    set_names = ("true", "wrongtrack", "indexplus1")
    run_records: list[dict[str, Any]] = []
    true_run01_aligned: np.ndarray | None = None

    for set_name in set_names:
        for run_idx in range(1, 7):
            tag = f"{set_name}-run-0{run_idx}"
            wav_path = stim_dir / f"{tag}.wav"
            aligned, raw_shape, rec = predict_single_wav(
                model,
                get_audio_and_text_events,
                wav_path,
                tag,
                target_rows=TARGET_ROWS,
                max_missing_end_rows=MAX_MISSING_END_ROWS,
            )
            if tag == "true-run-01":
                true_run01_aligned = aligned.copy()

            out_f32 = out_dir / f"{tag}.f32"
            out_f32.write_bytes(to_contract_vertex_major_bytes(aligned))
            del aligned
            gc.collect()

            rss_now = read_peak_rss_kib()
            mem_msg = f"rss_mib={rss_now['max_observed_process_kib'] / 1024.0:.1f}"
            if device == "cuda":
                peak_alloc = int(torch.cuda.max_memory_allocated())
                mem_msg += f" gpu_peak_mib={peak_alloc / (1024**2):.1f}"
            print(
                f"[tribe_infer] {tag}: raw_shape={raw_shape} "
                f"filled_end_rows={rec['missing_end_rows_filled']} "
                f"elapsed={rec['elapsed_seconds']:.2f}s {mem_msg} "
                f"({rec['padding_note']})",
                flush=True,
            )

            run_records.append(
                {
                    **rec,
                    "output_file": out_f32.name,
                    "output_bytes": TARGET_VERTICES * TARGET_ROWS * 4,
                    "output_layout": "little-endian float32 vertex-major [20484][615]",
                }
            )

    if true_run01_aligned is None:
        raise RuntimeError("true-run-01 was not evaluated")

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    if repeat_cache.exists() and any(repeat_cache.iterdir()):
        raise RuntimeError("repeat_cache is not empty prior to repeat check")

    model_repeat = TribeModel.from_pretrained(
        checkpoint_dir,
        cache_folder=repeat_cache,
        device=device,
        config_update=cfg_update,
    )
    verify_model_device_and_dtype(model_repeat, device)

    aligned_rep, _rep_raw_shape, rep_rec = predict_single_wav(
        model_repeat,
        get_audio_and_text_events,
        stim_dir / "true-run-01.wav",
        "true-run-01-repeat-empty-cache",
        target_rows=TARGET_ROWS,
        max_missing_end_rows=MAX_MISSING_END_ROWS,
    )
    repeat_max_abs_diff = float(np.max(np.abs(aligned_rep - true_run01_aligned)))
    repeat_mean_abs_diff = float(np.mean(np.abs(aligned_rep - true_run01_aligned)))
    print(
        f"[tribe_infer] true-run-01 repeat (empty cache): max_abs_diff={repeat_max_abs_diff:.6e} "
        f"mean_abs_diff={repeat_mean_abs_diff:.6e} elapsed={rep_rec['elapsed_seconds']:.2f}s "
        f"({rep_rec['padding_note']})",
        flush=True,
    )
    if repeat_max_abs_diff > MAX_REPEAT_DIFF:
        raise RuntimeError(
            f"Repeat difference max {repeat_max_abs_diff:.6e} exceeds {MAX_REPEAT_DIFF:.1e}"
        )

    del model_repeat, aligned_rep, true_run01_aligned
    gc.collect()

    total_wall = time.monotonic() - t_job_start
    rss_final = read_peak_rss_kib()
    cache_files, forbidden = audit_cache_no_llama_vjepa(hf_home, xdg_cache)

    peak_memory: dict[str, Any] = {
        **rss_final,
        "max_observed_process_gib": rss_final["max_observed_process_kib"] / (1024.0 ** 2),
    }
    hardware_info: dict[str, Any] = {
        "backend_device": device,
        "cpu_model": read_cpu_model_name(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "slurm_node": os.environ.get("SLURMD_NODENAME", platform.node()),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
    }

    if device == "cuda":
        peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
        peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
        if peak_allocated_bytes >= MAX_PEAK_GPU_BYTES:
            raise RuntimeError(
                f"Peak GPU allocated memory {peak_allocated_bytes} >= 8 GiB ({MAX_PEAK_GPU_BYTES})"
            )
        dev_props = torch.cuda.get_device_properties(0)
        hardware_info.update(
            {
                "gpu_device_name": torch.cuda.get_device_name(0),
                "gpu_compute_capability": f"{dev_props.major}.{dev_props.minor}",
                "gpu_total_vram_bytes": int(dev_props.total_memory),
                "gpu_total_vram_mib": dev_props.total_memory / (1024 ** 2),
            }
        )
        peak_memory.update(
            {
                "torch_cuda_peak_allocated_bytes": peak_allocated_bytes,
                "torch_cuda_peak_allocated_mib": peak_allocated_bytes / (1024 ** 2),
                "torch_cuda_peak_allocated_gib": peak_allocated_bytes / (1024 ** 3),
                "torch_cuda_peak_reserved_bytes": peak_reserved_bytes,
                "torch_cuda_peak_reserved_mib": peak_reserved_bytes / (1024 ** 2),
                "torch_cuda_peak_reserved_gib": peak_reserved_bytes / (1024 ** 3),
            }
        )
    else:
        hardware_info["gpu_device_name"] = "none (CPU-only execution)"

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
            "torch_wheel": read_wheel_record("torch"),
            "torchvision_wheel": read_wheel_record("torchvision"),
            "downloaded_wheels": collect_wheel_manifest(args.wheels_dir),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "transformers": pkg_version("transformers"),
            "neuralset": pkg_version("neuralset"),
            "neuraltrain": pkg_version("neuraltrain"),
            "exca": pkg_version("exca"),
            "x_transformers": pkg_version("x-transformers"),
            "soundfile": pkg_version("soundfile"),
        },
        "gpu": hardware_info,
        "dtype_and_device_audit": {
            **dtype_audit,
            "source_audit_summary": (
                "Both Wav2VecBert (facebook/w2v-bert-2.0, 773 F32 safetensors, torch.no_grad()) "
                "and FmriEncoderModel (best.ckpt FloatStorage, torch.inference_mode(), "
                "attn_flash=False, x_transformers RotaryEmbedding @autocast(enabled=False)) "
                "execute in float32 without autocast, bf16, or fp16 on both CUDA and CPU; "
                "CPU avoids cuDNN Conv1d allow_tf32=True 10-bit mantissa truncation used by "
                "default on Ampere/Ada GPUs and computes full IEEE-754 binary32 throughout."
            ),
        },
        "wall_time_seconds": total_wall,
        "peak_memory": peak_memory,
        "call_audit": {
            "audio_only": True,
            "get_events_dataframe_called": False,
            "cuda_calls_made": False if device == "cpu" else True,
            "llama_vjepa_cache_files": forbidden,
            "cache_file_count": len(cache_files),
        },
        "repeat_empty_cache_check": {
            "run_tag": "true-run-01",
            "empty_cache_verified": True,
            "max_abs_diff": repeat_max_abs_diff,
            "mean_abs_diff": repeat_mean_abs_diff,
            "threshold": MAX_REPEAT_DIFF,
            "held": repeat_max_abs_diff <= MAX_REPEAT_DIFF,
            **rep_rec,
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
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--mode", choices=("full", "pilot"), default="full")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--stim-dir", required=True)
    p.add_argument("--out-dir", default="")
    p.add_argument("--smoke-wav", default="")
    p.add_argument("--pilot-out", default="")
    p.add_argument("--wheels-dir", default="")
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--sounio-commit", required=True)
    p.add_argument("--tribev2-commit", required=True)
    p.add_argument("--weights-commit", required=True)
    p.add_argument("--w2v-commit", required=True)
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_inference(parse_args()))
