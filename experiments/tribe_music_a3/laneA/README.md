# Station [Sato] A3 Q1 — Lane A (Stimuli, Synthetic Gate & TRIBE v2 Inference)

Code and self-contained Slurm batch definitions for Lane A of Station `[Sato] A3 Q1` (`research/sato-a3-q1`).

## Source Files

- `synth_gen.cpp` — C++23 deterministic synthetic fMRI + prediction verification dataset generator (Item 4). Produces `5 subjects x 6 runs x 2 hemispheres` float32 `GZipBase64Binary` GIFTI volumes (`410` arrays/file, `Dim0=10242`), BIDS JSON sidecars (`TR = 1.5`, `StartTime = 0.709`), 18 vertex-major `[20484][615]` `.f32` predictions (`true`, `wrongtrack`, `indexplus1`), 6 `loud/run-0R.txt` series, and `EXPECTED.md` with closed-form analytical derivations of expected `r`, `r_spec`, `nc`, and the lag curve peaking at `L = 0` in `AUD`.
- `stim_gen.cpp` — C++23 GTZAN test-stimulus synthesizer and loudness extractor (Item 2, no Python). Verifies byte/event identity across `sub-001..005`, extracts 330,750-sample windows at `round(start * 22050)`, applies 44,100-sample `sin(linspace(0, pi/2, 44100))` fades, scales to `0.1` RMS after fades, writes 16-bit PCM WAVs (`mode 0600`) exclusively under `BASE/restricted/a3-q1-stim/` (`mode 0700`), and writes per-second RMS (`%.17g`, 615 lines) to `BASE/a3-q1/loud/run-0R.txt`.
- `tribe_infer.py` — Offline audio-only TRIBE v2 inference driver (`get_audio_and_text_events(..., audio_only=True)`, `TribeModel.get_events_dataframe` forbidden), validating 1 s `Segment` grid spacing from `0`, filling at most 2 missing trailing rows, verifying `<= 1e-4` empty-cache repeat consistency on `true-run-01`, checking `< 8 GiB` peak GPU memory and absence of Llama/V-JEPA2 cache files, and writing `[20484][615]` little-endian `float32` `.f32` outputs + `meta.json`.

## Self-Contained Slurm Jobs

- `jobs/a3_q1_laneA_synthetic.sbatch` — `cpu-hpc` (`normal`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`).
- `jobs/a3_q1_laneA_stimuli.sbatch` — `cpu-hpc` (`normal`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`).
- `jobs/a3_q1_laneA_infer_cpu.sbatch` — `cpu-hpc` (`normal`, `32` CPUs, `64G`, `08:00:00`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`, no GRES): CPU-only TRIBE v2 inference (`torch==2.6.0+cpu`, `--device cpu`, explicit threads), supporting `pilot` (`30 s` Slurm `36736` smoke WAV + `true-run-01`, no writes to `preds/`) and `full` (`18` runs + empty-cache repeat, writing `preds/`).
- `jobs/a3_q1_laneA_infer.sbatch` — `gpu-orangefs` (`gpuorangefs`, `--gres=gpu:l4:1` or `--gres=gpu:a5000:1` once `GPU_LEASES.json` / `gpu-lease status` shows the target GPU in idle batch mode).
