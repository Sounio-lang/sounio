#!/usr/bin/env bash
# N-21 lineage semantics — frozen prediction header.
# The source commit is filled with the pushed WIP commit before submission;
# the prediction block above the build is never edited after the first build.
# SOURCE_COMMIT: PENDING_WIP_COMMIT
# PREDICTION_FILE: claude/research/2026-12-07-n21-lineage-prediction.md
# ESTIMATE: about 850 new Lean lines; about 15 minutes Slurm wall time.
# P1: only tag, primitive q, lit, str address/length, call locals, and input read differ.
# P2: exactly [propext, Classical.choice, Quot.sound].
# P3: M and L completeness 100% for nonzero truth; all 159 v2 slots equal.
# P4: W10 CHECKPROG remains false and is uncovered by labels_sound_lineage.
# P5: about 850 Lean lines and 15 minutes wall time.
#
# The executable body will be completed before submission with the source
# commit, self-contained checkout, Lean 4.33.0 build, instrumentation, and
# receipt/hash collection. It is intentionally not submitted in this skeleton.

