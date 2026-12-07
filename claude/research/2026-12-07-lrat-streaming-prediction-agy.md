# L10-S2 Pre-Measurement Prediction: Streaming LRAT Checker in Sounio (AGY)

Date: 2026-12-07
Branch: `wip/l10-lrat-agy`
Baseline tree: `6c5a6764547a3a2503d47e64e383496e9efa14ee`
CephFS output directory: `/var/lib/cephfs-slurm/training/claude/l10-lrat-agy/` (worker view: `/orangefs/training/claude/l10-lrat-agy/`)

This document registers the cost model and predictions L1–L6 **before** building third-party tools, generating any CNF or LRAT proof, or running any benchmark.

---

## Algorithmic and Physical Model

1. **Time complexity in total hint count $H$**:
   - An LRAT proof consists of $S_{\text{add}}$ clause-addition steps and $S_{\text{del}}$ deletion steps, with total hint count $H = \sum_{s=1}^{S_{\text{add}}} |H_s|$.
   - With an open-addressing hash table keyed by `clause_id` (load factor $\le 0.70$, re-compacting tombstones and growing dynamically based on live clause count $C_{\text{live}}$) and bounded average clause width $\bar{k}$ (Tseitin encodings of 2-input gates produce 2- and 3-literal clauses; learned clauses remain bounded on miter proofs), each hint lookup and unit-propagation clause scan touches $O(\bar{k}) = O(1)$ words.
   - Using an explicit undo trail for literal assignments rather than clearing the full variable array per proof step keeps per-step assignment cleanup at $O(\text{assigned}_s) \le O(|C_s| + |H_s|)$ rather than $O(V)$.
   - Maintaining per-literal occurrence counters `occ[lit]` enables $O(1)$ RAT completeness verification against active clauses containing `-p`.
   - Total streaming check time therefore follows $T(H) = T_0 + c \cdot H = \Theta(H)$ once $c \cdot H \gg T_0$, giving log-log slope $1.0$ against $H$.

2. **Memory complexity in peak live clauses $C_{\text{peak}}$**:
   - Using 12 power-of-2 size-classed literal pools ($2, 4, \dots, 4096$ `i64` words) with per-class intrusive free lists that recycle deleted clause slots in $O(1)$, direct `heap_alloc`/`heap_free` (`munmap`) for huge clauses ($> 4096$ literals), and live-bounded hash table compaction, storage scales linearly with the peak live clause set rather than total historical clauses:
     $$\text{MaxRSS}(w) \approx R_0 + \alpha \cdot C_{\text{peak}}(w)$$
     where $R_0 \approx 2\text{--}8\text{ MiB}$ is the fixed static ELF + 64 KiB stream buffer footprint and $\alpha$ is the marginal bytes per peak live clause.

3. **Baseline capacity failure on $w=4$**:
   - Unmodified `stdlib/theorem/lrat.sio` allocates fixed compile-time arrays: `LRAT_MAX_CLAUSES = 128`, `LRAT_MAX_LITS = 1024`, `LRAT_MAX_VARS = 256`, and enforces arity/hint bounds `len <= 4` and `hlen <= 4`.
   - Even the $w=4$ Tseitin adder miter (`RCA(A,B,cin)` vs unrolled `CLA(B,A,cin)`) has 88 variables and 251 original CNF clauses (including a 5-literal miter disjunction), exceeding `LRAT_MAX_CLAUSES = 128` at CNF clause #129 (and `len <= 4` at clause #251) before LRAT proof replay can even begin. Thus the baseline fails by capacity, not logic.

---

## Predictions (L1–L6)

- **L1 (Baseline capacity failure on $w=4$)**:
  Unmodified `stdlib/theorem/lrat.sio` fails by capacity on `w=4` during original CNF ingestion: `lrat_add_clause4` returns `0` at CNF clause #129 when `LRAT_COUNT == 128 == LRAT_MAX_CLAUSES` (and also rejects the 5-literal miter clause `len = 5 > 4`, any proof step with $>4$ hints, or $>1024$ cumulative literals). We will record the exact refusal site and capacity counts.

- **L2 (Differential agreement)**:
  The Sounio streaming checker and independent C++23 twin return the identical verdict (`VERIFIED`, `REFUTED(step, reason)`, or `MALFORMED`) on 100% of valid miter proofs (`w in {4,8,12,16,24,32}` solved within 2 h, all `VERIFIED`) and on 100% of `1,200` deterministic seeded mutations (200 each of `hint_dropped`, `hint_reordered`, `literal_flipped`, `clause_id_perturbed`, `truncated`, `trailing_junk`). Prediction is agreement, not rejection. Any disagreement is logged immediately as an `ANOMALY` with its exact input preserved before judging which side is wrong.

- **L3 (Log-log scaling vs $H$)**:
  The ordinary least-squares log-log slope of streaming check time vs total hint count $H$ across solved widths is $1.0 \pm 0.2$ (i.e. $[0.8, 1.2]$) for both the Sounio checker and the C++23 twin (measured via internal monotonic streaming check timer free of OS `fork`/`execve` constant floor, with external `rusage_exec` process wall times also reported).

- **L4 (Sounio vs C++23 twin time ratio)**:
  Sounio checker check time is within `30x` of the C++23 twin (`T_sounio / T_twin <= 30.0`) at every solved width.
  - **Basis of the 30x bound**: Madaros `native_v2` emits direct x86-64 machine code without LLVM/GCC-style loop vectorization, global register allocation across calls, or aggressive inlining, and performs explicit `read_i64`/`write_i64` helper operations and bounds-checked `usize` array indexing. Empirically on integer kernels Madaros native codegen incurs ~2x–12x overhead vs `g++ -O3`, so `30x` bounds worst-case non-inlined memory-traffic and call overhead with ~2.5x headroom while still falsifying any superlinear or interpreter-scale slowdown.

- **L5 (Peak RSS scaling and cap)**:
  Sounio checker peak RSS (`MaxRSS` above base binary footprint $R_0$, as well as tracked peak live heap bytes) scales linearly with `peak_live_clauses`, and total `MaxRSS <= 8 GiB` (`8,388,608 KiB`) at the largest width the solver finishes within 2 h.

- **L6 (Solver dominance & proof size)**:
  Report the first width $w \in \{4,8,12,16,24,32\}$ where SAT solver wall time dominates Sounio proof checking wall time (`T_solver > T_sounio_check`), along with CNF and LRAT proof sizes (bytes, steps, total hints $H$, and peak live clauses).
