<!-- docs:meta
topic_id: repo.docs.evidence.hr-c1.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c1.readme
-->

# HR-C.1 · Scientific and semantic audit

2026-12-21. Proceed to an isolated HR-C.2 integration trial. Keep strict
scientific clearance, integrated bootstrap and publication open. No change
to the [frozen experiment](../hr-c0/README.md) or upstream was made.

The subject is `hr-c0/hr120` (932d54eded), with the HR12 gen2 executable
from Slurm 43998, SHA-256
`3d7221540fe1bb0f130014f742147a65821408a5d0d286fd97150cfa6a71f240`.
Source locations below use this revision. All hardware observations are
replays of archived data. No device, new synthesis or new bootstrap was
used. The experiments cover the recovery lane and selected dependencies.
They do not certify unrelated ADR-038–043 or ADR-045–049 results.

## Findings that affect integration

1. **Strict science check fails.** On examples/fpga/hr120_recover.sio the
   raw closure is complete, unsaturated and parse_failed=false.
   self-hosted/compiler/main.sio:2038 emits edge_capacity 1024.
   tools/science_boundary/attestor.py:706–764 rejects this fourth report
   record. Advisory returns UNKNOWN with exit 0. Strict returns UNKNOWN
   with exit 1 (E-SRB-000). The [probe](boundary.sh) reproduced the failure,
   isolated the field on a temporary parser fixture and checked rejection
   of a different unknown field. The frozen main has the identical reader
   and the same producer field at line 2028. Repair the schema separately,
   retain saturation and malformed-input checks, then retest both modes.
   Successful closure parsing alone cannot establish scientific eligibility.
2. **E391 has a model calibration gap.** SCSpatialReproducibleFpga:98
   sets latency 8 and distance 1 by construction. The explanatory message
   in self-hosted/check/check.sio:34164 uses that estimate. The archived
   Vitis control krnl_naive_f32_csynth.rpt:44 achieved II 3 against target
   1 with depth 77. Both rule out II 1 for the respective cases. The
   numerical bound 8 is not validated by that run. Label the estimate
   and avoid a universal physical impossibility claim.
3. **Recovery requires an intact association.** The [new C++ probe](frame.cpp)
   covered all 512 tags at all 64 bit offsets in two frames, with opposite
   side words and low-field boundaries. It checked duplicate forward,
   replay, unknown opcode and guards. For s=5 and x=17, inverse with x=20
   returned 4 and status 0. Adding 1 to y made it unreachable, yet inverse
   completed. Swapping two distinct y words retained the tags at their
   original positions. These are outside the documented valid contract.
   Host code must retain the side, ordering, matching frame and CU.
   A status of 0 only acknowledges the command.
4. **The certificate has a translation boundary.** In a temporary copy of
   the C++ kernel the [fault experiment](archive.sh) flipped an inverse bit
   only at x=0. All four coefficient literals remained identical. The old
   three-frame tb.cpp passed. The extra valid frame failed as expected.
   This synthetic mutation demonstrates missing coverage in that testbench.
   The full provenance check also binds the original source hash. Preserve
   the extra witness in HR-C.4. No defect was found for valid frames in the
   unmodified kernel.
5. **CI coverage is incomplete.** The frozen ADR-044 workflow calls
   HR6.3 and HR10.1–10.4 directly. No direct HR11 or HR12 gate call was
   found under .github/workflows. The SCInformation modules are absent
   from formal/lakefile.lean and formal/AxiomReport.lean. Local gates compile
   them separately. Make coverage explicit in HR-C.4, including strict
   rejection tests and the frame theorem queries.

## Claim register

The [Lean index](lean.tsv) records declaration lines and printed axioms.
Fresh Lean 4.33.0 copies compiled 182 named theorem/lemma declarations
across 13 modules, including private helpers and one attributed lemma.
SCCore was compiled as support. Eleven entries had no dependencies. The
remaining entries used subsets of propext, Classical.choice and Quot.sound.
No sorryAx or native reduction axiom occurred in the index. The count is
scoped to these files and excludes generated obligations.

| Claim | Proof or observation | Applicable limit |
|---|---|---|
| ADR-037 inversion | SCRev.sc_rev_bijection and sc_rev_bijection_rev | Well-typed statements and successful evaluation in the modeled store. No theorem of physical reversibility |
| ADR-044 finite sums | SCSpatialReproducibleFpga.f32_two_limb_split_exact and kulisch_tree_partition_invariance | Finite terms, exact scaled integers and a common arbitrary roundFn. The 2^30 overflow lemma assumes a prior sum bound. No complete binary32 rounding implementation proof |
| Reversible deletion | SCPersistentF32.remove_one, trace_refines_rebuild, raw_limb_fits, carry_fits | Valid multiset histories with up to 4096 live words for machine bounds. The old flags lose multiplicity. The new state retains ten limbs and five counters |
| Membership and reset | SCServiceInformation.inventory_collision, no_membership_decoder, reset_not_injective | A sum cannot validate membership. Checked REMOVE searches the inventory linearly. Only a raw update has fixed state cost. No heat measurement |
| HR11.1–11.3 | SCWordInformation and SCInformationContract, including SCInformationInverse.lean | Restricted IR slices and supported bitwise expression trees. Inverse laws apply to the serialized trees |
| HR11.4–11.6 | SCInformationAffine, SCInformationRecovery.lower_bound and SCInformationPipeline.GlobalOptimal | Fixed x, 64-bit modular affine arithmetic. The lower bound counts possible record values for one word and exact recovery of every input |
| HR11.7–11.9 | SCInformationPacked.frame, SCInformationForward.invariant and decode, calibration and holdout replays | Two-word access and sequential prefix invariant. RAM ranking uses measured or modeled pressure. One holdout cannot prove global optimality |
| HR12.0 | SCInformationFrame.reject, roundtrip, join plus hr120_frame and hr120_words from scripts/ci/hr120_gate.sh | Abstract frame and word arithmetic. No end-to-end proof of parsing, bank addressing, scheduling, XRT or RTL |
| Self-hosting | [20 recomputed compiler input keys](receipts.tsv) and [16 passing gates](gates.txt) | Historical receipt consistency and replay with one pinned gen2. No fresh equivalence result for a merged compiler |

For the HR12 example y = 1536s + 512x + 7 modulo 2^64, each reachable
output has 512 preimages at fixed x. Each of the 16,385 coordinates
can vary independently within that set, so a fixed output frame has
512^16385 preimages. Distinguishing all of them takes at least 147,465
bits in the worst case. The tags attain that bound. This counting
argument extends the per-word result on paper. The allocation has 55
padding bits, a separate live flag and RAM granularity. The host also
keeps y and x. The 85.9375% figure compares tag bits with an additional
64-bit copy of every original word. It is not total memory savings.

## Experimental cross-checks

* ADR-044 jobs 38888 and 38889 report 7 cohorts, 16 permutations, zero
  Kulisch mismatches and 0x44800001 versus 0x7fffffff for naive and Kahan
  on the 4M case. The original xclbin_build.log:278 records automatic
  reduction from 250 to 136.8 MHz. [External log hashes](adr044.sha256)
  are separate from the HR-C.0 archive.
* [Independent integer replay](f32.py) reconstructs live inventories,
  uncarried signed limbs, five counters and nearest-even output from
  bit patterns. It checks every word of five batch streams (host, L4,
  RTX 4000 Ada, U250 at 137 and 250 MHz). There are 3,209 transactions,
  3,191 distinct event sequences and 1,061,170 events per stream.
  HR8 reuses HR7 host and 137 MHz files. The new U250 stream is under
  hr8/routed, job 39623. GPU jobs 39579 and 39580 failed before the
  successful 39581 and 39582. Equal output files alone cannot identify
  devices. Device attribution relies on the job logs.
* All four persistent streams (HR9 and HR10.7 host and FPGA) matched
  5,276 reconstructed queries each, 84,416 words per stream. HR9 used
  an external persistent adapter. The HR10.6 native emission's HLS report
  and HR10.7 routed image, device log and session replay passed their
  auditors. See the prior [failure history](../hr-c0/README.md).
* HR11.8 and HR11.9 regenerated reports matched the frozen JSON byte
  for byte. For HR12, gen2 reproduced the archived C++ exactly. The
  raw-data audit reproduced the HLS, route and board JSON byte for byte.
  Both loops achieved II 1. XSIM took 100,320 cycles over ten commands.
  The 250 MHz CU had +0.340 ns setup and +0.010 ns hold. Job 44815
  matched 49,155 forward words, 49,154 unchanged inversions, one
  deliberate intervention and four rejections. No measured throughput
  follows from II alone. This is a different workload from HR8.

## Integration recommendation

Use the full frozen combination as an **isolated reference** in HR-C.2.
[Simulation](integration.json) found zero textual conflicts. Recompiling
the combined SCCore and SCRev succeeded. Five self-hosted files changed
relative to the lane. The candidate's input key starts f6e096f90129 and
has no receipt. Require new bootstrap evidence in HR-C.3.

Transplanting the net Train 21 to HR12 delta onto the same main yields
11 conflicts, including two modify/delete conflicts for ADR-044. This
simulation uses an explicit merge base and differs from replaying each
commit. Resolve scope before upstream submission. A full integration
also brings 43 inherited commits with work outside recovery. Compare
any smaller extraction with the full reference, especially the parser,
checker, IR builder, hardware emitters and bootstrap. Preserve the
original branches and recheck the actual main tip at integration time.

## Reproduction

Run from a clean detached checkout of hr-c0/hr120 with the HR-C.0 tags.
Set AUDIT to the absolute directory containing this document, LAB to the
private lab directory, LOGS to a fresh external log directory, and
MADAROS_RAW_BIN to the pinned HR12 gen2. Export those variables. The
receipt replay uses the original gate against isolated temporary Git
metadata. The strict probe succeeds only when it reproduces the documented
failure. Use Python 3.11+, Lean 4.33.0, Bash, Git and g++.

```bash
export XRT_INCLUDE="$LAB/hr10.7/include"
python3 "$AUDIT/../hr-c0/verify.py" --lab "$LAB"
bash "$AUDIT/receipts.sh" | cmp - "$AUDIT/receipts.tsv"
python3 "$AUDIT/lean.py" | cmp - "$AUDIT/lean.tsv"
python3 "$AUDIT/integration.py" | cmp - "$AUDIT/integration.json"
bash "$AUDIT/replay.sh"
bash "$AUDIT/boundary.sh"
bash "$AUDIT/archive.sh" "$LAB"
(cd /var/lib/cephfs-slurm/training/adr044-20261214 && sha256sum -c "$AUDIT/adr044.sha256")
```
