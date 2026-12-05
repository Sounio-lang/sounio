# N-14 decision 10 — first-class region pointers

Founder decision 10, 2026-12-05, selects option 3 for the Lean model on draft #3827. The kernel proves allocation, private-field storage, accessor return, checked indexing and read in one closed CpuBuf program. The previous single-cell theorems retain their class (b) scope.

## Contract and results

| Obligation | Class | Kernel evidence |
| --- | --- | --- |
| T1a/T5 on the new machine | (b) | `unchecked_run_preserves` takes an ordinary execution from closed entry, operand and Raw checks, and global `TrustedWT`. `t1a` and `t5` give WT and issuance for checked traces. `accessible_issued` covers foreign frames, private fields and arbitrary finite paths through pointer-valued cells. |
| Derive Formation | (b) | `step_derives` extracts the instruction's certificate judgement. Conversely, `step_output` recovers the actual result pointer from that judgement and a step. `derived_formation` proves that its certificate is live and that a lookup finds a cell of the claimed layout. `reachable_formation` also covers existing registers, suspended frames and live heap cells. |
| Release and resize | (b) | `release_raw`, `region_lifetime_examples`, `resized_reads` and `invalidated` cover admission, execution, retained/fill cells, and permanent invalidation of all certificates naming the old region. `alias_blocks_both` reaches an interior alias for every `0 < k < n` and excludes every successor for free and realloc. |
| CpuBuf | (b) | `closed_program` checks the fixed procedure image and its complete execution for every `i < n`. `reachable_reads` quantifies over every operational prefix ending at either load. The pointer names a region allocated earlier in the prefix, the selected cell is Formation-valid, and its actual payload satisfies issuance. `closed_unchecked` gets stuck at the physical load for `i = n > 0`. |
| Public logical bound | (b) | `public_bad_closed` reaches a client-modified length of `n + 1`. The numeric guard accepts `i = n` and the operand judgement refuses the index. `public_certified` proves the read when `i < limit ≤ n`. |

Class (a) includes the allocation signature, slot-certificate transfer, byte-address calculation, heap-update transport and algebra of the public-bound rule. Class (b) denotes the operational theorems above and their preservation lemmas. Class (c), the original full-language brief theorem, remains open. These proofs give the requested end-to-end theorem for the new fragment. A source checker and a simulation of compiled Sounio remain separate obligations.

## How the read is justified

A certificate carries allocation identity, byte base, homogeneous cell layout, cell position and extent. It also carries the write permission of its view. A word occupies one eight-byte cell. Arithmetic uses naturals. A pointer's byte address is base plus eight times its position. The signature records live shapes, and the slot environment records the actual certificate of each pointer-valued cell. The static rules are interpreted under these ghost environments. Symbolic bounds can be supplied by branch refinements, as in the proof for arbitrary `i` and `n`.

Allocation introduces a fresh region and initializes every cell from a typed operand. Projection requires the private owner. A checked index uses the numeric guard and a bound within the remaining certified extent. An offset needs an integral number of cells and an in-range result. R1 resolves integer bits against a live certified address under Raw. R3 requires a compatible live shape and can narrow a writable view to read-only. Pointer loads transfer the stored certificate. Calls and returns transport the same value while saving or restoring the caller's locals. The trusted contract covers all modules' views and all live cells. In this finite instruction set, `fragment_trustedWT` discharges that contract from the instruction rules. The general induction uses the Raw gate and operand typing and has no Discharge or reachable-state Formation premise.

The CpuBuf image puts the constructor and data accessor in module 0 and the client in module 1. The private field is modeled as a pointer-valued heap slot referenced by the handle. To exercise a real overwrite, the slot initially points at cell `n − 1`, then a store writes the base pointer before wrapping. For `n > 1` these positions differ. The public length accessor supplies the logical length. The data accessor projects the private slot, loads its pointer and returns it to the caller. The client's checked access reads the initialized word 37. The allocation-history theorem gives a substantive origin statement for that read in addition to the private-handle issuance invariant. The unchecked image changes just the indexing instruction. It can form a one-past cursor in the underlying transition system, whose physical load has no successor.

The BigFrame control models a publicly mutable logical bound on a distinct nominal handle. Its test concerns the authority of that bound. The CpuBuf and BigFrame source shapes motivate the programs; the proofs do not certify individual stdlib functions, all callers, or the current privacy of a particular source field.

## Lifetime and scope

A release consumes a base pointer. The region-wide alias condition covers the remaining registers, suspended arguments and locals, pointer slots, and private fields of heap-resident handles. Free discards internal references along with the block. Resize checks surviving payloads for pointers into the old region, copies the common prefix and initializes the new suffix. Every successful resize mints a new allocation identity, including reuse of the same byte base. Tombstones survive every later step. The closed examples free three cells, grow three to five and shrink three to two.

The model explicitly checks the alias condition on lifecycle transitions. Deriving it by a practical static alias analysis, modeling overlapping/heterogeneous layouts, integer overflow, nullable pointers, allocator failure, and compiler or ABI correspondence remain outside the result. The representation decision recorded here concerns ghost state in Lean. Any future Madaros representation proposal requires an options review in the draft description first.

## Reproduction

From `formal/lean4`, run `lake build` and `lake env lean AxiomReport.lean`. From the repository root, run `bash scripts/ci/lean_axiom_report.sh` and `node scripts/ci/lean_cache_contract.mjs "$PWD" --selftest`.

Lean 4.33.0 completed the 290-job package build. The canonical report checked 432 declarations across both packages, including all 162 explicitly named declarations added by this decision (80 theorems). Their dependency union is `propext`, `Classical.choice` and `Quot.sound`. The new modules contain zero proof placeholders, custom axioms or native decision shortcuts. The cache-contract self-test passed.
