<!-- docs:meta
topic_id: repo.docs.evidence.hr-local.plan
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-local.plan
-->

# Local-state U250 reversible batches

## Targets and evidence

Start from Sounio tree b89f29a003 and the four [single-state results](../hr-closure/README.md).
The old external-memory schedules had initiation intervals above 1 and
observed RTL intervals of 1033, 612, 1897 and 2037 cycles. The contract
here is one complete independent state transition per kernel clock
during a resident batch, for each of 16D forward, 16D inverse, 32D
forward and 32D inverse. Order and all 64 bits of each coordinate must
survive. A dependent chain must wait until its previous output is ready.
Do not use simultaneous execution of replicas to infer an individual II.

| Stage | Required observation | Refusal or recovery |
| --- | --- | --- |
| Emit | Both Sounio sources produce the audited forward and synthesized inverse bodies | Reject missing or changed entry signatures and extra interface pragmas |
| Bank | Load state and per-row parameters from AXI before issuing, drain a separate output store afterwards | Fail on a port conflict or false dependency. No dependence override |
| Schedule | Vitis reports achieved II=1 on both issue and output observer loops for each top, including the actual XO compilation | Inspect schedule and binding. Preserve operation order, integer semantics and double precision |
| Verify | Native Sounio vectors and C simulation agree for every coordinate. Four XSIM runs check RTL, including a deliberate invalid interior slot | Check a separate inverse against a native forward checkpoint, so mutual cancellation cannot hide a wrong forward result |
| Implement | One U250 image per set of cores that fits. Check final routes, clock frequency, setup and hold | Reduce frequency or split images if resource or timing evidence requires it. Record actual clocks |
| Run | Slurm-exclusive U250, matching XRT UUID, output sentinels, native reference, restored input and valid count equal to elapsed cycles per resident batch | Refuse emulation, missing cards, bad transfers, invalid outputs or gaps. Retain logs and hashes |

## Datapath and measurements

At depth 2048, one BRAM bank per input and output word needs
(16 + 6 + 16) × 2048 × 8 = 622592 bytes for each 16D CU and
(32 + 2 + 32) × 2048 × 8 = 1081344 bytes for each 32D CU before
mapping overhead. The loop reads one address across all input banks,
applies the inlined step to registers, then emits one packet containing
the entire result and a valid flag. A separate pipelined observer
uses nonblocking reads, stores all words and records valid transactions
and the inclusive clock span from first to last. An internal invalid
slot must make the valid count smaller than the span. XSIM must
exercise this counter before accepting physical receipts.

At the initial 200 MHz target the input plus output traffic would
require 60.8 GB/s (16D) or 105.6 GB/s (32D) per CU for uninterrupted
off-chip delivery. The design reuses local bandwidth instead. Report
the resident result separately from load, fill, drain and XRT wall time.
Clock rate is adjustable. A slower clock cannot replace interval evidence.

## Integration boundary

The compiler owns all arithmetic, guards and synthesized inverse code.
The build adapter owns banking, transport, instrumentation and CU names.
Keep the existing single-state ABI and gates available. Target 0 < rows
≤ 2048. A successful physical result requires new XRT evidence on each
CU. The previous Kulisch image and host simulations are separate controls.
