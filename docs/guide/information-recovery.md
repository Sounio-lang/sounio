<!-- docs:meta
topic_id: repo.docs.guide.information-recovery
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.information-recovery
-->

# Information recovery in Sounio

What must a caller retain to reconstruct an earlier state? Start by
choosing the state and the observations available to the inverse.

| Question | Start here | What to retain |
|---|---|---|
| Can I remove an observation from a running sum? | [Persistent services](persistent-services.md) and [service laws](../evidence/hr110.md) | The accumulator state and the word to remove. The checked service also needs the inventory to validate membership. |
| Which input words explain an output register? | [IR slice analysis](ir-information.md) | The selected trace interval and registers define the question. The analysis identifies dependencies in supported slices. |
| Can the compiler generate an inverse? | [Information contracts](information-contracts.md) | The result, any declared side input and, where needed, a recovery record for each state. |

## Two different recovery guarantees

**Persistent sums.** For valid histories, subtracting a known contribution
from ten limbs and five counters restores the aggregate for the remaining
observations. The machine bounds assume at most 4,096 live words. A
rounded sum alone cannot tell whether a word was present. Only the raw
state update has fixed cost. The checked removal searches the inventory
linearly.

**Affine frames.** In the [HR12 example](../../examples/fpga/hr120_recover.sio),
`y = 1536*s + 512*x + 7` wraps modulo 2⁶⁴. For a fixed side word `x`,
512 different inputs produce each reachable `y`. The kernel saves the
high nine bits of each `s` to select the original input. Supply the same
`x` and the ordered output frame to the same exclusive compute unit.
A successful command can return a different state if the caller changes
the side word. Status alone cannot authenticate that association.

## Reading the evidence

The [batch comparison](../evidence/hr-c1/README.md) covers the host,
NVIDIA L4, RTX 4000 Ada and Alveo U250. The U250 runs for the
[persistent service](../evidence/hr107.md) and [affine frames](../evidence/hr120.md)
are separate experiments. HR12 achieved II = 1 within each loop.
A whole frame takes many cycles. These results establish neither physical
reversibility nor energy savings.

| Record | Scope |
|---|---|
| [HR-C.0](../evidence/hr-c0/README.md) | Frozen revisions, compiler inputs and hardware provenance. |
| [HR-C.1](../evidence/hr-c1/README.md) | Proof assumptions, replay of archived traces and tests of invalid frame associations. |
| [HR-C.2](../evidence/hr-c2/README.md) | Isolated integration and the declared `swap` correction. The comparison retained 36 failures shared with the pinned main revision. |
| [HR-C.3](../evidence/hr-c3/README.md) | Compiler rebuild and differential replay. The [fixed-point receipt](../evidence/gen2-fixpoint/8327ef84506046135b796a189de1480169901c6372851db4d9c5c2ba73e7aa0b.receipt) binds byte-identical gen2 and gen3 to the measured inputs. |
| [HR-C.4](../evidence/hr-c4/README.md) | Required CPU and Lean checks, including frame recovery and the four swap controls. |
| [HR-C.5](../evidence/hr-c5/README.md) | Physical U250 replay of five archived images and the HR-C.4 frame witness at 250 MHz. |
| [HR-C.6](../evidence/hr-c6/README.md) | Integration with SMDC v3, fresh bootstrap and differential test results against upstream. |
| [HR-C.8](../evidence/hr-c8/README.md) | Integration review, stricter inverse guards, statistical admission and regression witnesses. |

The [HR-C.3 report](../evidence/gen2-fixpoint/8327ef84506046135b796a189de1480169901c6372851db4d9c5c2ba73e7aa0b.md)
records the strict science-boundary refusal `E-SRB-000` on `edge_capacity`.
That run compared generated C++ with the archives. It did not rerun the
hardware experiments.

## Reviewing the integration

The [integration report](../evidence/hr-c6/README.md) records the
compiler inputs and test coverage. Use its [path map](../evidence/hr-c6/review.tsv)
at the measured revision. Review the inherited Train 21 changes together
with the HR work wherever the map marks a path as shared. The compiler
depends on changes to the checker, parser and lowering in both ranges.

For this integration, keep the draft open until reviewers have assessed
the inherited scope, the common suite failures and the hosted CI results.
Preserve the measured compiler revision when merging. If extracting a
subset or changing compiler inputs, recompute the input key and obtain
a matching fixed-point receipt before promotion. Recheck the emitted
kernels against the archived sources before citing the existing device
runs for a changed compiler. Changed kernel bytes need fresh hardware
validation to support a new physical claim.
