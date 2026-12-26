# E426 optional-reference replay

Run from the repository root on Linux x86-64 with Bash, GNU coreutils, Python
3.10+ and Lean 4.33.0 via elan. Use a temporary directory that allows native
execution. The default compiler is the checked-in Madaros prebuilt selected
through the repository materializer and resolver. An explicit SOUC_BIN must
support the raw Madaros --check and build commands.

    bash formal/e426/runtimeop/replay.sh

The optional modes isolate failures.

| Mode | What runs |
| --- | --- |
| kernel | Rebuild the Lean model and prove the first exit and reference of each generated trial |
| native | Compile and run 497 comparisons, then check 115 unchanged-client cases and six negative controls |
| trace | Instrument each distinct probe with an IO marker at its actual return and check the marker and result |

The 55 panel IDs represent 50 different input texts. The 497 trials include
11 concrete counterexamples, 146 individual exits, 332 binary guard assignments
and eight additional alias controls. These sets overlap. They generate **328
distinct probe sources**. The trace joins each probe digest back to every case
that uses it. The guard sweep reaches 146 of 154 indexed exits, or 136 of 144
after deduplicating inputs. The sweep covers the tested binary classes only.

## What the checks establish

The panel contains closed Sounio controls and restricted projections. Its
original main functions are placeholders. The generated driver initializes
objects from a matrix and calls the same selector in the original argument
order. The observer checks the address or absence before the client frame
ends. It never follows a reference after that frame expires. A second function
returns the index of the first enabled arm. Success is process exit 40 plus
that index. Direct traces independently distinguish equal outcomes in c40 and
c70. In c24, flags zero and one at distinct addresses select the local copy.
Passing the same object twice excludes that outcome.

The Lean fixtures in multioption/Instances.lean include previously captured
OP2 packets and restricted ASTs. The kernel checks those fixtures and reduces
each generated case against the object semantics. The native test exercises
the selected compiler's code generation. It does not require or install the
historical E426 diagnostic producer. No claim is made about compilation of
unprojected upstream programs, parser correctness or backend verification.

The manifests pin all supplied panel texts, oracle data, and digests of the
generated cases and Lean trials. Keep these inputs fixed when testing a new
compiler. To inspect an individual generated source, run the following from
formal/e426/runtimeop with a zero-based case number.

    python3 -B -c 'import plan; print(plan.emit(list(plan.cases())[81]))'
