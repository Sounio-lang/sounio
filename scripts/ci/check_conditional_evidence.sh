#!/usr/bin/env bash
# Compare the compiled EL+ policy against the Lean oracle on exact dyadic inputs.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$root/stdlib"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
(
    cd formal
    export LEAN_PATH="$out"
    lean --version
    for module in OntologyELReasoner OntologyELClosureVerified OntologyELPlus \
                  OntologyELPlusClosureVerified OntologyELPlusClosureComplete; do
        lean -o "$out/$module.olean" "$module.lean"
    done
    lean -DwarningAsError=true -o "$out/ConditionalEvidence.olean" ConditionalEvidence.lean
    cat >"$out/Audit.lean" <<'LEAN'
import ConditionalEvidence
open Sounio.ConditionalEvidence
#print axioms trace_sound
#print axioms gate_preserves
#print axioms weak_veto
#print axioms conflict_veto
#print axioms unknown_only_numeric
#print axioms conditional_preservation
#print axioms trace_preserves
#print axioms example_trace
#print axioms uncertainty_monotone
LEAN
    lean "$out/Audit.lean" | tee "$out/axioms"
    # Restrict proof dependencies to the standard axioms used by the EL+ chain.
    awk '/depends on axioms:/ {
        sub(/^.*depends on axioms: /, "")
        gsub(/propext|Classical[.]choice|Quot[.]sound|[][ ,]/, "")
        if (length) exit 1
        n++
    }
    /does not depend on any axioms/ {n++}
    END {if (n != 9) exit 1}' "$out/axioms"
    lean -DwarningAsError=true --run ConditionalEvidenceCheck.lean >"$out/lean.rows"
)
"$SOUC_BIN" run tests/stdlib/nn/test_conditional_evidence.sio >"$out/sounio.log"
grep -qx CONDITIONAL_EVIDENCE_PASS "$out/sounio.log"
grep '^CASE ' "$out/sounio.log" >"$out/sounio.rows"
test "$(wc -l <"$out/lean.rows")" -eq 540
diff -u "$out/lean.rows" "$out/sounio.rows"
echo 'CONDITIONAL_EVIDENCE_PARITY_PASS (540 rows, 4860 decisions, 2 extreme uncertainties)'
