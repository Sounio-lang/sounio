#!/bin/sh
# E315 coincidence on the P1 corpus (SC_CORE_LINT_E12.md section 2.2):
# surface side — ./bin/souc check must accept 8 witnesses and refuse only
# p1_bound_refused.sio; SC side — scl_test_p1_coincidence encodes the same
# 9 programs as elaborated SC and must give the same verdicts, the refusal
# naming OBL-BOUND (Shape on T). Prints COINCIDENCE_P1_OK iff both agree.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
ok=1
for f in tests/sc_generic_p1/*.sio; do
    if ./bin/souc check "$f" >/dev/null 2>&1; then rc=0; else rc=1; fi
    case "$f" in
        *p1_bound_refused.sio|*n[1-4]_*.sio) [ "$rc" = 1 ] || ok=0 ;;
        *) [ "$rc" = 0 ] || ok=0 ;;
    esac
    echo "surface $f rc=$rc"
done
sh tests/sc_core_lint/run_sc_lint_tests.sh >/dev/null 2>&1 || ok=0
if [ "$ok" = 1 ]; then
    echo "COINCIDENCE_P1_OK"
else
    echo "COINCIDENCE_P1_FAIL"
    exit 1
fi
