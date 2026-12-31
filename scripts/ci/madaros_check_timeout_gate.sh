#!/usr/bin/env bash
# Probe the deadline passed to raw checks, including the empty-source adapter.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CAPTURE="$tmp/deadline" REAL_TIMEOUT
REAL_TIMEOUT=$(command -v timeout)
cat >"$tmp/timeout" <<'SH'
#!/usr/bin/env bash
if [[ ${3:-} != --check ]]; then exec "$REAL_TIMEOUT" "$@"; fi
echo "$1" > "$CAPTURE"
if [[ "$1" == 1 ]]; then exec "$REAL_TIMEOUT" "$1" sleep 5; fi
exit 124
SH
chmod +x "$tmp/timeout"
printf 'fn main() {}\n' > "$tmp/control.sio"
touch "$tmp/empty.sio"
for file in control empty; do
    for value in default 1 120 900 901 0 -1 bad 1.5 001 ''; do
        unset MADAROS_CHECK_TIMEOUT_SECONDS
        if [[ $value != default ]]; then export MADAROS_CHECK_TIMEOUT_SECONDS="$value"; fi
        rm -f "$CAPTURE"
        rc=0
        PATH="$tmp:$PATH" bin/madaros check "$tmp/$file.sio" >"$tmp/log" 2>&1 || rc=$?
        case "$value" in
            default|1|120|900)
                [[ $rc == 124 && $(cat "$CAPTURE") == "${MADAROS_CHECK_TIMEOUT_SECONDS-120}" ]] ;;
            *)
                [[ $rc == 2 && ! -f $CAPTURE ]]
                grep -q MADAROS_CHECK_TIMEOUT_SECONDS "$tmp/log" ;;
        esac
        if compgen -G "$tmp/madaros-empty-check.sio.*" >/dev/null; then exit 1; fi
    done
done
unset MADAROS_CHECK_TIMEOUT_SECONDS
bin/madaros check "$tmp/control.sio"
MADAROS_CHECK_TIMEOUT_SECONDS=900 bin/madaros --check "$tmp/control.sio"
echo MADAROS_CHECK_TIMEOUT_OK
