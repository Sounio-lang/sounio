#!/bin/bash
# Probe worker isolation with a reporting compiler stub. No code generation.
set -eo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
unset MADAROS_STACK_KB
cat > "$tmp/worker" <<'SH'
#!/bin/bash
case $1 in
    info) echo 'raw_mode: modular' ;;
    run) echo "${MADAROS_STACK_KB:-unset}" > "$2.seen" ;;
    *) exit 2 ;;
esac
SH
chmod +x "$tmp/worker"
export SOUNIO_TEST_SOUC_BIN="$tmp/worker"
for f in large normal; do
    echo '//@ run-pass' > "$tmp/$f.sio"
    echo "$tmp/$f.sio" >> "$tmp/list"
done
run_suite() {
    bash scripts/run_sio_test_suite.sh --test-list "$tmp/list" --jobs 2 --verbose > "$tmp/log" 2>&1
}
side="$tmp/large.sio.madaros-stack-kib"
echo 1048576 > "$side"
run_suite || { cat "$tmp/log"; exit 1; }
grep -qx 1048576 "$tmp/large.sio.seen"
grep -qx unset "$tmp/normal.sio.seen"
MADAROS_STACK_KB=786432 run_suite
grep -qx 786432 "$tmp/large.sio.seen"
grep -qx 786432 "$tmp/normal.sio.seen"
if (ulimit -Ss 524288 && ulimit -Hs 524288 && run_suite); then exit 1; fi
grep -q 'cannot reserve 1048576 KiB' "$tmp/log"
for invalid in 0 0524288 524287 1048577 1MiB; do
    echo "$invalid" > "$side"
    if run_suite; then exit 1; fi
    grep -q 'invalid Madaros stack sidecar' "$tmp/log"
done
echo HR_C6_STACK_CONTROLS_PASS
