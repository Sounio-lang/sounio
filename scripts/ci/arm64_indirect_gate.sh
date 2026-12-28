#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
source scripts/lib/gate_assert.sh
gate_name arm64_indirect
source scripts/lib/resolve_souc.sh
sounio_require_souc
{
    sed '/^module /d; /^use /d' self-hosted/native/{encode,aarch64}.sio
    sed -n '/^pub fn align16(/,/^}/p' self-hosted/native/frame.sio
    sed -n '/^pub fn patch_u32_le(/,/^}/p' self-hosted/native/reloc.sio
    sed -n '/^pub fn ir_arena_arg_at(/,/^}/p' self-hosted/ir/ir.sio
    sed -n -E '/^fn a64_preview_(emit_load_slot|emit_str_offset|patch_b|patch_b_cond_raw|emit_callable_path|emit_indirect)\(/,/^}/p' self-hosted/native/codegen_x86_linux.sio
    cat tests/compiler/linear_refill/armcall.sio
} >"$tmp/armcall.sio"
"$SOUC_BIN" build "$tmp/armcall.sio" -o "$tmp/emit"
timeout 15 "$tmp/emit" >"$tmp/calls"
# Give the emitted instructions an independent AAPCS64 caller and callee.
# Slot 80 holds either a plain code address or an odd descriptor pointer.
require_nonempty_file "$tmp/calls"
# The shell loop below consumes newline-terminated records. An arity alone
# cannot prove that the emitter produced an instruction.
[[ $(wc -l <"$tmp/calls") -eq 7 ]] || gate_fail "expected seven complete call records"
awk '
    BEGIN { split("0 1 7 8 9 16 40", arities) }
    NR > 7 || ("n" $1) != ("n" arities[NR]) || NF < 5 || (NF - 1) % 4 { exit 1 }
    { for (i = 2; i <= NF; i++) if ($i !~ /^[0-9]+$/ || $i > 255) exit 1 }
' "$tmp/calls" || gate_fail "invalid arity or incomplete AArch64 instruction bytes"
{
    echo '.text
.global _start
_start:
    mov x29, sp
    sub sp, sp, #672
    mov x19, sp'
    while read -r n bytes; do
        for ((i=0; i<n; i++)); do
            echo "mov x10, #$((100+i))
                  str x10, [sp, #$((672-16*(i+1)))]"
        done
        for shift_by in 0 1; do
            label="callee_${n}_$shift_by"
            echo "adr x10, $label"
            if ((shift_by)); then
                echo 'adr x11, descriptor
                      str x10, [x11, #32]
                      add x10, x11, #1'
            fi
            echo "str x10, [sp, #24]
                  .byte ${bytes// /,}
                  cmp sp, x19
                  b.ne fail
                  cmp x0, #$((500+n+shift_by))
                  b.ne fail
                  b after_$label
                  $label:
                  mov x11, sp
                  tst x11, #15
                  b.ne fail"
            if ((shift_by)); then
                echo 'adr x11, descriptor
                      cmp x0, x11
                      b.ne fail
                      ldr x11, [x0, #40]
                      cmp x11, #42
                      b.ne fail'
            fi
            for ((i=0; i<n; i++)); do
                index=$((i+shift_by))
                if ((index >= 8)); then
                    echo "ldr x10, [sp, #$(((index-8)*8))]"
                    index=10
                fi
                echo "cmp x$index, #$((100+i))
                      b.ne fail"
            done
            echo "mov x0, #$((500+n+shift_by))
                  ret
                  after_$label:"
        done
    done <"$tmp/calls"
    echo 'mov x0, #0
          b exit
          fail: mov x0, #1
          exit: mov x8, #93
          svc #0
          .data
          .balign 16
          descriptor: .quad 0,0,0,0,0,42'
} >"$tmp/calls.s"
clang --target=aarch64-linux-gnu -c "$tmp/calls.s" -o "$tmp/calls.o"
ld.lld -m aarch64elf -static -e _start "$tmp/calls.o" -o "$tmp/calls.elf"
timeout 10 qemu-aarch64 "$tmp/calls.elf"
echo ARM64_INDIRECT_OK
