# Hosted C clients

Run `scripts/ci/madaros_d05_ffi_isolation_gate.sh` with `MADAROS_RAW_BIN` set
to the executable under test on Linux x86-64. The gate runs the x86-64
clients and inspects the cross-target objects. To check execution on
the target, generate the artifacts from the repository root.

```sh
set -eu
src=tests/fixtures/hosted
"$MADAROS_RAW_BIN" --emit-obj "$src/abi.sio" --target aarch64-macos -o host.o
for ext in obj so; do
    "$MADAROS_RAW_BIN" "--emit-$ext" "$src/checked.sio" --target aarch64-linux -o "checked.$ext"
done
```

On Apple Silicon, put `client.c` beside `host.o` and use the Apple SDK.
The fixture uses local calls and at most eight scalar arguments.
The system linker produces the final executable or dynamic library.

```sh
set -eu
export SDKROOT="$(/usr/bin/xcrun --sdk macosx --show-sdk-path)"
/usr/bin/xcrun clang client.c host.o -o direct
./direct
/usr/bin/xcrun clang -dynamiclib host.o -o "$PWD/libhost.dylib"
/usr/bin/xcrun clang client.c ./libhost.dylib -o dynamic
./dynamic
```

On Linux AArch64, put `checked.c` beside both checked artifacts. The
client forks to check SIGTRAP on signed overflow.

```sh
set -eu
ulimit -c 0
for ext in obj so; do
    cc -O2 checked.c "./checked.$ext" -o check
    ./check
done
```

On Linux x86-64, adding `--copy-box-i64` when emitting an object or
shared library changes the C return type of a supported `Box<i64>`
export to `int64_t`. The caller gets the value and has nothing to free.
Without this flag the compiler refuses that export. The D05 gate
includes positive and negative examples and exercises both list and
repeat initializers for writable global word arrays.
