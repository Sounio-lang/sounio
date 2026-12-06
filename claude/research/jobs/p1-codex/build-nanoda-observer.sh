#!/usr/bin/env bash
# Build the supplemental tracer against the LLVM major/minor of the pinned rustc.
set -euo pipefail
base=${1:?staging directory}
here=$(cd "$(dirname "$0")" && pwd)
rustc=/usr/bin/rustc
[[ $("$rustc" -vV | awk '/LLVM version/{print $3}') == "$(llvm-config --version)" ]]
g++ -shared -fPIC $(llvm-config --cxxflags) "$here/nanoda-timing.cpp" -o "$base/support/timing.so" $(llvm-config --ldflags --libs core passes)
gcc -O2 -c "$here/nanoda-clock.c" -o "$base/support/clock.o"
cd "$base/src/nanoda_lib"
export CARGO_HOME="/tmp/p1-codex-cargo-$UID" CARGO_TARGET_DIR="/tmp/p1-codex-cargo-$UID/timing"
export PATH="/usr/bin:/bin" RUSTC="$rustc" RUSTC_BOOTSTRAP=1
export RUSTFLAGS="-Zllvm-plugins=$base/support/timing.so -C link-arg=$base/support/clock.o"
cargo build --locked --release -j2
cp "$CARGO_TARGET_DIR/release/nanoda_bin" "$base/bin/timed-k2"
