"""Exercise generated C++ at every record width, including tails and odd bank boundaries."""
import subprocess
import struct
import sys
from pathlib import Path

from hr118_audit import check_payload
from packed_hls import Layout, channel, kernel


def reject(f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("unexpected successful lowering")


root = Path(sys.argv[1])
entry = ["scale", "put", "get", "5"]
reject(channel, [entry], "unknown")
reject(channel, [entry, entry], "scale")
reject(kernel, Layout(5, 0), "bram", False)
reject(kernel, Layout(5, 123), "dram", False)
reject(kernel, Layout(5, (1 << 24) + 1), "uram", False)
reject(Layout, 65, 1)
for src in sorted((root/"run").glob("*_*.cpp")):
    subprocess.run(["g++", "-O2", src, root/"run/tb.cpp", "-o", root/"sim"], check=True)
    subprocess.run([root/"sim"], check=True)

code = ["using W = unsigned long long;", """
void check(void (*fn)(const W*, W*), unsigned n, W mask) {
    W in[131], out[131];
    for(unsigned k=0; k<4; ++k) {
        for(unsigned i=0; i<n; ++i) {
            in[i] = k==0 ? ~0ULL : k==1 ? 0 : (i+k)*0x9e3779b97f4a7c15ULL;
            out[i] = ~(in[i] & mask);
        }
        fn(in, out);
        for(unsigned i=0; i<n; ++i)
            if(out[i] != (in[i] & mask)) __builtin_abort();
    }
}
"""]
calls = []
for d in range(65):
    for n in (1, 64, 131):
        name = f"test_{d}_{n}"
        code.append(kernel(Layout(d, n), "bram", False).replace("void records(", f"void {name}("))
        calls.append(f"check({name}, {n}, {hex((1<<d)-1)}ULL);")
src = root/"sweep.cpp"
src.write_text("\n".join(code + ["int main() {"] + calls + ["}"]))
subprocess.run(["g++", "-fsanitize=undefined,bounds", "-fno-sanitize-recover=all",
                src, "-o", root/"sweep"], check=True)
subprocess.run([root/"sweep"], check=True)
print("HR118_CPP_PASS widths=65 counts=3 frames=4 negatives=6")

# Two mutually consistent but corrupt C and RTL output files must still fail.

sample = bytearray()
for frame in range(3):
    sample += struct.pack(">Q", 16387)
    for i in range(16387):
        sample += struct.pack(">Q", (31, 0, i * 21 ^ (i >> 3))[frame] & 31)
sample += bytes.fromhex("5a5aa5a50f0ff0f0")
check_payload(sample)
for offset in (0, 111, -9, -1):
    changed = sample.copy()
    changed[offset] ^= 1
    reject(check_payload, changed)
print("HR118_PAYLOAD_NEGATIVE_PASS mutations=4")
