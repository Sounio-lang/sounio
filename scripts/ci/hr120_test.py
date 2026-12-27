"""Check both compiler routes and exercise all lossy widths with a fixed side."""
from pathlib import Path
import os
import subprocess
import sys

tmp = Path(sys.argv[1])
compiler = os.environ["MADAROS_RAW_BIN"]
mask = (1 << 64) - 1
fixture = Path("examples/fpga/hr120_recover.sio").read_text()


def emit(text, route="compile", error=None):
    src = tmp/"input.sio"
    src.write_text(text)
    out = tmp/"kernel.cpp"
    out.unlink(missing_ok=True)
    result = subprocess.run([compiler, route, src, "-t", "fpga-u250", "-o", out],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
    if error:
        if result.returncode == 0 or error not in result.stdout or out.exists():
            raise ValueError(result.stdout[-500:])
        return
    if result.returncode or "SIO_FPGA_RECOVER_V1" not in result.stdout:
        raise ValueError(result.stdout[-500:])
    return out.read_text()


for route in ("compile", "--native-v2-compile"):
    assert emit(fixture, route) == (tmp/"top.cpp").read_text()
    for old, wrong in (("operation = recover", "operation = unknown"),
                       ("operation = recover", "operation = recover, operation = recover"),
                       (", pack = put, unpack = get", ""), ("ii = 1", "ii = 0")):
        emit(fixture.replace(old, wrong), route, "E439")
    emit(fixture.replace("given = x, ", ""), route, "E436")

code = ["""using W = unsigned long long;
void exercise(void (*f)(const W*, W*, unsigned, W), unsigned n, W a) {
    W s[8201], y[8202], r[8202];
    for (W x : {0ULL, 1ULL, ~0ULL, 1ULL << 63}) {
        for (unsigned i=0;i<n;++i) s[i] = (i+x)*0x9e3779b97f4a7c15ULL;
        y[n] = r[n] = 7;
        f(s,y,0,x);
        if(y[n]) __builtin_abort();
        for (unsigned i=0;i<n;++i)
            if (y[i] != a*s[i] + 13*x + (1ULL<<63)) __builtin_abort();
        f(y,r,1,x);
        if(r[n]) __builtin_abort();
        for (unsigned i=0;i<n;++i) if (s[i]!=r[i]) __builtin_abort();
    }
}
"""]
calls = []
for d in range(65):
    a = (0xd123456789abcdef << d) & mask
    n = 8201 if d < 32 else 131
    source = f"""@information_recoverable(given = x, record = save, inverse = undo, pack = put, unpack = get)
@storage(auto, records = {n}, memory = uram, operation = recover)
@pipeline(ii = 1)
fn f(s: i64, x: i64) -> i64 {{
    wrapping_add(wrapping_mul(s, {hex(a)}), wrapping_add(wrapping_mul(13, x), 0x8000000000000000))
}}
fn main() -> i32 {{ 0 }}
"""
    cpp = emit(source)
    assert ">> 64" not in cpp and "<< 64" not in cpp
    code.append(cpp.replace("recover_frame", f"test_{d}"))
    calls.append(f"exercise(test_{d}, {n}, {hex(a)}ULL);")
(tmp/"all.cpp").write_text("#include <initializer_list>\n" + "\n".join(code + ["int main(){"] + calls + ["}"]))
subprocess.run(["g++", "-fsanitize=undefined,bounds", "-fno-sanitize-recover=all",
                tmp/"all.cpp", "-o", tmp/"all"], check=True)
subprocess.run([tmp/"all"], check=True, timeout=30)
print("HR120_NATIVE_PASS widths=65 frames=260 routes=2 negatives=10")
