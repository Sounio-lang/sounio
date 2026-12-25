"""Lower one checked Madaros recovery channel to an ordered U250 store/read kernel."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from certify_inverse import certify
from packed_layout import Layout


def channel(headers, name):
    hits = [row for row in headers if row[0] == name]
    if len(hits) != 1:
        raise ValueError("expected exactly one certified pack/unpack channel")
    return int(hits[0][3])


def kernel(layout, ram, dense):
    """Forward the uncommitted prefix. Each completed word is written exactly once."""
    if ram not in ("bram", "uram") or not 1 <= layout.count <= 1 << 24:
        raise ValueError("unsupported memory or count")
    d, n = layout.width, layout.count
    plan = layout.plan()
    arrays = []
    flush = ""
    write = "unsigned long long pending = 0;"
    store, load = "", "out[i] = 0;"
    if dense:
        arrays.append(("words", n))
        write = ""
        store, load = "words[i] = tag;", "out[i] = words[i];"
    elif d:
        arrays.append(("even", plan["even_depth"]))
        if plan["odd_depth"]:
            arrays.append(("odd", plan["odd_depth"]))
        pos = f"""unsigned bit = i * {d}u;
        unsigned j = bit >> 6;
        unsigned row = j >> 1;
        unsigned off = bit & 63;"""
        commit = "even[row] = low;"
        fetch = "unsigned long long low = even[row], high = 0;"
        flush = "even[0] = pending;"
        if plan["odd_depth"]:
            commit = "if (j & 1) odd[row] = low; else even[row] = low;"
            fetch = f"""unsigned erow = (j + 1) >> 1;
        unsigned long long e = erow < {plan['even_depth']} ? even[erow] : 0;
        unsigned long long o = row < {plan['odd_depth']} ? odd[row] : 0;
        unsigned long long low = (j & 1) ? o : e;
        unsigned long long high = (j & 1) ? e : o;"""
            last = layout.words - 1
            flush = f"{'odd' if last & 1 else 'even'}[{last >> 1}] = pending;"
        store = f"""{pos}
        unsigned long long low = pending | (tag << off);
        if (off + {d} >= 64) {{
            {commit}
            pending = (tag >> 1) >> (63 - off);
        }} else {{
            pending = low;
        }}"""
        load = f"""{pos}
        {fetch}
        out[i] = ((low >> off) | ((high << 1) << (63 - off))) & mask;"""
        if not plan["padding_bits"]:
            flush = ""
    else:
        write = ""
    declarations = "\n".join(f"    unsigned long long {a}[{size}];\n"
                             f"#pragma HLS bind_storage variable={a} type=ram_1p impl={ram} latency=2"
                             for a, size in arrays)
    return f"""// Generated from a certified {d}-bit record. One complete frame per call.
extern "C" void records(const unsigned long long *in, unsigned long long *out) {{
#pragma HLS interface m_axi port=in bundle=gmem0 depth={n} offset=slave
#pragma HLS interface m_axi port=out bundle=gmem1 depth={n} offset=slave
#pragma HLS interface s_axilite port=in bundle=control
#pragma HLS interface s_axilite port=out bundle=control
#pragma HLS interface s_axilite port=return bundle=control
    const unsigned long long mask = {hex((1<<d)-1)}ULL;
{declarations}
    {write}
WRITE_RECORDS:
    for (unsigned i = 0; i < {n}; ++i) {{
#pragma HLS pipeline II=1
        const unsigned long long tag = in[i] & mask;
        {store}
    }}
    {flush}
READ_RECORDS:
    for (unsigned i = 0; i < {n}; ++i) {{
#pragma HLS pipeline II=1
        {load}
    }}
}}
"""


def testbench(layout):
    return f"""#include <cstdio>
extern "C" void records(const unsigned long long *, unsigned long long *);
static const unsigned N = {layout.count};
static unsigned long long src[N], dst[N];
int main() {{
    for (unsigned frame=0; frame<3; ++frame) {{
        for (unsigned i=0; i<N; ++i) {{
            src[i] = frame == 0 ? ~0ULL : frame == 1 ? 0 : i*0x9e3779b97f4a7c15ULL ^ (i>>3);
            dst[i] = ~src[i];
        }}
        records(src,dst);
        for (unsigned i=0; i<N; ++i) {{
            if (dst[i] != (src[i] & {hex((1<<layout.width)-1)}ULL)) {{
                std::printf("mismatch %u %u\\n",frame,i);
                return 1;
            }}
        }}
    }}
    std::printf("HR118_PASS frames=3 records=%u\\n",N);
    return 0;
}}
"""


def emit(layout, dest):
    dest.mkdir()
    (dest/"tb.cpp").write_text(testbench(layout))
    for ram in ("bram", "uram"):
        for dense in (False, True):
            name = ("dense" if dense else "packed") + "_" + ram
            (dest/f"{name}.cpp").write_text(kernel(layout, ram, dense))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("name")
    cli.add_argument("count", type=int)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    if args.dest.exists() or not 1 <= args.count <= 1 << 24:
        cli.error("use a fresh output path and count in 1..16777216")
    proof = args.dest.with_name(args.dest.name + ".lean")
    headers = certify(os.environ["MADAROS_RAW_BIN"], args.source, proof)
    layout = Layout(channel(headers, args.name), args.count)
    emit(layout, args.dest)
    (args.dest/"layout.json").write_text(json.dumps(dict(
        channel=args.name, certificate_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),
        **layout.plan()), indent=2) + "\n")
    flow = Path(__file__).resolve().parents[2] / "scripts/ci/hr118"
    for filename in ("flow.tcl", "run.sh"):
        (args.dest / filename).write_bytes((flow / filename).read_bytes())
    inputs = sorted(args.dest.glob("*.cpp")) + [args.dest / f for f in ("layout.json", "flow.tcl", "run.sh")]
    (args.dest / "input.sha256").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in inputs))
    for filename in ("map.sh", "map.tcl"):
        (args.dest / filename).write_bytes((flow / filename).read_bytes())
