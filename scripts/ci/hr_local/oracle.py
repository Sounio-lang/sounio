"""Build native input, forward checkpoint, and inverse tuples from original Sounio."""
from pathlib import Path
import sys

out = Path(sys.argv[1])
for d, src, step in [(16, 'reversible_clinical','clinical_pk_fpga_step'),
                     (32,'r5_pathion32','clinical_32d_circ28_step')]:
    source = Path(f'examples/fpga/adr037_{src}_u250.sio').read_text()
    params = (['1 + (r % 6)', '18 + (r % 9)', '22 + (r % 11)', '(r * 997) % 4096',
               'r % 30', 'if (r % 3) == 0 { 1 } else { 131072 }'] if d==16 else
              ['pack_regimen(r % 2, (r * 997) % 4096, (r / 2) % 4, 2048 + ((r * 23) % 4096))', 'r % 30'])
    init = ''.join(f'        let p{i}: i64 = {expr}\n' for i,expr in enumerate(params))
    call = step + '(&!s, ' + ', '.join(f'p{i}' for i in range(len(params))) + ')'
    dump = '        j = 0\n        while j < '+str(d)+' { print_int(s[j as usize]); println(""); j = j + 1 }\n'
    source = source.split('fn main()')[0] + f'''
fn main() -> i32 with IO, Mut, Div, Panic {{
    var r: i64 = 0
    while r < 4096 {{
        var s: [i64; {d}] = [0; {d}]
        var j: i64 = 0
        while j < {d} {{
            s[j as usize] = ((r + 1) * (7919 + j * 41) + j * 3541) % 2400001 - 800000
            j = j + 1
        }}
        s[0] = 131072000 + r * 67
        s[14] = 399 + (r % 3)
        s[{d-1}] = if r % 2 == 0 {{ 4611686018427387904 + r }} else {{ 0 - 4611686018427387904 - r }}
{init}{dump}'''
    source += ''.join(f'        print_int(p{i}); println("")\n' for i in range(len(params)))
    source += f'''        {call}
{dump}        invert {call}
{dump}        r = r + 1
    }}
    0
}}
'''
    (out/f'native{d}.sio').write_text(source)
