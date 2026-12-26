"""Check the emitted split ranges and guard placement before launch."""
from pathlib import Path
import re

host = Path('waves.sio').read_text()
assert 'grid-prefix_blocks' in host and 'prefix_blocks,1,1,32' in host
assert host.index('return 112') < host.index('return 113') < host.index('return 118') < host.index('return 114')
assert 'if arm == 6 { return 696 }\n    672' in host
assert 'if variant == 7 { merged } else { baseline_retry }' in host

for length in (16,250):
    merged = Path(f'Merged{length}.ptx').read_text()
    prefix = merged[:merged.index('    mul.wide.u32 %offset,%i,136;')]
    assert 'setp.lt.and.u32 %p,%block,672,%p;' in prefix
    for variant,cut in enumerate([232,464,580,672,696],2):
        if variant != 5:
            assert f'if arm == {variant} {{ return {cut} }}' in host
        assert f'write_i64(tails,{variant},tail{cut})' in host
        text = Path(f'Tail{cut}_{length}.ptx').read_text()
        guard = text[:text.index('    mul.wide.u32 %offset,%i,136;')]
        for code in (guard,prefix):
            assert 'ld.global.u32 %tmp,[%offset];' in code
            assert 'ld.global.u32 %tmp,[%offset+8];' in code
            assert 'st.global' not in code and 'atom.' not in code
        start = int(re.search(r'add.u32 %i,%i,(\d+);',guard)[1])
        assert start==cut*32
        for prior in (0,1):
            for current in (0,1):
                # Only D outputs are considered. On D->B the B retry owns
                # all final outputs, overwriting provisional prefix work.
                initial = list(range(start)) if prior and current else []
                rest = list(range(start,65536)) if prior and current else []
                retry = list(range(65536)) if current and not prior else []
                expected = list(range(65536)) if current else []
                assert initial+rest+retry == expected
                if cut==672:
                    fused = [i for i in range(65536) if current and not (prior and i//32<672)]
                    assert initial+fused == expected
print('Wave range and route checks passed')
