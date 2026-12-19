"""Exit on D before touching the shared work counter or the per-lane state."""
from pathlib import Path

for window in (16,250):
    s = Path(f'T64_{window}.ptx').read_text()
    hook = 'ld.param.u64 %dispatch,[unused];'
    assert s.count(hook)==1
    guard = """ld.param.u64 %offset,[control];
ld.global.u32 %tmp,[%offset];
setp.ne.u32 %p,%tmp,0; @%p ret;
"""
    Path(f'Guard{window}.ptx').write_text(s.replace(hook,guard+hook))
