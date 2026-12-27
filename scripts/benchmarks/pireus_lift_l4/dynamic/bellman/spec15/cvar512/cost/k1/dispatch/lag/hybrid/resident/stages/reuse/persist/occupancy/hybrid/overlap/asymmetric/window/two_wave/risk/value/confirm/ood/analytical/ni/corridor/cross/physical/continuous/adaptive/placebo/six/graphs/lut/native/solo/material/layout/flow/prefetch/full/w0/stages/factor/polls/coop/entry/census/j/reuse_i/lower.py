"""Specialize only the entry poll in the two unused J harness slots."""
from pathlib import Path

for n in (16, 250):
    src = Path(f'Initial{n}.ptx').read_text()
    guard = '    setp.ne.u32 %p,%tmp,1; @%p ret;\n'
    lane = '    mov.u32 %tmp,%laneid;\n'
    test = '    setp.eq.u32 %p,%tmp,1;\n'
    load = '    ld.acquire.gpu.global.u32 %tmp,[%offset+32];\n'
    assert src.count(load) == 1 and src.count(guard) == 1
    pre, rest = src.split(guard)
    before, entry = rest.split(lane, 1)
    poll, tail = entry.split(test, 1)
    assert '    @%p'+load[3:] in poll and 'shfl.sync.idx' in poll
    assert '@%confirmedD bra acceptD;' in tail and load in tail
    assert all(op not in tail for op in ('shfl.', 'bar.', 'vote.', 'activemask.'))
    # R. Issue an independent prior load and warp poll before testing prior.
    # The immutable prior still controls ownership even if publication is early.
    r = pre.replace('ld.global.u32 %tmp,[%offset+8]', 'ld.global.u32 %idx,[%offset+8]')
    assert r != pre and '%idx' not in before + lane + poll
    r += before + lane + poll + guard.replace('%tmp','%idx')
    # S. Each lane retains its own confirmation. A pending lane rechecks at 16.
    s = pre + guard + before + load
    for slot, head in [('CoopW',r), ('Final',s)]:
        Path(f'{slot}{n}.ptx').write_text(head + test + tail)
