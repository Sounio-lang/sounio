"""Reject stale resident synthesis, source changes and missing compiler markers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import sys

from reuse import verify_native


def controls(stage, fresh, rtl, build, receipts):
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        for pattern in ('*.cpp','*.log','*.txt','*.sio','inputs.sha256'):
            for item in stage.glob(pattern):
                shutil.copyfile(item,scratch/item.name)
        synth = scratch/'fresh.json'
        shutil.copyfile(fresh,synth)
        def check(reason=None):
            try:
                verify_native(scratch,synth,rtl,build,receipts)
            except ValueError as error:
                if not reason or reason not in str(error):
                    raise
                return
            if reason:
                raise AssertionError('accepted '+reason)
        check()
        for name in ('hr16_fwd.cpp','hr16_inv.cpp','hr32_inv.cpp','hr32_fwd.cpp'):
            data = json.loads(fresh.read_text())
            data[name[:-4]]['issue']['ii'] = 2
            synth.write_text(json.dumps(data))
            check('changed synthesis')
            shutil.copyfile(fresh,synth)
            with (scratch/name).open('ab') as f:
                f.write(b' ')
            check(name)
            shutil.copyfile(stage/name,scratch/name)
            log = Path(name).with_suffix('.log')
            (scratch/log).write_text('')
            check('missing compiler marker')
            shutil.copyfile(stage/log,scratch/log)
    print('HR_NATIVE_REUSE_CONTROLS_PASS 12')


if __name__=='__main__':
    controls(*(Path(arg).resolve() for arg in sys.argv[1:]))
