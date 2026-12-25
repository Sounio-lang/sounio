"""Recompute every U250 output and cadence word, and verify the allocation."""
import csv
import json
from pathlib import Path
import re
import struct
import sys

from audit import TOPS, digest, frame, require


def expected(root):
    for top in TOPS:
        d = int(top[2:4])
        ref = list(map(int,(root/f'v{d}.txt').read_text().split()))
        require(len(ref)==4096*(3*d+(6 if d==16 else 2)), 'native dimensions')
        for i,n in enumerate((1,67,1024,2048,2048,2048)):
            _, y = frame(top,ref,n,2048 if i==4 else 0,i==1)
            yield top, i, n, y


def replay(root, data):
    offset = 0
    batches = []
    for top,i,n,y in expected(root):
        size = 8*len(y)
        require(data[offset:offset+size]==struct.pack('<'+str(len(y))+'q',*y), f'{top} round {i}')
        offset += size
        batches.append(dict(top=top,round=i,rows=n,valid=y[-1]>>32,cycles=y[-1]&0xffffffff,words=len(y)-1))
    require(offset==len(data),'trailing data')
    return batches


def verify(root, job):
    run = root/job
    route = json.loads((root/'route.json').read_text())
    controller = root/f'scontrol-{job}.txt'
    if controller.exists():
        fields = {}
        for name in ('JobId','Partition','JobState','ExitCode','RunTime','NodeList','AllocTRES'):
            fields[name], = re.findall(r'(?:^| )'+name+r'=(\S+)',controller.read_text())
        allocation = dict(JobID=fields['JobId'],Partition=fields['Partition'],State=fields['JobState'],
                          ExitCode=fields['ExitCode'],Elapsed=fields['RunTime'],NodeList=fields['NodeList'],
                          AllocTRES=fields['AllocTRES'],source='scontrol',sha256=digest(controller))
    else:
        with (root/'slurm.psv').open() as f:
            allocation, = csv.DictReader(f,delimiter='|')
        allocation.update(source='sacct',sha256=digest(root/'slurm.psv'))
    require([allocation[k] for k in ('JobID','Partition','State','ExitCode')]==
            [job,'fpga','COMPLETED','0:0'] and 'gres/fpga:u250=1' in allocation['AllocTRES'].split(','), 'Slurm')
    path = root/f'u250-{job}.log'
    log = path.read_text()
    require(log.rstrip().endswith('HR_LOCAL_PHYSICAL_PASS'), 'incomplete job')
    require('HR_LOCAL_XRT_PASS '+route['uuid'] in log and (run/'uuid').read_text().strip()==route['uuid'], 'UUID')
    require(digest(run/'resident.hw.xclbin')==route['xclbin_sha256'], 'bitstream')
    device = re.search(rf'^{job} (\S+) (\S+) (/dev/dri/renderD\d+)$',log,re.M)
    require(device and device[1]==allocation['NodeList'] and 'xilinx_u250' in log, 'U250')
    require(re.findall(r"Mig Calibrated +: (\w+)",log)[-1]=="true", "DDR calibration")
    clocks = re.findall(r'DATA_CLK \(Data\)\s+: (\d+) MHz',log)
    require(clocks and int(clocks[-1])==route['clock_mhz'],'device clock')
    hashes = {}
    for name in ('v16.txt','v32.txt','board','board.bin'):
        hashes[name] = digest(run/name)
        if name!='board.bin':
            require(hashes[name]==digest(root/name),name)
    require(hashes['board.bin']+'  board.bin' in log, 'trace digest')
    batches = replay(run,(run/'board.bin').read_bytes())
    for row in batches:
        prefix = row['top']+' '+ ' '.join(f'{k}={v}' for k,v in row.items() if k!='top')
        elapsed, = re.findall('^'+prefix+r' host_us=(\d+)$',log,re.M)
        row['host_us'] = int(elapsed)
    for top in TOPS:
        for n in (0,2049):
            require(f'{top} refused rows={n}\n' in log, 'capacity control')
    return dict(allocation=allocation,host=device[1],bdf=device[2],render=device[3],
                uuid=route['uuid'],clock_mhz=int(clocks[-1]),sha256=hashes,log_sha256=digest(path),
                matched_words=sum(r['words'] for r in batches),batches=batches)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),sys.argv[2]),indent=2))
