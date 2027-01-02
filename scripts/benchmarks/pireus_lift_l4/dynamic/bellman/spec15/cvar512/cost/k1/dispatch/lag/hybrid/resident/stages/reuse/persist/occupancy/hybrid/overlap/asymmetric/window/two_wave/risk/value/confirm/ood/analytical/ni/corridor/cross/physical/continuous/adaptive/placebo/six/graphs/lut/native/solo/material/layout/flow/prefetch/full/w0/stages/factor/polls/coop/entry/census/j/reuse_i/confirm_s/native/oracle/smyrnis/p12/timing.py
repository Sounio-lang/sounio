import sys
from config import modes,sizes,names,layout

job=int(sys.argv[1])
assert 0<=job<6
expected=json.loads(Path('expected.json').read_text())
observed={}
pool=alloc(Path('pool').read_bytes())
init,state,snap,drive=[alloc(bytes(32*1024**2)) for _ in range(4)]
fail=alloc(bytes(4))
u=c.c_uint

def rotate(items,offset):
    return [items[(offset+(1 if job%2==0 else -1)*i)%len(items)] for i in range(len(items))]

with open('timings.csv','w',newline='') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow('job mode channels layout banks round ready_us bare_us undo_us'.split())
    for mode in rotate(modes,job):
        for n in rotate(sizes,job):
            for k in rotate(range(4),job+sizes.index(n)+modes.index(mode)):
                b,w,total=layout(mode,n,k)
                blocks=b*n//512
                setup=kernel(f'init{k}',blocks,128,init,drive,pool,u(b),u(w),fail)
                cp=kernel('checkpoint',total//2048,128,state,snap)
                step,shock=[kernel(f'step{k}',blocks,128,state,drive,u(b),u(w),u(n),u(s),fail) for s in (0,1)]
                undo=kernel(f'undo{k}',b//128,128,state,snap,u(b),u(w),u(n),fail)
                def reset():
                    call('MemcpyDtoDAsync_v2',state,init,c.c_size_t(total),None)
                setup()
                for rep in range(-3,12):
                    reset()
                    ready=measure(cp,step)
                    recover=measure(undo)
                    reset()
                    bare=measure(step)
                    if rep>=0:
                        writer.writerow([job,mode,n,names[k],b,rep,ready,bare,recover])
                # Verify the final timed bare advance and an independent recovery.
                row={'clean':digest(state,total)}
                reset()
                cp()
                shock()
                row['checkpoint']=digest(snap,total)
                row['shock']=digest(state,total)
                undo()
                row['restored']=digest(state,total)
                key=f'{mode}-{n}-{k}'
                if row!=expected[key]: raise RuntimeError(key,row)
                observed[key]=row
            out.flush()
        print('pass',job,mode,flush=True)
assert digest(fail,4)==hashlib.sha256(bytes(4)).hexdigest()
assert expected==observed
Path('observed.json').write_text(json.dumps(observed,sort_keys=True,indent=2))
print('verified',len(observed),'cells; no narrowing failures',flush=True)
