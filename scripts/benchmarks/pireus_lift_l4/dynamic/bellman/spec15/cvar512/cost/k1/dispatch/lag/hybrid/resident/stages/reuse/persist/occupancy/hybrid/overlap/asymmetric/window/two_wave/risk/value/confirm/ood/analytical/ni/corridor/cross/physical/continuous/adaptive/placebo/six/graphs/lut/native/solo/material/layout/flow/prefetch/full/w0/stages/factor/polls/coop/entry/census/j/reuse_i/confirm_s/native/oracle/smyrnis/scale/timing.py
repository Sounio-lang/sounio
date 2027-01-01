import csv,hashlib,json
B=4096
module=ptr()
call('ModuleLoadData',ref(module),Path('scale.ptx').read_bytes())
def kernel(name,blocks,threads,*args):
    fn=ptr()
    call('ModuleGetFunction',ref(fn),module,name.encode())
    params=(ptr*len(args))(*(c.addressof(a) for a in args))
    def execute():
        call('LaunchKernel',fn,blocks,1,1,threads,1,1,0,None,params,None)
        return args
    return execute

def digest(addr,nbytes):
    buf=c.create_string_buffer(nbytes)
    call('MemcpyDtoH_v2',buf,addr,c.c_size_t(nbytes))
    return hashlib.sha256(buf.raw).hexdigest()

def event():
    e=ptr()
    call('EventCreate',ref(e),0)
    return e

start,end=event(),event()
lead=kernel('lead',1,1)
def measure(*ops):
    lead()
    call('EventRecord',start,None)
    for op in ops: op()
    call('EventRecord',end,None)
    call('EventSynchronize',end)
    value=c.c_float()
    call('EventElapsedTime',ref(value),start,end)
    return value.value*1000

initial=[alloc(Path(f'init{k}').read_bytes()) for k in range(4)]
initial.append(initial[2])
drive=alloc(Path('drive').read_bytes())
state,snap,log,fail=[alloc(bytes(n)) for n in (B*64*32,B*64*32,B*64*64,4)]
u=c.c_uint
def config(n,k):
    size=B*n*[24,24,32,16,32][k]
    def reset():
        call('MemcpyDtoDAsync_v2',state,initial[k],c.c_size_t(size),None)
    copy=kernel('checkpoint',size//2048,128,state,snap)
    step,shock,bare=[kernel(f'step{a}',B*n//512,128,state,drive,log,fail,u(s))
                     for a,s in [(k,0),(k,1),(2 if k==4 else k,0)]]
    batch,one=[kernel(f'undo{k}',(num+127)//128,128,state,snap,log,fail,u(n),u(num))
               for num in (B,1)]
    return size,reset,copy,step,shock,bare,batch,one

records={}
with open('timings.csv','w',newline='') as out:
    writer=csv.writer(out)
    writer.writerow('channels layout round snapshot_us step_us ready_us recover_batch_us recover_one_us bare_us'.split())
    for n in (4,8,16,32,64):
        variants=[config(n,k) for k in range(5)]
        for k,(size,reset,copy,step,shock,bare,batch,one) in enumerate(variants):
            row={}
            reset()
            step()
            row['clean']=digest(state,size)
            reset()
            if k!=4: copy()
            shock()
            row['shock']=digest(state,size)
            if k==4: row['log']=digest(log,B*n*64)
            else: row['snapshot']=digest(snap,size)
            batch()
            row['restored']=digest(state,size)
            records[f'{n}-{k}']=row
        for rep in range(-3,15):
            for i in range(5):
                k=(rep+i)%5
                size,reset,copy,step,shock,bare,batch,one=variants[k]
                reset()
                cp=measure(copy) if k!=4 else 0.
                step_us=measure(step)
                reset()
                ready=measure(step) if k==4 else measure(copy,step)
                batch_us=measure(batch)
                reset()
                step()
                single=measure(one)
                if k==4:
                    reset()
                    raw=measure(bare)
                else: raw=step_us
                if rep>=0: writer.writerow([n,k,rep,cp,step_us,ready,batch_us,single,raw])
        out.flush()
        print('completed',n,flush=True)
assert digest(fail,4)==hashlib.sha256(bytes(4)).hexdigest()
Path('observed.json').write_text(json.dumps(records,indent=2))
print('checked narrowing, zero overflows')
