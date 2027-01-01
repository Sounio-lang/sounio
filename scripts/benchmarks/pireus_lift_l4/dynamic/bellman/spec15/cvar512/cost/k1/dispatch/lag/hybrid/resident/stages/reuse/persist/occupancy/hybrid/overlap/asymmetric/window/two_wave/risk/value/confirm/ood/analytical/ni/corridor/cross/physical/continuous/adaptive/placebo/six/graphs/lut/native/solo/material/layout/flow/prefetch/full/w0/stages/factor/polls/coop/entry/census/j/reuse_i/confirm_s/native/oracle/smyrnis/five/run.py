"""One untimed PTX replay, no CPU forecasts or reference outputs on device."""
import ctypes as c
from pathlib import Path
import struct

cuda = c.CDLL('libcuda.so.1')
ptr, ref = c.c_void_p, c.byref

def call(name,*args):
    rc = getattr(cuda,'cu'+name)(*args)
    if rc:
        msg = c.c_char_p()
        cuda.cuGetErrorString(rc,ref(msg))
        raise RuntimeError(name,rc,msg.value)

def alloc(data):
    buf = ptr()
    call('MemAlloc_v2',ref(buf),c.c_size_t(len(data)))
    call('MemcpyHtoD_v2',buf,data,c.c_size_t(len(data)))
    return buf

def save(name,buf,n):
    data = c.create_string_buffer(n)
    call('MemcpyDtoH_v2',data,buf,c.c_size_t(n))
    Path(name).write_bytes(data.raw)

def launch(name,blocks,threads,*args):
    mod,fn = ptr(),ptr()
    call('ModuleLoadData',ref(mod),Path(name+'.ptx').read_bytes())
    call('ModuleGetFunction',ref(fn),mod,b'dyn')
    params = (ptr*len(args))(*(c.addressof(x) for x in args))
    call('LaunchKernel',fn,blocks,1,1,threads,1,1,0,None,params,None)
    call('CtxSynchronize')
    call('ModuleUnload',mod)

call('Init',0)
device = c.c_int()
call('DeviceGet',ref(device),0)
name = c.create_string_buffer(128)
call('DeviceGetName',name,128,device)
print(name.value,flush=True)
ctx = ptr()
call('DevicePrimaryCtxRetain',ref(ctx),device)
call('CtxSetCurrent',ctx)
base = alloc(bytes(26*3504))
launch('base',1,32,alloc(Path('bold.raw').read_bytes()),base)
save('base.gpu',base,26*3504)
n = 384
bank = alloc(Path('cases').read_bytes())
ids = alloc(struct.pack('<384H',*range(383),0))
u = c.c_uint
for arm in ('fixed','k1','cal'):
    state,out = alloc(bytes(n*136)),alloc(bytes(n*2496))
    launch(arm,6,64,state,out,bank,u(250),u(n),u(5124),alloc(bytes(64)),
           alloc(bytes(64)),u(1),u(1),bank,ids)
    save(arm+'.state',state,n*136)
    save(arm+'.gpu',out,n*2496)
