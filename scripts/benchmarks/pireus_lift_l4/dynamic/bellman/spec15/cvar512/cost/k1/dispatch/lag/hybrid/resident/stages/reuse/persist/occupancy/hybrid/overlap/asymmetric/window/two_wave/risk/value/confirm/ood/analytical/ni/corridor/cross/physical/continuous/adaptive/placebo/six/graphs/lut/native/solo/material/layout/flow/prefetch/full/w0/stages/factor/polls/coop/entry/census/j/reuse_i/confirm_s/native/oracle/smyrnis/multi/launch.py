buffers = [alloc(Path(f).read_bytes()) for f in ('data','warm','var')]
sizes = [130*146*4*5*8,130*146*4*16*8,48]
outputs = [alloc(bytes(n)) for n in sizes]
launch('panel',5,32,*buffers,*outputs)
for f,p,n in zip(('pred','trace','sizes'),outputs,sizes):
    save(f+'.gpu',p,n)
