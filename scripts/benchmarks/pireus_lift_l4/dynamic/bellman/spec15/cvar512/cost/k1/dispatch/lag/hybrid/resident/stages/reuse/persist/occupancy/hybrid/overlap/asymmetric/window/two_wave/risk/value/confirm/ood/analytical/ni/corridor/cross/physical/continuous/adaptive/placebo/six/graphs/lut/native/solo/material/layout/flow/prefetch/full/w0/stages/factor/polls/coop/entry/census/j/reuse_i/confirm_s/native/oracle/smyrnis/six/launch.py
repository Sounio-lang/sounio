adaptive = alloc(bytes(26*146*2*8))
launch('adaptive',26,146,alloc(Path('bold.raw').read_bytes()),adaptive)
save('adaptive.gpu',adaptive,26*146*2*8)
n = 384
u = c.c_uint
for arm,source,config,count in [('k1','cases',5124,383),('slow','slow',5132,26)]:
    bank = alloc(Path(source).read_bytes())
    ids = alloc(struct.pack('<384H',*(i%count for i in range(n))))
    state,out = alloc(bytes(n*136)),alloc(bytes(n*2496))
    launch('k1',6,64,state,out,bank,u(250),u(n),u(config),alloc(bytes(64)),
           alloc(bytes(64)),u(1),u(1),bank,ids)
    save(arm+'.state',state,n*136)
    save(arm+'.gpu',out,n*2496)
