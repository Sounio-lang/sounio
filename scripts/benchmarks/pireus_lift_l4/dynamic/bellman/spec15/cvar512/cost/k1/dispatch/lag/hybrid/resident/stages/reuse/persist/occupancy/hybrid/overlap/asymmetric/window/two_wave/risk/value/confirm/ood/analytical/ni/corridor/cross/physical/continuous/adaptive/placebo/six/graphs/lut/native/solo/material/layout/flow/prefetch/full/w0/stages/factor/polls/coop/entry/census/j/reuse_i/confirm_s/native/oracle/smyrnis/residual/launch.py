signal = alloc(Path('bold.raw').read_bytes())
ar = alloc(bytes(26*146*16))
launch('adaptive',26,146,signal,ar)
save('ar.gpu',ar,26*146*16)
bank = alloc(Path('warm').read_bytes())
ew = alloc(bytes(26*146*8))
launch('pack',1,32,signal,ar,bank,ew)
save('scalar.gpu',ew,26*146*8)
save('inputs.gpu',bank,26*3272)
n = 384
ids = alloc(struct.pack('<384H',*(j%26 for j in range(n))))
u = c.c_uint
audit = alloc(bytes(n*24000))
outputs = []
for arm in ('fixed','gated'):
    state,out = alloc(bytes(n*136)),alloc(bytes(n*2496))
    launch(arm,6,64,state,out,audit,u(250),u(n),u(5124),alloc(bytes(64)),
           alloc(bytes(64)),u(1),u(1),bank,ids)
    save(arm+'.state',state,n*136)
    save(arm+'.gpu',out,n*2496)
    outputs.append(out)
save('audit.gpu',audit,26*24000)
pred = alloc(bytes(26*146*32))
launch('combine',26,146,ar,ew,*outputs,pred)
save('forecast.gpu',pred,26*146*32)
