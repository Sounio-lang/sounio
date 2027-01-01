prior = alloc(Path('sums').read_bytes())
six = alloc(bytes(26*146*72))
launch('gain',1,32,pred,*outputs,bank,prior,six)
save('six.gpu',six,26*146*72)
