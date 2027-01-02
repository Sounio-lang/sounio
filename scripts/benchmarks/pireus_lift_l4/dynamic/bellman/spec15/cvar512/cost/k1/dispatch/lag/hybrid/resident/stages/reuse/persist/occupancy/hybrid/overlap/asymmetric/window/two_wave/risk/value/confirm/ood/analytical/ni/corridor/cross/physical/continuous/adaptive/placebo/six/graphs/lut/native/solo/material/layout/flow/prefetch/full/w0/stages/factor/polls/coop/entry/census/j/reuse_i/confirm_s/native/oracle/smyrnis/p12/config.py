sizes=(32,48,64,96,128,256)
modes=('matched','budget','fixed')
names=('linear12','p16','manual12','cert12')
def layout(mode,n,k):
    stride=16 if mode=='matched' or k==1 else 12
    banks=4096 if mode=='fixed' else 9*1024**2//(n*stride)
    size=n*banks*stride
    assert banks%128==0 and size%2048==0
    assert mode=='fixed' or size==9*1024**2
    return banks,stride,size
