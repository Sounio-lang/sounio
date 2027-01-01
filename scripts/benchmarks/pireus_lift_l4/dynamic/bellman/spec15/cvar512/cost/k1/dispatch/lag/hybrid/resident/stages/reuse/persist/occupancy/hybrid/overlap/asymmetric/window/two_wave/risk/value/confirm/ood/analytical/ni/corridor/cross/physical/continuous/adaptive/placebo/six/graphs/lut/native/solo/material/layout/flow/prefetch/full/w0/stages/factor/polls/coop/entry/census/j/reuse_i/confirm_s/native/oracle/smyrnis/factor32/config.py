sizes=(32,48,64,96,128,256)
modes=('matched','budget','fixed')
names=('A32','B32','C32','A64','B64','C64')
def layout(mode,n,k):
    width=4 if k<3 else 8
    stride=16 if mode=='matched' or k%3==2 else 12
    per_channel=width*stride//4
    banks=4096 if mode=='fixed' else 9*1024**2//(n*per_channel)
    size=n*banks*per_channel
    assert banks%128==0 and size%2048==0
    assert mode=='fixed' or size==9*1024**2
    return banks,stride,size
