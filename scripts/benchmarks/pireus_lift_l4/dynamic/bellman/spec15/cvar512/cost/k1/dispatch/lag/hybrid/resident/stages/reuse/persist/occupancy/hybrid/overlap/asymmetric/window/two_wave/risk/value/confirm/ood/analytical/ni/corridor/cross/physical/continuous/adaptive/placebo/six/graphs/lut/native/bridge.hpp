// The pinned native-v2 internal convention clobbers SysV nonvolatile GPRs.
// Force an ABI boundary in both directions, including on graph replay.
using GP2Entry=long(*)(Word*,long);
__attribute__((noinline)) static long invoke(GP2Entry entry,Word *p,long phase){
    long status=entry(p,phase);
    asm volatile("" ::: "rbx","r12","r13","r14","r15","memory");
    return status;
}
