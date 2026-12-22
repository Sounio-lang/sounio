"""Extract the CPU-only data path of the frozen 49138 harness."""
from pathlib import Path
from hashlib import sha256
src=Path('lut.cpp').read_text()
assert sha256(src.encode()).hexdigest()=='0e7e22e8ea2795ea1ea1a80ea878007d59cd989bf13d0db394401267c301bb0e'
def take(a,b):
    return src[src.index(a):src.index(b,src.index(a))]
code=src[:src.index('int main(')]+'''
int main(){
    using Frame=array<array<unsigned,6>,6>;
    vector<Frame> tape;
    bool recording=false;
    int tick=0,current=-1;
    ofstream bank("bank",ios::binary), panel("ids",ios::binary), meta("groups",ios::binary);
    int base=0,count=0;
    auto save=[&](){
        auto &a=arms[1];
        static_assert(sizeof(Fixture)==640 && sizeof(Gold)==2496);
        for(int r:mixed){
            auto f=source[r];
            f.samples[0]=a.meta[r][0]; f.samples[1]=a.meta[r][1];
            bank.write((char*)&f,640);
            bank.write((char*)&a.prefix[r],136);
            bank.write((char*)&a.gold[r],2496);
        }
    };
'''+take('    ifstream in("policy")','    Arm &a=')+take('    vector<int> cold;','    CUfunction gatedWave')+take('    auto batch=','        int eligible=0,warps')+'''
        for(int r:ids){
            uint16_t id=base+r;
            panel.write((char*)&id,2);
        }
        uint64_t info[]={unsigned(current),unsigned(tick),fields[0],expected[0],expected[1],expected[2],expected[3]};
        meta.write((char*)info,sizeof info);
        if(!control)printf("selected %d %d %u\\n",current,tick,fields[0]);
        ++tick;
        ++count;
    };
'''+take('    tape.emplace_back(Frame{});','    for(auto &group:execs)').replace('    check_full();','    save();check_full();').replace('    validate_inputs();','    base=countC;validate_inputs();').replace('if(seq/48!=block)continue;','').replace('        CHECK(cuMemcpyHtoD(actions,tape.data(),sizeof(Frame)*tape.size()));','')+'''
    assert(count==1937 && bank && panel && meta);
}
'''
Path('oracle.cpp').write_text(code)
