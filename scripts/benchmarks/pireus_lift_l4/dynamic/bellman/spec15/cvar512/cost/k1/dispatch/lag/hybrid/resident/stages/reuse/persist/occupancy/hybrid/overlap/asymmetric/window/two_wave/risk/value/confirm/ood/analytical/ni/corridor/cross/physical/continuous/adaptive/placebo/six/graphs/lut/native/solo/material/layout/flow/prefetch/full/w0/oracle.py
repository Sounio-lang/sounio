"""Generate all 22016 CPU snapshots with no Value tape or selection."""
from pathlib import Path
from hashlib import sha256

s = Path("oracle.cpp").read_text()
assert sha256(s.encode()).hexdigest() == 'fe0629416146215e168c306dd5867c23965c5d40b0378b8f9b1c2b74e01f5f93'
def splice(a,b,code=""):
    global s
    i=s.index(a)
    s=s[:i]+code+s[s.index(b,i):]

splice('#include "distance.hpp"', '#include "sweep_reference.hpp"')
splice('int main(){','    int tick=', '''int main(int argc,char**argv){
    assert(argc==2);
    int panel_id=atoi(argv[1]);
    assert(panel_id>=0 && panel_id<5);
''')
splice('        if(recording){','        for(int r:ids){\n            uint16_t')
splice('    tape.emplace_back','    auto check_full')
splice('        recording=true;', '        for(auto t:plans[seq])\n            batch(65536,t.dwell,t.phase,t.age,t.span,16,t.density,t.aligned);\n    }','        tick=0;\n')
s=s.replace('71435612','275253000+panel_id').replace('94186200+seq','425253000+1024*panel_id+seq')
s=s.replace('count==1937','count==22018').replace('        rng.seed(', '        assert(!dense.empty() && !cold.empty());\n        rng.seed(')
s=s.replace('    save();check_full();\n    for(int r:mixed)', '    assert(base+mixed.size()<65536);\n    save();check_full();\n    for(int r:mixed)')
Path("w0.cpp").write_text(s)
