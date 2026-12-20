        if(!control){
            auto ex=aux[current][tick];
            auto &prior=tape[tick];
            bool target=!fields[0] && !prior[5][0] && prior[5][1]==232 && prior[2][1]==0;
            assert(target==(ex.index>=0));
            if(!target){tick++;return;}
            assert(ex.real==prior[3][1] && ex.real==prior[4][1]);
        }
