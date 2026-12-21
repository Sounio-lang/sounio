        if(!control){
            auto &prior=tape[tick];
            if(prior[5][0] || prior[5][1]!=232 || prior[2][1]){
                tick++;
                return;
            }
        }
