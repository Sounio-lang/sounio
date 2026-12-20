    struct Extra { int real,shuffled,index; };
    vector<vector<Extra>> aux(192,vector<Extra>(1024,{-1,-1,-1}));
    ifstream af("aux"+to_string(panel));
    int si,ti;
    Extra ex;
    while(af>>si>>ti>>ex.real>>ex.shuffled>>ex.index)aux.at(si).at(ti)=ex;
    assert(af.eof());
    int current=-1;
    CUdeviceptr decisions;
    unsigned codes[2][3]={{0,0,0},{0,232,0}};
    CHECK(cuMemAlloc(&decisions,sizeof codes));
    CHECK(cuMemcpyHtoD(decisions,codes,sizeof codes));
    CUevent mark[6];
    for(auto &e:mark)CHECK(cuEventCreate(&e,0));
    auto now=[](){return (long long)chrono::duration_cast<chrono::microseconds>(
        chrono::system_clock::now().time_since_epoch()).count();};
    auto us=[&](CUevent start,CUevent stop){
        float elapsed; CHECK(cuEventElapsedTime(&elapsed,start,stop));return elapsed*1000.;
    };
