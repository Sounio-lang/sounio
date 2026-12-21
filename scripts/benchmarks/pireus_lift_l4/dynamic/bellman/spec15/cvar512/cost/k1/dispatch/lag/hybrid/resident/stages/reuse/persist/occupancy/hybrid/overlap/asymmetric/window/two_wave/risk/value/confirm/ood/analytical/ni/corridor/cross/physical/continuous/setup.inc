    CUfunction gatedWave[2][2];
    for(int k=0;k<2;k++)for(int c=0;c<2;c++){
        string name=string(k?"Flow":"Resident")+to_string(c?250:16);
        gatedWave[k][c]=load(name);
        inspect(gatedWave[k][c],name,64);
    }
    int current=-1;
    CUdeviceptr decisions;
    unsigned codes[2][3]={{0,0,0},{0,232,0}};
    CHECK(cuMemAlloc(&decisions,sizeof codes));
    CHECK(cuMemcpyHtoD(decisions,codes,sizeof codes));
