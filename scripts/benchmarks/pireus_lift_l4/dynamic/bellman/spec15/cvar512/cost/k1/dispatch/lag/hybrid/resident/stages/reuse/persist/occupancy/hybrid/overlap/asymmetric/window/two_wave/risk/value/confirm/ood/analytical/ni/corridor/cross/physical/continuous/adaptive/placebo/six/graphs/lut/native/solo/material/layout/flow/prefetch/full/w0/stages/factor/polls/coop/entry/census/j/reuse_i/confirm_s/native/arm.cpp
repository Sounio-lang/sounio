#include "arm.hpp"
i64 gp2_load_startd(CudaExec* g, string path) {
    auto addr = (i64)dlsym(g->cuda,pb_cstr("cuModuleLoad"));
    if (addr == 0) { return 0; }
    auto load = (int(*)(i64,i64))(addr);
    auto tmp = heap_alloc(8);
    if (load(tmp,(i64)pb_cstr(path)) != 0) { return 0; }
    return ce_function(g,read_i64(tmp,0),"dyn");
}
i64 gp2_startd(CudaExec* g, i64 steps, bool force_i, bool allow_fallback) {
    if (steps != 16 && steps != 250) { return 0; }
    if (!force_i) {
        auto s = ((steps == 16)?(gp2_load_startd(g,"Final16.cubin")):(gp2_load_startd(g,"Final250.cubin")));
        if (s != 0 || !allow_fallback) { return s; }
    }
    if (steps == 16) { return gp2_load_startd(g,"Initial16.cubin"); } else { return gp2_load_startd(g,"Initial250.cubin"); }
}
i64 stamp(i64 ts) {
    if (syscall(113,1,ts,0,0,0,0) != 0) { return 0; }
    return read_i64(ts,0)*1000000000 + read_i64(ts,1);
}
bool input_bytes(i64 addr, i64 size) {
    i64 pos = 0;
    while (pos < size) {
        auto got = syscall(63,0,addr+pos,size-pos,0,0,0);
        if (got <= 0) { return false; }
        pos = pos+got;
    }
    return true;
}
i64 driver(CudaExec* g, string name) {
    return (i64)dlsym(g->cuda,pb_cstr(name));
}
i64 module_fn(CudaExec* g, string path, string entry) {
    auto load = (int(*)(i64,i64))(driver(g,"cuModuleLoad"));
    auto tmp = heap_alloc(8);
    if (load(tmp,(i64)pb_cstr(path)) != 0) { return 0; }
    return ce_function(g,read_i64(tmp,0),entry);
}
void bind_arg(i64 buf, i64 idx, i64 value) {
    write_i64(buf,idx,ce_arg(value));
}
void set_arg(i64 buf, i64 idx, i64 value) {
    write_i64(read_i64(buf,idx),0,value);
}
void bind_api(CudaExec* g, i64 p) {
    write_i64(p,0,driver(g,"cuMemsetD32Async"));
    write_i64(p,1,driver(g,"cuMemcpyDtoDAsync_v2"));
    write_i64(p,2,driver(g,"cuEventRecord"));
    write_i64(p,3,driver(g,"cuStreamWaitEvent"));
    write_i64(p,4,driver(g,"cuLaunchKernel"));
    write_i64(p,5,driver(g,"cuStreamBeginCapture_v2"));
    write_i64(p,6,driver(g,"cuStreamEndCapture"));
    write_i64(p,7,driver(g,"cuGraphGetNodes"));
    write_i64(p,8,driver(g,"cuGraphNodeGetType"));
    write_i64(p,9,driver(g,"cuGraphKernelNodeGetParams_v2"));
    write_i64(p,10,driver(g,"cuGraphKernelNodeSetAttribute"));
    write_i64(p,11,driver(g,"cuGraphKernelNodeGetAttribute"));
    write_i64(p,12,driver(g,"cuGraphInstantiateWithFlags"));
    write_i64(p,13,driver(g,"cuGraphDestroy"));
    write_i64(p,102,driver(g,"cuGraphLaunch"));
    write_i64(p,103,driver(g,"cuGraphUpload"));
}
i64 gp2_enqueue(i64 p) {
    auto clear = (int(*)(i64,i64,i64,i64))(read_i64(p,0));
    auto copy = (int(*)(i64,i64,i64,i64))(read_i64(p,1));
    auto mark = (int(*)(i64,i64))(read_i64(p,2));
    auto wait_event = (int(*)(i64,i64,i64))(read_i64(p,3));
    auto launch = (int(*)(i64,i64,i64,i64,i64,i64,i64,i64,i64,i64,i64))(read_i64(p,4));
    auto work = read_i64(p,15);
    auto probe = read_i64(p,16);
    auto rec = read_i64(p,19);
    auto bq = read_i64(p,22);
    auto grid = read_i64(p,24)/32;
    auto dargs = read_i64(p,32);
    if (copy(rec+8,rec,4,work) != 0) { return 107; }
    if (clear(rec+12,0,13,work) != 0) { return 101; }
    if (clear(read_i64(p,20),0,4,work) != 0) { return 102; }
    if (mark(read_i64(p,17),work) != 0) { return 103; }
    if (wait_event(probe,read_i64(p,17),0) != 0) { return 104; }
    if (launch(read_i64(p,25),1,1,1,128,1,1,0,probe,read_i64(p,30),0) != 0) { return 105; }
    if (mark(read_i64(p,18),probe) != 0) { return 106; }
    if (clear(bq,0,1,work) != 0) { return 108; }
    if (clear(read_i64(p,23),0,1,work) != 0) { return 109; }
    if (launch(read_i64(p,26),464,1,1,64,1,1,0,work,read_i64(p,31),0) != 0) { return 110; }
    if (read_i64(p,33) != 0) {
        if (copy(rec+40,bq,4,work) != 0) { return 111; }
    }
    if (launch(read_i64(p,27),grid,1,1,32,1,1,0,work,dargs,0) != 0) { return 112; }
    if (wait_event(work,read_i64(p,18),0) != 0) { return 113; }
    if (launch(read_i64(p,26),464,1,1,64,1,1,0,work,read_i64(p,104),0) != 0) { return 116; }
    if (launch(read_i64(p,28),grid,1,1,32,1,1,0,work,dargs,0) != 0) { return 114; }
    if (launch(read_i64(p,29),grid,1,1,32,1,1,0,work,dargs,0) != 0) { return 115; }
    return 0;
}
i64 gp2_priorities(i64 p, i64 plan) {
    auto nodes = (int(*)(i64,i64,i64))(read_i64(p,7));
    auto kind = (int(*)(i64,i64))(read_i64(p,8));
    auto params = (int(*)(i64,i64))(read_i64(p,9));
    auto set_attr = (int(*)(i64,i64,i64))(read_i64(p,10));
    auto get_attr = (int(*)(i64,i64,i64))(read_i64(p,11));
    auto base = p;
    if (nodes(plan,0,base+288) != 0) { return 201; }
    if (read_i64(p,36) > 32) { return 202; }
    if (nodes(plan,base+304,base+288) != 0) { return 203; }
    auto i = 0;
    auto kernels = 0;
    auto probes = 0;
    while (i < read_i64(p,36)) {
        auto node = read_i64(p,38+i);
        if (kind(node,base+296) != 0) { return 204; }
        if (read_i64(p,37) == 0) {
            if (params(node,base+560) != 0) { return 205; }
            kernels = kernels+1;
            i64 priority = 0;
            if (read_i64(p,70) == read_i64(p,25)) {
                probes = probes+1;
                priority = 4294967294;
            }
            write_i64(p,86,priority);
            if (set_attr(node,8,base+688) != 0) { return 206; }
            if (get_attr(node,8,base+752) != 0) { return 207; }
            if ((read_i64(p,94) & 4294967295) != priority) { return 208; }
        }
        i = i+1;
    }
    if (kernels != 6 || probes != 1) { return 209; }
    return 0;
}
i64 gp2_dispatch(i64 p, i64 phase) {
    if (read_i64(p,24) != 65536) { return 300; }
    auto work = read_i64(p,15);
    if (phase == 1) {
        auto handle = read_i64(p,34);
        if (handle == 0) { return gp2_enqueue(p); }
        auto replay = (int(*)(i64,i64))(read_i64(p,102));
        return replay(handle,work);
    }
    if (phase != 0 || read_i64(p,34) != 0) { return 301; }
    auto i = 0;
    while (i < 14) {
        if (read_i64(p,i) == 0) {
            if (i < 5) { return 302; }
            return 0;
        }
        i = i+1;
    }
    if (read_i64(p,102) == 0 || read_i64(p,103) == 0) { return 0; }
    auto begin = (int(*)(i64,i64))(read_i64(p,5));
    auto finish = (int(*)(i64,i64))(read_i64(p,6));
    auto instantiate = (int(*)(i64,i64,i64))(read_i64(p,12));
    auto destroy = (int(*)(i64))(read_i64(p,13));
    auto upload = (int(*)(i64,i64))(read_i64(p,103));
    auto base = p;
    if (begin(work,1) != 0) { return 303; }
    auto status = gp2_enqueue(p);
    if (finish(work,base+280) != 0) { return 304; }
    auto plan = read_i64(p,35);
    auto result = status;
    if (result == 0) { result = gp2_priorities(p,plan); }
    if (result == 0) {
        if (instantiate(base+272,plan,8) != 0) { result = 305; }
    }
    if (destroy(plan) != 0) { return 306; }
    if (result != 0) { return result; }
    if (upload(read_i64(p,34),work) != 0) { return 307; }
    return 0;
}
bool workers(CudaExec* g, i64 p, i64 steps) {
    write_i64(p,25,module_fn(g,"IndirectNativePublish.cubin","dyn"));
    if (steps == 16) {
        write_i64(p,26,module_fn(g,"Fast16.cubin","dyn"));
        write_i64(p,27,gp2_startd(g,steps,false,true));
        write_i64(p,28,module_fn(g,"IndirectRetryD16.cubin","dyn"));
        write_i64(p,29,module_fn(g,"IndirectFinishD16.cubin","dyn"));
    } else {
        write_i64(p,26,module_fn(g,"Fast250.cubin","dyn"));
        write_i64(p,27,gp2_startd(g,steps,false,true));
        write_i64(p,28,module_fn(g,"IndirectRetryD250.cubin","dyn"));
        write_i64(p,29,module_fn(g,"IndirectFinishD250.cubin","dyn"));
    }
    auto i = 19;
    while (i < 30) {
        if (i != 21 && read_i64(p,i) == 0) { return false; }
        i = i+1;
    }
    return true;
}
i64 word32(i64 ptr, i64 n) {
    return (read_i64(ptr,n/2) >> (32*(n%2))) & 4294967295;
}
i64 mirror_arm(i64 layout, i64 graph) {
    if (layout >= 2) { return layout-2; }
    if (graph == 1 || graph == 2) { return 1-layout; }
    return layout;
}
i64 order4(i64 slot) {
    if (slot < 2) { return slot; }
    return 5-slot;
}
i32 main() {
    auto ts = heap_alloc(16);
    auto begin = stamp(ts);
    auto g = ce_open();
    if (!g.ok) { return 1; }
    auto q = ce_queue(&g);
    auto t = ce_prepare_timed(&g);
    if (!q.ok || !t.ok) { return 2; }
    auto p = heap_alloc(840);
    auto i = 0;
    while (i < 105) { write_i64(p,i,0); i = i+1; }
    bind_api(&g,p);
    write_i64(p,15,ce_queue_stream(&q));
    auto create_stream = (int(*)(i64,i64,i64))(driver(&g,"cuStreamCreateWithPriority"));
    auto event = (int(*)(i64,i64))(driver(&g,"cuEventCreate"));
    if (create_stream(p+128,1,0-2) != 0) { return 3; }
    if (event(p+136,2) != 0 || event(p+144,2) != 0) { return 4; }
    auto cpu = syscall(222,0L,160000000L,3L,34L,-1L,0L);
    auto groups = heap_alloc(22018*56);
    if (cpu <= 0 || !input_bytes(cpu,8)) { return 5; }
    auto size = read_i64(cpu,0);
    if (size <= 0 || size > 160000000) { return 6; }
    auto bank = ce_alloc(&g,size);
    auto ids = ce_alloc(&g,318*131072);
    if (bank == 0 || ids == 0 || !input_bytes(groups,22018*56)) { return 7; }
    if (!input_bytes(cpu,size) || ce_h2d(&g,bank,cpu,size) != 0) { return 8; }
    auto maps = syscall(222,0L,22018L*131072,3L,34L,-1L,0L);
    if (maps <= 0 || !input_bytes(maps,22018L*131072)) { return 9; }
    write_i64(cpu,0,0);
    if (!input_bytes(cpu,1)) { return 64; }
    auto cohort = read_i64(cpu,0)-48;
    if (cohort < 0 || cohort > 4) { return 65; }
    print("cohort ");print_int(cohort);println("");
    auto n = 65536;
    if (n%32 != 0) { return 67; }
    auto snap = ce_alloc(&g,n*136);
    auto state = ce_alloc(&g,n*136);
    auto data = ce_alloc(&g,n*504);
    auto out = ce_alloc(&g,n*2496);
    auto err = ce_alloc(&g,8);
    auto panel = module_fn(&g,"panel.cubin","panel");
    if (snap == 0 || state == 0 || data == 0 || out == 0 || err == 0 || panel == 0) { return 11; }
    write_i64(p,19,ce_alloc(&g,16384));
    write_i64(p,20,ce_alloc(&g,16));
    write_i64(p,22,ce_alloc(&g,4100));
    write_i64(p,23,ce_alloc(&g,(n+1)*4));
    write_i64(p,24,n);
    auto pack = heap_alloc(72);
    bind_arg(pack,0,bank); bind_arg(pack,1,ids); bind_arg(pack,2,snap);
    bind_arg(pack,3,state); bind_arg(pack,4,data); bind_arg(pack,5,out);
    bind_arg(pack,6,err); bind_arg(pack,7,250); bind_arg(pack,8,0);
    auto pubargs = heap_alloc(96);
    auto bargs = heap_alloc(96);
    auto dargs = heap_alloc(88);
    write_i64(p,30,pubargs); write_i64(p,31,bargs); write_i64(p,32,dargs);
    i = 30;
    while (i <= 32) {
        auto args = read_i64(p,i);
        bind_arg(args,0,state); bind_arg(args,1,out); bind_arg(args,2,data);
        bind_arg(args,3,250); bind_arg(args,4,n); bind_arg(args,5,5124);
        bind_arg(args,6,read_i64(p,23)); bind_arg(args,7,read_i64(p,19));
        bind_arg(args,8,snap);
        i = i+1;
    }
    auto scratch = ce_alloc(&g,n*640);
    if (scratch == 0) { return 14; }
    set_arg(pubargs,1,scratch);
    set_arg(pubargs,0,snap); set_arg(pubargs,6,read_i64(p,20)); set_arg(pubargs,8,0-1);
    set_arg(bargs,6,read_i64(p,22)); set_arg(bargs,8,1);
    bind_arg(bargs,9,1); bind_arg(bargs,10,snap);
    auto release = (int(*)(i64))(driver(&g,"cuGraphExecDestroy"));
    auto work = ce_queue_stream(&q);
    auto mark = (int(*)(i64,i64))(read_i64(p,2));
    auto copy = (int(*)(i64,i64,i64,i64))(read_i64(p,1));
    auto mapbuf = ce_alloc(&g,131072);
    if (mapbuf == 0) { return 14; }
    auto occ = (int(*)(i64,i64,i64,i64))(driver(&g,"cuOccupancyMaxActiveBlocksPerMultiprocessor"));
    auto attr = (int(*)(i64,i64,i64))(driver(&g,"cuFuncGetAttribute"));
    bind_arg(pubargs,9,bank); bind_arg(pubargs,10,mapbuf);
    set_arg(bargs,10,bank); bind_arg(bargs,11,mapbuf);
    bind_arg(dargs,9,bank); bind_arg(dargs,10,mapbuf);
    auto retry_args = heap_alloc(96);
    i = 0;
    while (i < 12) {
        write_i64(retry_args,i,read_i64(bargs,i));
        i = i+1;
    }
    bind_arg(retry_args,7,read_i64(p,19)+28);
    write_i64(p,104,retry_args);
    auto handles = heap_alloc(64);
    auto raw_elapsed = driver(&g,"cuEventElapsedTime");
    if (raw_elapsed == 0) { return 61; }
    auto elapsed_fn = (int(*)(i64,i64,i64))(raw_elapsed);
    auto cell = heap_alloc(8);
    write_i64(cell,0,0);
    auto ev = heap_alloc(8*1276);
    i = 0;
    while (i < 1276) {
        if (event(ev+i*8,0) != 0) { return 15; }
        i = i+1;
    }
    if (!ce_queue_fill(&q,err,0,8)) { return 16; }
    print("init_ns ");print_int(stamp(ts)-begin);println("");
    auto mode = 0;
    while (mode < 5) {
        auto steps = ((mode < 3)?(250):(16));
        auto audit = ((mode < 4)?(1):(0));
        set_arg(pack,7,steps);
        set_arg(pubargs,3,steps);set_arg(bargs,3,steps);set_arg(dargs,3,steps);
        set_arg(pubargs,8,((mode < 3)?(mode-1):(0-1)));
        set_arg(bargs,9,audit);
        write_i64(p,33,audit);
        auto arms = 4;
        if (!workers(&g,p,steps)) { return 17; }
        auto fast = read_i64(p,26);
        auto pathInitial = gp2_startd(&g,steps,true,false);
        if (pathInitial == 0) { return 66; }
        auto pathFinal = gp2_startd(&g,steps,false,false);
        if (pathFinal == 0) { return 66; }
        auto first = ((mode < 3)?(0):(2));
        auto end = ((mode < 3)?(2):(22018));
        while (first < end) {
            auto seq = read_i64(groups,first*7);
            auto last = first+1;
            if (mode >= 3) {
                while (last < end) {
                    if (read_i64(groups,last*7) != seq) { break; }
                    last = last+1;
                }
            }
            if (last-first > 318) { return 20; }
            if (ce_h2d(&g,ids,(maps+first*131072L),(last-first)*131072) != 0) { return 10; }
            auto layouts = ((mode == 4)?(4):(1));
            auto block = 0;
            while (block < layouts) {
                auto layout = ((mode < 4)?(0):((seq+cohort+order4(block))%4));
                auto flavor = 0;
                while (flavor < arms) {
                    auto variant = mirror_arm(layout,flavor);
                    write_i64(p,26,fast);
                    write_i64(p,27,((variant == 0)?(pathInitial):(pathFinal)));
                    if (mode == 4 && first == 2) {
                        auto func = read_i64(p,26);
                        if (occ(cpu,func,64,0) != 0 || attr(cpu+8,4,func) != 0) { return 53; }
                        auto blocks = word32(cpu,0);
                        auto regs = word32(cpu,2);
                        print("resources ");print_int(flavor);print(" ");print_int(blocks);print(" ");print_int(regs);println("");
                        if (blocks < 8 || regs > 128) { return 54; }
                    }
                    i = 34;
                    while (i < 102) { write_i64(p,i,0); i = i+1; }
                    auto rc = gp2_dispatch(p,0);
                    if (rc != 0 || read_i64(p,34) == 0) { print("prepare ");print_int(rc);return 18; }
                    write_i64(handles,flavor,read_i64(p,34));
                    flavor = flavor+1;
                }
                if (!ce_queue_wait(&q)) { return 19; }
                auto rep = ((mode < 4)?(0):(0-1));
                auto rounds = ((mode < 4)?(1):(2));
                while (rep < rounds) {
                    auto slot = 0;
                    while (slot < arms) {
                        auto graph = ((mode == 4 && (seq/4+cohort+rep+2)%2 == 1)?(3-slot):(slot));
                        auto arm = mirror_arm(layout,graph);
                        auto profile = mode == 4 && rep == 0;
                        auto wall = stamp(ts);
                        if (!ce_queue_start(&t,&q)) { return 21; }
                        if (!ce_queue_fill(&q,read_i64(p,19),0,4)) { return 56; }
                        auto batch = first;
                        while (batch < last) {
                            auto index = batch-first;
                            auto idptr = ids+index*131072;
                            auto pos = 4+4*index;
                            set_arg(pack,1,idptr);
                            if (profile && mark(read_i64(ev,pos),work) != 0) { return 25; }
                            if (copy(mapbuf,idptr,131072,work) != 0) { return 28; }
                            if (profile && mark(read_i64(ev,pos+1),work) != 0) { return 29; }
                            if (audit == 1) {
                                if (!ce_queue_fill(&q,out,165,n*(((steps == 16)?(640):(2496))))) { return 32; }
                            }
                            if (profile && mark(read_i64(ev,pos+2),work) != 0) { return 33; }
                            write_i64(p,34,read_i64(handles,graph));
                            if (gp2_dispatch(p,1) != 0) { return 34; }
                            if (profile && mark(read_i64(ev,pos+3),work) != 0) { return 35; }
                            if (audit == 1 || rep < 0) {
                                set_arg(pack,8,1);
                                if (!ce_enqueue(&t,&q,panel,256,256,pack)) { return 36; }
                            }
                            if (audit == 1) {
                                if (!ce_queue_wait(&q)) { return 38; }
                                if (ce_d2h(&g,cpu,err,8) != 0) { return 39; }
                                if (read_i64(cpu,0) != 0) {
                                    print("diff ");print_int(batch);print(" ");print_int(arm);print(" ");print_int(read_i64(cpu,0));println("");
                                    return 40;
                                }
                                auto header = groups+batch*56;
                                auto route = ((mode == 1 || mode == 2)?(mode-1):(read_i64(header,2)));
                                if (ce_d2h(&g,cpu,read_i64(p,19),48) != 0) { return 41; }
                                if (word32(cpu,0) != route || word32(cpu,8) != route+1) { return 42; }
                                auto prior = 0;
                                if (batch > first) { prior = read_i64(header-56,2); }
                                if (word32(cpu,2) != prior || word32(cpu,3) != 0 || word32(cpu,4) != 0) { return 57; }
                                auto retry_code = ((route == prior)?(2):(route));
                                if (word32(cpu,9) != retry_code) { return 58; }
                                if (ce_d2h(&g,cpu,read_i64(p,20),16) != 0) { return 43; }
                                i = 0;
                                while (i < 4) {
                                    if (word32(cpu,i) != read_i64(header,3+i)) { return 44; }
                                    i = i+1;
                                }
                            }
                            batch = batch+1;
                        }
                        i64 device = (ce_queue_stop_ms(&t,&q)*1000000.0);
                        auto elapsed = stamp(ts)-wall;
                        if (device <= 0 || elapsed <= 0) { return 45; }
                        if (mode == 4) {
                            set_arg(pack,8,1);
                            if (!ce_enqueue(&t,&q,panel,256,256,pack)) { return 46; }
                            if (!ce_queue_wait(&q)) { return 47; }
                            if (ce_d2h(&g,cpu,err,8) != 0 || read_i64(cpu,0) != 0) { return 48; }
                            if (rep >= 0) {
                                print("time ");print_int(seq);print(" ");print_int(last-first);
                                print(" ");print_int(rep);print(" ");print_int(arm);
                                print(" ");print_int(layout);print(" ");print_int(graph);
                                print(" ");print_int(device);print(" ");print_int(elapsed);println("");
                            }
                            if (profile) {
                                i = 0;
                                while (i < last-first) {
                                    auto pos = 4+i*4;
                                    print("stage ");print_int(rep);print(" ");print_int(first+i);print(" ");print_int(arm);
                                    auto j = 0;
                                    while (j < 4) {
                                        if (elapsed_fn(cell,read_i64(ev,4),read_i64(ev,pos+j)) != 0) { return 63; }
                                        i64 ns = (f32_bits_to_f64(read_i64(cell,0) & 4294967295)*1000000.0);
                                        print(" ");print_int(ns);
                                        j = j+1;
                                    }
                                    println("");
                                    i = i+1;
                                }
                            }
                        }
                        slot = slot+1;
                    }
                    rep = rep+1;
                }
                i = 0;
                while (i < arms) {
                    if (release(read_i64(handles,i)) != 0) { return 49; }
                    i = i+1;
                }
                block = block+1;
            }
            first = last;
        }
        print("verified ");print_int(mode);println("");
        mode = mode+1;
    }
    println("PASS");
    return 0;
}
