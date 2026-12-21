foreach top {hr9} {
    open_project prj_hr106_$top
    set_top $top
    add_files hr9.cpp
    add_files -tb ${top}_tb.cpp
    open_solution solution1 -flow_target vitis
    set_part {xcu250-figd2104-2L-e}
    create_clock -period 4.0 -name default
    csim_design
    csynth_design
    cosim_design -rtl verilog
    close_project
}
exit
