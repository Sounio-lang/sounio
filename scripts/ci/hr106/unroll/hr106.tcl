foreach top {hr9} {
    open_project prj_hr106_$top
    set_top $top
    add_files hr9.cpp
    add_files -tb ${top}_tb.cpp
    open_solution solution1 -flow_target vitis
    set_part {xcu250-figd2104-2L-e}
    create_clock -period 4.0 -name default
    csim_design
    set_directive_inline "sio_step"
    config_compile -pipeline_loops 0
    config_unroll -tripcount_threshold 33
    csynth_design
    close_project
}
exit
