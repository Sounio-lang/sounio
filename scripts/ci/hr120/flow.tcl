set variant recover_frame
open_project prj_$variant
set_top recover_frame
add_files recover_frame.cpp
add_files -tb tb.cpp
open_solution solution1 -flow_target vitis
set_part {xcu250-figd2104-2L-e}
create_clock -period 4.0 -name default
csim_design
csynth_design
cosim_design -rtl verilog
close_project
exit
