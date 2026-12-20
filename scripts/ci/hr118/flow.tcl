set variant $::env(VARIANT)
open_project prj_$variant
set_top records
add_files ${variant}.cpp
add_files -tb tb.cpp
open_solution solution1 -flow_target vitis
set_part {xcu250-figd2104-2L-e}
create_clock -period 4.0 -name default
csim_design
csynth_design
cosim_design -rtl verilog
close_project
exit
