set top $::env(TOP)
open_project -reset p_$top
set_top $top
add_files $top.cpp -cflags "-std=gnu++14 -ffp-contract=off"
open_solution -reset sol -flow_target vitis
set_part xcu250-figd2104-2L-e
create_clock -period 5
csynth_design
exit
