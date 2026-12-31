set top $::env(TOP)
set dim [string range $top 2 3]
set inv [expr {[string match "*_inv" $top] ? 1 : 0}]
open_project p_$top
set_top $top
add_files -tb v$dim.txt
add_files -tb tb.cpp -cflags "-std=gnu++14 -DTOP=$top -DDIM=$dim -DINV=$inv"
open_solution sol
csim_design
cosim_design -rtl verilog -tool xsim
exit
