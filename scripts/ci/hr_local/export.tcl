set top $::env(TOP)
open_project p_$top
open_solution sol
export_design -format xo -rtl verilog -output $top.xo
exit
