set target [file dirname [file normalize [info script]]]
set clk [get_clocks clk_kernel_00_unbuffered_net]
puts "HR_LOCAL routed period [get_property PERIOD $clk]"
report_clocks -file $target/clocks.rpt
report_timing_summary -file $target/summary.rpt
report_timing -from $clk -to $clk -max_paths 30 -file $target/kernel.rpt
report_timing -from $clk -to $clk -delay_type min -max_paths 10 -file $target/hold.rpt
report_utilization -hierarchical -file $target/util.rpt
