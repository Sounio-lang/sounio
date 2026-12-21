# Run after run.sh in the experiment directory. No shell, routing or bitstream.
set_param general.maxThreads 2
foreach variant {packed_bram packed_uram dense_bram dense_uram} {
    read_verilog [glob prj_$variant/solution1/syn/verilog/*.v]
    synth_design -top records -part xcu250-figd2104-2L-e -mode out_of_context
    report_utilization -file ${variant}_util.rpt
    report_utilization -hierarchical -file ${variant}_hier.rpt
    set f [open ${variant}.counts w]
    foreach prim {RAMB18E2 RAMB36E2 URAM288 DSP48E2} {
        puts $f "$prim [llength [get_cells -quiet -hier -filter "REF_NAME == $prim"]]"
    }
    close $f
    close_project
}
exit
