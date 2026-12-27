set dim $::env(DIM)
set top $::env(TOP)
# In 2025.1 the cosim wrapper collapses a double underscore in the
# top name, while csynth preserves it. Use the same token for both.
set flags "-std=gnu++14 -ffp-contract=off"
if {[regsub {__rev_inv$} $top {_rev_inv} name]} {
    append flags " -D${top}=${name}"
    set top $name
}
open_project -reset $top
set_top $top
add_files k$dim.cpp -cflags $flags
add_files -tb test.cpp -cflags "$flags -DDIM=$dim"
open_solution -reset solution -flow_target vitis
set_part {xcu250-figd2104-2L-e}
create_clock -period 4
set_directive_interface -mode m_axi -depth $dim -offset slave -bundle gmem $top s
csim_design
csynth_design
cosim_design -rtl verilog -tool xsim
exit
