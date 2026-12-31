set kname clk_kernel_00_unbuffered_net
set kclock [get_clocks $kname]
set src [get_property SOURCE_PINS $kclock]
puts "HR_LOCAL incoming period [get_property PERIOD $kclock] source $src"
if {[llength $src] != 1} {error "unexpected kernel clock source"}
set pin [get_pins -quiet $src]
if {[llength $pin] == 0} {set pin [get_ports $src]}
if {[llength $pin] != 1} {error "missing source"}
create_clock -name $kname -period 6.666 -waveform {0 2} $pin
puts "HR_LOCAL enforced period [get_property PERIOD [get_clocks $kname]]"
