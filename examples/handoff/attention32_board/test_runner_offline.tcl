# Exercise the generated OpenOCD script with Tcl memory stubs; never opens USB.
# Usage: tclsh test_runner_offline.tcl generated-script.tcl pass|corrupt|timeout
if {[llength $argv] != 2} { error "expected generated script and scenario" }
lassign $argv generated scenario
if {$scenario ni {pass corrupt timeout}} { error "unknown scenario $scenario" }
array set mem {}
set original_vmem {}
set original_imem {}
for {set i 0} {$i < 1794} {incr i} {
  set address [expr {0x20000ffc + 4*$i}]
  set value [format %08x [expr {0x12345678 ^ $i}]]
  set mem($address) $value
  lappend original_vmem $value
}
for {set i 0} {$i < 111} {incr i} {
  set address [expr {0x00020000 + 4*$i}]
  set value [format %08x [expr {0x87654321 ^ $i}]]
  set mem($address) $value
  lappend original_imem $value
}
set mem([expr {0x00040008}]) 00000001
set mem([expr {0x00040018}]) 00000000
set resumed 0
set shutdown_called 0
set launched 0
set messages {}
proc init {} {}
proc halt {} {}
proc resume {} {
  incr ::resumed
  return ""
}
proc reg {name} {
  if {$name ne "misa"} { error "unexpected register $name" }
  return "misa 0x800000000034112d"
}
proc echo {message} {
  lappend ::messages $message
  return ""
}
proc shutdown {} { set ::shutdown_called 1 }
proc mdw {address count} {
  if {$count != 1} { error "unexpected mdw count" }
  set address [expr {$address}]
  if {![info exists ::mem($address)]} { error "unexpected mdw address [format 0x%08x $address]" }
  return [format "0x%08x: %s" $address $::mem($address)]
}
proc mww {address value} {
  set address [expr {$address}]
  if {!$::launched && ($address == 0x20000ffc || $address == 0x20002c00)} {
    error "runner attempted to stage a board guard word"
  }
  set ::mem($address) [format %08x [expr {$value}]]
  if {$address == 0x00040018 && $value == 1} {
    set ::launched 1
    if {$::scenario eq "timeout"} {
      set ::mem([expr {0x00040008}]) 00000001
      return
    }
    for {set i 0} {$i < 1792} {incr i} {
      set ::mem([expr {0x20001000 + 4*$i}]) [lindex $::expected_payload_words $i]
    }
    if {$::scenario eq "corrupt"} { set ::mem([expr {0x20001c00}]) ffffffff }
    set ::mem([expr {0x00040008}]) 00000005
    set ::mem([expr {0x00040018}]) 00000000
    set ::mem([expr {0x00040010}]) 00000db6
    set ::mem([expr {0x00040014}]) 00000405
    set ::mem([expr {0x00040004}]) 00000405
  }
}
source $generated
if {!$shutdown_called || $resumed != 1} { error "shutdown or host resume did not occur" }
for {set i 0} {$i < 1794} {incr i} {
  set address [expr {0x20000ffc + 4*$i}]
  if {$mem($address) ne [lindex $original_vmem $i]} { error "VMEM restore differs at $i" }
}
for {set i 0} {$i < 111} {incr i} {
  set address [expr {0x00020000 + 4*$i}]
  if {$mem($address) ne [lindex $original_imem $i]} { error "IMEM restore differs at $i" }
}
set result [lindex [lsearch -all -inline $messages "RUN_RESULT=*"] end]
if {$scenario eq "pass" && ![string match "RUN_RESULT=PASS*" $result]} {
  error "expected pass, got $result"
}
if {$scenario ne "pass" && ![string match "RUN_RESULT=FAIL*" $result]} {
  error "expected failure, got $result"
}
puts "OFFLINE_RUNNER_TEST=$scenario RESTORE=PASS RESULT=$result"
