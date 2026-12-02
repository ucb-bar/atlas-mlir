# Atlas-MLIR scalar store/load roundtrip. No DRAM or DMA.
proc read32 {address} {
  set line [mdw $address 1]
  if {![regexp {:[[:space:]]*([0-9a-fA-F]+)} $line whole hex]} {
    error "could not parse mdw at $address: $line"
  }
  if {[scan $hex %x value] != 1} { error "bad word: $hex" }
  return $value
}
proc check32 {label actual expected} {
  if {$actual != $expected} {
    error "$label mismatch: got [format 0x%08x $actual], expected [format 0x%08x $expected]"
  }
  echo "$label=[format 0x%08x $actual]"
}

set host_may_be_halted 0
set atlas_may_be_running 0
set originals_valid 0
set vmem_may_be_modified 0
set original_words {}
set result [catch {
  init
  set host_may_be_halted 1
  halt
  set misa_line [reg misa]
  if {![string match *0x800000000034112d* $misa_line]} {
    error "unexpected host MISA: $misa_line"
  }
  mww 0x00040018 0
  check32 EXEC_STOP [read32 0x00040018] 0
  set before_status [read32 0x00040008]
  if {$before_status != 1 && $before_status != 5} {
    error "unexpected prior Atlas halt status [format 0x%08x $before_status]"
  }
  echo "STATUS_BEFORE=[format 0x%08x $before_status]"
  mww 0x00040010 0
  mww 0x00040014 0
  mww 0x00040004 0
  check32 DBG0_CLEARED [read32 0x00040010] 0
  check32 DBG1_CLEARED [read32 0x00040014] 0
  check32 INSTRET_CLEARED [read32 0x00040004] 0

  # Save the entire 32-byte line so cleanup can restore any altered word.
  for {set i 0} {$i < 8} {incr i} {
    set addr [expr {0x20000000 + 4*$i}]
    lappend original_words [read32 $addr]
  }
  set originals_valid 1
  echo "VMEM_ORIGINAL0=[format 0x%08x [lindex $original_words 0]]"
  set vmem_may_be_modified 1
  mww 0x20000000 0
  check32 VMEM_CLEARED [read32 0x20000000] 0

  # Atlas-MLIR image: x1=0x123; SW x1,0(x0); DELAY 8;
  # LW x2,0(x0); DELAY 8; DBG1=x2; ECALL.
  set words {0x12300093 0x00102023 0x00801067 0x00002103 0x00801067 0xc1111073 0x00000073}
  for {set i 0} {$i < 7} {incr i} {
    set addr [expr {0x00020000 + 4*$i}]
    mww $addr [lindex $words $i]
    check32 "IMEM_WORD$i" [read32 $addr] [lindex $words $i]
  }

  set atlas_may_be_running 1
  mww 0x00040018 1
  set finished 0
  for {set attempt 0} {$attempt < 10} {incr attempt} {
    set status [read32 0x00040008]
    if {$status == 5} { set finished 1; break }
    if {($status & 1) && $status != 1} {
      error "unexpected Atlas halt status [format 0x%08x $status]"
    }
  }
  if {!$finished} { error "scalar VMEM program did not ECALL within 10 status reads" }
  check32 STATUS_ECALL $status 5
  check32 EXEC_AFTER_ECALL [read32 0x00040018] 0
  check32 DBG0_AFTER [read32 0x00040010] 0
  check32 DBG1_AFTER [read32 0x00040014] 0x123
  check32 VMEM_WORD0_AFTER [read32 0x20000000] 0x123
  set retired [read32 0x00040004]
  if {$retired < 1} { error "no Atlas instructions retired" }
  echo "INSTRET_AFTER=[format 0x%08x $retired]"
  for {set i 1} {$i < 8} {incr i} {
    set addr [expr {0x20000000 + 4*$i}]
    check32 "VMEM_GUARD$i" [read32 $addr] [lindex $original_words $i]
  }
  mww 0x00040018 0
  check32 EXEC_FINAL [read32 0x00040018] 0
  set atlas_may_be_running 0
} failure]

set stop_rc 0
if {$atlas_may_be_running} {
  set stop_rc [catch {
    mww 0x00040018 0
    check32 EXEC_CLEANUP [read32 0x00040018] 0
  } stop_failure]
  echo "ATLAS_STOP_CLEANUP_RC=$stop_rc $stop_failure"
}
set restore_rc 0
set restore_failure ""
if {$vmem_may_be_modified && $originals_valid && !$stop_rc} {
  set restore_rc [catch {
    for {set i 0} {$i < 8} {incr i} {
      set addr [expr {0x20000000 + 4*$i}]
      mww $addr [lindex $original_words $i]
      check32 "VMEM_RESTORED$i" [read32 $addr] [lindex $original_words $i]
    }
  } restore_failure]
}
if {$host_may_be_halted} {
  set resume_rc [catch {resume} resume_failure]
  echo "HOST_RESUME_RC=$resume_rc $resume_failure"
} else {
  set resume_rc 0
}
if {$result || $stop_rc || $restore_rc || $resume_rc} {
  echo "RUN_RESULT=FAIL $failure $restore_failure"
} else {
  echo "RUN_RESULT=PASS scalar VMEM store/load returned 0x123 and memory restored"
}
shutdown
