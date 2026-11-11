# Atlas-MLIR VLI.ALL + MXU0 matmul + VSTORE; 1 KiB on-chip output only.
proc readhex {address} {
  set line [mdw $address 1]
  if {![regexp {:[[:space:]]*([0-9a-fA-F]+)} $line whole hex]} {
    error "could not parse mdw at $address: $line"
  }
  return [string tolower $hex]
}
proc checkhex {label actual expected} {
  if {$actual ne $expected} { error "$label mismatch: got $actual expected $expected" }
  echo "$label=$actual"
}

set host_may_be_halted 0
set atlas_may_be_running 0
set originals_valid 0
set output_may_be_modified 0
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
  checkhex EXEC_STOP [readhex 0x00040018] 00000000
  set before_status [readhex 0x00040008]
  if {$before_status ne "00000001" && $before_status ne "00000005"} {
    error "unexpected prior Atlas halt status $before_status"
  }
  echo "STATUS_BEFORE=$before_status"
  mww 0x00040010 0
  mww 0x00040014 0
  mww 0x00040004 0
  checkhex DBG0_CLEARED [readhex 0x00040010] 00000000
  checkhex DBG1_CLEARED [readhex 0x00040014] 00000000

  # Save 256 output words and one guard word on each side.
  for {set i 0} {$i < 258} {incr i} {
    set addr [expr {0x200007fc + 4*$i}]
    lappend original_words [readhex $addr]
  }
  set originals_valid 1
  echo "OUTPUT_SAVED=256 GUARDS_SAVED=2"
  set output_may_be_modified 1
  for {set i 0} {$i < 256} {incr i} {
    set addr [expr {0x20000800 + 4*$i}]
    mww $addr 0x11112222
  }
  for {set i 0} {$i < 256} {incr i} {
    set addr [expr {0x20000800 + 4*$i}]
    set got [readhex $addr]
    if {$got ne "11112222"} { error "output sentinel mismatch at word $i: $got" }
  }
  echo "OUTPUT_SENTINEL_VERIFIED=256"

  # Exact atlas-emit words for 32x32 E4M3 1.0 x 1.0 => BF16 32.0.
  set words {3838025f 08001067 3838005f 08001067 00008077 04001067 14000077 0a001067 10000177 04001067 20000413 00042107 04001067 00100093 c1009073 00000073}
  for {set i 0} {$i < 16} {incr i} {
    set addr [expr {0x00020000 + 4*$i}]
    set word [lindex $words $i]
    mww $addr 0x$word
    set got [readhex $addr]
    if {$got ne $word} { error "IMEM word $i mismatch: $got expected $word" }
  }
  echo "IMEM_VERIFIED=16"

  set atlas_may_be_running 1
  mww 0x00040018 1
  set finished 0
  for {set attempt 0} {$attempt < 20} {incr attempt} {
    set status [readhex 0x00040008]
    if {$status eq "00000005"} { set finished 1; break }
    if {$status ne "00000000" && $status ne "00000001"} {
      error "unexpected Atlas halt status $status"
    }
  }
  if {!$finished} { error "MXU0 program did not ECALL within 20 status reads" }
  checkhex STATUS_ECALL $status 00000005
  checkhex EXEC_AFTER_ECALL [readhex 0x00040018] 00000000
  checkhex DBG0_AFTER [readhex 0x00040010] 00000001
  checkhex DBG1_AFTER [readhex 0x00040014] 00000000

  for {set i 0} {$i < 256} {incr i} {
    set addr [expr {0x20000800 + 4*$i}]
    set got [readhex $addr]
    if {$got ne "42004200"} {
      error "MXU0 output mismatch at word $i: $got expected 42004200"
    }
  }
  echo "MXU0_OUTPUT_MATCHED=256 BF16_32.0_WORDS"
  checkhex GUARD_BEFORE [readhex 0x200007fc] [lindex $original_words 0]
  checkhex GUARD_AFTER [readhex 0x20000c00] [lindex $original_words 257]
  mww 0x00040018 0
  checkhex EXEC_FINAL [readhex 0x00040018] 00000000
  set atlas_may_be_running 0
} failure]

set stop_rc 0
if {$atlas_may_be_running} {
  set stop_rc [catch {
    mww 0x00040018 0
    checkhex EXEC_CLEANUP [readhex 0x00040018] 00000000
  } stop_failure]
  echo "ATLAS_STOP_CLEANUP_RC=$stop_rc $stop_failure"
}
set restore_rc 0
set restore_failure ""
if {$output_may_be_modified && $originals_valid && !$stop_rc} {
  set restore_rc [catch {
    for {set i 0} {$i < 258} {incr i} {
      set addr [expr {0x200007fc + 4*$i}]
      mww $addr 0x[lindex $original_words $i]
    }
    for {set i 0} {$i < 258} {incr i} {
      set addr [expr {0x200007fc + 4*$i}]
      set got [readhex $addr]
      if {$got ne [lindex $original_words $i]} {
        error "VMEM restore mismatch at word $i: $got"
      }
    }
    echo "VMEM_RESTORED=258_WORDS"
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
  echo "RUN_RESULT=PASS MXU0 FP8 ones matmul gave BF16 32 across 1 KiB; VMEM restored"
}
shutdown
