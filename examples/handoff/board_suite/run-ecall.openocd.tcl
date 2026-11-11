# Bounded one-word Atlas ECALL run. Invoked after sophialake-soc-jtag.cfg.
# All addresses and status bits are from the pinned Atlas CSRFile/ScalarCore RTL.
proc read32 {address} {
  set line [mdw $address 1]
  if {![regexp {:[[:space:]]*([0-9a-fA-F]+)} $line whole hex]} {
    error "could not parse mdw at $address: $line"
  }
  if {[scan $hex %x value] != 1} {
    error "could not decode word at $address: $hex"
  }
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
set result [catch {
  init
  set host_may_be_halted 1
  halt
  set misa_line [reg misa]
  if {![string match *0x800000000034112d* $misa_line]} {
    error "unexpected host MISA: $misa_line"
  }
  echo "HOST_MISA=$misa_line"

  # Stop the accelerator before touching its SRAM and clear test-visible state.
  mww 0x00040018 0
  check32 EXEC_STOP [read32 0x00040018] 0
  set before_status [read32 0x00040008]
  if {$before_status != 1 && $before_status != 5} {
    error "unexpected prior Atlas halt status [format 0x%08x $before_status]"
  }
  echo "STATUS_BEFORE=[format 0x%08x $before_status]"
  mww 0x00040010 0
  mww 0x00040014 0
  check32 DBG0_CLEARED [read32 0x00040010] 0
  check32 DBG1_CLEARED [read32 0x00040014] 0

  # Exact Atlas-MLIR ECALL image: one 32-bit word, no VMEM or DRAM use.
  mww 0x00020000 0x00000073
  check32 IMEM_WORD0 [read32 0x00020000] 0x00000073

  # Restart at word 0 and allow at most 10 JTAG reads for completion.
  set atlas_may_be_running 1
  mww 0x00040018 1
  set finished 0
  for {set attempt 0} {$attempt < 10} {incr attempt} {
    set status [read32 0x00040008]
    if {$status == 5} {
      set finished 1
      break
    }
    if {($status & 1) && $status != 1} {
      error "unexpected Atlas halt status [format 0x%08x $status]"
    }
  }
  if {!$finished} {
    error "ECALL did not halt within 10 status reads; last status=[format 0x%08x $status]"
  }
  check32 STATUS_ECALL $status 5
  check32 EXEC_AFTER_ECALL [read32 0x00040018] 0
  check32 DBG0_AFTER [read32 0x00040010] 0
  check32 DBG1_AFTER [read32 0x00040014] 0
  mww 0x00040018 0
  check32 EXEC_FINAL [read32 0x00040018] 0
  set atlas_may_be_running 0
} failure]

if {$atlas_may_be_running} {
  set stop_result [catch {mww 0x00040018 0} stop_failure]
  echo "ATLAS_STOP_CLEANUP_RC=$stop_result $stop_failure"
}
if {$host_may_be_halted} {
  set resume_result [catch {resume} resume_failure]
  echo "HOST_RESUME_RC=$resume_result $resume_failure"
} else {
  set resume_result 0
}
if {$result || $resume_result} {
  echo "RUN_RESULT=FAIL $failure"
} else {
  echo "RUN_RESULT=PASS one-word ECALL halted Atlas with status 0x00000005"
}
shutdown
