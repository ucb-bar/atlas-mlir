// On-chip VPU diagnostic: broadcast BF16 1 and 2, add, store BF16 3.
// No DMA or DRAM; host preserves the 1 KiB output window in VMEM.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.vli"(%s0) {mode = "all", dst = 0 : i32, immediate = 16256 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.delay"(%s1) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.vli"(%s2) {mode = "all", dst = 2 : i32, immediate = 16384 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.delay"(%s3) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.vpu_binary"(%s4) {kind = "add", dst = 4 : i32, lhs = 0 : i32, rhs = 2 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.delay"(%s5) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.alu_imm"(%s6) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.vstore"(%s7) {src = 4 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.delay"(%s8) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.alu_imm"(%s9) {kind = "addi", dst = 1 : i32, src = 0 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.csr"(%s10) {kind = "rrw", dst = 0 : i32, source = 1 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.trap"(%s11) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
