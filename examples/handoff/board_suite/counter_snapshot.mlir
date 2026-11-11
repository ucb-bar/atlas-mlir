// Qualify Atlas's own cycle and retired-instruction CSRs without VMEM or DMA.
// DBG0 = elapsed Atlas cycles; DBG1 = retired instructions in the sampled body.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 1 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 2 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 3 : i32, src = 0 : i32, immediate = 7 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.alu_imm"(%s3) {kind = "addi", dst = 4 : i32, src = 0 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.alu_reg"(%s4) {kind = "add", dst = 5 : i32, lhs = 3 : i32, rhs = 4 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.csr"(%s5) {kind = "rrs", dst = 6 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.csr"(%s6) {kind = "rrs", dst = 7 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.alu_reg"(%s7) {kind = "sub", dst = 8 : i32, lhs = 7 : i32, rhs = 1 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.alu_reg"(%s8) {kind = "sub", dst = 9 : i32, lhs = 6 : i32, rhs = 2 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.csr"(%s9) {kind = "rrw", dst = 0 : i32, source = 8 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.csr"(%s10) {kind = "rrw", dst = 0 : i32, source = 9 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.trap"(%s11) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
