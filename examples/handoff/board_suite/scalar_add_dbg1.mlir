// Small observable scalar test: DBG1 = 7 + 5 = 12, then ECALL.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.alu_imm"(%s0) {kind = "addi", dst = 1 : i32, src = 0 : i32, immediate = 7 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.alu_imm"(%s1) {kind = "addi", dst = 2 : i32, src = 0 : i32, immediate = 5 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_reg"(%s2) {kind = "add", dst = 3 : i32, lhs = 1 : i32, rhs = 2 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.csr"(%s3) {kind = "rrw", dst = 0 : i32, source = 3 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.trap"(%s4) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
