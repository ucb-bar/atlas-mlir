// Scalar VMEM test without DMA: store 0x123, load it, report in DBG1.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.alu_imm"(%s0) {kind = "addi", dst = 1 : i32, src = 0 : i32, immediate = 291 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.scalar_store"(%s1) {kind = "sw", src = 1 : i32, base = 0 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.delay"(%s2) {cycles = 8 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.scalar_load"(%s3) {kind = "lw", dst = 2 : i32, base = 0 : i32, offset = 0 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 8 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.csr"(%s5) {kind = "rrw", dst = 0 : i32, source = 2 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.trap"(%s6) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
