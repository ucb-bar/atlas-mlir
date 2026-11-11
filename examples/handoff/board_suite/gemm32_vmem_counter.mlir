// One 32x32x32 MXU0 panel, FP8 A and W in VMEM, BF16 output in VMEM.
// A at 0x1000, W[N,K] at 0x1400, output halves at 0x1800 and 0x1c00.
// Input scales are unity (E8M0 code 127); source-derived scales require
// separate qualification before this program is used with those bytes.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.csr"(%s1) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.alu_imm"(%s2) {kind = "addi", dst = 6 : i32, src = 0 : i32, immediate = 1024 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.vload"(%s3) {dst = 0 : i32, base = 6 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.delay"(%s4) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.alu_imm"(%s5) {kind = "addi", dst = 7 : i32, src = 0 : i32, immediate = 1280 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.vload"(%s6) {dst = 4 : i32, base = 7 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.delay"(%s7) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.mxu_push"(%s8) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.mxu_matmul"(%s10) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.delay"(%s11) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.mxu_pop"(%s12) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.delay"(%s13) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.alu_imm"(%s14) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1536 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.vstore"(%s15) {src = 2 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s17 = "atlas.delay"(%s16) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s18 = "atlas.alu_imm"(%s17) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 1792 : i32} : (!atlas.state) -> !atlas.state
  %s19 = "atlas.vstore"(%s18) {src = 3 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s20 = "atlas.delay"(%s19) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s21 = "atlas.csr"(%s20) {kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state
  %s22 = "atlas.csr"(%s21) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state
  %s23 = "atlas.alu_reg"(%s22) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state
  %s24 = "atlas.alu_reg"(%s23) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state
  %s25 = "atlas.csr"(%s24) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s26 = "atlas.csr"(%s25) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state
  %s27 = "atlas.trap"(%s26) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
