// On-chip MXU0 diagnostic: two 32x32 E4M3 tiles of +1.0 (byte 0x38)
// multiply to BF16 32.0. VLI.ALL 0x3838 supplies raw FP8 pairs without DMA.
module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.vli"(%s0) {mode = "all", dst = 4 : i32, immediate = 14392 : i32} : (!atlas.state) -> !atlas.state
  %s2 = "atlas.delay"(%s1) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s3 = "atlas.vli"(%s2) {mode = "all", dst = 0 : i32, immediate = 14392 : i32} : (!atlas.state) -> !atlas.state
  %s4 = "atlas.delay"(%s3) {cycles = 128 : i32} : (!atlas.state) -> !atlas.state
  %s5 = "atlas.mxu_push"(%s4) {kind = "weight_fp8", unit = 0 : i32, src = 4 : i32, slot = 0 : i32} : (!atlas.state) -> !atlas.state
  %s6 = "atlas.delay"(%s5) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s7 = "atlas.mxu_matmul"(%s6) {unit = 0 : i32, src = 0 : i32, weight_slot = 0 : i32, acc_slot = 0 : i32, accumulate = false} : (!atlas.state) -> !atlas.state
  %s8 = "atlas.delay"(%s7) {cycles = 160 : i32} : (!atlas.state) -> !atlas.state
  %s9 = "atlas.mxu_pop"(%s8) {format = "bf16", unit = 0 : i32, dst = 2 : i32, slot = 0 : i32, scale_reg = 0 : i32} : (!atlas.state) -> !atlas.state
  %s10 = "atlas.delay"(%s9) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s11 = "atlas.alu_imm"(%s10) {kind = "addi", dst = 8 : i32, src = 0 : i32, immediate = 512 : i32} : (!atlas.state) -> !atlas.state
  %s12 = "atlas.vstore"(%s11) {src = 2 : i32, base = 8 : i32, offset = 0 : i32, format = "raw"} : (!atlas.state) -> !atlas.state
  %s13 = "atlas.delay"(%s12) {cycles = 64 : i32} : (!atlas.state) -> !atlas.state
  %s14 = "atlas.alu_imm"(%s13) {kind = "addi", dst = 1 : i32, src = 0 : i32, immediate = 1 : i32} : (!atlas.state) -> !atlas.state
  %s15 = "atlas.csr"(%s14) {kind = "rrw", dst = 0 : i32, source = 1 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state
  %s16 = "atlas.trap"(%s15) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
