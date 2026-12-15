module {
  func.func @activation_quantizer() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415919168 : i64, atlas.output_dram_bytes = 64 : i64} {
    %quant0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %quant1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %quant2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %quant3 = "atlas.virtual_vpu_splat"() {bits = 0 : i32} : () -> !atlas.virtual_bf16
    %scalar4 = arith.constant 127 : i32
    %quant5 = "atlas.virtual_raw_pack_fp8"(%quant3, %scalar4) : (!atlas.virtual_bf16, i32) -> !atlas.virtual_fp8
    %quant6 = "atlas.virtual_save"(%quant0, %quant2, %quant5) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %scalar7 = arith.constant 0 : i32
    %scalar8 = arith.constant -1879048192 : i32
    %scalar9 = arith.constant -1879048128 : i32
    cf.br ^group(%quant6, %scalar7, %scalar8, %scalar9 : !atlas.virtual_state, i32, i32, i32)
    ^group(%gs: !atlas.virtual_state, %gi: i32, %gip: i32, %gop: i32):
    %scalar10 = arith.constant 1 : i32
    %scalar11 = arith.cmpi ult, %gi, %scalar10 : i32
    cf.cond_br %scalar11, ^group_body(%gs : !atlas.virtual_state), ^finish(%gs : !atlas.virtual_state)
    ^group_body(%gbs: !atlas.virtual_state):
    %scalar12 = arith.constant -127 : i32
    %scalar13 = arith.constant -127 : i32
    %scalar14 = arith.constant 127 : i32
    %scalar15 = arith.addi %scalar13, %scalar14 : i32
    %scalar16 = arith.constant 255 : i32
    %scalar17 = arith.andi %gi, %scalar16 : i32
    %quant18 = "atlas.virtual_slot_store"(%gbs, %quant2, %scalar12, %scalar17) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    cf.br ^encode_start(%quant18 : !atlas.virtual_state)
    ^encode_start(%start_encode: !atlas.virtual_state):
    cf.br ^encode_body(%start_encode : !atlas.virtual_state)
    ^encode_body(%cbs: !atlas.virtual_state):
    %scalar19 = arith.constant 64 : i32
    %quant20, %quant21 = "atlas.virtual_dma_load_bf16"(%cbs, %gip, %scalar19) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %quant22 = "atlas.virtual_raw_pack_fp8"(%quant21, %scalar15) : (!atlas.virtual_bf16, i32) -> !atlas.virtual_fp8
    %scalar23 = arith.constant 32 : i32
    %quant24 = "atlas.virtual_dma_store_fp8"(%quant20, %quant22, %gop, %scalar23) : (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state
    cf.br ^group_end(%quant24 : !atlas.virtual_state)
    ^group_end(%ges: !atlas.virtual_state):
    %scalar25 = arith.constant 1 : i32
    %scalar26 = arith.addi %gi, %scalar25 : i32
    %scalar27 = arith.constant 64 : i32
    %scalar28 = arith.addi %gip, %scalar27 : i32
    %scalar29 = arith.constant 32 : i32
    %scalar30 = arith.addi %gop, %scalar29 : i32
    cf.br ^group(%ges, %scalar26, %scalar28, %scalar30 : !atlas.virtual_state, i32, i32, i32)
    ^finish(%final: !atlas.virtual_state):
    %quant31, %quant32 = "atlas.virtual_restore"(%final, %quant2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %scalar33 = arith.constant -1879048096 : i32
    %scalar34 = arith.constant 32 : i32
    %quant35 = "atlas.virtual_dma_store_fp8"(%quant31, %quant32, %scalar33, %scalar34) : (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state
    return %quant35 : !atlas.virtual_state
  }
}
