module {
  func.func @activation_quantizer() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415919296 : i64, atlas.output_dram_bytes = 128 : i64} {
    %quant0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %quant1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %quant2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %quant3 = "atlas.virtual_vpu_splat"() {bits = 0 : i32} : () -> !atlas.virtual_bf16
    %scalar4 = arith.constant 127 : i32
    %quant5 = "atlas.virtual_raw_pack_fp8"(%quant3, %scalar4) : (!atlas.virtual_bf16, i32) -> !atlas.virtual_fp8
    %quant6 = "atlas.virtual_save"(%quant0, %quant2, %quant5) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %scalar7 = arith.constant 0 : i32
    %scalar8 = arith.constant -1879048192 : i32
    %scalar9 = arith.constant -1879048000 : i32
    cf.br ^group(%quant6, %scalar7, %scalar8, %scalar9 : !atlas.virtual_state, i32, i32, i32)
    ^group(%gs: !atlas.virtual_state, %gi: i32, %gip: i32, %gop: i32):
    %scalar10 = arith.constant 1 : i32
    %scalar11 = arith.cmpi ult, %gi, %scalar10 : i32
    cf.cond_br %scalar11, ^group_body(%gs : !atlas.virtual_state), ^finish(%gs : !atlas.virtual_state)
    ^group_body(%gbs: !atlas.virtual_state):
    %scalar12 = arith.constant 0 : i32
    %scalar13 = arith.constant 0 : i32
    cf.br ^amax(%gbs, %scalar12, %scalar13, %gip : !atlas.virtual_state, i32, i32, i32)
    ^amax(%as: !atlas.virtual_state, %ai: i32, %am: i32, %aptr: i32):
    %scalar14 = arith.constant 3 : i32
    %scalar15 = arith.cmpi ult, %ai, %scalar14 : i32
    cf.cond_br %scalar15, ^amax_body(%as : !atlas.virtual_state), ^scale(%as, %am : !atlas.virtual_state, i32)
    ^amax_body(%abs: !atlas.virtual_state):
    %scalar16 = arith.constant 64 : i32
    %quant17, %quant18 = "atlas.virtual_dma_load_bf16"(%abs, %aptr, %scalar16) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %quant19 = "atlas.virtual_vpu_reduce"(%quant18) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant20 = "atlas.virtual_vpu_reduce"(%quant19) {kind = "col_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant21 = "atlas.virtual_save"(%quant17, %quant1, %quant20) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %quant22, %quant23 = "atlas.virtual_slot_load"(%quant21, %quant1) {kind = "lhu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, i32)
    %quant24 = "atlas.virtual_vpu_reduce"(%quant18) {kind = "row_min"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant25 = "atlas.virtual_vpu_reduce"(%quant24) {kind = "col_min"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant26 = "atlas.virtual_save"(%quant22, %quant1, %quant25) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %quant27, %quant28 = "atlas.virtual_slot_load"(%quant26, %quant1) {kind = "lhu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, i32)
    %scalar29 = arith.constant 32767 : i32
    %scalar30 = arith.andi %quant23, %scalar29 : i32
    %scalar31 = arith.constant 32767 : i32
    %scalar32 = arith.andi %quant28, %scalar31 : i32
    %scalar33 = arith.cmpi ult, %scalar30, %scalar32 : i32
    %scalar34 = arith.extui %scalar33 : i1 to i32
    %scalar35 = arith.constant 0 : i32
    %scalar36 = arith.subi %scalar35, %scalar34 : i32
    %scalar37 = arith.xori %scalar32, %scalar30 : i32
    %scalar38 = arith.andi %scalar37, %scalar36 : i32
    %scalar39 = arith.xori %scalar30, %scalar38 : i32
    %scalar40 = arith.constant 32640 : i32
    %scalar41 = arith.cmpi uge, %scalar39, %scalar40 : i32
    cf.cond_br %scalar41, ^exception(%quant27 : !atlas.virtual_state), ^fast(%quant27 : !atlas.virtual_state)
    ^exception(%es: !atlas.virtual_state):
    %quant42 = "atlas.virtual_save"(%es, %quant1, %quant18) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scalar43 = arith.constant 0 : i32
    cf.br ^lane(%quant42, %scalar43, %am : !atlas.virtual_state, i32, i32)
    ^lane(%ls: !atlas.virtual_state, %li: i32, %lm: i32):
    %scalar44 = arith.constant 32 : i32
    %scalar45 = arith.cmpi ult, %li, %scalar44 : i32
    cf.cond_br %scalar45, ^lane_body(%ls : !atlas.virtual_state), ^join(%ls, %lm : !atlas.virtual_state, i32)
    ^lane_body(%lbs: !atlas.virtual_state):
    %quant46, %quant47 = "atlas.virtual_slot_load"(%lbs, %quant1, %li) {kind = "lhu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32) -> (!atlas.virtual_state, i32)
    %scalar48 = arith.constant 32767 : i32
    %scalar49 = arith.andi %quant47, %scalar48 : i32
    %scalar50 = arith.cmpi ult, %lm, %scalar49 : i32
    %scalar51 = arith.extui %scalar50 : i1 to i32
    %scalar52 = arith.constant 32640 : i32
    %scalar53 = arith.cmpi ult, %scalar49, %scalar52 : i32
    %scalar54 = arith.extui %scalar53 : i1 to i32
    %scalar55 = arith.andi %scalar51, %scalar54 : i32
    %scalar56 = arith.constant 0 : i32
    %scalar57 = arith.subi %scalar56, %scalar55 : i32
    %scalar58 = arith.xori %scalar49, %lm : i32
    %scalar59 = arith.andi %scalar58, %scalar57 : i32
    %scalar60 = arith.xori %lm, %scalar59 : i32
    %scalar61 = arith.constant 1 : i32
    %scalar62 = arith.addi %li, %scalar61 : i32
    cf.br ^lane(%quant46, %scalar62, %scalar60 : !atlas.virtual_state, i32, i32)
    ^fast(%fs: !atlas.virtual_state):
    %scalar63 = arith.cmpi ult, %am, %scalar39 : i32
    %scalar64 = arith.extui %scalar63 : i1 to i32
    %scalar65 = arith.constant 0 : i32
    %scalar66 = arith.subi %scalar65, %scalar64 : i32
    %scalar67 = arith.xori %scalar39, %am : i32
    %scalar68 = arith.andi %scalar67, %scalar66 : i32
    %scalar69 = arith.xori %am, %scalar68 : i32
    cf.br ^join(%fs, %scalar69 : !atlas.virtual_state, i32)
    ^join(%js: !atlas.virtual_state, %jm: i32):
    %scalar70 = arith.constant 1 : i32
    %scalar71 = arith.addi %ai, %scalar70 : i32
    %scalar72 = arith.constant 64 : i32
    %scalar73 = arith.addi %aptr, %scalar72 : i32
    cf.br ^amax(%js, %scalar71, %jm, %scalar73 : !atlas.virtual_state, i32, i32, i32)
    ^scale(%ss: !atlas.virtual_state, %sm: i32):
    %scalar74 = arith.constant 0 : i32
    %scalar75 = arith.constant 7 : i32
    %scalar76 = arith.shrui %sm, %scalar75 : i32
    %scalar77 = arith.constant 135 : i32
    %scalar78 = arith.subi %scalar76, %scalar77 : i32
    %scalar79 = arith.constant 16 : i32
    %scalar80 = arith.cmpi uge, %sm, %scalar79 : i32
    %scalar81 = arith.extui %scalar80 : i1 to i32
    %scalar82 = arith.constant 4 : i32
    %scalar83 = arith.shrui %sm, %scalar82 : i32
    %scalar84 = arith.constant 0 : i32
    %scalar85 = arith.subi %scalar84, %scalar81 : i32
    %scalar86 = arith.xori %scalar83, %sm : i32
    %scalar87 = arith.andi %scalar86, %scalar85 : i32
    %scalar88 = arith.xori %sm, %scalar87 : i32
    %scalar89 = arith.constant 4 : i32
    %scalar90 = arith.constant 0 : i32
    %scalar91 = arith.subi %scalar90, %scalar81 : i32
    %scalar92 = arith.xori %scalar89, %scalar74 : i32
    %scalar93 = arith.andi %scalar92, %scalar91 : i32
    %scalar94 = arith.xori %scalar74, %scalar93 : i32
    %scalar95 = arith.addi %scalar74, %scalar94 : i32
    %scalar96 = arith.constant 4 : i32
    %scalar97 = arith.cmpi uge, %scalar88, %scalar96 : i32
    %scalar98 = arith.extui %scalar97 : i1 to i32
    %scalar99 = arith.constant 2 : i32
    %scalar100 = arith.shrui %scalar88, %scalar99 : i32
    %scalar101 = arith.constant 0 : i32
    %scalar102 = arith.subi %scalar101, %scalar98 : i32
    %scalar103 = arith.xori %scalar100, %scalar88 : i32
    %scalar104 = arith.andi %scalar103, %scalar102 : i32
    %scalar105 = arith.xori %scalar88, %scalar104 : i32
    %scalar106 = arith.constant 2 : i32
    %scalar107 = arith.constant 0 : i32
    %scalar108 = arith.subi %scalar107, %scalar98 : i32
    %scalar109 = arith.xori %scalar106, %scalar74 : i32
    %scalar110 = arith.andi %scalar109, %scalar108 : i32
    %scalar111 = arith.xori %scalar74, %scalar110 : i32
    %scalar112 = arith.addi %scalar95, %scalar111 : i32
    %scalar113 = arith.constant 2 : i32
    %scalar114 = arith.cmpi uge, %scalar105, %scalar113 : i32
    %scalar115 = arith.extui %scalar114 : i1 to i32
    %scalar116 = arith.constant 1 : i32
    %scalar117 = arith.shrui %scalar105, %scalar116 : i32
    %scalar118 = arith.constant 0 : i32
    %scalar119 = arith.subi %scalar118, %scalar115 : i32
    %scalar120 = arith.xori %scalar117, %scalar105 : i32
    %scalar121 = arith.andi %scalar120, %scalar119 : i32
    %scalar122 = arith.xori %scalar105, %scalar121 : i32
    %scalar123 = arith.constant 1 : i32
    %scalar124 = arith.constant 0 : i32
    %scalar125 = arith.subi %scalar124, %scalar115 : i32
    %scalar126 = arith.xori %scalar123, %scalar74 : i32
    %scalar127 = arith.andi %scalar126, %scalar125 : i32
    %scalar128 = arith.xori %scalar74, %scalar127 : i32
    %scalar129 = arith.addi %scalar112, %scalar128 : i32
    %scalar130 = arith.constant 141 : i32
    %scalar131 = arith.subi %scalar129, %scalar130 : i32
    %scalar132 = arith.cmpi ne, %scalar76, %scalar74 : i32
    %scalar133 = arith.extui %scalar132 : i1 to i32
    %scalar134 = arith.constant 0 : i32
    %scalar135 = arith.subi %scalar134, %scalar133 : i32
    %scalar136 = arith.xori %scalar78, %scalar131 : i32
    %scalar137 = arith.andi %scalar136, %scalar135 : i32
    %scalar138 = arith.xori %scalar131, %scalar137 : i32
    %scalar139 = arith.cmpi ne, %sm, %scalar74 : i32
    %scalar140 = arith.extui %scalar139 : i1 to i32
    %scalar141 = arith.constant 0 : i32
    %scalar142 = arith.subi %scalar141, %scalar140 : i32
    %scalar143 = arith.xori %scalar138, %scalar74 : i32
    %scalar144 = arith.andi %scalar143, %scalar142 : i32
    %scalar145 = arith.xori %scalar74, %scalar144 : i32
    %scalar146 = arith.constant -127 : i32
    %scalar147 = arith.constant -127 : i32
    %scalar148 = arith.cmpi slt, %scalar145, %scalar147 : i32
    %scalar149 = arith.extui %scalar148 : i1 to i32
    %scalar150 = arith.constant 0 : i32
    %scalar151 = arith.subi %scalar150, %scalar149 : i32
    %scalar152 = arith.xori %scalar146, %scalar145 : i32
    %scalar153 = arith.andi %scalar152, %scalar151 : i32
    %scalar154 = arith.xori %scalar145, %scalar153 : i32
    %scalar155 = arith.constant 127 : i32
    %scalar156 = arith.constant 127 : i32
    %scalar157 = arith.cmpi slt, %scalar156, %scalar154 : i32
    %scalar158 = arith.extui %scalar157 : i1 to i32
    %scalar159 = arith.constant 0 : i32
    %scalar160 = arith.subi %scalar159, %scalar158 : i32
    %scalar161 = arith.xori %scalar155, %scalar154 : i32
    %scalar162 = arith.andi %scalar161, %scalar160 : i32
    %scalar163 = arith.xori %scalar154, %scalar162 : i32
    %scalar164 = arith.constant 127 : i32
    %scalar165 = arith.addi %scalar163, %scalar164 : i32
    %scalar166 = arith.constant 255 : i32
    %scalar167 = arith.andi %gi, %scalar166 : i32
    %quant168 = "atlas.virtual_slot_store"(%ss, %quant2, %scalar145, %scalar167) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    cf.br ^encode_start(%quant168 : !atlas.virtual_state)
    ^encode_start(%start_encode: !atlas.virtual_state):
    %scalar169 = arith.constant 0 : i32
    cf.br ^encode(%start_encode, %scalar169, %gip, %gop : !atlas.virtual_state, i32, i32, i32)
    ^encode(%cs: !atlas.virtual_state, %ci: i32, %cip: i32, %cop: i32):
    %scalar170 = arith.constant 3 : i32
    %scalar171 = arith.cmpi ult, %ci, %scalar170 : i32
    cf.cond_br %scalar171, ^encode_body(%cs : !atlas.virtual_state), ^group_end(%cs : !atlas.virtual_state)
    ^encode_body(%cbs: !atlas.virtual_state):
    %scalar172 = arith.constant 64 : i32
    %quant173, %quant174 = "atlas.virtual_dma_load_bf16"(%cbs, %cip, %scalar172) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %quant175 = "atlas.virtual_raw_pack_fp8"(%quant174, %scalar165) : (!atlas.virtual_bf16, i32) -> !atlas.virtual_fp8
    %scalar176 = arith.constant 32 : i32
    %quant177 = "atlas.virtual_dma_store_fp8"(%quant173, %quant175, %cop, %scalar176) : (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state
    %scalar178 = arith.constant 1 : i32
    %scalar179 = arith.addi %ci, %scalar178 : i32
    %scalar180 = arith.constant 64 : i32
    %scalar181 = arith.addi %cip, %scalar180 : i32
    %scalar182 = arith.constant 32 : i32
    %scalar183 = arith.addi %cop, %scalar182 : i32
    cf.br ^encode(%quant177, %scalar179, %scalar181, %scalar183 : !atlas.virtual_state, i32, i32, i32)
    ^group_end(%ges: !atlas.virtual_state):
    %scalar184 = arith.constant 1 : i32
    %scalar185 = arith.addi %gi, %scalar184 : i32
    %scalar186 = arith.constant 192 : i32
    %scalar187 = arith.addi %gip, %scalar186 : i32
    %scalar188 = arith.constant 96 : i32
    %scalar189 = arith.addi %gop, %scalar188 : i32
    cf.br ^group(%ges, %scalar185, %scalar187, %scalar189 : !atlas.virtual_state, i32, i32, i32)
    ^finish(%final: !atlas.virtual_state):
    %quant190, %quant191 = "atlas.virtual_restore"(%final, %quant2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %scalar192 = arith.constant -1879047904 : i32
    %scalar193 = arith.constant 32 : i32
    %quant194 = "atlas.virtual_dma_store_fp8"(%quant190, %quant191, %scalar192, %scalar193) : (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state
    return %quant194 : !atlas.virtual_state
  }
}
