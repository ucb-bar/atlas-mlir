module {
  func.func @activation_quantizer() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415919232 : i64, atlas.output_dram_bytes = 96 : i64} {
    %quant0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %quant1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %quant2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %quant3 = "atlas.virtual_vpu_splat"() {bits = 0 : i32} : () -> !atlas.virtual_bf16
    %scalar4 = arith.constant 127 : i32
    %quant5 = "atlas.virtual_raw_pack_fp8"(%quant3, %scalar4) : (!atlas.virtual_bf16, i32) -> !atlas.virtual_fp8
    %quant6 = "atlas.virtual_save"(%quant0, %quant2, %quant5) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %scalar7 = arith.constant 0 : i32
    %scalar8 = arith.constant -1879048192 : i32
    %scalar9 = arith.constant -1879048064 : i32
    cf.br ^group(%quant6, %scalar7, %scalar8, %scalar9 : !atlas.virtual_state, i32, i32, i32)
    ^group(%gs: !atlas.virtual_state, %gi: i32, %gip: i32, %gop: i32):
    %scalar10 = arith.constant 1 : i32
    %scalar11 = arith.cmpi ult, %gi, %scalar10 : i32
    cf.cond_br %scalar11, ^group_body(%gs : !atlas.virtual_state), ^finish(%gs : !atlas.virtual_state)
    ^group_body(%gbs: !atlas.virtual_state):
    %scalar12 = arith.constant 128 : i32
    %quant13, %quant14 = "atlas.virtual_dma_load_bf16"(%gbs, %gip, %scalar12) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scalar15 = arith.constant 0 : i32
    cf.br ^amax_body(%quant13 : !atlas.virtual_state)
    ^amax_body(%abs: !atlas.virtual_state):
    %quant16 = "atlas.virtual_vpu_reduce"(%quant14) {kind = "row_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant17 = "atlas.virtual_vpu_reduce"(%quant16) {kind = "col_max"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant18 = "atlas.virtual_save"(%abs, %quant1, %quant17) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %quant19, %quant20 = "atlas.virtual_slot_load"(%quant18, %quant1) {kind = "lhu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, i32)
    %quant21 = "atlas.virtual_vpu_reduce"(%quant14) {kind = "row_min"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant22 = "atlas.virtual_vpu_reduce"(%quant21) {kind = "col_min"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %quant23 = "atlas.virtual_save"(%quant19, %quant1, %quant22) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %quant24, %quant25 = "atlas.virtual_slot_load"(%quant23, %quant1) {kind = "lhu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, i32)
    %scalar26 = arith.constant 32767 : i32
    %scalar27 = arith.andi %quant20, %scalar26 : i32
    %scalar28 = arith.constant 32767 : i32
    %scalar29 = arith.andi %quant25, %scalar28 : i32
    %scalar30 = arith.cmpi ult, %scalar27, %scalar29 : i32
    %scalar31 = arith.extui %scalar30 : i1 to i32
    %scalar32 = arith.constant 0 : i32
    %scalar33 = arith.subi %scalar32, %scalar31 : i32
    %scalar34 = arith.xori %scalar29, %scalar27 : i32
    %scalar35 = arith.andi %scalar34, %scalar33 : i32
    %scalar36 = arith.xori %scalar27, %scalar35 : i32
    %scalar37 = arith.constant 32640 : i32
    %scalar38 = arith.cmpi uge, %scalar36, %scalar37 : i32
    cf.cond_br %scalar38, ^exception(%quant24 : !atlas.virtual_state), ^fast(%quant24 : !atlas.virtual_state)
    ^exception(%es: !atlas.virtual_state):
    %quant39 = "atlas.virtual_save"(%es, %quant1, %quant14) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scalar40 = arith.constant 0 : i32
    cf.br ^lane(%quant39, %scalar40, %scalar15 : !atlas.virtual_state, i32, i32)
    ^lane(%ls: !atlas.virtual_state, %li: i32, %lm: i32):
    %scalar41 = arith.constant 64 : i32
    %scalar42 = arith.cmpi ult, %li, %scalar41 : i32
    cf.cond_br %scalar42, ^lane_body(%ls : !atlas.virtual_state), ^join(%ls, %lm : !atlas.virtual_state, i32)
    ^lane_body(%lbs: !atlas.virtual_state):
    %quant43, %quant44 = "atlas.virtual_slot_load"(%lbs, %quant1, %li) {kind = "lhu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32) -> (!atlas.virtual_state, i32)
    %scalar45 = arith.constant 32767 : i32
    %scalar46 = arith.andi %quant44, %scalar45 : i32
    %scalar47 = arith.cmpi ult, %lm, %scalar46 : i32
    %scalar48 = arith.extui %scalar47 : i1 to i32
    %scalar49 = arith.constant 32640 : i32
    %scalar50 = arith.cmpi ult, %scalar46, %scalar49 : i32
    %scalar51 = arith.extui %scalar50 : i1 to i32
    %scalar52 = arith.andi %scalar48, %scalar51 : i32
    %scalar53 = arith.constant 0 : i32
    %scalar54 = arith.subi %scalar53, %scalar52 : i32
    %scalar55 = arith.xori %scalar46, %lm : i32
    %scalar56 = arith.andi %scalar55, %scalar54 : i32
    %scalar57 = arith.xori %lm, %scalar56 : i32
    %scalar58 = arith.constant 1 : i32
    %scalar59 = arith.addi %li, %scalar58 : i32
    cf.br ^lane(%quant43, %scalar59, %scalar57 : !atlas.virtual_state, i32, i32)
    ^fast(%fs: !atlas.virtual_state):
    cf.br ^join(%fs, %scalar36 : !atlas.virtual_state, i32)
    ^join(%js: !atlas.virtual_state, %jm: i32):
    cf.br ^scale(%js, %jm : !atlas.virtual_state, i32)
    ^scale(%ss: !atlas.virtual_state, %sm: i32):
    %scalar60 = arith.constant 0 : i32
    %scalar61 = arith.constant 7 : i32
    %scalar62 = arith.shrui %sm, %scalar61 : i32
    %scalar63 = arith.constant 135 : i32
    %scalar64 = arith.subi %scalar62, %scalar63 : i32
    %scalar65 = arith.constant 16 : i32
    %scalar66 = arith.cmpi uge, %sm, %scalar65 : i32
    %scalar67 = arith.extui %scalar66 : i1 to i32
    %scalar68 = arith.constant 4 : i32
    %scalar69 = arith.shrui %sm, %scalar68 : i32
    %scalar70 = arith.constant 0 : i32
    %scalar71 = arith.subi %scalar70, %scalar67 : i32
    %scalar72 = arith.xori %scalar69, %sm : i32
    %scalar73 = arith.andi %scalar72, %scalar71 : i32
    %scalar74 = arith.xori %sm, %scalar73 : i32
    %scalar75 = arith.constant 4 : i32
    %scalar76 = arith.constant 0 : i32
    %scalar77 = arith.subi %scalar76, %scalar67 : i32
    %scalar78 = arith.xori %scalar75, %scalar60 : i32
    %scalar79 = arith.andi %scalar78, %scalar77 : i32
    %scalar80 = arith.xori %scalar60, %scalar79 : i32
    %scalar81 = arith.addi %scalar60, %scalar80 : i32
    %scalar82 = arith.constant 4 : i32
    %scalar83 = arith.cmpi uge, %scalar74, %scalar82 : i32
    %scalar84 = arith.extui %scalar83 : i1 to i32
    %scalar85 = arith.constant 2 : i32
    %scalar86 = arith.shrui %scalar74, %scalar85 : i32
    %scalar87 = arith.constant 0 : i32
    %scalar88 = arith.subi %scalar87, %scalar84 : i32
    %scalar89 = arith.xori %scalar86, %scalar74 : i32
    %scalar90 = arith.andi %scalar89, %scalar88 : i32
    %scalar91 = arith.xori %scalar74, %scalar90 : i32
    %scalar92 = arith.constant 2 : i32
    %scalar93 = arith.constant 0 : i32
    %scalar94 = arith.subi %scalar93, %scalar84 : i32
    %scalar95 = arith.xori %scalar92, %scalar60 : i32
    %scalar96 = arith.andi %scalar95, %scalar94 : i32
    %scalar97 = arith.xori %scalar60, %scalar96 : i32
    %scalar98 = arith.addi %scalar81, %scalar97 : i32
    %scalar99 = arith.constant 2 : i32
    %scalar100 = arith.cmpi uge, %scalar91, %scalar99 : i32
    %scalar101 = arith.extui %scalar100 : i1 to i32
    %scalar102 = arith.constant 1 : i32
    %scalar103 = arith.shrui %scalar91, %scalar102 : i32
    %scalar104 = arith.constant 0 : i32
    %scalar105 = arith.subi %scalar104, %scalar101 : i32
    %scalar106 = arith.xori %scalar103, %scalar91 : i32
    %scalar107 = arith.andi %scalar106, %scalar105 : i32
    %scalar108 = arith.xori %scalar91, %scalar107 : i32
    %scalar109 = arith.constant 1 : i32
    %scalar110 = arith.constant 0 : i32
    %scalar111 = arith.subi %scalar110, %scalar101 : i32
    %scalar112 = arith.xori %scalar109, %scalar60 : i32
    %scalar113 = arith.andi %scalar112, %scalar111 : i32
    %scalar114 = arith.xori %scalar60, %scalar113 : i32
    %scalar115 = arith.addi %scalar98, %scalar114 : i32
    %scalar116 = arith.constant 141 : i32
    %scalar117 = arith.subi %scalar115, %scalar116 : i32
    %scalar118 = arith.cmpi ne, %scalar62, %scalar60 : i32
    %scalar119 = arith.extui %scalar118 : i1 to i32
    %scalar120 = arith.constant 0 : i32
    %scalar121 = arith.subi %scalar120, %scalar119 : i32
    %scalar122 = arith.xori %scalar64, %scalar117 : i32
    %scalar123 = arith.andi %scalar122, %scalar121 : i32
    %scalar124 = arith.xori %scalar117, %scalar123 : i32
    %scalar125 = arith.cmpi ne, %sm, %scalar60 : i32
    %scalar126 = arith.extui %scalar125 : i1 to i32
    %scalar127 = arith.constant 0 : i32
    %scalar128 = arith.subi %scalar127, %scalar126 : i32
    %scalar129 = arith.xori %scalar124, %scalar60 : i32
    %scalar130 = arith.andi %scalar129, %scalar128 : i32
    %scalar131 = arith.xori %scalar60, %scalar130 : i32
    %scalar132 = arith.constant 127 : i32
    %scalar133 = arith.andi %sm, %scalar132 : i32
    %scalar134 = arith.constant 97 : i32
    %scalar135 = arith.cmpi uge, %scalar133, %scalar134 : i32
    %scalar136 = arith.extui %scalar135 : i1 to i32
    %scalar137 = arith.constant 1 : i32
    %scalar138 = arith.constant 7 : i32
    %scalar139 = arith.andi %scalar115, %scalar138 : i32
    %scalar140 = arith.shli %scalar137, %scalar139 : i32
    %scalar141 = arith.constant 3 : i32
    %scalar142 = arith.shli %scalar140, %scalar141 : i32
    %scalar143 = arith.subi %scalar142, %scalar140 : i32
    %scalar144 = arith.constant 2 : i32
    %scalar145 = arith.shli %sm, %scalar144 : i32
    %scalar146 = arith.cmpi ult, %scalar143, %scalar145 : i32
    %scalar147 = arith.extui %scalar146 : i1 to i32
    %scalar148 = arith.cmpi ne, %scalar62, %scalar60 : i32
    %scalar149 = arith.extui %scalar148 : i1 to i32
    %scalar150 = arith.constant 0 : i32
    %scalar151 = arith.subi %scalar150, %scalar149 : i32
    %scalar152 = arith.xori %scalar136, %scalar147 : i32
    %scalar153 = arith.andi %scalar152, %scalar151 : i32
    %scalar154 = arith.xori %scalar147, %scalar153 : i32
    %scalar155 = arith.andi %scalar154, %scalar126 : i32
    %scalar156 = arith.addi %scalar131, %scalar155 : i32
    %scalar157 = arith.constant -127 : i32
    %scalar158 = arith.constant -127 : i32
    %scalar159 = arith.cmpi slt, %scalar156, %scalar158 : i32
    %scalar160 = arith.extui %scalar159 : i1 to i32
    %scalar161 = arith.constant 0 : i32
    %scalar162 = arith.subi %scalar161, %scalar160 : i32
    %scalar163 = arith.xori %scalar157, %scalar156 : i32
    %scalar164 = arith.andi %scalar163, %scalar162 : i32
    %scalar165 = arith.xori %scalar156, %scalar164 : i32
    %scalar166 = arith.constant 127 : i32
    %scalar167 = arith.constant 127 : i32
    %scalar168 = arith.cmpi slt, %scalar167, %scalar165 : i32
    %scalar169 = arith.extui %scalar168 : i1 to i32
    %scalar170 = arith.constant 0 : i32
    %scalar171 = arith.subi %scalar170, %scalar169 : i32
    %scalar172 = arith.xori %scalar166, %scalar165 : i32
    %scalar173 = arith.andi %scalar172, %scalar171 : i32
    %scalar174 = arith.xori %scalar165, %scalar173 : i32
    %scalar175 = arith.constant 127 : i32
    %scalar176 = arith.addi %scalar174, %scalar175 : i32
    %scalar177 = arith.constant 255 : i32
    %scalar178 = arith.andi %gi, %scalar177 : i32
    %quant179 = "atlas.virtual_slot_store"(%ss, %quant2, %scalar156, %scalar178) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    cf.br ^encode_start(%quant179 : !atlas.virtual_state)
    ^encode_start(%start_encode: !atlas.virtual_state):
    cf.br ^encode_body(%start_encode : !atlas.virtual_state)
    ^encode_body(%cbs: !atlas.virtual_state):
    %quant180 = "atlas.virtual_raw_pack_fp8"(%quant14, %scalar176) : (!atlas.virtual_bf16, i32) -> !atlas.virtual_fp8
    %scalar181 = arith.constant 64 : i32
    %quant182 = "atlas.virtual_dma_store_fp8"(%cbs, %quant180, %gop, %scalar181) : (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state
    cf.br ^group_end(%quant182 : !atlas.virtual_state)
    ^group_end(%ges: !atlas.virtual_state):
    %scalar183 = arith.constant 1 : i32
    %scalar184 = arith.addi %gi, %scalar183 : i32
    %scalar185 = arith.constant 128 : i32
    %scalar186 = arith.addi %gip, %scalar185 : i32
    %scalar187 = arith.constant 64 : i32
    %scalar188 = arith.addi %gop, %scalar187 : i32
    cf.br ^group(%ges, %scalar184, %scalar186, %scalar188 : !atlas.virtual_state, i32, i32, i32)
    ^finish(%final: !atlas.virtual_state):
    %quant189, %quant190 = "atlas.virtual_restore"(%final, %quant2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %scalar191 = arith.constant -1879048000 : i32
    %scalar192 = arith.constant 32 : i32
    %quant193 = "atlas.virtual_dma_store_fp8"(%quant189, %quant190, %scalar191, %scalar192) : (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state
    return %quant193 : !atlas.virtual_state
  }
}
