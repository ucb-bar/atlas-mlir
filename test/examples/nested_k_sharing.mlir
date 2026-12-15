module attributes {atlas.program_entries = ["first", "second"]} {
  func.func @first() -> !atlas.virtual_state attributes {atlas.retain_bf16_accumulators, atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415984640 : i64, atlas.output_dram_bytes = 2048 : i64} {
    %start = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %zero_m = arith.constant 0 : i32
    %a_initial = arith.constant -1879048192 : i32
    %w_initial = arith.constant -1879031808 : i32
    %y_initial = arith.constant -1878982656 : i32
    cf.br ^batch_body(%start : !atlas.virtual_state)
  ^batch_body(%batch_start: !atlas.virtual_state):
    cf.br ^m_body(%batch_start : !atlas.virtual_state)
  ^m_body(%mb: !atlas.virtual_state):
    %zero_n = arith.constant 0 : i32
    cf.br ^n_body(%mb : !atlas.virtual_state)
  ^n_body(%nb: !atlas.virtual_state):
    %first_bytes = arith.constant 1024 : i32
    %first_a_s, %first_a = "atlas.virtual_dma_load_fp8"(%nb, %a_initial, %first_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_w_s, %first_w = "atlas.virtual_dma_load_fp8"(%first_a_s, %w_initial, %first_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_weight_s, %first_weight = "atlas.virtual_mxu_load_weight"(%first_w_s, %first_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %first_dot_s, %first_acc = "atlas.virtual_mxu_reset"(%first_weight_s, %first_a, %first_weight)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %first_result_s, %first_result = "atlas.virtual_mxu_readout_bf16"(%first_dot_s, %first_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %zero_k = arith.constant 0 : i32
    %a_step = arith.constant 1024 : i32
    %w_step = arith.constant 1024 : i32
    %afirst = arith.addi %a_initial, %a_step : i32
    %wfirst = arith.addi %w_initial, %w_step : i32
    cf.br ^ku_header(%first_result_s, %zero_k, %afirst, %wfirst, %first_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^ku_header(%kus: !atlas.virtual_state, %ku: i32, %ku_ap: i32, %ku_wp: i32, %ku_value: !atlas.virtual_bf16):
    %ku_count = arith.constant 1 : i32
    %ku_more = arith.cmpi ult, %ku, %ku_count : i32
    cf.cond_br %ku_more, ^ku_body(%kus : !atlas.virtual_state), ^ku_tail(%kus, %ku_value : !atlas.virtual_state, !atlas.virtual_bf16)
  ^ku_body(%kub: !atlas.virtual_state):
    %ku_step_0_bytes = arith.constant 1024 : i32
    %ku_step_0_a_s, %ku_step_0_a = "atlas.virtual_dma_load_fp8"(%kub, %ku_ap, %ku_step_0_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_0_w_s, %ku_step_0_w = "atlas.virtual_dma_load_fp8"(%ku_step_0_a_s, %ku_wp, %ku_step_0_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_1_a_offset = arith.constant 1024 : i32
    %ku_step_1_w_offset = arith.constant 1024 : i32
    %ku_step_1_ap = arith.addi %ku_ap, %ku_step_1_a_offset : i32
    %ku_step_1_wp = arith.addi %ku_wp, %ku_step_1_w_offset : i32
    %ku_step_1_bytes = arith.constant 1024 : i32
    %ku_step_1_a_s, %ku_step_1_a = "atlas.virtual_dma_load_fp8"(%ku_step_0_w_s, %ku_step_1_ap, %ku_step_1_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_1_w_s, %ku_step_1_w = "atlas.virtual_dma_load_fp8"(%ku_step_1_a_s, %ku_step_1_wp, %ku_step_1_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_2_a_offset = arith.constant 1024 : i32
    %ku_step_2_w_offset = arith.constant 1024 : i32
    %ku_step_2_ap = arith.addi %ku_step_1_ap, %ku_step_2_a_offset : i32
    %ku_step_2_wp = arith.addi %ku_step_1_wp, %ku_step_2_w_offset : i32
    %ku_step_2_bytes = arith.constant 1024 : i32
    %ku_step_2_a_s, %ku_step_2_a = "atlas.virtual_dma_load_fp8"(%ku_step_1_w_s, %ku_step_2_ap, %ku_step_2_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_2_w_s, %ku_step_2_w = "atlas.virtual_dma_load_fp8"(%ku_step_2_a_s, %ku_step_2_wp, %ku_step_2_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_3_a_offset = arith.constant 1024 : i32
    %ku_step_3_w_offset = arith.constant 1024 : i32
    %ku_step_3_ap = arith.addi %ku_step_2_ap, %ku_step_3_a_offset : i32
    %ku_step_3_wp = arith.addi %ku_step_2_wp, %ku_step_3_w_offset : i32
    %ku_step_3_bytes = arith.constant 1024 : i32
    %ku_step_3_a_s, %ku_step_3_a = "atlas.virtual_dma_load_fp8"(%ku_step_2_w_s, %ku_step_3_ap, %ku_step_3_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_3_w_s, %ku_step_3_w = "atlas.virtual_dma_load_fp8"(%ku_step_3_a_s, %ku_step_3_wp, %ku_step_3_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_0_weight_s, %ku_step_0_weight = "atlas.virtual_mxu_load_weight"(%ku_step_3_w_s, %ku_step_0_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_0_seed_s, %ku_step_0_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_0_weight_s, %ku_value) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_0_dot_s, %ku_step_0_acc = "atlas.virtual_mxu_accumulate"(%ku_step_0_seed_s, %ku_step_0_a, %ku_step_0_weight, %ku_step_0_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_0_result_s, %ku_step_0_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_0_dot_s, %ku_step_0_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_1_weight_s, %ku_step_1_weight = "atlas.virtual_mxu_load_weight"(%ku_step_0_result_s, %ku_step_1_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_1_seed_s, %ku_step_1_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_1_weight_s, %ku_step_0_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_1_dot_s, %ku_step_1_acc = "atlas.virtual_mxu_accumulate"(%ku_step_1_seed_s, %ku_step_1_a, %ku_step_1_weight, %ku_step_1_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_1_result_s, %ku_step_1_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_1_dot_s, %ku_step_1_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_2_weight_s, %ku_step_2_weight = "atlas.virtual_mxu_load_weight"(%ku_step_1_result_s, %ku_step_2_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_2_seed_s, %ku_step_2_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_2_weight_s, %ku_step_1_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_2_dot_s, %ku_step_2_acc = "atlas.virtual_mxu_accumulate"(%ku_step_2_seed_s, %ku_step_2_a, %ku_step_2_weight, %ku_step_2_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_2_result_s, %ku_step_2_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_2_dot_s, %ku_step_2_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_3_weight_s, %ku_step_3_weight = "atlas.virtual_mxu_load_weight"(%ku_step_2_result_s, %ku_step_3_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_3_seed_s, %ku_step_3_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_3_weight_s, %ku_step_2_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_3_dot_s, %ku_step_3_acc = "atlas.virtual_mxu_accumulate"(%ku_step_3_seed_s, %ku_step_3_a, %ku_step_3_weight, %ku_step_3_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_3_result_s, %ku_step_3_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_3_dot_s, %ku_step_3_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_4_a_offset = arith.constant 4096 : i32
    %ku_step_4_w_offset = arith.constant 4096 : i32
    %ku_step_4_ap = arith.addi %ku_ap, %ku_step_4_a_offset : i32
    %ku_step_4_wp = arith.addi %ku_wp, %ku_step_4_w_offset : i32
    %ku_step_4_bytes = arith.constant 1024 : i32
    %ku_step_4_a_s, %ku_step_4_a = "atlas.virtual_dma_load_fp8"(%ku_step_3_result_s, %ku_step_4_ap, %ku_step_4_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_4_w_s, %ku_step_4_w = "atlas.virtual_dma_load_fp8"(%ku_step_4_a_s, %ku_step_4_wp, %ku_step_4_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_5_a_offset = arith.constant 1024 : i32
    %ku_step_5_w_offset = arith.constant 1024 : i32
    %ku_step_5_ap = arith.addi %ku_step_4_ap, %ku_step_5_a_offset : i32
    %ku_step_5_wp = arith.addi %ku_step_4_wp, %ku_step_5_w_offset : i32
    %ku_step_5_bytes = arith.constant 1024 : i32
    %ku_step_5_a_s, %ku_step_5_a = "atlas.virtual_dma_load_fp8"(%ku_step_4_w_s, %ku_step_5_ap, %ku_step_5_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_5_w_s, %ku_step_5_w = "atlas.virtual_dma_load_fp8"(%ku_step_5_a_s, %ku_step_5_wp, %ku_step_5_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_6_a_offset = arith.constant 1024 : i32
    %ku_step_6_w_offset = arith.constant 1024 : i32
    %ku_step_6_ap = arith.addi %ku_step_5_ap, %ku_step_6_a_offset : i32
    %ku_step_6_wp = arith.addi %ku_step_5_wp, %ku_step_6_w_offset : i32
    %ku_step_6_bytes = arith.constant 1024 : i32
    %ku_step_6_a_s, %ku_step_6_a = "atlas.virtual_dma_load_fp8"(%ku_step_5_w_s, %ku_step_6_ap, %ku_step_6_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_6_w_s, %ku_step_6_w = "atlas.virtual_dma_load_fp8"(%ku_step_6_a_s, %ku_step_6_wp, %ku_step_6_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_7_a_offset = arith.constant 1024 : i32
    %ku_step_7_w_offset = arith.constant 1024 : i32
    %ku_step_7_ap = arith.addi %ku_step_6_ap, %ku_step_7_a_offset : i32
    %ku_step_7_wp = arith.addi %ku_step_6_wp, %ku_step_7_w_offset : i32
    %ku_step_7_bytes = arith.constant 1024 : i32
    %ku_step_7_a_s, %ku_step_7_a = "atlas.virtual_dma_load_fp8"(%ku_step_6_w_s, %ku_step_7_ap, %ku_step_7_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_7_w_s, %ku_step_7_w = "atlas.virtual_dma_load_fp8"(%ku_step_7_a_s, %ku_step_7_wp, %ku_step_7_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_4_weight_s, %ku_step_4_weight = "atlas.virtual_mxu_load_weight"(%ku_step_7_w_s, %ku_step_4_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_4_seed_s, %ku_step_4_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_4_weight_s, %ku_step_3_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_4_dot_s, %ku_step_4_acc = "atlas.virtual_mxu_accumulate"(%ku_step_4_seed_s, %ku_step_4_a, %ku_step_4_weight, %ku_step_4_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_4_result_s, %ku_step_4_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_4_dot_s, %ku_step_4_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_5_weight_s, %ku_step_5_weight = "atlas.virtual_mxu_load_weight"(%ku_step_4_result_s, %ku_step_5_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_5_seed_s, %ku_step_5_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_5_weight_s, %ku_step_4_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_5_dot_s, %ku_step_5_acc = "atlas.virtual_mxu_accumulate"(%ku_step_5_seed_s, %ku_step_5_a, %ku_step_5_weight, %ku_step_5_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_5_result_s, %ku_step_5_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_5_dot_s, %ku_step_5_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_6_weight_s, %ku_step_6_weight = "atlas.virtual_mxu_load_weight"(%ku_step_5_result_s, %ku_step_6_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_6_seed_s, %ku_step_6_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_6_weight_s, %ku_step_5_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_6_dot_s, %ku_step_6_acc = "atlas.virtual_mxu_accumulate"(%ku_step_6_seed_s, %ku_step_6_a, %ku_step_6_weight, %ku_step_6_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_6_result_s, %ku_step_6_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_6_dot_s, %ku_step_6_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_7_weight_s, %ku_step_7_weight = "atlas.virtual_mxu_load_weight"(%ku_step_6_result_s, %ku_step_7_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_7_seed_s, %ku_step_7_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_7_weight_s, %ku_step_6_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_7_dot_s, %ku_step_7_acc = "atlas.virtual_mxu_accumulate"(%ku_step_7_seed_s, %ku_step_7_a, %ku_step_7_weight, %ku_step_7_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_7_result_s, %ku_step_7_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_7_dot_s, %ku_step_7_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_stride = arith.constant 1 : i32
    %ku_a_stride = arith.constant 8192 : i32
    %ku_w_stride = arith.constant 8192 : i32
    %ku_next = arith.addi %ku, %ku_stride : i32
    %ku_an = arith.addi %ku_ap, %ku_a_stride : i32
    %ku_wn = arith.addi %ku_wp, %ku_w_stride : i32
    cf.br ^ku_header(%ku_step_7_result_s, %ku_next, %ku_an, %ku_wn, %ku_step_7_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^ku_tail(%kut: !atlas.virtual_state, %kt_value: !atlas.virtual_bf16):
    cf.br ^store(%kut, %kt_value : !atlas.virtual_state, !atlas.virtual_bf16)
  ^store(%ss: !atlas.virtual_state, %result: !atlas.virtual_bf16):
    %out_bytes = arith.constant 2048 : i32
    %stored = "atlas.virtual_dma_store_bf16"(%ss, %result, %y_initial, %out_bytes)  : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    cf.br ^m_next(%stored : !atlas.virtual_state)
  ^m_next(%mn: !atlas.virtual_state):
    cf.br ^done(%mn : !atlas.virtual_state)
  ^done(%end: !atlas.virtual_state):
    return %end : !atlas.virtual_state
  }
  func.func @second() -> !atlas.virtual_state attributes {atlas.retain_bf16_accumulators, atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415986688 : i64, atlas.output_dram_bytes = 2048 : i64} {
    %start = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %zero_m = arith.constant 0 : i32
    %a_initial = arith.constant -1879048192 : i32
    %w_initial = arith.constant -1879031808 : i32
    %y_initial = arith.constant -1878980608 : i32
    cf.br ^batch_body(%start : !atlas.virtual_state)
  ^batch_body(%batch_start: !atlas.virtual_state):
    cf.br ^m_body(%batch_start : !atlas.virtual_state)
  ^m_body(%mb: !atlas.virtual_state):
    %zero_n = arith.constant 0 : i32
    cf.br ^n_body(%mb : !atlas.virtual_state)
  ^n_body(%nb: !atlas.virtual_state):
    %first_bytes = arith.constant 1024 : i32
    %first_a_s, %first_a = "atlas.virtual_dma_load_fp8"(%nb, %a_initial, %first_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_w_s, %first_w = "atlas.virtual_dma_load_fp8"(%first_a_s, %w_initial, %first_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_weight_s, %first_weight = "atlas.virtual_mxu_load_weight"(%first_w_s, %first_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %first_dot_s, %first_acc = "atlas.virtual_mxu_reset"(%first_weight_s, %first_a, %first_weight)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %first_result_s, %first_result = "atlas.virtual_mxu_readout_bf16"(%first_dot_s, %first_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %zero_k = arith.constant 0 : i32
    %a_step = arith.constant 1024 : i32
    %w_step = arith.constant 1024 : i32
    %afirst = arith.addi %a_initial, %a_step : i32
    %wfirst = arith.addi %w_initial, %w_step : i32
    cf.br ^ku_header(%first_result_s, %zero_k, %afirst, %wfirst, %first_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^ku_header(%kus: !atlas.virtual_state, %ku: i32, %ku_ap: i32, %ku_wp: i32, %ku_value: !atlas.virtual_bf16):
    %ku_count = arith.constant 1 : i32
    %ku_more = arith.cmpi ult, %ku, %ku_count : i32
    cf.cond_br %ku_more, ^ku_body(%kus : !atlas.virtual_state), ^ku_tail(%kus, %ku_value : !atlas.virtual_state, !atlas.virtual_bf16)
  ^ku_body(%kub: !atlas.virtual_state):
    %ku_step_0_bytes = arith.constant 1024 : i32
    %ku_step_0_a_s, %ku_step_0_a = "atlas.virtual_dma_load_fp8"(%kub, %ku_ap, %ku_step_0_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_0_w_s, %ku_step_0_w = "atlas.virtual_dma_load_fp8"(%ku_step_0_a_s, %ku_wp, %ku_step_0_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_1_a_offset = arith.constant 1024 : i32
    %ku_step_1_w_offset = arith.constant 1024 : i32
    %ku_step_1_ap = arith.addi %ku_ap, %ku_step_1_a_offset : i32
    %ku_step_1_wp = arith.addi %ku_wp, %ku_step_1_w_offset : i32
    %ku_step_1_bytes = arith.constant 1024 : i32
    %ku_step_1_a_s, %ku_step_1_a = "atlas.virtual_dma_load_fp8"(%ku_step_0_w_s, %ku_step_1_ap, %ku_step_1_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_1_w_s, %ku_step_1_w = "atlas.virtual_dma_load_fp8"(%ku_step_1_a_s, %ku_step_1_wp, %ku_step_1_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_2_a_offset = arith.constant 1024 : i32
    %ku_step_2_w_offset = arith.constant 1024 : i32
    %ku_step_2_ap = arith.addi %ku_step_1_ap, %ku_step_2_a_offset : i32
    %ku_step_2_wp = arith.addi %ku_step_1_wp, %ku_step_2_w_offset : i32
    %ku_step_2_bytes = arith.constant 1024 : i32
    %ku_step_2_a_s, %ku_step_2_a = "atlas.virtual_dma_load_fp8"(%ku_step_1_w_s, %ku_step_2_ap, %ku_step_2_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_2_w_s, %ku_step_2_w = "atlas.virtual_dma_load_fp8"(%ku_step_2_a_s, %ku_step_2_wp, %ku_step_2_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_3_a_offset = arith.constant 1024 : i32
    %ku_step_3_w_offset = arith.constant 1024 : i32
    %ku_step_3_ap = arith.addi %ku_step_2_ap, %ku_step_3_a_offset : i32
    %ku_step_3_wp = arith.addi %ku_step_2_wp, %ku_step_3_w_offset : i32
    %ku_step_3_bytes = arith.constant 1024 : i32
    %ku_step_3_a_s, %ku_step_3_a = "atlas.virtual_dma_load_fp8"(%ku_step_2_w_s, %ku_step_3_ap, %ku_step_3_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_3_w_s, %ku_step_3_w = "atlas.virtual_dma_load_fp8"(%ku_step_3_a_s, %ku_step_3_wp, %ku_step_3_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_0_weight_s, %ku_step_0_weight = "atlas.virtual_mxu_load_weight"(%ku_step_3_w_s, %ku_step_0_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_0_seed_s, %ku_step_0_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_0_weight_s, %ku_value) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_0_dot_s, %ku_step_0_acc = "atlas.virtual_mxu_accumulate"(%ku_step_0_seed_s, %ku_step_0_a, %ku_step_0_weight, %ku_step_0_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_0_result_s, %ku_step_0_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_0_dot_s, %ku_step_0_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_1_weight_s, %ku_step_1_weight = "atlas.virtual_mxu_load_weight"(%ku_step_0_result_s, %ku_step_1_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_1_seed_s, %ku_step_1_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_1_weight_s, %ku_step_0_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_1_dot_s, %ku_step_1_acc = "atlas.virtual_mxu_accumulate"(%ku_step_1_seed_s, %ku_step_1_a, %ku_step_1_weight, %ku_step_1_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_1_result_s, %ku_step_1_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_1_dot_s, %ku_step_1_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_2_weight_s, %ku_step_2_weight = "atlas.virtual_mxu_load_weight"(%ku_step_1_result_s, %ku_step_2_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_2_seed_s, %ku_step_2_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_2_weight_s, %ku_step_1_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_2_dot_s, %ku_step_2_acc = "atlas.virtual_mxu_accumulate"(%ku_step_2_seed_s, %ku_step_2_a, %ku_step_2_weight, %ku_step_2_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_2_result_s, %ku_step_2_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_2_dot_s, %ku_step_2_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_3_weight_s, %ku_step_3_weight = "atlas.virtual_mxu_load_weight"(%ku_step_2_result_s, %ku_step_3_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_3_seed_s, %ku_step_3_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_3_weight_s, %ku_step_2_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_3_dot_s, %ku_step_3_acc = "atlas.virtual_mxu_accumulate"(%ku_step_3_seed_s, %ku_step_3_a, %ku_step_3_weight, %ku_step_3_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_3_result_s, %ku_step_3_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_3_dot_s, %ku_step_3_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_4_a_offset = arith.constant 4096 : i32
    %ku_step_4_w_offset = arith.constant 4096 : i32
    %ku_step_4_ap = arith.addi %ku_ap, %ku_step_4_a_offset : i32
    %ku_step_4_wp = arith.addi %ku_wp, %ku_step_4_w_offset : i32
    %ku_step_4_bytes = arith.constant 1024 : i32
    %ku_step_4_a_s, %ku_step_4_a = "atlas.virtual_dma_load_fp8"(%ku_step_3_result_s, %ku_step_4_ap, %ku_step_4_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_4_w_s, %ku_step_4_w = "atlas.virtual_dma_load_fp8"(%ku_step_4_a_s, %ku_step_4_wp, %ku_step_4_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_5_a_offset = arith.constant 1024 : i32
    %ku_step_5_w_offset = arith.constant 1024 : i32
    %ku_step_5_ap = arith.addi %ku_step_4_ap, %ku_step_5_a_offset : i32
    %ku_step_5_wp = arith.addi %ku_step_4_wp, %ku_step_5_w_offset : i32
    %ku_step_5_bytes = arith.constant 1024 : i32
    %ku_step_5_a_s, %ku_step_5_a = "atlas.virtual_dma_load_fp8"(%ku_step_4_w_s, %ku_step_5_ap, %ku_step_5_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_5_w_s, %ku_step_5_w = "atlas.virtual_dma_load_fp8"(%ku_step_5_a_s, %ku_step_5_wp, %ku_step_5_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_6_a_offset = arith.constant 1024 : i32
    %ku_step_6_w_offset = arith.constant 1024 : i32
    %ku_step_6_ap = arith.addi %ku_step_5_ap, %ku_step_6_a_offset : i32
    %ku_step_6_wp = arith.addi %ku_step_5_wp, %ku_step_6_w_offset : i32
    %ku_step_6_bytes = arith.constant 1024 : i32
    %ku_step_6_a_s, %ku_step_6_a = "atlas.virtual_dma_load_fp8"(%ku_step_5_w_s, %ku_step_6_ap, %ku_step_6_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_6_w_s, %ku_step_6_w = "atlas.virtual_dma_load_fp8"(%ku_step_6_a_s, %ku_step_6_wp, %ku_step_6_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_7_a_offset = arith.constant 1024 : i32
    %ku_step_7_w_offset = arith.constant 1024 : i32
    %ku_step_7_ap = arith.addi %ku_step_6_ap, %ku_step_7_a_offset : i32
    %ku_step_7_wp = arith.addi %ku_step_6_wp, %ku_step_7_w_offset : i32
    %ku_step_7_bytes = arith.constant 1024 : i32
    %ku_step_7_a_s, %ku_step_7_a = "atlas.virtual_dma_load_fp8"(%ku_step_6_w_s, %ku_step_7_ap, %ku_step_7_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_7_w_s, %ku_step_7_w = "atlas.virtual_dma_load_fp8"(%ku_step_7_a_s, %ku_step_7_wp, %ku_step_7_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_4_weight_s, %ku_step_4_weight = "atlas.virtual_mxu_load_weight"(%ku_step_7_w_s, %ku_step_4_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_4_seed_s, %ku_step_4_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_4_weight_s, %ku_step_3_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_4_dot_s, %ku_step_4_acc = "atlas.virtual_mxu_accumulate"(%ku_step_4_seed_s, %ku_step_4_a, %ku_step_4_weight, %ku_step_4_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_4_result_s, %ku_step_4_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_4_dot_s, %ku_step_4_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_5_weight_s, %ku_step_5_weight = "atlas.virtual_mxu_load_weight"(%ku_step_4_result_s, %ku_step_5_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_5_seed_s, %ku_step_5_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_5_weight_s, %ku_step_4_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_5_dot_s, %ku_step_5_acc = "atlas.virtual_mxu_accumulate"(%ku_step_5_seed_s, %ku_step_5_a, %ku_step_5_weight, %ku_step_5_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_5_result_s, %ku_step_5_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_5_dot_s, %ku_step_5_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_6_weight_s, %ku_step_6_weight = "atlas.virtual_mxu_load_weight"(%ku_step_5_result_s, %ku_step_6_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_6_seed_s, %ku_step_6_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_6_weight_s, %ku_step_5_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_6_dot_s, %ku_step_6_acc = "atlas.virtual_mxu_accumulate"(%ku_step_6_seed_s, %ku_step_6_a, %ku_step_6_weight, %ku_step_6_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_6_result_s, %ku_step_6_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_6_dot_s, %ku_step_6_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_7_weight_s, %ku_step_7_weight = "atlas.virtual_mxu_load_weight"(%ku_step_6_result_s, %ku_step_7_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %ku_step_7_seed_s, %ku_step_7_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_7_weight_s, %ku_step_6_result) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_7_dot_s, %ku_step_7_acc = "atlas.virtual_mxu_accumulate"(%ku_step_7_seed_s, %ku_step_7_a, %ku_step_7_weight, %ku_step_7_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %ku_step_7_result_s, %ku_step_7_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_7_dot_s, %ku_step_7_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_stride = arith.constant 1 : i32
    %ku_a_stride = arith.constant 8192 : i32
    %ku_w_stride = arith.constant 8192 : i32
    %ku_next = arith.addi %ku, %ku_stride : i32
    %ku_an = arith.addi %ku_ap, %ku_a_stride : i32
    %ku_wn = arith.addi %ku_wp, %ku_w_stride : i32
    cf.br ^ku_header(%ku_step_7_result_s, %ku_next, %ku_an, %ku_wn, %ku_step_7_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^ku_tail(%kut: !atlas.virtual_state, %kt_value: !atlas.virtual_bf16):
    cf.br ^store(%kut, %kt_value : !atlas.virtual_state, !atlas.virtual_bf16)
  ^store(%ss: !atlas.virtual_state, %result: !atlas.virtual_bf16):
    %out_bytes = arith.constant 2048 : i32
    %stored = "atlas.virtual_dma_store_bf16"(%ss, %result, %y_initial, %out_bytes)  : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    cf.br ^m_next(%stored : !atlas.virtual_state)
  ^m_next(%mn: !atlas.virtual_state):
    cf.br ^done(%mn : !atlas.virtual_state)
  ^done(%end: !atlas.virtual_state):
    return %end : !atlas.virtual_state
  }
}
