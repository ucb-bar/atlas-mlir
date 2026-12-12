module attributes {atlas.program_entries = ["first", "second"]} {
  func.func @first() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415984640 : i64, atlas.output_dram_bytes = 2048 : i64} {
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
    cf.br ^k_header(%first_result_s, %zero_k, %afirst, %wfirst, %first_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^k_header(%ks: !atlas.virtual_state, %k: i32, %ap: i32, %wp: i32, %carried: !atlas.virtual_bf16):
    %k_count = arith.constant 2 : i32
    %k_more = arith.cmpi ult, %k, %k_count : i32
    cf.cond_br %k_more, ^k_body(%ks : !atlas.virtual_state), ^store(%ks, %carried : !atlas.virtual_state, !atlas.virtual_bf16)
  ^k_body(%kb: !atlas.virtual_state):
    %step_bytes = arith.constant 1024 : i32
    %step_a_s, %step_a = "atlas.virtual_dma_load_fp8"(%kb, %ap, %step_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %step_w_s, %step_w = "atlas.virtual_dma_load_fp8"(%step_a_s, %wp, %step_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %step_weight_s, %step_weight = "atlas.virtual_mxu_load_weight"(%step_w_s, %step_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %step_seed_s, %step_seed = "atlas.virtual_mxu_load_acc_bf16"(%step_weight_s, %carried) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %step_dot_s, %step_acc = "atlas.virtual_mxu_accumulate"(%step_seed_s, %step_a, %step_weight, %step_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %step_result_s, %step_result = "atlas.virtual_mxu_readout_bf16"(%step_dot_s, %step_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %one_k = arith.constant 1 : i32
    %step_a_stride = arith.constant 1024 : i32
    %step_w_stride = arith.constant 1024 : i32
    %kn = arith.addi %k, %one_k : i32
    %an = arith.addi %ap, %step_a_stride : i32
    %wn = arith.addi %wp, %step_w_stride : i32
    cf.br ^k_header(%step_result_s, %kn, %an, %wn, %step_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^store(%ss: !atlas.virtual_state, %result: !atlas.virtual_bf16):
    %out_bytes = arith.constant 2048 : i32
    %stored = "atlas.virtual_dma_store_bf16"(%ss, %result, %y_initial, %out_bytes)  : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    cf.br ^m_next(%stored : !atlas.virtual_state)
  ^m_next(%mn: !atlas.virtual_state):
    cf.br ^done(%mn : !atlas.virtual_state)
  ^done(%end: !atlas.virtual_state):
    return %end : !atlas.virtual_state
  }
  func.func @second() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2415986688 : i64, atlas.output_dram_bytes = 2048 : i64} {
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
    cf.br ^k_header(%first_result_s, %zero_k, %afirst, %wfirst, %first_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^k_header(%ks: !atlas.virtual_state, %k: i32, %ap: i32, %wp: i32, %carried: !atlas.virtual_bf16):
    %k_count = arith.constant 2 : i32
    %k_more = arith.cmpi ult, %k, %k_count : i32
    cf.cond_br %k_more, ^k_body(%ks : !atlas.virtual_state), ^store(%ks, %carried : !atlas.virtual_state, !atlas.virtual_bf16)
  ^k_body(%kb: !atlas.virtual_state):
    %step_bytes = arith.constant 1024 : i32
    %step_a_s, %step_a = "atlas.virtual_dma_load_fp8"(%kb, %ap, %step_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %step_w_s, %step_w = "atlas.virtual_dma_load_fp8"(%step_a_s, %wp, %step_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %step_weight_s, %step_weight = "atlas.virtual_mxu_load_weight"(%step_w_s, %step_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %step_seed_s, %step_seed = "atlas.virtual_mxu_load_acc_bf16"(%step_weight_s, %carried) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %step_dot_s, %step_acc = "atlas.virtual_mxu_accumulate"(%step_seed_s, %step_a, %step_weight, %step_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %step_result_s, %step_result = "atlas.virtual_mxu_readout_bf16"(%step_dot_s, %step_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %one_k = arith.constant 1 : i32
    %step_a_stride = arith.constant 1024 : i32
    %step_w_stride = arith.constant 1024 : i32
    %kn = arith.addi %k, %one_k : i32
    %an = arith.addi %ap, %step_a_stride : i32
    %wn = arith.addi %wp, %step_w_stride : i32
    cf.br ^k_header(%step_result_s, %kn, %an, %wn, %step_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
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
