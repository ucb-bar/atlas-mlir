// Compiler-generated MXU1 counted qlinear M64 N64 K768; no hand tile schedule.
// The list scheduler must keep protected DMA address scalars within 17 registers.
builtin.module {
  func.func @looped_matmul() -> !atlas.virtual_state attributes {atlas.retain_bf16_accumulators, atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2416021504 : i64, atlas.output_dram_bytes = 10240 : i64} {
    %start = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %restore_data = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch", atlas.exponent_scratch = "data"} : () -> !atlas.virtual_spill
    %restore_lhs = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch", atlas.exponent_scratch = "lhs"} : () -> !atlas.virtual_spill
    %restore_rhs = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch", atlas.exponent_scratch = "rhs"} : () -> !atlas.virtual_spill
    %restore_status = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch", atlas.exponent_scratch = "status"} : () -> !atlas.virtual_spill
    %restore_zero = "atlas.virtual_vpu_splat"() {bits = 0 : i32} : () -> !atlas.virtual_bf16
    %restore_status_start = "atlas.virtual_save"(%start, %restore_status, %restore_zero) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %restore_mask_left = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %restore_mask_right = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %restore_factor_lhs = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %restore_factor_rhs0 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %restore_factor_rhs1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"} : () -> !atlas.virtual_spill
    %restore_ones = "atlas.virtual_vpu_splat"() {bits = 16256 : i32} : () -> !atlas.virtual_bf16
    %restore_mask_s = "atlas.virtual_save"(%restore_status_start, %restore_mask_left, %restore_ones) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %restore_mask_c = arith.constant 256 : i32
    cf.br ^restore_mask_header(%restore_mask_s, %restore_mask_c : !atlas.virtual_state, i32)
  ^restore_mask_header(%restore_mask_s_1: !atlas.virtual_state, %restore_mask_i: i32):
    %restore_mask_c_1 = arith.constant 512 : i32
    %restore_mask_cmp = arith.cmpi ult, %restore_mask_i, %restore_mask_c_1 : i32
    cf.cond_br %restore_mask_cmp, ^restore_mask_body(%restore_mask_s_1 : !atlas.virtual_state), ^restore_mask_done(%restore_mask_s_1 : !atlas.virtual_state)
  ^restore_mask_body(%restore_mask_b: !atlas.virtual_state):
    %restore_mask_c_2 = arith.constant 511 : i32
    %restore_mask_andi = arith.andi %restore_mask_i, %restore_mask_c_2 : i32
    %restore_mask_c_3 = arith.constant 0 : i32
    %restore_mask_s_2 = "atlas.virtual_slot_store"(%restore_mask_b, %restore_mask_left, %restore_mask_c_3, %restore_mask_andi) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    %restore_mask_c_4 = arith.constant 1 : i32
    %restore_mask_addi = arith.addi %restore_mask_i, %restore_mask_c_4 : i32
    cf.br ^restore_mask_header(%restore_mask_s_2, %restore_mask_addi : !atlas.virtual_state, i32)
  ^restore_mask_done(%restore_mask_d: !atlas.virtual_state):
    %restore_mask_s_3, %restore_mask_v = "atlas.virtual_restore"(%restore_mask_d, %restore_mask_left) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %restore_mask_right_1 = "atlas.virtual_vpu_binary"(%restore_ones, %restore_mask_v) {kind = "sub"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %restore_mask_s_4 = "atlas.virtual_save"(%restore_mask_s_3, %restore_mask_right, %restore_mask_right_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    cf.br ^restore_ready(%restore_mask_s_4 : !atlas.virtual_state)
  ^restore_ready(%restore_start: !atlas.virtual_state):
    cf.br ^batch_body(%restore_start : !atlas.virtual_state)
  ^batch_body(%batch_start: !atlas.virtual_state):
    %zero_m = arith.constant 0 : i32
    %a_initial = arith.constant -1879048192 : i32
    %y_initial = arith.constant -1878945792 : i32
    cf.br ^m_header(%batch_start, %zero_m, %a_initial, %y_initial : !atlas.virtual_state, i32, i32, i32)
  ^m_header(%ms: !atlas.virtual_state, %m: i32, %arow: i32, %yrow: i32):
    %m_count = arith.constant 2 : i32
    %m_more = arith.cmpi ult, %m, %m_count : i32
    cf.cond_br %m_more, ^m_body(%ms : !atlas.virtual_state), ^done(%ms : !atlas.virtual_state)
  ^m_body(%mb: !atlas.virtual_state):
    %w_initial = arith.constant -1878999040 : i32
    %zero_n = arith.constant 0 : i32
    cf.br ^n_header(%mb, %zero_n, %w_initial, %yrow : !atlas.virtual_state, i32, i32, i32)
  ^n_header(%ns: !atlas.virtual_state, %n: i32, %wrow: i32, %ytile: i32):
    %n_count = arith.constant 2 : i32
    %n_more = arith.cmpi ult, %n, %n_count : i32
    cf.cond_br %n_more, ^n_body(%ns : !atlas.virtual_state), ^m_next(%ns : !atlas.virtual_state)
  ^n_body(%nb: !atlas.virtual_state):
    %first_bytes = arith.constant 1024 : i32
    %first_a_s, %first_a = "atlas.virtual_dma_load_fp8"(%nb, %arow, %first_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_bytes_1 = arith.constant 1024 : i32
    %first_w_s, %first_w = "atlas.virtual_dma_load_fp8"(%first_a_s, %wrow, %first_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_weight_s, %first_weight = "atlas.virtual_mxu_load_weight"(%first_w_s, %first_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %first_dot_s, %first_acc = "atlas.virtual_mxu_reset"(%first_weight_s, %first_a, %first_weight) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %first_result_s, %first_result = "atlas.virtual_mxu_readout_bf16"(%first_dot_s, %first_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %a_step = arith.constant 1024 : i32
    %afirst = arith.addi %arow, %a_step : i32
    %w_step = arith.constant 1024 : i32
    %wfirst = arith.addi %wrow, %w_step : i32
    %zero_k = arith.constant 0 : i32
    cf.br ^ku_header(%first_result_s, %zero_k, %afirst, %wfirst, %first_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^ku_header(%kus: !atlas.virtual_state, %ku: i32, %ku_ap: i32, %ku_wp: i32, %ku_value: !atlas.virtual_bf16):
    %ku_count = arith.constant 2 : i32
    %ku_more = arith.cmpi ult, %ku, %ku_count : i32
    cf.cond_br %ku_more, ^ku_body(%kus : !atlas.virtual_state), ^ku_tail(%kus, %ku_value : !atlas.virtual_state, !atlas.virtual_bf16)
  ^ku_body(%kub: !atlas.virtual_state):
    %ku_step_0_bytes = arith.constant 1024 : i32
    %ku_step_0_a_s, %ku_step_0_a = "atlas.virtual_dma_load_fp8"(%kub, %ku_ap, %ku_step_0_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_0_bytes_1 = arith.constant 1024 : i32
    %ku_step_0_w_s, %ku_step_0_w = "atlas.virtual_dma_load_fp8"(%ku_step_0_a_s, %ku_wp, %ku_step_0_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_1_a_offset = arith.constant 1024 : i32
    %ku_step_1_ap = arith.addi %ku_ap, %ku_step_1_a_offset : i32
    %ku_step_1_w_offset = arith.constant 1024 : i32
    %ku_step_1_wp = arith.addi %ku_wp, %ku_step_1_w_offset : i32
    %ku_step_1_bytes = arith.constant 1024 : i32
    %ku_step_1_a_s, %ku_step_1_a = "atlas.virtual_dma_load_fp8"(%ku_step_0_w_s, %ku_step_1_ap, %ku_step_1_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_1_bytes_1 = arith.constant 1024 : i32
    %ku_step_1_w_s, %ku_step_1_w = "atlas.virtual_dma_load_fp8"(%ku_step_1_a_s, %ku_step_1_wp, %ku_step_1_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_2_a_offset = arith.constant 1024 : i32
    %ku_step_2_ap = arith.addi %ku_step_1_ap, %ku_step_2_a_offset : i32
    %ku_step_2_w_offset = arith.constant 1024 : i32
    %ku_step_2_wp = arith.addi %ku_step_1_wp, %ku_step_2_w_offset : i32
    %ku_step_2_bytes = arith.constant 1024 : i32
    %ku_step_2_a_s, %ku_step_2_a = "atlas.virtual_dma_load_fp8"(%ku_step_1_w_s, %ku_step_2_ap, %ku_step_2_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_2_bytes_1 = arith.constant 1024 : i32
    %ku_step_2_w_s, %ku_step_2_w = "atlas.virtual_dma_load_fp8"(%ku_step_2_a_s, %ku_step_2_wp, %ku_step_2_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_3_a_offset = arith.constant 1024 : i32
    %ku_step_3_ap = arith.addi %ku_step_2_ap, %ku_step_3_a_offset : i32
    %ku_step_3_w_offset = arith.constant 1024 : i32
    %ku_step_3_wp = arith.addi %ku_step_2_wp, %ku_step_3_w_offset : i32
    %ku_step_3_bytes = arith.constant 1024 : i32
    %ku_step_3_a_s, %ku_step_3_a = "atlas.virtual_dma_load_fp8"(%ku_step_2_w_s, %ku_step_3_ap, %ku_step_3_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_3_bytes_1 = arith.constant 1024 : i32
    %ku_step_3_w_s, %ku_step_3_w = "atlas.virtual_dma_load_fp8"(%ku_step_3_a_s, %ku_step_3_wp, %ku_step_3_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_0_weight_s, %ku_step_0_weight = "atlas.virtual_mxu_load_weight"(%ku_step_3_w_s, %ku_step_0_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_0_seed_s, %ku_step_0_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_0_weight_s, %ku_value) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_0_dot_s, %ku_step_0_acc = "atlas.virtual_mxu_accumulate"(%ku_step_0_seed_s, %ku_step_0_a, %ku_step_0_weight, %ku_step_0_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_0_result_s, %ku_step_0_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_0_dot_s, %ku_step_0_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_1_weight_s, %ku_step_1_weight = "atlas.virtual_mxu_load_weight"(%ku_step_0_result_s, %ku_step_1_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_1_seed_s, %ku_step_1_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_1_weight_s, %ku_step_0_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_1_dot_s, %ku_step_1_acc = "atlas.virtual_mxu_accumulate"(%ku_step_1_seed_s, %ku_step_1_a, %ku_step_1_weight, %ku_step_1_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_1_result_s, %ku_step_1_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_1_dot_s, %ku_step_1_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_2_weight_s, %ku_step_2_weight = "atlas.virtual_mxu_load_weight"(%ku_step_1_result_s, %ku_step_2_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_2_seed_s, %ku_step_2_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_2_weight_s, %ku_step_1_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_2_dot_s, %ku_step_2_acc = "atlas.virtual_mxu_accumulate"(%ku_step_2_seed_s, %ku_step_2_a, %ku_step_2_weight, %ku_step_2_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_2_result_s, %ku_step_2_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_2_dot_s, %ku_step_2_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_3_weight_s, %ku_step_3_weight = "atlas.virtual_mxu_load_weight"(%ku_step_2_result_s, %ku_step_3_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_3_seed_s, %ku_step_3_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_3_weight_s, %ku_step_2_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_3_dot_s, %ku_step_3_acc = "atlas.virtual_mxu_accumulate"(%ku_step_3_seed_s, %ku_step_3_a, %ku_step_3_weight, %ku_step_3_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_3_result_s, %ku_step_3_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_3_dot_s, %ku_step_3_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_4_a_offset = arith.constant 4096 : i32
    %ku_step_4_ap = arith.addi %ku_ap, %ku_step_4_a_offset : i32
    %ku_step_4_w_offset = arith.constant 4096 : i32
    %ku_step_4_wp = arith.addi %ku_wp, %ku_step_4_w_offset : i32
    %ku_step_4_bytes = arith.constant 1024 : i32
    %ku_step_4_a_s, %ku_step_4_a = "atlas.virtual_dma_load_fp8"(%ku_step_3_result_s, %ku_step_4_ap, %ku_step_4_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_4_bytes_1 = arith.constant 1024 : i32
    %ku_step_4_w_s, %ku_step_4_w = "atlas.virtual_dma_load_fp8"(%ku_step_4_a_s, %ku_step_4_wp, %ku_step_4_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_5_a_offset = arith.constant 1024 : i32
    %ku_step_5_ap = arith.addi %ku_step_4_ap, %ku_step_5_a_offset : i32
    %ku_step_5_w_offset = arith.constant 1024 : i32
    %ku_step_5_wp = arith.addi %ku_step_4_wp, %ku_step_5_w_offset : i32
    %ku_step_5_bytes = arith.constant 1024 : i32
    %ku_step_5_a_s, %ku_step_5_a = "atlas.virtual_dma_load_fp8"(%ku_step_4_w_s, %ku_step_5_ap, %ku_step_5_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_5_bytes_1 = arith.constant 1024 : i32
    %ku_step_5_w_s, %ku_step_5_w = "atlas.virtual_dma_load_fp8"(%ku_step_5_a_s, %ku_step_5_wp, %ku_step_5_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_6_a_offset = arith.constant 1024 : i32
    %ku_step_6_ap = arith.addi %ku_step_5_ap, %ku_step_6_a_offset : i32
    %ku_step_6_w_offset = arith.constant 1024 : i32
    %ku_step_6_wp = arith.addi %ku_step_5_wp, %ku_step_6_w_offset : i32
    %ku_step_6_bytes = arith.constant 1024 : i32
    %ku_step_6_a_s, %ku_step_6_a = "atlas.virtual_dma_load_fp8"(%ku_step_5_w_s, %ku_step_6_ap, %ku_step_6_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_6_bytes_1 = arith.constant 1024 : i32
    %ku_step_6_w_s, %ku_step_6_w = "atlas.virtual_dma_load_fp8"(%ku_step_6_a_s, %ku_step_6_wp, %ku_step_6_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_7_a_offset = arith.constant 1024 : i32
    %ku_step_7_ap = arith.addi %ku_step_6_ap, %ku_step_7_a_offset : i32
    %ku_step_7_w_offset = arith.constant 1024 : i32
    %ku_step_7_wp = arith.addi %ku_step_6_wp, %ku_step_7_w_offset : i32
    %ku_step_7_bytes = arith.constant 1024 : i32
    %ku_step_7_a_s, %ku_step_7_a = "atlas.virtual_dma_load_fp8"(%ku_step_6_w_s, %ku_step_7_ap, %ku_step_7_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_7_bytes_1 = arith.constant 1024 : i32
    %ku_step_7_w_s, %ku_step_7_w = "atlas.virtual_dma_load_fp8"(%ku_step_7_a_s, %ku_step_7_wp, %ku_step_7_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %ku_step_4_weight_s, %ku_step_4_weight = "atlas.virtual_mxu_load_weight"(%ku_step_7_w_s, %ku_step_4_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_4_seed_s, %ku_step_4_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_4_weight_s, %ku_step_3_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_4_dot_s, %ku_step_4_acc = "atlas.virtual_mxu_accumulate"(%ku_step_4_seed_s, %ku_step_4_a, %ku_step_4_weight, %ku_step_4_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_4_result_s, %ku_step_4_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_4_dot_s, %ku_step_4_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_5_weight_s, %ku_step_5_weight = "atlas.virtual_mxu_load_weight"(%ku_step_4_result_s, %ku_step_5_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_5_seed_s, %ku_step_5_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_5_weight_s, %ku_step_4_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_5_dot_s, %ku_step_5_acc = "atlas.virtual_mxu_accumulate"(%ku_step_5_seed_s, %ku_step_5_a, %ku_step_5_weight, %ku_step_5_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_5_result_s, %ku_step_5_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_5_dot_s, %ku_step_5_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_6_weight_s, %ku_step_6_weight = "atlas.virtual_mxu_load_weight"(%ku_step_5_result_s, %ku_step_6_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_6_seed_s, %ku_step_6_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_6_weight_s, %ku_step_5_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_6_dot_s, %ku_step_6_acc = "atlas.virtual_mxu_accumulate"(%ku_step_6_seed_s, %ku_step_6_a, %ku_step_6_weight, %ku_step_6_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_6_result_s, %ku_step_6_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_6_dot_s, %ku_step_6_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_step_7_weight_s, %ku_step_7_weight = "atlas.virtual_mxu_load_weight"(%ku_step_6_result_s, %ku_step_7_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %ku_step_7_seed_s, %ku_step_7_seed = "atlas.virtual_mxu_load_acc_bf16"(%ku_step_7_weight_s, %ku_step_6_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_7_dot_s, %ku_step_7_acc = "atlas.virtual_mxu_accumulate"(%ku_step_7_seed_s, %ku_step_7_a, %ku_step_7_weight, %ku_step_7_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %ku_step_7_result_s, %ku_step_7_result = "atlas.virtual_mxu_readout_bf16"(%ku_step_7_dot_s, %ku_step_7_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %ku_stride = arith.constant 1 : i32
    %ku_next = arith.addi %ku, %ku_stride : i32
    %ku_a_stride = arith.constant 8192 : i32
    %ku_an = arith.addi %ku_ap, %ku_a_stride : i32
    %ku_w_stride = arith.constant 8192 : i32
    %ku_wn = arith.addi %ku_wp, %ku_w_stride : i32
    cf.br ^ku_header(%ku_step_7_result_s, %ku_next, %ku_an, %ku_wn, %ku_step_7_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^ku_tail(%kut: !atlas.virtual_state, %kt_value: !atlas.virtual_bf16):
    %kt_a_offset = arith.constant 17408 : i32
    %kt_ap = arith.addi %arow, %kt_a_offset : i32
    %kt_w_offset = arith.constant 17408 : i32
    %kt_wp = arith.addi %wrow, %kt_w_offset : i32
    %kt_step_0_bytes = arith.constant 1024 : i32
    %kt_step_0_a_s, %kt_step_0_a = "atlas.virtual_dma_load_fp8"(%kut, %kt_ap, %kt_step_0_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_0_bytes_1 = arith.constant 1024 : i32
    %kt_step_0_w_s, %kt_step_0_w = "atlas.virtual_dma_load_fp8"(%kt_step_0_a_s, %kt_wp, %kt_step_0_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_1_a_offset = arith.constant 1024 : i32
    %kt_step_1_ap = arith.addi %kt_ap, %kt_step_1_a_offset : i32
    %kt_step_1_w_offset = arith.constant 1024 : i32
    %kt_step_1_wp = arith.addi %kt_wp, %kt_step_1_w_offset : i32
    %kt_step_1_bytes = arith.constant 1024 : i32
    %kt_step_1_a_s, %kt_step_1_a = "atlas.virtual_dma_load_fp8"(%kt_step_0_w_s, %kt_step_1_ap, %kt_step_1_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_1_bytes_1 = arith.constant 1024 : i32
    %kt_step_1_w_s, %kt_step_1_w = "atlas.virtual_dma_load_fp8"(%kt_step_1_a_s, %kt_step_1_wp, %kt_step_1_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_2_a_offset = arith.constant 1024 : i32
    %kt_step_2_ap = arith.addi %kt_step_1_ap, %kt_step_2_a_offset : i32
    %kt_step_2_w_offset = arith.constant 1024 : i32
    %kt_step_2_wp = arith.addi %kt_step_1_wp, %kt_step_2_w_offset : i32
    %kt_step_2_bytes = arith.constant 1024 : i32
    %kt_step_2_a_s, %kt_step_2_a = "atlas.virtual_dma_load_fp8"(%kt_step_1_w_s, %kt_step_2_ap, %kt_step_2_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_2_bytes_1 = arith.constant 1024 : i32
    %kt_step_2_w_s, %kt_step_2_w = "atlas.virtual_dma_load_fp8"(%kt_step_2_a_s, %kt_step_2_wp, %kt_step_2_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_3_a_offset = arith.constant 1024 : i32
    %kt_step_3_ap = arith.addi %kt_step_2_ap, %kt_step_3_a_offset : i32
    %kt_step_3_w_offset = arith.constant 1024 : i32
    %kt_step_3_wp = arith.addi %kt_step_2_wp, %kt_step_3_w_offset : i32
    %kt_step_3_bytes = arith.constant 1024 : i32
    %kt_step_3_a_s, %kt_step_3_a = "atlas.virtual_dma_load_fp8"(%kt_step_2_w_s, %kt_step_3_ap, %kt_step_3_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_3_bytes_1 = arith.constant 1024 : i32
    %kt_step_3_w_s, %kt_step_3_w = "atlas.virtual_dma_load_fp8"(%kt_step_3_a_s, %kt_step_3_wp, %kt_step_3_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_0_weight_s, %kt_step_0_weight = "atlas.virtual_mxu_load_weight"(%kt_step_3_w_s, %kt_step_0_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %kt_step_0_seed_s, %kt_step_0_seed = "atlas.virtual_mxu_load_acc_bf16"(%kt_step_0_weight_s, %kt_value) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_0_dot_s, %kt_step_0_acc = "atlas.virtual_mxu_accumulate"(%kt_step_0_seed_s, %kt_step_0_a, %kt_step_0_weight, %kt_step_0_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_0_result_s, %kt_step_0_result = "atlas.virtual_mxu_readout_bf16"(%kt_step_0_dot_s, %kt_step_0_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %kt_step_1_weight_s, %kt_step_1_weight = "atlas.virtual_mxu_load_weight"(%kt_step_0_result_s, %kt_step_1_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %kt_step_1_seed_s, %kt_step_1_seed = "atlas.virtual_mxu_load_acc_bf16"(%kt_step_1_weight_s, %kt_step_0_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_1_dot_s, %kt_step_1_acc = "atlas.virtual_mxu_accumulate"(%kt_step_1_seed_s, %kt_step_1_a, %kt_step_1_weight, %kt_step_1_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_1_result_s, %kt_step_1_result = "atlas.virtual_mxu_readout_bf16"(%kt_step_1_dot_s, %kt_step_1_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %kt_step_2_weight_s, %kt_step_2_weight = "atlas.virtual_mxu_load_weight"(%kt_step_1_result_s, %kt_step_2_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %kt_step_2_seed_s, %kt_step_2_seed = "atlas.virtual_mxu_load_acc_bf16"(%kt_step_2_weight_s, %kt_step_1_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_2_dot_s, %kt_step_2_acc = "atlas.virtual_mxu_accumulate"(%kt_step_2_seed_s, %kt_step_2_a, %kt_step_2_weight, %kt_step_2_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_2_result_s, %kt_step_2_result = "atlas.virtual_mxu_readout_bf16"(%kt_step_2_dot_s, %kt_step_2_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %kt_step_3_weight_s, %kt_step_3_weight = "atlas.virtual_mxu_load_weight"(%kt_step_2_result_s, %kt_step_3_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %kt_step_3_seed_s, %kt_step_3_seed = "atlas.virtual_mxu_load_acc_bf16"(%kt_step_3_weight_s, %kt_step_2_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_3_dot_s, %kt_step_3_acc = "atlas.virtual_mxu_accumulate"(%kt_step_3_seed_s, %kt_step_3_a, %kt_step_3_weight, %kt_step_3_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_3_result_s, %kt_step_3_result = "atlas.virtual_mxu_readout_bf16"(%kt_step_3_dot_s, %kt_step_3_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %kt_step_4_a_offset = arith.constant 4096 : i32
    %kt_step_4_ap = arith.addi %kt_ap, %kt_step_4_a_offset : i32
    %kt_step_4_w_offset = arith.constant 4096 : i32
    %kt_step_4_wp = arith.addi %kt_wp, %kt_step_4_w_offset : i32
    %kt_step_4_bytes = arith.constant 1024 : i32
    %kt_step_4_a_s, %kt_step_4_a = "atlas.virtual_dma_load_fp8"(%kt_step_3_result_s, %kt_step_4_ap, %kt_step_4_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_4_bytes_1 = arith.constant 1024 : i32
    %kt_step_4_w_s, %kt_step_4_w = "atlas.virtual_dma_load_fp8"(%kt_step_4_a_s, %kt_step_4_wp, %kt_step_4_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_5_a_offset = arith.constant 1024 : i32
    %kt_step_5_ap = arith.addi %kt_step_4_ap, %kt_step_5_a_offset : i32
    %kt_step_5_w_offset = arith.constant 1024 : i32
    %kt_step_5_wp = arith.addi %kt_step_4_wp, %kt_step_5_w_offset : i32
    %kt_step_5_bytes = arith.constant 1024 : i32
    %kt_step_5_a_s, %kt_step_5_a = "atlas.virtual_dma_load_fp8"(%kt_step_4_w_s, %kt_step_5_ap, %kt_step_5_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_5_bytes_1 = arith.constant 1024 : i32
    %kt_step_5_w_s, %kt_step_5_w = "atlas.virtual_dma_load_fp8"(%kt_step_5_a_s, %kt_step_5_wp, %kt_step_5_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_6_a_offset = arith.constant 1024 : i32
    %kt_step_6_ap = arith.addi %kt_step_5_ap, %kt_step_6_a_offset : i32
    %kt_step_6_w_offset = arith.constant 1024 : i32
    %kt_step_6_wp = arith.addi %kt_step_5_wp, %kt_step_6_w_offset : i32
    %kt_step_6_bytes = arith.constant 1024 : i32
    %kt_step_6_a_s, %kt_step_6_a = "atlas.virtual_dma_load_fp8"(%kt_step_5_w_s, %kt_step_6_ap, %kt_step_6_bytes) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_6_bytes_1 = arith.constant 1024 : i32
    %kt_step_6_w_s, %kt_step_6_w = "atlas.virtual_dma_load_fp8"(%kt_step_6_a_s, %kt_step_6_wp, %kt_step_6_bytes_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %kt_step_4_weight_s, %kt_step_4_weight = "atlas.virtual_mxu_load_weight"(%kt_step_6_w_s, %kt_step_4_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %kt_step_4_seed_s, %kt_step_4_seed = "atlas.virtual_mxu_load_acc_bf16"(%kt_step_4_weight_s, %kt_step_3_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_4_dot_s, %kt_step_4_acc = "atlas.virtual_mxu_accumulate"(%kt_step_4_seed_s, %kt_step_4_a, %kt_step_4_weight, %kt_step_4_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_4_result_s, %kt_step_4_result = "atlas.virtual_mxu_readout_bf16"(%kt_step_4_dot_s, %kt_step_4_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %kt_step_5_weight_s, %kt_step_5_weight = "atlas.virtual_mxu_load_weight"(%kt_step_4_result_s, %kt_step_5_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %kt_step_5_seed_s, %kt_step_5_seed = "atlas.virtual_mxu_load_acc_bf16"(%kt_step_5_weight_s, %kt_step_4_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_5_dot_s, %kt_step_5_acc = "atlas.virtual_mxu_accumulate"(%kt_step_5_seed_s, %kt_step_5_a, %kt_step_5_weight, %kt_step_5_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_5_result_s, %kt_step_5_result = "atlas.virtual_mxu_readout_bf16"(%kt_step_5_dot_s, %kt_step_5_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %kt_step_6_weight_s, %kt_step_6_weight = "atlas.virtual_mxu_load_weight"(%kt_step_5_result_s, %kt_step_6_w) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %kt_step_6_seed_s, %kt_step_6_seed = "atlas.virtual_mxu_load_acc_bf16"(%kt_step_6_weight_s, %kt_step_5_result) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_6_dot_s, %kt_step_6_acc = "atlas.virtual_mxu_accumulate"(%kt_step_6_seed_s, %kt_step_6_a, %kt_step_6_weight, %kt_step_6_seed) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %kt_step_6_result_s, %kt_step_6_result = "atlas.virtual_mxu_readout_bf16"(%kt_step_6_dot_s, %kt_step_6_acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    cf.br ^store(%kt_step_6_result_s, %kt_step_6_result : !atlas.virtual_state, !atlas.virtual_bf16)
  ^store(%ss: !atlas.virtual_state, %result: !atlas.virtual_bf16):
    %restore_lbase = arith.constant -1878949888 : i32
    %restore_factor_c = arith.constant 2048 : i32
    %restore_factor_s, %restore_factor_v = "atlas.virtual_dma_load_bf16"(%ss, %restore_lbase, %restore_factor_c) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %restore_factor_s_1 = "atlas.virtual_save"(%restore_factor_s, %restore_lhs, %restore_factor_v) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %restore_rbase = arith.constant -1878947840 : i32
    %restore_factor_c_1 = arith.constant 2048 : i32
    %restore_factor_s_2, %restore_factor_v_1 = "atlas.virtual_dma_load_bf16"(%restore_factor_s_1, %restore_rbase, %restore_factor_c_1) : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %restore_factor_s_3 = "atlas.virtual_save"(%restore_factor_s_2, %restore_rhs, %restore_factor_v_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %restore_factor_zero = "atlas.virtual_vpu_splat"() {bits = 0 : i32} : () -> !atlas.virtual_bf16
    %restore_factor_s_4 = "atlas.virtual_save"(%restore_factor_s_3, %restore_factor_lhs, %restore_factor_zero) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %restore_factor_s_5 = "atlas.virtual_save"(%restore_factor_s_4, %restore_factor_rhs0, %restore_factor_zero) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %restore_factor_s_6 = "atlas.virtual_save"(%restore_factor_s_5, %restore_factor_rhs1, %restore_factor_zero) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %restore_factor_c_2 = arith.constant 0 : i32
    %restore_factor_c_3 = arith.constant 511 : i32
    %restore_factor_andi = arith.andi %restore_factor_c_2, %restore_factor_c_3 : i32
    %restore_factor_s_7, %restore_factor_v_2 = "atlas.virtual_slot_load"(%restore_factor_s_6, %restore_lhs, %restore_factor_andi) {kind = "lw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32) -> (!atlas.virtual_state, i32)
    %restore_factor_c_4 = arith.constant -50 : i32
    %restore_factor_cmp = arith.cmpi slt, %restore_factor_v_2, %restore_factor_c_4 : i32
    %restore_factor_c_5 = arith.constant 47 : i32
    %restore_factor_cmp_1 = arith.cmpi sgt, %restore_factor_v_2, %restore_factor_c_5 : i32
    %restore_factor_ori = arith.ori %restore_factor_cmp, %restore_factor_cmp_1 : i1
    %restore_factor_flag = arith.extui %restore_factor_ori : i1 to i32
    %restore_factor_c_6 = arith.constant 0 : i32
    %restore_factor_ori_1 = arith.ori %restore_factor_c_6, %restore_factor_flag : i32
    %restore_factor_c_7 = arith.constant 127 : i32
    %restore_factor_addi = arith.addi %restore_factor_v_2, %restore_factor_c_7 : i32
    %restore_factor_c_8 = arith.constant 7 : i32
    %restore_factor_shli = arith.shli %restore_factor_addi, %restore_factor_c_8 : i32
    %restore_factor_c_9 = arith.constant 0 : i32
    %restore_factor_c_10 = arith.constant 511 : i32
    %restore_factor_andi_1 = arith.andi %restore_factor_c_9, %restore_factor_c_10 : i32
    %restore_factor_s_8, %restore_factor_v_3 = "atlas.virtual_slot_load"(%restore_factor_s_7, %restore_rhs, %restore_factor_andi_1) {kind = "lw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32) -> (!atlas.virtual_state, i32)
    %restore_factor_c_11 = arith.constant -50 : i32
    %restore_factor_cmp_2 = arith.cmpi slt, %restore_factor_v_3, %restore_factor_c_11 : i32
    %restore_factor_c_12 = arith.constant 47 : i32
    %restore_factor_cmp_3 = arith.cmpi sgt, %restore_factor_v_3, %restore_factor_c_12 : i32
    %restore_factor_ori_2 = arith.ori %restore_factor_cmp_2, %restore_factor_cmp_3 : i1
    %restore_factor_flag_1 = arith.extui %restore_factor_ori_2 : i1 to i32
    %restore_factor_ori_3 = arith.ori %restore_factor_ori_1, %restore_factor_flag_1 : i32
    %restore_factor_c_13 = arith.constant 127 : i32
    %restore_factor_addi_1 = arith.addi %restore_factor_v_3, %restore_factor_c_13 : i32
    %restore_factor_c_14 = arith.constant 7 : i32
    %restore_factor_shli_1 = arith.shli %restore_factor_addi_1, %restore_factor_c_14 : i32
    %restore_factor_c_15 = arith.constant 128 : i32
    %restore_factor_subi = arith.subi %restore_factor_shli, %restore_factor_c_15 : i32
    %restore_factor_c_16 = arith.constant 0 : i32
    %restore_factor_c_17 = arith.constant 511 : i32
    %restore_factor_andi_2 = arith.andi %restore_factor_c_16, %restore_factor_c_17 : i32
    %restore_factor_s_9 = "atlas.virtual_slot_store"(%restore_factor_s_8, %restore_factor_lhs, %restore_factor_subi, %restore_factor_andi_2) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    %restore_factor_c_18 = arith.constant 128 : i32
    %restore_factor_subi_1 = arith.subi %restore_factor_shli_1, %restore_factor_c_18 : i32
    %restore_factor_c_19 = arith.constant 0 : i32
    %restore_factor_c_20 = arith.constant 511 : i32
    %restore_factor_andi_3 = arith.andi %restore_factor_c_19, %restore_factor_c_20 : i32
    %restore_factor_s_10 = "atlas.virtual_slot_store"(%restore_factor_s_9, %restore_factor_rhs0, %restore_factor_subi_1, %restore_factor_andi_3) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    %restore_factor_c_21 = arith.constant 0 : i32
    cf.br ^restore_factor_header(%restore_factor_s_10, %restore_factor_c_21, %restore_factor_ori_3 : !atlas.virtual_state, i32, i32)
  ^restore_factor_header(%restore_factor_s_11: !atlas.virtual_state, %restore_factor_i: i32, %restore_factor_bad: i32):
    %restore_factor_c_22 = arith.constant 8 : i32
    %restore_factor_cmp_4 = arith.cmpi ult, %restore_factor_i, %restore_factor_c_22 : i32
    cf.cond_br %restore_factor_cmp_4, ^restore_factor_body(%restore_factor_s_11 : !atlas.virtual_state), ^restore_factor_done(%restore_factor_s_11, %restore_factor_bad : !atlas.virtual_state, i32)
  ^restore_factor_body(%restore_factor_b: !atlas.virtual_state):
    %restore_factor_c_23 = arith.constant 1 : i32
    %restore_factor_addi_2 = arith.addi %restore_factor_i, %restore_factor_c_23 : i32
    cf.br ^restore_factor_header(%restore_factor_b, %restore_factor_addi_2, %restore_factor_bad : !atlas.virtual_state, i32, i32)
  ^restore_factor_done(%restore_factor_d: !atlas.virtual_state, %restore_factor_rejected: i32):
    %restore_factor_c_24 = arith.constant 0 : i32
    %restore_factor_cmp_5 = arith.cmpi eq, %restore_factor_rejected, %restore_factor_c_24 : i32
    cf.cond_br %restore_factor_cmp_5, ^restore_vector(%restore_factor_d : !atlas.virtual_state), ^restore_scalar(%restore_factor_d : !atlas.virtual_state) {atlas.exponent_restoration_guard = "normal_pow2_v1", atlas.exponent_lower = -50 : i32, atlas.exponent_upper = 47 : i32}
  ^restore_vector(%restore_vector_s: !atlas.virtual_state):
    %restore_factor_s_12, %restore_factor_v_4 = "atlas.virtual_restore"(%restore_vector_s, %restore_factor_lhs) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %restore_factor_col_sum = "atlas.virtual_vpu_reduce"(%restore_factor_v_4) {kind = "col_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %restore_factor_row_sum = "atlas.virtual_vpu_reduce"(%restore_factor_col_sum) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %restore_factor_s_13, %restore_factor_v_5 = "atlas.virtual_restore"(%restore_factor_s_12, %restore_factor_rhs0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %restore_factor_col_sum_1 = "atlas.virtual_vpu_reduce"(%restore_factor_v_5) {kind = "col_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %restore_factor_row_sum_1 = "atlas.virtual_vpu_reduce"(%restore_factor_col_sum_1) {kind = "row_sum"} : (!atlas.virtual_bf16) -> !atlas.virtual_bf16
    %restore_factor_mul = "atlas.virtual_vpu_binary"(%result, %restore_factor_row_sum) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %restore_factor_mul_1 = "atlas.virtual_vpu_binary"(%restore_factor_mul, %restore_factor_row_sum_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %out_bytes = arith.constant 2048 : i32
    %restore_vector_stored = "atlas.virtual_dma_store_bf16"(%restore_factor_s_13, %restore_factor_mul_1, %ytile, %out_bytes) : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    cf.br ^restore_join(%restore_vector_stored : !atlas.virtual_state)
  ^restore_scalar(%restore_scalar_s: !atlas.virtual_state):
    %restore_factor_c_25 = arith.constant 0 : i32
    %restore_factor_c_26 = arith.constant 511 : i32
    %restore_factor_andi_4 = arith.andi %restore_factor_c_25, %restore_factor_c_26 : i32
    %restore_factor_c_27 = arith.constant 1 : i32
    %restore_factor_s_14 = "atlas.virtual_slot_store"(%restore_scalar_s, %restore_status, %restore_factor_c_27, %restore_factor_andi_4) {kind = "sw", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32, i32) -> !atlas.virtual_state
    %out_bytes_1 = arith.constant 2048 : i32
    %restore_scalar_stored = "atlas.virtual_dma_store_bf16"(%restore_factor_s_14, %restore_factor_zero, %ytile, %out_bytes_1) : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    cf.br ^restore_join(%restore_scalar_stored : !atlas.virtual_state)
  ^restore_join(%stored: !atlas.virtual_state):
    %one_n = arith.constant 1 : i32
    %nn = arith.addi %n, %one_n : i32
    %w_row_step = arith.constant 24576 : i32
    %wnext = arith.addi %wrow, %w_row_step : i32
    %out_bytes_2 = arith.constant 2048 : i32
    %ynext = arith.addi %ytile, %out_bytes_2 : i32
    cf.br ^n_header(%stored, %nn, %wnext, %ynext : !atlas.virtual_state, i32, i32, i32)
  ^m_next(%mn: !atlas.virtual_state):
    %one_m = arith.constant 1 : i32
    %mm = arith.addi %m, %one_m : i32
    %a_row_step = arith.constant 24576 : i32
    %arow_next = arith.addi %arow, %a_row_step : i32
    %y_row_step = arith.constant 4096 : i32
    %yrow_next = arith.addi %yrow, %y_row_step : i32
    cf.br ^m_header(%mn, %mm, %arow_next, %yrow_next : !atlas.virtual_state, i32, i32, i32)
  ^done(%end: !atlas.virtual_state):
    %restore_finish_s, %restore_finish_v = "atlas.virtual_restore"(%end, %restore_status) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %restore_finish_c = arith.constant -1878937600 : i32
    %restore_finish_c_1 = arith.constant 2048 : i32
    %restore_finish_s_1 = "atlas.virtual_dma_store_bf16"(%restore_finish_s, %restore_finish_v, %restore_finish_c, %restore_finish_c_1) : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    func.return %restore_finish_s_1 : !atlas.virtual_state
  }
}