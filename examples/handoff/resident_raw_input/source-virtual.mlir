// Pinned raw input used for a bounded indexed scalar gather into an i32 output.
module {
  func.func @resident_raw() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %input = "atlas.virtual_slot"() {kind = "raw", words = 256 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %output = "atlas.virtual_slot"() {kind = "i32", words = 1 : i32, slot_word = 135424 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %seed = "atlas.virtual_slot_load"(%s0, %input) {kind = "lbu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, i32)
    %limit = arith.constant 15 : i32
    %index = arith.andi %seed, %limit : i32
    %s2, %element = "atlas.virtual_slot_load"(%s1, %input, %index) {kind = "lbu", byte_offset = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_spill, i32) -> (!atlas.virtual_state, i32)
    %s3 = "atlas.virtual_save"(%s2, %output, %element) : (!atlas.virtual_state, !atlas.virtual_spill, i32) -> !atlas.virtual_state
    return %s3 : !atlas.virtual_state
  }
}
