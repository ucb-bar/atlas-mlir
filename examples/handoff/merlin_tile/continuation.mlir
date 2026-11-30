// The second instruction continues the first BF16 result. Both consume the
// same weight, so the allocator can trial one immutable FP8 load.
module {
  func.func @two_steps(%a0: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>, %a1: tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16> {
    %first = "atlas_tile.mxu1_matmul"(%a0, %w) : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    %second = "atlas_tile.mxu1_matmul"(%a1, %w, %first) : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>, tensor<32x32xbf16>) -> tensor<32x32xbf16>
    return %second : tensor<32x32xbf16>
  }
}
