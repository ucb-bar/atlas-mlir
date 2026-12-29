module {
  func.func @two_layer_mlp(
      %x: tensor<32x32xf8E4M3FN>,
      %w0: tensor<32x32xf8E4M3FN>,
      %w1: tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16> {
    %sum = "atlas_tile.mxu0_matmul"(%x, %w0)
        : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    %relu = "atlas_tile.relu"(%sum) : (tensor<32x32xbf16>) -> tensor<32x32xbf16>
    %codes = "atlas_tile.pack_fp8"(%relu) {scale_code = 127 : i32}
        : (tensor<32x32xbf16>) -> tensor<32x32xf8E4M3FN>
    %result = "atlas_tile.mxu1_matmul"(%codes, %w1)
        : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    return %result : tensor<32x32xbf16>
  }
}
