module {
  func.func @copy_rows(%source: memref<1024xi32>, %output: memref<1024xi32>) {
    %tiles = memref.alloc() : memref<2x256xi32, 1>
    %read_tag = memref.alloc() : memref<2xi32>
    %write_tag = memref.alloc() : memref<1xi32>
    %size = arith.constant 256 : index
    %bias = arith.constant 23 : i32
    affine.for %step = 0 to 2 {
      affine.dma_start %source[%step * 512], %tiles[0, 0], %read_tag[0], %size : memref<1024xi32>, memref<2x256xi32, 1>, memref<2xi32>
      affine.dma_wait %read_tag[0], %size : memref<2xi32>
      affine.for %i = 0 to 8 {
        %value = affine.load %tiles[0, %i] : memref<2x256xi32, 1>
        %adjusted = arith.addi %value, %bias : i32
        affine.store %adjusted, %tiles[0, %i] : memref<2x256xi32, 1>
      }
      affine.dma_start %tiles[0, 0], %output[%step * 512], %write_tag[0], %size : memref<2x256xi32, 1>, memref<1024xi32>, memref<1xi32>
      affine.dma_wait %write_tag[0], %size : memref<1xi32>
      affine.dma_start %source[%step * 512 + 256], %tiles[1, 0], %read_tag[1], %size : memref<1024xi32>, memref<2x256xi32, 1>, memref<2xi32>
      affine.dma_wait %read_tag[1], %size : memref<2xi32>
      affine.for %i = 0 to 8 {
        %value = affine.load %tiles[1, %i] : memref<2x256xi32, 1>
        %adjusted = arith.addi %value, %bias : i32
        affine.store %adjusted, %tiles[1, %i] : memref<2x256xi32, 1>
      }
      affine.dma_start %tiles[1, 0], %output[%step * 512 + 256], %write_tag[0], %size : memref<2x256xi32, 1>, memref<1024xi32>, memref<1xi32>
      affine.dma_wait %write_tag[0], %size : memref<1xi32>
    }
    memref.dealloc %write_tag : memref<1xi32>
    memref.dealloc %read_tag : memref<2xi32>
    memref.dealloc %tiles : memref<2x256xi32, 1>
    return
  }
}
