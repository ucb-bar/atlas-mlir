#ifndef ATLAS_TILE_OPS
#define ATLAS_TILE_OPS
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def AtlasTile_Dialect : Dialect {
  let name = "atlas_tile";
  let cppNamespace = "::mlir::atlas_tile";
  let summary = "Functional Atlas contractions and row reductions";
}

class AtlasTile_Op<string name, list<Trait> traits> :
    Op<AtlasTile_Dialect, name, traits>;
class AtlasTileTensor<Type element> : RankedTensorOf<[element], [
    CPred<[{::llvm::cast<::mlir::RankedTensorType>($_self).getShape() ==
            ::llvm::ArrayRef<int64_t>({::mlir::atlas::kAtlasTileSide, ::mlir::atlas::kAtlasTileSide}) &&
            !::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding()}]>]>;

def AtlasTile_MXU0MatmulOp : AtlasTile_Op<"mxu0_matmul", [Pure]> {
  let summary = "One K32 MXU0 contraction of A[M,K] with W[N,K]";
  let description = [{
    Raw finite FP8 operands and a BF16 result rounded after each sequential
    reduction step. An optional BF16 partial seeds a continuation tile.
  }];
  let arguments = (ins AtlasTileTensor<F8E4M3FN>:$activation,
                       AtlasTileTensor<F8E4M3FN>:$weight,
                       Optional<AtlasTileTensor<BF16>>:$partial);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_MXU1MatmulOp : AtlasTile_Op<"mxu1_matmul", [Pure]> {
  let summary = "One model47 MXU1 K32 contraction of A[M,K] with W[N,K]";
  let description = [{
    The optional BF16 partial seeds the accumulator for a continuation tile.
    FP8/E8M0 quantization and result rescaling belong to the surrounding
    program. The physical contraction operates on the raw E4M3FN operands.
  }];
  let arguments = (ins AtlasTileTensor<F8E4M3FN>:$activation,
                       AtlasTileTensor<F8E4M3FN>:$weight,
                       Optional<AtlasTileTensor<BF16>>:$partial);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_ReductionOp : AtlasTile_Op<"reduction", [Pure]> {
  let summary = "A contract-bound final-axis row computation";
  let arguments = (ins RankedTensorOf<[BF16, F32]>:$input, StrAttr:$mapping, StrAttr:$contract);
  let results = (outs RankedTensorOf<[BF16]>:$result);
  let hasVerifier = 1;
}
#endif
