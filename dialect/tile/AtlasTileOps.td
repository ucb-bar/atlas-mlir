#ifndef ATLAS_TILE_OPS
#define ATLAS_TILE_OPS
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def AtlasTile_Dialect : Dialect {
  let name = "atlas_tile";
  let cppNamespace = "::mlir::atlas_tile";
  let summary = "Functional Atlas matrix and vector tiles";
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
    reduction step. The optional BF16 partial seeds the accumulator for a
    continuation tile; otherwise the accumulator starts from positive zero.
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

def AtlasTile_SplatOp : AtlasTile_Op<"splat", [Pure]> {
  let arguments = (ins ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<65535>]>:$bits);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_BinaryOp : AtlasTile_Op<"binary", [Pure]> {
  let arguments = (ins AtlasTileTensor<BF16>:$lhs, AtlasTileTensor<BF16>:$rhs, StrAttr:$kind);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_UnaryOp : AtlasTile_Op<"unary", [Pure]> {
  let arguments = (ins AtlasTileTensor<BF16>:$input, StrAttr:$kind);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_ReduceOp : AtlasTile_Op<"reduce", [Pure]> {
  let summary = "Fill each row with its BF16 reduction";
  let arguments = (ins AtlasTileTensor<BF16>:$input, StrAttr:$kind);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_BF16Row : RankedTensorOf<[BF16], [
    CPred<[{::llvm::cast<::mlir::RankedTensorType>($_self).getShape() ==
            ::llvm::ArrayRef<int64_t>({::mlir::atlas::kAtlasTileSide}) &&
            !::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding()}]>]>;

def AtlasTile_BiasOp : AtlasTile_Op<"bias", [Pure]> {
  let summary = "Add a broadcast row or tile with truncating BF16 VADD";
  let arguments = (ins AtlasTileTensor<BF16>:$input,
                       AnyTypeOf<[AtlasTile_BF16Row, AtlasTileTensor<BF16>]>:$bias);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_ReluOp : AtlasTile_Op<"relu", [Pure]> {
  let summary = "Apply the Atlas BF16 VRELU lane equation";
  let description = [{Each lane with its sign bit set becomes positive zero.
    Other lanes keep their original bits.}];
  let arguments = (ins AtlasTileTensor<BF16>:$input);
  let results = (outs AtlasTileTensor<BF16>:$result);
}

def AtlasTile_PackFP8Op : AtlasTile_Op<"pack_fp8", [Pure]> {
  let summary = "Round BF16 lanes to E4M3FN with a fixed E8M0 scale";
  let description = [{Divide each BF16 lane by its E8M0 scale and apply
    Atlas VFP8PACK rounding and saturation. The result uses the logical
    FP8 tile layout expected by the matrix engines.}];
  let arguments = (ins AtlasTileTensor<BF16>:$input,
                       ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<255>]>:$scale_code);
  let results = (outs AtlasTileTensor<F8E4M3FN>:$result);
}

def AtlasTile_TransposeOp : AtlasTile_Op<"transpose", [Pure]> {
  let summary = "Transpose the E4M3FN codes of a tile on the XLU";
  let description = [{Element (j, i) of the result is element (i, j) of the
    input. No code changes.}];
  let arguments = (ins AtlasTileTensor<F8E4M3FN>:$input);
  let results = (outs AtlasTileTensor<F8E4M3FN>:$result);
}
#endif
