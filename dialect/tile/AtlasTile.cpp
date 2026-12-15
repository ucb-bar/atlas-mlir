#include "AtlasTile/AtlasTile.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::atlas_tile;
#include "AtlasTile/AtlasTileOpsDialect.cpp.inc"

void AtlasTileDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "AtlasTile/AtlasTileOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "AtlasTile/AtlasTileOps.cpp.inc"

LogicalResult ReductionOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  struct RowContract {
    llvm::StringLiteral mapping, digest;
    int64_t maxWidth;
    bool scores;
  };
  static constexpr RowContract contracts[] = {
#include "RowContracts.inc"
  };
  auto row = llvm::find_if(contracts, [this](const RowContract &item) {
    return getMapping() == item.mapping;
  });
  if (row == std::end(contracts))
    return emitOpError("unknown row mapping");
  if (getContract() != row->digest || input.getElementType().isF32() != row->scores)
    return emitOpError("row contract or entry precision differs from the mapping");
  if (input.getEncoding() || result.getEncoding() || input.getShape() != result.getShape() ||
      !input.getRank() || llvm::any_of(input.getShape(), [](int64_t n) { return n <= 0; }) ||
      input.getShape().back() > row->maxWidth)
    return emitOpError("expected matching static row shapes within the mapping width");
  return success();
}
