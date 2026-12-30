// Translate the generic Merlin handoff into a registered, verifier-checked
// functional operation. All operands (including the optional prior result)
// preserve their SSA identity.
#include "AtlasTile/AtlasTile.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::atlas_tile;

namespace {
// Contract identities cover arithmetic, the bound ISA and the register layout.
// Merlin separately checks that every incoming tile matches its selected design.
constexpr llvm::StringLiteral mxu0Contract =
    "ee0f64078fbf8c30468a64ffa2fdfe8c05f5dc30018edf3e293ce50d81d5405b";
constexpr llvm::StringLiteral mxu1Contract =
    "cdc47a23ba62697bc19feec2ab5f04a6b9b423a2e98e1a91e58ac9e732188559";

struct MerlinInputToTile : PassWrapper<MerlinInputToTile, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MerlinInputToTile)
  StringRef getArgument() const final { return "convert-merlin-input-to-atlas-tile"; }
  void runOnOperation() override {
    auto module = getOperation();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !isa<func::FuncOp>(module.getBody()->front())) {
      module.emitError("a device image requires one tile entry function");
      return signalPassFailure();
    }
    auto func = cast<func::FuncOp>(module.getBody()->front());
    if (!llvm::hasSingleElement(func.getBody()) ||
        !isa<func::ReturnOp>(func.front().getTerminator())) {
      func.emitError("expected a straight-line tile entry function");
      return signalPassFailure();
    }
    bool foundTile = false;
    for (auto &op : llvm::make_early_inc_range(func.front().without_terminator())) {
      auto unit = op.getAttrOfType<StringAttr>("unit");
      auto mapping = op.getAttrOfType<StringAttr>("mapping");
      auto contract = op.getAttrOfType<StringAttr>("contract_sha256");
      bool mxu0 = mapping && mapping.getValue() == "mxu0_matmul";
      bool mxu1 = mapping && mapping.getValue() == "mxu1_matmul";
      bool admitted = contract &&
                      (mxu0 ? contract.getValue() == mxu0Contract
                            : mxu1 && contract.getValue() == mxu1Contract);
      if (!admitted) {
        op.emitError("unimplemented Atlas arithmetic or hardware binding contract");
        return signalPassFailure();
      }
      module->setAttr("atlas.explicit_partial_residency", UnitAttr::get(module.getContext()));
      if (op.getName().getStringRef() != "merlin_iface.tile" || !unit ||
          unit.getValue() != "atlas" || (op.getNumOperands() != 2 && op.getNumOperands() != 3) ||
          op.getNumResults() != 1 || op.getNumRegions() || op.getNumSuccessors()) {
        op.emitError("expected two FP8 operands, an optional BF16 partial, and a BF16 result");
        return signalPassFailure();
      }
      OpBuilder builder(&op);
      OperationState state(op.getLoc(), mxu0 ? MXU0MatmulOp::getOperationName() : MXU1MatmulOp::getOperationName());
      state.addOperands(op.getOperands());
      state.addTypes(op.getResultTypes());
      auto *tile = builder.create(state);
      op.replaceAllUsesWith(tile);
      op.erase();
      foundTile = true;
    }
    if (!foundTile || func.getNumResults() == 0) {
      func.emitError("expected at least one tile contraction and a device result");
      signalPassFailure();
    }
  }
};
}
void mlir::atlas_tile::registerMerlinInputToTilePass() {
  PassRegistration<MerlinInputToTile>();
}
