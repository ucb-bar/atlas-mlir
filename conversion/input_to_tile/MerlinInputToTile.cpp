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
// Contract identities cover arithmetic, the bound ISA and the memory layout.
// Merlin separately checks that every incoming tile matches its selected design.
constexpr llvm::StringLiteral mxu0Contract =
    "024efa6903d966d8b1ddda76c2e7b7f016a8a38ce1a761d442d97e6b9b0942db";
constexpr llvm::StringLiteral mxu1Contract =
    "0b3c2d0146e2d0949599ff0e55bc6413c0570b521d74fe429f34af0c81f71624";
constexpr llvm::StringLiteral mxu1PreviousContract =
    "66ff436c64dfdf7f218ecee308a595c3c6ef2c62c3a82ed1202dc0e00b93f155";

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
                            : mxu1 && (contract.getValue() == mxu1Contract ||
                                       contract.getValue() == mxu1PreviousContract));
      if (!admitted) {
        op.emitError("unimplemented Atlas arithmetic or hardware binding contract");
        return signalPassFailure();
      }
      if (mxu1 && contract.getValue() == mxu1Contract)
        module->setAttr("atlas.explicit_partial_residency", UnitAttr::get(module.getContext()));
      if (op.getName().getStringRef() != "merlin_iface.tile" || !unit ||
          unit.getValue() != "atlas" || (op.getNumOperands() != 2 && (!mxu1 || op.getNumOperands() != 3)) ||
          op.getNumResults() != 1 || op.getNumRegions() || op.getNumSuccessors()) {
        op.emitError("expected two FP8 operands and a BF16 result (MXU1 also accepts a BF16 partial)");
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
