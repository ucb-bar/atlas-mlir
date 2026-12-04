#ifndef ATLAS_TILE_CONTRACT_VERIFICATION_H
#define ATLAS_TILE_CONTRACT_VERIFICATION_H

#include "Atlas/AtlasRegisterAllocationVerification.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::atlas {
struct AtlasVerificationContext;

// Tile commands and DMA launches one source operation expands to. The mailbox
// prelude (DMA launch, wait) precedes the per-argument LWs and all of these.
struct AtlasTileExpansion { unsigned commands, launches; };
AtlasTileExpansion atlasTileExpansion(llvm::StringRef sourceOp);
AtlasTileExpansion atlasTileExpansion(Operation *op, unsigned prefillHalves);
constexpr int32_t kMailboxPreludeCommands = 2;

// Number of trailing register halves to clear before each prefix load. The
// final buffer verifier checks every surviving word origin in the emitted stream.
llvm::DenseMap<Operation *, unsigned> atlasDMAPrefillHalves(
    func::FuncOp function, llvm::ArrayRef<VirtualDMAAssignment> dmaAssignments,
    bool trimDMAPrefills);

// Builds static transfer records from live source, checked placements and the
// boundary ABI, without consulting the lowering's planned commands.
FailureOr<ArrayAttr> buildAtlasTileContract(
    func::FuncOp function,
    llvm::ArrayRef<VirtualRegisterAssignment> tensorRegisters,
    llvm::ArrayRef<VirtualDMAAssignment> dmaAssignments,
    const FixedResourcePlacement &fixed,
    llvm::ArrayRef<int32_t> scalarArgumentRegs,
    llvm::ArrayRef<VirtualRegisterAssignment> scalarRegisters = {}, bool trimDMAPrefills = false);

// Checks a generated artifact's VLOAD/VSTORE/DMA/WAIT and mailbox LW commands
// and their emitted-path predecessors. See docs/dialect-reference.md.
LogicalResult verifyAtlasGeneratedTileContract(const AtlasVerificationContext &ctx);

} // namespace mlir::atlas

#endif
