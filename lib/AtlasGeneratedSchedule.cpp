#include "Atlas/AtlasAddressAnalysis.h"
#include "Atlas/AtlasGeneratedSchedule.h"
#include "Atlas/AtlasBufferContractVerification.h"
#include "Atlas/AtlasDMAContractVerification.h"
#include "Atlas/AtlasMXUContractVerification.h"
#include "Atlas/AtlasTileContractVerification.h"
#include "Atlas/AtlasCFGContractVerification.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasSourceMemoryEffectContract.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasVerificationContext.h"
#include "Atlas/AtlasWorkBudget.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace mlir::atlas;

bool mlir::atlas::canOverlapAtlasGeneratedDMA(ArrayRef<Operation *> ops,
                                              ArrayRef<AtlasLoop> loops, size_t pc) {
  Operation *op = ops[pc];
  // ScalarCore captures DMA operands at launch; later scalar writes are safe.
  if (isa<DelayOp, MXUPushOp, MXUMatmulOp, MXUPopOp, VPUUnaryOp, VPUBinaryOp,
          VPUReduceOp, VPUPackOp, VLIOp, XLUTransposeOp, VLoadOp, VStoreOp,
          ALURegOp, ALUImmOp, UpperOp>(op))
    return true;
  if (auto load = dyn_cast<ScalarLoadOp>(op); load && load.getKind() == "seli")
    return true;
  return findAtlasLoopAt(loops, pc) != nullptr;
}

LogicalResult mlir::atlas::verifyAtlasGeneratedSchedule(
    const AtlasVerificationContext &ctx) {
  assert(ctx.generated && "generated checks require the structural stage");
  ModuleOp module = ctx.module;
  auto limit = atlasProgramWordLimit(module);
  if (failed(limit)) return failure();
  if (ctx.words.size() > *limit)
    return module.emitOpError("generated program exceeds the ")
           << *limit << "-word policy limit, including inserted delays"
           << atlasLimit("program-words", *limit, ctx.words.size());
  if (failed(verifyAtlasTimingState(module)) || failed(requireAtlasGeneratedArtifact(module)) ||
      failed(verifyAtlasBoundedDMAAddresses(ctx)) ||
      failed(verifyAtlasGeneratedDMAMemory(ctx)) || failed(verifyAtlasGeneratedDMAContract(ctx)) ||
      failed(verifyAtlasGeneratedMXUContract(ctx)) || failed(verifyAtlasGeneratedTileContract(ctx)) ||
      failed(verifyAtlasGeneratedCFGContract(ctx)) ||
      failed(verifyAtlasGeneratedSourceMemoryEffectContract(ctx)) ||
      failed(verifyAtlasGeneratedBufferContract(ctx)))
    return failure();
  return ctx.timed ? verifyAtlasTiming(ctx) : success();
}

LogicalResult mlir::atlas::verifyAtlasGeneratedSchedule(ModuleOp module) {
  if (module->hasAttr(kAtlasDMAWaitsPending))
    return module.emitOpError("generated stream still needs its DMA waits; "
                              "run --insert-atlas-dma-waits first");
  auto ctx = buildAtlasVerificationContext(module, /*generated=*/true);
  return failed(ctx) ? failure() : verifyAtlasGeneratedSchedule(*ctx);
}

namespace {
struct VerifyAtlasGeneratedSchedulePass
    : PassWrapper<VerifyAtlasGeneratedSchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyAtlasGeneratedSchedulePass)
  StringRef getArgument() const final {
    return "verify-atlas-generated-schedule";
  }
  StringRef getDescription() const final {
    return "Check generated resources, correspondence, branch slots and retained timing proofs";
  }
  void runOnOperation() override {
    if (failed(verifyAtlasGeneratedSchedule(getOperation())))
      signalPassFailure();
  }
};
} // namespace

void mlir::atlas::registerVerifyAtlasGeneratedSchedulePass() {
  PassRegistration<VerifyAtlasGeneratedSchedulePass>();
}

std::unique_ptr<Pass> mlir::atlas::createVerifyAtlasGeneratedSchedulePass() {
  return std::make_unique<VerifyAtlasGeneratedSchedulePass>();
}
