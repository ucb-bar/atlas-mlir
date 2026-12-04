#ifndef ATLAS_PIPELINE_H
#define ATLAS_PIPELINE_H

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"

namespace mlir::atlas {

struct AtlasCompileOptions : PassPipelineOptions<AtlasCompileOptions> {
  Option<unsigned> programSizeLimit{
      *this, "program-size-limit-bytes", llvm::cl::init(0),
      llvm::cl::desc("Optional smaller instruction-memory budget in bytes")};
  Option<std::string> allocationReport{
      *this, "allocation-report",
      llvm::cl::desc("Write the allocation plan as JSON to this file, also "
                     "when it does not fit")};
  Option<bool> vmemOffsets{*this, "vmem-offsets", llvm::cl::init(false),
      llvm::cl::desc("Use a known staging pointer and an LSU displacement for vector transfers")};
  Option<bool> trimDMAPrefills{*this, "trim-dma-prefills", llvm::cl::init(false),
      llvm::cl::desc("Clear only uncovered halves and reuse proven zero suffixes across register-only MXU work")};
  Option<bool> bankedDMAStaging{*this, "banked-dma-staging", llvm::cl::init(false),
      llvm::cl::desc("Rotate tile-only explicit DMA transfers through free staging windows in three VMEM banks")};
  Option<bool> relativeScalarLiterals{
      *this, "relative-scalar-literals", llvm::cl::init(false),
      llvm::cl::desc("Use a known scalar helper value for nearby constants")};
  Option<bool> enhancedVirtualScheduling{
      *this, "enhanced-virtual-scheduling", llvm::cl::init(false),
      llvm::cl::desc("Enable register-aware scheduling and address sinking")};
  Option<bool> guardedPack{
      *this, "guarded-pack", llvm::cl::desc("Convert proven-finite PACK through MXU"),
      llvm::cl::init(false)};
};

// --atlas-compile: one virtual function to timed machine IR, with every
// verifier. MXU and register pressure are recovered by spilling, boundary
// tiles become schedulable DMA, and the stream scheduler reorders each block
// and inserts its delays. Every tool that compiles virtual IR runs this, or
// its stages in order: --atlas-compile-verify, -schedule, -spill, -lower and
// -time.
void buildAtlasCompilePipeline(OpPassManager &pm,
                               const AtlasCompileOptions &options);

// --atlas-compile-unscheduled: the native binding's qualification lowering.
// The same spilling, lowering and verifiers, but no boundary DMA, virtual or
// stream scheduling: delays are inserted in source order.
void buildAtlasCompileUnscheduledPipeline(OpPassManager &pm,
                                          const AtlasCompileOptions &options);

void registerAtlasCompilePipelines();

} // namespace mlir::atlas

#endif
