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
  Option<bool> guardedPack{
      *this, "guarded-pack", llvm::cl::desc("Convert proven-finite PACK through MXU"),
      llvm::cl::init(false)};
  Option<bool> dmaSerialize{
      *this, "dma-serialize", llvm::cl::init(false),
      llvm::cl::desc("Keep at most one explicit DMA transfer in flight: complete "
                     "every pending transfer before each launch (upstream "
                     "conservative DMA programming rule); the stream verifier "
                     "then rejects any overlapping launch")};
  Option<bool> profileKernelCycles{
      *this, "profile-kernel-cycles", llvm::cl::init(false),
      llvm::cl::desc("Publish an in-program 32-bit kernel cycle delta to DBG1; "
                     "the host may read the separately cleared instret MMIO counter")};
  Option<bool> profileC00Markers{
      *this, "profile-c00-markers", llvm::cl::init(false),
      llvm::cl::desc("Read C00 once at kernel entry and once before the final "
                     "ECALL, writing no CSR; an external ROI counter toggles "
                     "on C00 reads (FireSim whole-application profiling)")};
  Option<bool> preciseResidentSlots{
      *this, "precise-resident-slots", llvm::cl::init(false),
      llvm::cl::desc("Let virtual scheduling move proven pinned full-resident "
                     "VMEM slot accesses across independent work")};
  Option<bool> prefetchResidentWeights{
      *this, "prefetch-resident-weights", llvm::cl::init(false),
      llvm::cl::desc("Schedule an independent next weight for the same FP8 "
                     "activation before its current MXU contraction when "
                     "two weight slots and resident registers permit")};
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
