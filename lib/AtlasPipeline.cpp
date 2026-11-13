#include "Atlas/AtlasPipeline.h"
#include "Atlas/AtlasDMAWaitInsertion.h"
#include "Atlas/AtlasBranchRelaxation.h"
#include "Atlas/AtlasDelayInsertion.h"
#include "Atlas/AtlasEncoding.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasGeneratedSchedule.h"
#include "Atlas/AtlasGuardedPack.h"
#include "Atlas/AtlasScheduling.h"
#include "Atlas/AtlasSpilling.h"
#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasStreamVerification.h"
#include "Atlas/AtlasVirtualBoundaryToDMA.h"
#include "Atlas/AtlasVirtualScheduling.h"
#include "Atlas/AtlasVirtualToMachine.h"
#include "Atlas/AtlasVirtualVerification.h"
#include "Atlas/AtlasLoop.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasTiming.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/PassRegistry.h"
#include <vector>

using namespace mlir;
using namespace mlir::atlas;

namespace {
// The selected virtual allocator reserves x30/x31. A profiled program writes
// its start cycle to DBG1, then replaces it with the modulo-2^32 delta after
// atlas.complete has drained all prior fixed-latency work. DBG0 remains the
// existing completion signal. This is the kernel's own interval; the
// free-running cycle MMIO register cannot be bracketed accurately over JTAG.
struct InstrumentAtlasKernelCyclesPass
    : PassWrapper<InstrumentAtlasKernelCyclesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InstrumentAtlasKernelCyclesPass)
  // c00Only: one `csrrs x30, C00, x0` at entry and one before each ECALL, no
  // CSR writes. Otherwise the DBG1 delta form below.
  explicit InstrumentAtlasKernelCyclesPass(bool c00Only = false) : c00Only(c00Only) {}
  bool c00Only;
  StringRef getArgument() const final { return "instrument-atlas-kernel-cycles"; }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(requireAtlasGeneratedArtifact(module)))
      return signalPassFailure();
    auto stream = readAtlasStream(module, AtlasStreamReadMode::Verification);
    if (failed(stream) || stream->ops.empty())
      return signalPassFailure();
    ArrayRef<Operation *> ops = stream->ops;
    constexpr unsigned cycleReg = 30, startReg = 31;
    constexpr unsigned cycleCSR = 0xc00, instretCSR = 0xc02, dbg1CSR = 0xc11;
    unsigned traps = 0;
    for (auto [pc, op] : llvm::enumerate(ops)) {
      const timing::Instr &in = stream->instrs[pc];
      bool csrImmediate = in.op->opClass == timing::OpClass::Csr &&
                          in.op->name.back() == 'i';
      if ((timing::hasOperand(*in.op, "xd") &&
           (in.rd == cycleReg || in.rd == startReg)) ||
          (timing::hasOperand(*in.op, "x1") && !csrImmediate &&
           (in.rs1 == cycleReg || in.rs1 == startReg)) ||
          (timing::hasOperand(*in.op, "x2") &&
           (in.rs2 == cycleReg || in.rs2 == startReg))) {
        op->emitOpError("kernel cycle instrumentation needs reserved x30/x31");
        return signalPassFailure();
      }
      if (auto csr = dyn_cast<CSROp>(op);
          csr && (csr.getAddress() == dbg1CSR || csr.getAddress() == cycleCSR ||
                  csr.getAddress() == instretCSR)) {
        op->emitOpError("kernel cycle instrumentation needs untouched counter and DBG1 CSRs");
        return signalPassFailure();
      }
      if (auto trap = dyn_cast<TrapOp>(op)) {
        if (trap.getKind() != "ecall" || pc == 0 ||
            !ops[pc - 1]->hasAttr("atlas.complete")) {
          trap.emitOpError("profiled generated exits need atlas.complete immediately before ECALL");
          return signalPassFailure();
        }
        ++traps;
      }
    }
    if (traps == 0) {
      module.emitOpError("kernel cycle instrumentation needs an ECALL exit");
      return signalPassFailure();
    }

    // Insertion changes instruction indices. Preserve each original branch
    // target, including a back edge to the first original instruction: that
    // edge must skip the one-time entry snapshot. A direct edge to ECALL is
    // unsupported because it would bypass completion and the tail snapshot.
    std::vector<int64_t> shifted(ops.size());
    int64_t added = c00Only ? 1 : 2;
    for (size_t pc = 0; pc < ops.size(); ++pc) {
      if (isa<TrapOp>(ops[pc])) added += c00Only ? 1 : 4;
      shifted[pc] = int64_t(pc) + added;
    }
    OpBuilder builder(module.getContext());
    for (auto [pc, op] : llvm::enumerate(ops)) {
      auto distance = atlasRedirectDistance(op);
      if (!distance) continue;
      int64_t target = int64_t(pc) + *distance;
      if (target < 0 || target >= int64_t(ops.size()) ||
          isa<TrapOp>(ops[target])) {
        op->emitOpError("profiled redirect does not reach an original non-trap instruction");
        return signalPassFailure();
      }
      StringRef name = isa<BranchOp>(op) ? "offset_bytes" : "offset";
      op->setAttr(name, builder.getI32IntegerAttr(
                            int32_t(2 * (shifted[target] - shifted[pc]))));
    }

    auto tag = [&](Operation *newOp, Operation *owner) {
      auto block = owner->getAttr(kAtlasTagCFGBlock);
      if (block) newOp->setAttr(kAtlasTagCFGBlock, block);
      newOp->setAttr(kAtlasKernelCycleProfile, builder.getUnitAttr());
    };
    auto insertCSR = [&](Operation *before, Value &state, StringRef kind,
                         unsigned dst, unsigned source, unsigned address) {
      builder.setInsertionPoint(before);
      auto op = CSROp::create(builder, before->getLoc(), state.getType(), state,
                              kind, dst, source, address);
      tag(op, before);
      state = op.getResult();
    };
    Operation *first = ops.front();
    Value state = first->getOperand(0);
    insertCSR(first, state, "rrs", cycleReg, 0, cycleCSR);
    if (c00Only) {
      first->setOperand(0, state);
      for (Operation *original : ops) {
        auto trap = dyn_cast<TrapOp>(original);
        if (!trap) continue;
        state = trap.getState();
        insertCSR(trap, state, "rrs", cycleReg, 0, cycleCSR);
        trap.setOperand(state);
      }
      module->setAttr(kAtlasKernelCycleProfile, builder.getStringAttr("c00-pair-v1"));
      if (failed(relaxAtlasBranches(module))) signalPassFailure();
      return;
    }
    insertCSR(first, state, "rrw", 0, cycleReg, dbg1CSR);
    first->setOperand(0, state);

    for (Operation *original : ops) {
      auto trap = dyn_cast<TrapOp>(original);
      if (!trap) continue;
      state = trap.getState();
      insertCSR(trap, state, "rrs", cycleReg, 0, cycleCSR);
      insertCSR(trap, state, "rrs", startReg, 0, dbg1CSR);
      builder.setInsertionPoint(trap);
      auto sub = ALURegOp::create(builder, trap.getLoc(), state.getType(), state,
                                 "sub", cycleReg, cycleReg, startReg);
      tag(sub, trap);
      state = sub.getResult();
      insertCSR(trap, state, "rrw", 0, cycleReg, dbg1CSR);
      trap.setOperand(state);
    }
    module->setAttr(kAtlasKernelCycleProfile,
                    builder.getStringAttr("dbg1-c00-delta32-v1"));
    if (failed(relaxAtlasBranches(module))) signalPassFailure();
  }
};

// Fresh mandatory lowering clears any previous provider, and delay insertion
// produces a timed built-in stream. The machine verifier already includes all
// generated contracts and strict timing, plus LLVM target checks. Repeating
// those checks in two more passes adds no facts; retain their metadata update.
// This private pass is not used by standalone or custom-provider pipelines.
struct FinalizeAtlasMandatoryCompilationPass
    : PassWrapper<FinalizeAtlasMandatoryCompilationPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FinalizeAtlasMandatoryCompilationPass)
  StringRef getArgument() const final { return "finalize-atlas-mandatory-compilation"; }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(requireAtlasGeneratedArtifact(module)))
      return signalPassFailure();
    auto state = module->getAttrOfType<StringAttr>(kAtlasTimingState);
    auto provider = module->getAttrOfType<StringAttr>(kAtlasTimingProvider);
    if (!state || state.getValue() != "timed" || !provider ||
        provider.getValue() != timing::kNpuModelTimingProviderId) {
      module.emitError("mandatory finalization requires a timed built-in generated stream");
      return signalPassFailure();
    }
    SmallVector<uint32_t> words;
    if (failed(verifyAtlasArtifact(module, /*llvmBlock=*/true, words)))
      return signalPassFailure();
    recordAtlasVerifiedTiming(module, provider.getValue());
  }
};

// Live MXU handles become saved tiles before the strict virtual verifier,
// which bounds each unit's slots.
void buildVerifyStage(OpPassManager &pm, const AtlasCompileOptions &options) {
  pm.addPass(createSpillAtlasMXUStatePass());
  pm.addPass(createVerifyAtlasVirtualStreamPass());
  if (options.guardedPack)
    pm.addPass(createLowerAtlasGuardedPackPass());
}

// Boundary tiles become explicit DMA, which the scheduler can queue and
// overlap with other work.
void buildScheduleStage(OpPassManager &pm,
                        const AtlasCompileOptions &options) {
  pm.addPass(createLowerAtlasVirtualBoundaryToDMAPass());
  pm.addPass(createScheduleAtlasVirtualPass(options.preciseResidentSlots,
                                            options.prefetchResidentWeights));
  pm.addPass(createVerifyAtlasVirtualStreamPass());
}

// The schedule may exceed the registers; spilling recovers it.
void buildSpillStage(OpPassManager &pm, bool scheduled,
                     const AtlasCompileOptions &options) {
  pm.addPass(createSpillAtlasVirtualPass());
  pm.addPass(createVerifyAtlasVirtualStreamPass());
  pm.addPass(createLowerAtlasPackRelayoutPass());
  // The first schedule costed each PACK as its scalar relayout loop; order
  // the MXU round trips that replaced them by their own cost.
  if (scheduled)
    pm.addPass(createScheduleAtlasVirtualPass(options.preciseResidentSlots,
                                              options.prefetchResidentWeights));
  // Keep the allocated helper values visible in the virtual stage artifact,
  // and recover any register pressure introduced by the quantized BF16 tile.
  pm.addPass(createSpillAtlasVirtualPass());
  pm.addPass(createVerifyAtlasVirtualStreamPass());
}

void buildLowerStage(OpPassManager &pm, const AtlasCompileOptions &options) {
  pm.addPass(createLowerAtlasVirtualToMachinePass(options.allocationReport,
                                                options.programSizeLimit));
  if (options.profileKernelCycles && options.profileC00Markers) {
    pm.addPass(std::make_unique<InstrumentAtlasKernelCyclesPass>(true));
  } else if (options.profileKernelCycles || options.profileC00Markers) {
    pm.addPass(std::make_unique<InstrumentAtlasKernelCyclesPass>(
        bool(options.profileC00Markers)));
  }
}

// Each transfer's wait goes before what needs it done; the generated-schedule
// check requires the waits.
void insertDMAWaits(OpPassManager &pm, bool serialize = false) {
  pm.addPass(createInsertAtlasDMAWaitsPass(serialize));
  pm.addPass(createVerifyAtlasMachineStreamPass());
  pm.addPass(createVerifyAtlasGeneratedSchedulePass());
}

void verifyTimedStream(OpPassManager &pm) {
  pm.addPass(createVerifyAtlasMachineStreamPass());
  pm.addPass(createVerifyAtlasTimingPass());
  pm.addPass(createVerifyAtlasGeneratedSchedulePass());
}

// The stream scheduler reorders each block and inserts the delays its order
// needs.
void buildTimeStage(OpPassManager &pm, bool serialize) {
  insertDMAWaits(pm, serialize);
  pm.addPass(createScheduleAtlasStreamPass());
  verifyTimedStream(pm);
}
} // namespace

void mlir::atlas::buildAtlasCompilePipeline(OpPassManager &pm,
                                            const AtlasCompileOptions &options) {
  buildVerifyStage(pm, options);
  buildScheduleStage(pm, options);
  buildSpillStage(pm, /*scheduled=*/true, options);
  buildLowerStage(pm, options);
  buildTimeStage(pm, options.dmaSerialize);
}

void mlir::atlas::buildAtlasCompileUnscheduledPipeline(
    OpPassManager &pm, const AtlasCompileOptions &options) {
  if (options.guardedPack) {
    pm.addPass(createSpillAtlasMXUStatePass());
    pm.addPass(createLowerAtlasGuardedPackPass());
  }
  // Spilling admits MXU pressure, so it runs before strict verification.
  buildSpillStage(pm, /*scheduled=*/false, options);
  buildLowerStage(pm, options);
  insertDMAWaits(pm, options.dmaSerialize);
  pm.addPass(createInsertAtlasDelaysPass());
  pm.addPass(std::make_unique<FinalizeAtlasMandatoryCompilationPass>());
}

void mlir::atlas::registerAtlasCompilePipelines() {
  PassPipelineRegistration<AtlasCompileOptions>(
      "atlas-compile",
      "Compile one virtual Atlas function to timed, verified machine IR",
      buildAtlasCompilePipeline);
  PassPipelineRegistration<AtlasCompileOptions>(
      "atlas-compile-unscheduled",
      "Compile one virtual Atlas function without boundary DMA or scheduling, "
      "inserting delays in source order",
      buildAtlasCompileUnscheduledPipeline);
  PassPipelineRegistration<AtlasCompileOptions>("atlas-compile-verify",
                             "atlas-compile stage 1: spill MXU state and verify",
                             buildVerifyStage);
  PassPipelineRegistration<AtlasCompileOptions>(
      "atlas-compile-schedule",
      "atlas-compile stage 2: expose boundary DMA and schedule",
      buildScheduleStage);
  PassPipelineRegistration<AtlasCompileOptions>("atlas-compile-spill",
                             "atlas-compile stage 3: spill register pressure",
                             [](OpPassManager &pm, const AtlasCompileOptions &options) {
                               buildSpillStage(pm, /*scheduled=*/true, options);
                             });
  PassPipelineRegistration<AtlasCompileOptions>(
      "atlas-compile-lower",
      "atlas-compile stage 4: allocate and lower to machine IR",
      buildLowerStage);
  PassPipelineRegistration<>(
      "atlas-compile-time",
      "atlas-compile stage 5: insert DMA waits, stream-schedule and verify timing",
      [](OpPassManager &pm) { buildTimeStage(pm, /*serialize=*/false); });
}
