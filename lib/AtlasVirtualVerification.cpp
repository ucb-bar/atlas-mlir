#include "Atlas/AtlasVirtualVerification.h"
#include "Atlas/AtlasAddressAnalysis.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasSpilling.h"
#include "Atlas/AtlasVirtualAllocation.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include <iterator>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::atlas;

namespace {
// One scalar arithmetic admission rule is shared by every virtual family.
std::optional<LogicalResult> verifyScalarArithmetic(Operation &operation) {
  if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
    Type type = constant.getResult().getType();
    if (!isa<IntegerAttr>(constant.getValue()) || (!type.isInteger(1) && !type.isInteger(32)))
      return constant.emitOpError("virtual scalar constants require i1 or i32");
    return success();
  }
  if (isa<arith::AddIOp, arith::SubIOp, arith::AndIOp, arith::OrIOp,
          arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp>(operation)) {
    Type type = operation.getResult(0).getType();
    bool logical = isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(operation);
    if (!type.isInteger(32) && !(logical && type.isInteger(1)))
      return operation.emitOpError("virtual scalar arithmetic requires i32 (logical bitwise operations also admit i1)");
    if (auto flags = operation.getAttrOfType<arith::IntegerOverflowFlagsAttr>("overflowFlags");
        flags && flags.getValue() != arith::IntegerOverflowFlags::none)
      return operation.emitOpError("virtual scalar arithmetic requires wrapping arithmetic");
    if (isa<arith::ShLIOp, arith::ShRUIOp>(operation)) {
      auto range = provenI32UnsignedRange(operation.getOperand(1), &operation);
      if (!range || range->last >= 32)
        return operation.emitOpError("virtual shift distance needs a proven unsigned range below32");
    }
    return success();
  }
  if (auto extension = dyn_cast<arith::ExtUIOp>(operation)) {
    if (!extension.getIn().getType().isInteger(1) || !extension.getOut().getType().isInteger(32))
      return extension.emitOpError("virtual extension requires i1 to i32");
    return success();
  }
  if (auto cmp = dyn_cast<arith::CmpIOp>(operation)) {
    if (!cmp.getLhs().getType().isInteger(32) || !cmp.getRhs().getType().isInteger(32))
      return cmp.emitOpError("virtual scalar comparison requires i32 operands");
    return success();
  }
  return std::nullopt;
}

// The DRAM bytes [first, last) a virtual DMA launch moves, and whether it
// writes them. The launch's op verifier proves its address and size.
struct DRAMEffect {
  std::optional<std::pair<uint64_t, uint64_t>> span;
  bool write;
};

DRAMEffect dramEffect(Operation *launch) {
  std::optional<VirtualDMATransfer> transfer = virtualDMATransfer(launch);
  assert(transfer && "a virtual DMA launch");
  std::optional<uint32_t> first = provenI32(transfer->dram->get()),
                          bytes = provenI32(transfer->size->get());
  DRAMEffect e{std::nullopt, transfer->store};
  if (first && bytes)
    e.span = {{*first, static_cast<uint64_t>(*first) + *bytes}};
  return e;
}

// Track the weights resident on each unit and the current version of each
// live accumulator, at most one per hardware slot, within a block. A weight
// stays resident while it has uses left, so every use finds it.
struct VirtualMXUResources {
  SmallVector<Value, kVirtualMXUSlots> weights[2];
  SmallVector<Value, kVirtualMXUSlots> accumulators[2];
  llvm::DenseMap<Value, unsigned> remainingUses;
  bool allowPressure = false;

  // The resident weights of `unit` that something still uses.
  SmallVector<Value, kVirtualMXUSlots> &liveWeights(unsigned unit) {
    llvm::erase_if(weights[unit],
                   [&](Value weight) { return remainingUses[weight] == 0; });
    return weights[unit];
  }

  LogicalResult startAccumulator(Operation &op, unsigned unit, Value acc,
                                 StringRef verb) {
    if (!allowPressure && accumulators[unit].size() >= kVirtualMXUSlots)
      return op.emitOpError("cannot ")
             << verb << " a unit with " << kVirtualMXUSlots
             << " live accumulators";
    accumulators[unit].push_back(acc);
    return success();
  }

  // Replace the live accumulator version `acc` with `next`, or retire it.
  LogicalResult consumeAccumulator(Operation &op, unsigned unit, Value acc,
                                   Value next) {
    auto found = llvm::find(accumulators[unit], acc);
    if (found == accumulators[unit].end())
      return op.emitOpError("must consume the current accumulator version; "
                            "stale accumulator handle");
    if (next)
      *found = next;
    else
      accumulators[unit].erase(found);
    return success();
  }

  LogicalResult verify(Operation &op) {
    if (auto load = dyn_cast<VirtualMXULoadWeightOp>(op)) {
      Value weight = load.getWeight();
      unsigned unit = cast<VirtualMXUWeightType>(weight.getType()).getUnit();
      if (unit > 1)
        return op.emitOpError("MXU unit must be in [0, 1]");
      if (!allowPressure && liveWeights(unit).size() >= kVirtualMXUSlots)
        return op.emitOpError("cannot load a weight on a unit with ")
               << kVirtualMXUSlots << " live weights";
      weights[unit].push_back(weight);
      remainingUses[weight] =
          std::distance(weight.use_begin(), weight.use_end());
      return success();
    }
    if (isa<VirtualMXULoadAccFP8Op, VirtualMXULoadAccBF16Op>(op)) {
      Value acc = op.getResult(1);
      unsigned unit = cast<VirtualMXUAccType>(acc.getType()).getUnit();
      if (unit > 1)
        return op.emitOpError("MXU unit must be in [0, 1]");
      return startAccumulator(op, unit, acc, "load");
    }
    if (auto reset = dyn_cast<VirtualMXUResetOp>(op)) {
      unsigned unit = cast<VirtualMXUAccType>(reset.getAcc().getType()).getUnit();
      if (unit > 1)
        return op.emitOpError("MXU unit must be in [0, 1]");
      --remainingUses[reset.getWeight()];
      return startAccumulator(op, unit, reset.getAcc(), "reset");
    }
    if (auto accumulate = dyn_cast<VirtualMXUAccumulateOp>(op)) {
      unsigned unit =
          cast<VirtualMXUAccType>(accumulate.getAcc().getType()).getUnit();
      if (unit > 1)
        return op.emitOpError("MXU unit must be in [0, 1]");
      --remainingUses[accumulate.getWeight()];
      return consumeAccumulator(op, unit, accumulate.getAcc(),
                                accumulate.getNextAcc());
    }
    Value acc = virtualMXUReadoutAcc(&op);
    unsigned unit = cast<VirtualMXUAccType>(acc.getType()).getUnit();
    if (unit > 1)
      return op.emitOpError("MXU unit must be in [0, 1]");
    return consumeAccumulator(op, unit, acc, Value{});
  }

  LogicalResult verifyClosed(Operation *where) {
    for (unsigned unit = 0; unit < 2; ++unit)
      if (!accumulators[unit].empty())
        return where->emitOpError(
                   "must read out the live MXU accumulator before block exit; unit ")
               << unit;
    return success();
  }

  LogicalResult verifyEdge(Operation &where, ValueRange operands) {
    llvm::DenseSet<Value> forwarded;
    for (Value value : operands) {
      auto type = dyn_cast<VirtualMXUAccType>(value.getType());
      if (!type) continue;
      if (type.getUnit() > 1 ||
          !llvm::is_contained(accumulators[type.getUnit()], value) ||
          !forwarded.insert(value).second)
        return where.emitOpError(
            "must forward each current MXU accumulator exactly once per edge");
    }
    for (auto &unit : accumulators)
      for (Value value : unit)
        if (!forwarded.contains(value))
          return where.emitOpError("cannot drop a live MXU accumulator at a CFG edge");
    return success();
  }
};

// The virtual state is an SSA edge value. Every successor receives the current
// state as its first block argument; a conditional branch may pass that same
// state to both mutually exclusive successors. MLIR checks ordinary value
// dominance and the remaining block-argument types.
LogicalResult verifySuccessor(Operation &op, Block *dest, ValueRange operands,
                              Value state) {
  if (dest->getNumArguments() == 0 ||
      !isa<VirtualStateType>(dest->getArgument(0).getType()) ||
      operands.empty() || operands.front() != state) {
    op.emitOpError("must pass the current virtual state as successor argument 0");
    return failure();
  }
  return success();
}

LogicalResult verifyVirtualBlock(Block &block, bool entry, bool cfg,
                                 unsigned &starts, unsigned &outputs,
                                 llvm::DenseSet<int64_t> &outputIndices,
                                 bool allowMXUPressure, bool allowMXUCFG) {
  Value state;
  VirtualMXUResources mxu;
  mxu.allowPressure = allowMXUPressure;
  if (cfg) {
    if (entry) {
      for (BlockArgument arg : block.getArguments())
        if (!arg.getType().isInteger(1) && !arg.getType().isInteger(32)) {
          block.getParentOp()->emitOpError(
              "virtual entry arguments must be i1/i32 controls; tiles enter through virtual_input_bf16");
          return failure();
        }
    } else {
      if (block.getNumArguments() == 0 ||
          !isa<VirtualStateType>(block.getArgument(0).getType())) {
        block.getParentOp()->emitOpError(
            "non-entry virtual block requires a virtual_state argument 0");
        return failure();
      }
      state = block.getArgument(0);
      for (BlockArgument arg : block.getArguments().drop_front()) {
        if (allowMXUCFG && isa<VirtualMXUWeightType, VirtualMXUAccType>(arg.getType())) {
          bool accumulator = isa<VirtualMXUAccType>(arg.getType());
          unsigned unit = accumulator ? cast<VirtualMXUAccType>(arg.getType()).getUnit()
                                      : cast<VirtualMXUWeightType>(arg.getType()).getUnit();
          if (unit > 1)
            return block.getParentOp()->emitOpError("MXU unit must be in [0, 1]");
          if (accumulator) mxu.accumulators[unit].push_back(arg);
          else {
            mxu.weights[unit].push_back(arg);
            mxu.remainingUses[arg] = std::distance(arg.use_begin(), arg.use_end());
          }
          continue;
        }
        if (!isa<VirtualBF16Type, VirtualFP8Type>(arg.getType()) &&
            !arg.getType().isInteger(1) && !arg.getType().isInteger(32)) {
          block.getParentOp()->emitOpError(
              "virtual block arguments must be BF16/FP8 tiles or i1/i32 controls");
          return failure();
        }
      }
    }
  }

  for (Operation &operation : block.getOperations()) {
    // Dominance alone permits cross-block captures of resident handles.
    for (Value operand : operation.getOperands()) {
      if (isa<VirtualMXUWeightType, VirtualMXUAccType>(operand.getType()) &&
          operand.getParentBlock() != &block)
        return operation.emitOpError(
            "virtual MXU handles cannot cross CFG blocks");
    }
    if (auto start = dyn_cast<VirtualStartOp>(operation)) {
      if (!entry || &operation != &block.front() || ++starts != 1 || state) {
        start.emitOpError("virtual_start must be the unique first entry operation");
        return failure();
      }
      state = start.getNext();
      continue;
    }
    if (auto input = dyn_cast<VirtualInputBF16Op>(operation)) {
      if (!state || input.getState() != state) {
        input.emitOpError("nonlinear virtual state chain");
        return failure();
      }
      state = input.getNext();
      continue;
    }
    if (auto input = dyn_cast<VirtualInputFP8Op>(operation)) {
      if (!state || input.getState() != state) {
        input.emitOpError("nonlinear virtual state chain");
        return failure();
      }
      state = input.getNext();
      continue;
    }
    if (auto output = dyn_cast<VirtualOutputBF16Op>(operation)) {
      if (!state || output.getState() != state) {
        output.emitOpError("nonlinear virtual state chain");
        return failure();
      }
      int64_t index = output.getIndexAttr().getValue().getSExtValue();
      if (!outputIndices.insert(index).second) {
        output.emitOpError("duplicate virtual output index ") << index;
        return failure();
      }
      state = output.getNext();
      ++outputs;
      continue;
    }
    // Atomic: a load returns its tile and a store completes in place, in
    // state order. Physical waits come after lowering.
    if (isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op,
            VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op>(operation)) {
      if (!state || operation.getOperand(0) != state)
        return operation.emitOpError("nonlinear virtual state chain");
      state = operation.getResult(0);
      if (isa<VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op>(operation))
        ++outputs;
      continue;
    }
    if (isa<VirtualSlotOp>(operation))
      continue;
    if (isAtlasSpillStore(&operation) || isAtlasSpillLoad(&operation) ||
        isAtlasSlotAccess(&operation) || isa<VirtualControlOp>(operation)) {
      if (!state || operation.getOperand(0) != state)
        return operation.emitOpError("nonlinear virtual state chain");
      if (auto save = dyn_cast<VirtualSaveOp>(operation))
        if (save.getSlot().getDefiningOp<VirtualSlotOp>().getPurpose() == "output") ++outputs;
      state = operation.getResult(0);
      continue;
    }
    if (isa<VirtualMXULoadWeightOp, VirtualMXULoadAccFP8Op,
            VirtualMXULoadAccBF16Op, VirtualMXUResetOp, VirtualMXUAccumulateOp,
            VirtualMXUReadoutBF16Op, VirtualMXUReadoutFP8Op>(operation)) {
      if (!state || operation.getOperand(0) != state)
        return operation.emitOpError("nonlinear virtual state chain");
      if (failed(mxu.verify(operation)))
        return failure();
      state = operation.getResult(0);
      continue;
    }
    if (auto matmul = dyn_cast<VirtualMXUMatmulOp>(operation)) {
      unsigned unit = matmul.getUnit();
      if (unit > 1)
        return matmul.emitOpError("unit must be in [0, 1]");
      if (!mxu.accumulators[unit].empty())
        return matmul.emitOpError(
            "legacy virtual_mxu_matmul cannot overwrite a live accumulator");
      // Legacy matmul overwrites a weight slot and completes readout internally.
      if (!mxu.liveWeights(unit).empty())
        return matmul.emitOpError(
            "legacy virtual_mxu_matmul cannot overwrite a live weight");
      continue;
    }
    if (isa<VirtualVPUUnaryOp, VirtualVPUBinaryOp, VirtualVPUReduceOp,
            VirtualVPUSplatOp, VirtualXLUTransposeOp, VirtualPackFP8Op,
            VirtualPackRoundTripBF16Op, VirtualRawPackFP8Op, VirtualScaleConstantOp>(operation))
      continue;
    if (auto scalar = verifyScalarArithmetic(operation)) {
      if (failed(*scalar)) return failure();
      continue;
    }
    if (cfg) {
      bool resourceEdge = allowMXUCFG && isa<cf::BranchOp, cf::CondBranchOp>(operation);
      if (!resourceEdge && operation.hasTrait<OpTrait::IsTerminator>() &&
          failed(mxu.verifyClosed(&operation)))
        return failure();
      if (auto branch = dyn_cast<cf::BranchOp>(operation)) {
        if (resourceEdge && failed(mxu.verifyEdge(operation, branch.getDestOperands())))
          return failure();
        return verifySuccessor(operation, branch.getDest(),
                               branch.getDestOperands(), state);
      }
      if (auto branch = dyn_cast<cf::CondBranchOp>(operation)) {
        if (resourceEdge &&
            (failed(mxu.verifyEdge(operation, branch.getTrueDestOperands())) ||
             failed(mxu.verifyEdge(operation, branch.getFalseDestOperands()))))
          return failure();
        if (failed(verifySuccessor(operation, branch.getTrueDest(),
                                   branch.getTrueDestOperands(), state)) ||
            failed(verifySuccessor(operation, branch.getFalseDest(),
                                   branch.getFalseDestOperands(), state)))
          return failure();
        return success();
      }
      if (auto ret = dyn_cast<func::ReturnOp>(operation)) {
        if (!state || ret.getNumOperands() != 1 || ret.getOperand(0) != state) {
          ret.emitOpError("must return the current virtual state");
          return failure();
        }
        return success();
      }
    }
    operation.emitOpError("operation is outside the virtual Atlas stage");
    return failure();
  }
  if (cfg) {
    block.getParentOp()->emitOpError("virtual CFG block has no terminator");
    return failure();
  }
  return mxu.verifyClosed(block.getParentOp());
}

LogicalResult verifyVirtualFunction(func::FuncOp function,
                                  bool allowMXUPressure, bool allowMXUCFG) {
  if (function->hasAttr(kAtlasExtendedSpillFrame) &&
      (!isa<UnitAttr>(function->getAttr(kAtlasExtendedSpillFrame)) ||
       function->hasAttr("atlas.resident_vmem")))
    return function.emitOpError("extended spill frame is a unit marker for DRAM-mode functions");
  if (function->hasAttr("atlas.resident_full_vmem") &&
      (!isa<UnitAttr>(function->getAttr("atlas.resident_full_vmem")) ||
       !function->hasAttr("atlas.resident_vmem")))
    return function.emitOpError("full VMEM address contract requires resident VMEM mode and a unit marker");
  if (function->hasAttr("atlas.resident_vmem")) {
    if (!isa<UnitAttr>(function->getAttr("atlas.resident_vmem")) ||
        function.getNumArguments() || function->hasAttr("atlas.input_dram_base") ||
        function->hasAttr("atlas.output_dram_base") || function->hasAttr("atlas.control_dram_base"))
      return function.emitOpError("resident VMEM mode requires a unit marker and no DRAM or scalar boundary");
    bool otherBoundary = false;
    function.walk([&](Operation *op) {
      otherBoundary |= isa<VirtualInputFP8Op, VirtualInputBF16Op, VirtualOutputBF16Op,
                           VirtualDMALoadFP8Op, VirtualDMALoadBF16Op,
                           VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op>(op);
    });
    if (otherBoundary)
      return function.emitOpError("resident VMEM mode accepts only pinned input/output slots");
  }
  if (function->hasAttr("atlas.memory_controls")) {
    if (!isa<UnitAttr>(function->getAttr("atlas.memory_controls")) ||
        !function.getNumArguments() || function.getNumArguments() > 256)
      return function.emitOpError("memory control ABI requires at most 256 controls");
    for (Value argument : function.getArguments())
      if (!argument.use_empty())
        return function.emitOpError("memory controls must be read through virtual_control");
  }
  if (function.isExternal() || function.getBody().empty() ||
      function.getFunctionType().getNumResults() != 1 ||
      !isa<VirtualStateType>(function.getFunctionType().getResult(0))) {
    function.emitOpError("virtual function must have a body and return one virtual_state");
    return failure();
  }
  unsigned starts = 0;
  unsigned outputs = 0;
  llvm::DenseSet<int64_t> outputIndices;
  Block *returnBlock = nullptr;
  for (Block &block : function.getBody()) {
    if (failed(verifyVirtualBlock(block, &block == &function.getBody().front(),
                                  /*cfg=*/true, starts, outputs,
                                  outputIndices, allowMXUPressure, allowMXUCFG)))
      return failure();
    if (isa<func::ReturnOp>(block.getTerminator())) {
      if (returnBlock) {
        function.emitOpError("virtual CFG requires one return block");
        return failure();
      }
      returnBlock = &block;
    }
  }
  if (starts != 1 || outputs == 0) {
    function.emitOpError("virtual CFG requires one start and at least one output");
    return failure();
  }
  if (!returnBlock) {
    function.emitOpError("virtual CFG requires a return block");
    return failure();
  }
  if (failed(verifyAtlasOutputBuffer(function))) return failure();
  bool explicitBuffer = function->hasAttr("atlas.output_dram_bytes");
  // For the indexed ABI, all externally visible outputs live in the
  // unique return block. Thus every terminating path executes them exactly
  // once. More general path-sensitive boundary effects need a separate proof.
  for (Block &block : function.getBody())
    for (Operation &op : block)
      if (isa<VirtualOutputBF16Op, VirtualDMAStoreFP8Op,
              VirtualDMAStoreBF16Op>(op) &&
          &block != returnBlock && !explicitBuffer) {
        op.emitOpError("virtual CFG outputs must be in the return block");
        return failure();
      }
  for (Block &block : function.getBody())
    for (Operation &op : block)
      if (auto save = dyn_cast<VirtualSaveOp>(op))
        if (save.getSlot().getDefiningOp<VirtualSlotOp>().getPurpose() == "output" &&
            &block != returnBlock)
          return save.emitOpError("resident VMEM outputs must be in the return block");
  llvm::DenseSet<Block *> reachable;
  llvm::SmallVector<Block *> pending{&function.getBody().front()};
  while (!pending.empty()) {
    Block *block = pending.pop_back_val();
    if (!reachable.insert(block).second)
      continue;
    for (Block *successor : block->getTerminator()->getSuccessors())
      pending.push_back(successor);
  }
  if (reachable.size() != function.getBody().getBlocks().size()) {
    function.emitOpError("virtual CFG contains an unreachable block");
    return failure();
  }
  return verifyAtlasSpillSlots(function);
}

struct VerifyAtlasVirtualStreamPass
    : PassWrapper<VerifyAtlasVirtualStreamPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyAtlasVirtualStreamPass)

  StringRef getArgument() const final { return "verify-atlas-virtual-stream"; }
  StringRef getDescription() const final {
    return "Check virtual BF16 SSA values, CFG state edges, and stage isolation";
  }

  void runOnOperation() override {
    if (failed(mlir::atlas::verifyAtlasVirtualModule(getOperation())))
      return signalPassFailure();
  }
};
} // namespace

LogicalResult mlir::atlas::verifyAtlasVirtualModule(ModuleOp module,
                                                  bool allowMXUPressure,
                                                  bool allowMXUCFG) {
  bool hasFunctions = llvm::any_of(module.getBody()->getOperations(),
                                   [](Operation &op) { return isa<func::FuncOp>(op); });
  if (hasFunctions) {
    for (Operation &op : module.getBody()->getOperations()) {
      auto function = dyn_cast<func::FuncOp>(op);
      if (!function)
        return op.emitOpError(
            "virtual CFG module must contain only func.func operations");
      if (failed(verifyVirtualFunction(function, allowMXUPressure, allowMXUCFG)))
        return failure();
    }
    return success();
  }
  unsigned starts = 0;
  unsigned outputs = 0;
  llvm::DenseSet<int64_t> outputIndices;
  if (failed(verifyVirtualBlock(*module.getBody(), /*entry=*/true,
                                /*cfg=*/false, starts, outputs,
                                outputIndices, allowMXUPressure, allowMXUCFG)))
    return failure();
  if (starts != 1 || outputs == 0)
    return module.emitOpError(
        "virtual stream requires one start and at least one output");
  return success();
}

void mlir::atlas::registerVerifyAtlasVirtualStreamPass() {
  PassRegistration<VerifyAtlasVirtualStreamPass>();
}

std::unique_ptr<Pass> mlir::atlas::createVerifyAtlasVirtualStreamPass() {
  return std::make_unique<VerifyAtlasVirtualStreamPass>();
}

std::optional<VirtualDMATransfer>
mlir::atlas::virtualDMATransfer(Operation *op) {
  return llvm::TypeSwitch<Operation *, std::optional<VirtualDMATransfer>>(op)
      .Case<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op>([](auto load) {
        return VirtualDMATransfer{&load.getDramByteMutable(),
                                  &load.getSizeBytesMutable(), load.getValue(),
                                  false};
      })
      .Case<VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op>([](auto store) {
        return VirtualDMATransfer{&store.getDramByteMutable(),
                                  &store.getSizeBytesMutable(), store.getSrc(),
                                  true};
      })
      .Default([](Operation *) { return std::nullopt; });
}

Value mlir::atlas::virtualMXUReadoutAcc(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<VirtualMXUReadoutBF16Op, VirtualMXUReadoutFP8Op>(
          [](auto readout) { return readout.getAcc(); })
      .Default([](Operation *) { return Value(); });
}

bool mlir::atlas::isVirtualDMAImmediate(Value value) {
  if (!value.getDefiningOp<arith::ConstantOp>() || !value.getType().isInteger(32) ||
      value.use_empty())
    return false;
  return llvm::all_of(value.getUses(), [](OpOperand &use) {
    auto transfer = virtualDMATransfer(use.getOwner());
    return transfer && (&use == transfer->dram || &use == transfer->size);
  });
}

bool mlir::atlas::isVirtualDMALoadedTile(Value value) {
  auto result = dyn_cast<OpResult>(value);
  return result && result.getResultNumber() == 1 &&
         isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op>(result.getOwner());
}

bool mlir::atlas::virtualDMAConflict(Operation *a, Operation *b) {
  DRAMEffect x = dramEffect(a), y = dramEffect(b);
  if (!x.write && !y.write)
    return false;
  // A span that cannot be proven may touch anything.
  return !x.span || !y.span ||
         (x.span->first < y.span->second && y.span->first < x.span->second);
}
