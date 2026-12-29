#include "Atlas/AtlasVirtualAllocation.h"
#include "Atlas/AtlasWorkBudget.h"
#include "Atlas/AtlasDMAAllocationVerification.h"
#include "Atlas/AtlasMXUAllocationVerification.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasSpilling.h"
#include "Atlas/AtlasRegisterAllocationVerification.h"
#include "Atlas/AtlasTarget.h"
#include "Atlas/AtlasVirtualVerification.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/AsmState.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include <algorithm>
#include <iterator>
#include <tuple>

using namespace mlir;
using namespace mlir::atlas;

namespace {
constexpr unsigned kTensorPairTemporary = 62;
// BF16 pairs this far apart share both of their banks. A bank reads one register per cycle.
constexpr unsigned kTensorBankPairs = 16;
// Each DMA transfer in flight holds a channel and a staging window the size of
// a BF16 tile.
constexpr uint32_t kStagingWindowWords = kAtlasBF16TileWords;

// Whether `function` has FP8 values, which keep m0-m31 and move BF16 pairs
// above them, and a pack, which keeps x10-x17 for its relayout loop.
void findReservations(func::FuncOp function, bool &mixedFp8, bool &hasPack) {
  mixedFp8 = false;
  hasPack = false;
  function.walk([&](Operation *op) {
    hasPack |= isa<VirtualPackFP8Op>(op);
    for (Type type : op->getResultTypes())
      mixedFp8 |= isa<VirtualFP8Type>(type);
  });
}

FixedResourcePlacement selectedResources() {
  FixedResourcePlacement resources;
  resources.tensorTemporary = kTensorPairTemporary;
  resources.scalarTemporary = 27;
  resources.firstScalarValue = 10;
  resources.lastScalarValue = 26;
  resources.halfSizeReg = 2;
  resources.haltReg = 1;
  resources.inputBaseReg = 6;
  resources.inputDramReg = 1;
  resources.outputBaseReg = 8;
  resources.outputDramReg = 3;
  resources.loadChannel = 0;
  resources.storeChannel = 1;
  resources.inputWord = 0;
  resources.outputWord = 65536;
  resources.mailboxWord = 0;
  resources.inputWindowWords = 65536;
  resources.outputWindowWords = 65536;
  resources.packWord = 32768;
  resources.packRelayoutWord = 33024;
  resources.stagingWord = 131072;
  resources.dmaBaseReg = 4;
  resources.dmaDramReg = 7;
  resources.dmaSizeReg = 9;
  // Bank 2: eight DMA staging windows first, then the spill frame. The
  // boundary windows and PACK scratch use banks 0 and 1.
  resources.spillWord = resources.stagingWord + kAtlasDMAChannels * kStagingWindowWords;
  resources.spillWindowWords = 65536 - kAtlasDMAChannels * kStagingWindowWords;
  resources.loopSpillWindowWords = kAtlasVmemBytes / 4 - resources.spillWord;
  resources.scaleReg = 3;
  resources.packSourceRegs = {10, 11};
  resources.packDestinationReg = 12;
  resources.packRowReg = 13;
  resources.packRowsReg = 14;
  resources.packTemporaryRegs = {16, 17};
  resources.mxuWeightSlot = 0;
  resources.mxuAccSlot = 0;
  return resources;
}

unsigned firstScalarValue(const FixedResourcePlacement &fixed, bool hasPack) {
  return hasPack ? fixed.lastPackRegister() + 1 : fixed.firstScalarValue;
}

unsigned capacity(RegisterKind kind, bool mixedFp8, bool hasPack) {
  if (kind == RegisterKind::BF16)
    return (kTensorPairTemporary - (mixedFp8 ? kFP8Registers : 0)) / 2;
  if (kind == RegisterKind::FP8)
    return kFP8Registers;
  FixedResourcePlacement fixed = selectedResources();
  return fixed.lastScalarValue - firstScalarValue(fixed, hasPack) + 1;
}
} // namespace

std::optional<ScalarImmediate> mlir::atlas::scalarImmediateFor(Operation *op) {
  if (op->getNumOperands() != 2 || op->getNumResults() != 1)
    return std::nullopt;
  bool commutative = isa<arith::AddIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op);
  bool shift = isa<arith::ShLIOp, arith::ShRUIOp>(op);
  auto cmp = dyn_cast<arith::CmpIOp>(op);
  if (!commutative && !shift && !cmp) return std::nullopt;
  if (!op->getOperand(0).getType().isInteger(32) &&
      !(op->getOperand(0).getType().isInteger(1) &&
        isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op)))
    return std::nullopt;
  for (unsigned index : {1u, 0u}) {
    if (index == 0 && shift) continue;
    auto constant = op->getOperand(index).getDefiningOp<arith::ConstantOp>();
    auto attr = constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr{};
    if (!attr) continue;
    uint32_t bits = uint32_t(attr.getValue().getZExtValue());
    int64_t immediate = int32_t(bits);
    StringRef kind, finish;
    if (cmp) {
      auto predicate = cmp.getPredicate();
      if (index == 0) {
        switch (predicate) {
        case arith::CmpIPredicate::slt: predicate = arith::CmpIPredicate::sgt; break;
        case arith::CmpIPredicate::sle: predicate = arith::CmpIPredicate::sge; break;
        case arith::CmpIPredicate::sgt: predicate = arith::CmpIPredicate::slt; break;
        case arith::CmpIPredicate::sge: predicate = arith::CmpIPredicate::sle; break;
        case arith::CmpIPredicate::ult: predicate = arith::CmpIPredicate::ugt; break;
        case arith::CmpIPredicate::ule: predicate = arith::CmpIPredicate::uge; break;
        case arith::CmpIPredicate::ugt: predicate = arith::CmpIPredicate::ult; break;
        case arith::CmpIPredicate::uge: predicate = arith::CmpIPredicate::ule; break;
        default: break;
        }
      }
      if (predicate == arith::CmpIPredicate::eq || predicate == arith::CmpIPredicate::ne) {
        kind = "xori"; finish = predicate == arith::CmpIPredicate::eq ? "eq" : "ne";
      } else if (predicate == arith::CmpIPredicate::slt || predicate == arith::CmpIPredicate::sge) {
        kind = "slti"; if (predicate == arith::CmpIPredicate::sge) finish = "invert";
      } else if (predicate == arith::CmpIPredicate::sgt || predicate == arith::CmpIPredicate::sle) {
        kind = "slti"; ++immediate;
        if (predicate == arith::CmpIPredicate::sgt) finish = "invert";
      } else {
        kind = "sltiu";
        if (predicate == arith::CmpIPredicate::ugt || predicate == arith::CmpIPredicate::ule) {
          if (bits == UINT32_MAX) continue;
          immediate = int32_t(bits + 1);
        }
        if (predicate == arith::CmpIPredicate::uge || predicate == arith::CmpIPredicate::ugt)
          finish = "invert";
      }
    } else {
      kind = isa<arith::AddIOp>(op) ? "addi" : isa<arith::AndIOp>(op) ? "andi" :
          isa<arith::OrIOp>(op) ? "ori" : isa<arith::XOrIOp>(op) ? "xori" :
          isa<arith::ShLIOp>(op) ? "slli" : "srli";
    }
    if (shift ? bits > 31 : immediate < -2048 || immediate > 2047) continue;
    return ScalarImmediate{op->getOperand(1-index), kind, finish, int32_t(immediate), index};
  }
  return std::nullopt;
}

bool mlir::atlas::isVirtualScalarImmediate(Value value) {
  if (!value.getDefiningOp<arith::ConstantOp>() ||
      (!value.getType().isInteger(1) && !value.getType().isInteger(32)) || value.use_empty())
    return false;
  return llvm::all_of(value.getUses(), [](OpOperand &use) {
    auto immediate = scalarImmediateFor(use.getOwner());
    return immediate && immediate->operand == use.getOperandNumber();
  });
}

std::optional<RegisterKind> mlir::atlas::registerKindOf(Value value) {
  Type type = value.getType();
  if (isa<VirtualBF16Type>(type))
    return RegisterKind::BF16;
  if (isa<VirtualFP8Type>(type))
    return RegisterKind::FP8;
  if ((type.isInteger(1) || type.isInteger(32)) && !isVirtualDMAImmediate(value) &&
      !isVirtualScalarImmediate(value) &&
      !isAtlasMemoryControl(value))
    return RegisterKind::Scalar;
  return std::nullopt;
}

uint32_t mlir::atlas::atlasSpillFrameWords(Operation *program) {
  auto ports = program->getAttrOfType<IntegerAttr>("atlas.input_dram_base");
  if (!program->hasAttr(kAtlasProductLoop) || !ports)
    return selectedResources().spillWindowWords;
  return atlasLoopSpillFrameWords(ports.getInt());
}

uint32_t mlir::atlas::atlasLoopSpillFrameWords(uint64_t inputBase) {
  FixedResourcePlacement fixed = selectedResources();
  return atlasVmemBusSpan(inputBase, 1) ? fixed.spillWindowWords : fixed.loopSpillWindowWords;
}

RegisterCapacities mlir::atlas::registerCapacities(func::FuncOp function) {
  bool mixedFp8, hasPack;
  findReservations(function, mixedFp8, hasPack);
  return {capacity(RegisterKind::BF16, mixedFp8, hasPack),
          capacity(RegisterKind::FP8, mixedFp8, hasPack),
          capacity(RegisterKind::Scalar, mixedFp8, hasPack)};
}

std::string mlir::atlas::locationText(Location loc) {
  if (auto file = dyn_cast<FileLineColRange>(loc))
    return llvm::formatv("{0}:{1}:{2}",
                         llvm::sys::path::filename(file.getFilename()),
                         file.getStartLine(), file.getStartColumn())
        .str();
  std::string text;
  llvm::raw_string_ostream os(text);
  loc.print(os);
  return text;
}

VirtualAllocationPlan::VirtualAllocationPlan()
    : fixedResources(selectedResources()) {}

LogicalResult VirtualAllocationPlan::allocate(func::FuncOp function) {
  this->function = function;
  workExhausted = false;
  tileRegs.clear();
  fp8Regs.clear();
  scalarRegs.clear();
  mxuResources.clear();
  dmaTransfers.clear();
  scalarArgumentRegs.clear();
  findReservations(function, mixedFp8, hasPack);
  // Every resource is placed even after one does not fit, so the diagnostics
  // and report() name each one that does not. MXU and DMA state never
  // crosses a block, so each block places its own. DMA comes first: its
  // staging windows decide where each loaded tile's register begins.
  bool fits = true;
  unsigned nextTransfer = 0;
  for (Block &block : function.getBody())
    fits &= succeeded(placeDMA(block, nextTransfer));
  stageLoads();
  for (RegisterKind kind :
       {RegisterKind::BF16, RegisterKind::FP8, RegisterKind::Scalar})
    fits &= succeeded(colorValues(kind));
  if (function->hasAttr("atlas.memory_controls"))
    scalarArgumentRegs.assign(function.getNumArguments(), -1);
  else if (pressure[static_cast<unsigned>(RegisterKind::Scalar)].used)
    for (BlockArgument arg : function.getArguments())
      scalarArgumentRegs.push_back(scalar(arg));
  for (Block &block : function.getBody())
    fits &= succeeded(placeMXU(block));
  return success(fits);
}

// Each weight holds the lowest free slot of its unit until its last use; each
// accumulator chain holds the lowest free slot from its start to its readout.
// The verifier already bounds both; these checks state what lowering relies on.
LogicalResult VirtualAllocationPlan::placeMXU(Block &block) {
  using Slots = std::array<Value, kVirtualMXUSlots>;
  std::array<Slots, 2> weightSlots{}, accSlots{};
  llvm::DenseMap<Value, unsigned> remainingUses;
  auto take = [&](Operation &op, Slots &slots, Value value,
                  unsigned unit) -> LogicalResult {
    for (unsigned slot = 0; slot < kVirtualMXUSlots; ++slot)
      if (!slots[slot]) {
        slots[slot] = value;
        mxuResources[value] = {unit, slot};
        return success();
      }
    return op.emitOpError("needs an MXU slot while every slot of its unit "
                          "is live");
  };
  auto release = [](Slots &slots, Value value) {
    for (Value &owner : slots)
      if (owner == value)
        owner = Value{};
  };
  // The live accumulator `acc` replaces or ends, and where it is.
  auto liveAccumulator = [&](Operation &op,
                             Value acc) -> FailureOr<MXUPlacement> {
    auto placed = mxuResources.find(acc);
    if (placed == mxuResources.end() ||
        accSlots[placed->second.unit][placed->second.slot] != acc)
      return op.emitOpError("uses an accumulator that is not live");
    return placed->second;
  };
  for (Operation &op : block) {
    for (Value operand : op.getOperands())
      if (auto weight = dyn_cast<VirtualMXUWeightType>(operand.getType()))
        if (--remainingUses[operand] == 0)
          release(weightSlots[weight.getUnit()], operand);
    if (auto load = dyn_cast<VirtualMXULoadWeightOp>(op)) {
      Value weight = load.getWeight();
      unsigned unit = cast<VirtualMXUWeightType>(weight.getType()).getUnit();
      if (failed(take(op, weightSlots[unit], weight, unit)))
        return failure();
      remainingUses[weight] =
          std::distance(weight.use_begin(), weight.use_end());
      if (weight.use_empty())
        release(weightSlots[unit], weight);
    } else if (auto accumulate = dyn_cast<VirtualMXUAccumulateOp>(op)) {
      // The next version stays in its chain's slot.
      FailureOr<MXUPlacement> placement =
          liveAccumulator(op, accumulate.getAcc());
      if (failed(placement))
        return failure();
      mxuResources[accumulate.getNextAcc()] = *placement;
      accSlots[placement->unit][placement->slot] = accumulate.getNextAcc();
    } else if (Value acc = virtualMXUReadoutAcc(&op)) {
      FailureOr<MXUPlacement> placement = liveAccumulator(op, acc);
      if (failed(placement))
        return failure();
      accSlots[placement->unit][placement->slot] = Value{};
    } else if (isa<VirtualMXULoadAccFP8Op, VirtualMXULoadAccBF16Op,
                   VirtualMXUResetOp>(op)) {
      Value acc = op.getResult(1);
      unsigned unit = cast<VirtualMXUAccType>(acc.getType()).getUnit();
      if (failed(take(op, accSlots[unit], acc, unit)))
        return failure();
    } else if (auto matmul = dyn_cast<VirtualMXUMatmulOp>(op)) {
      // The legacy form uses fixed slots of its unit, which must be free.
      unsigned unit = matmul.getUnit();
      if (weightSlots[unit][fixedResources.mxuWeightSlot] ||
          accSlots[unit][fixedResources.mxuAccSlot])
        return op.emitOpError("overwrites MXU slots that are live");
    }
  }
  for (const Slots &slots : accSlots)
    if (llvm::any_of(slots, [](Value acc) { return bool(acc); }))
      return block.getTerminator()->emitOpError(
          "leaves an MXU accumulator live at the block end");
  return success();
}

// Each transfer holds a channel while its DMA may be in flight and a staging
// window until nothing reads it; the DMA latches its registers at launch, so
// all share three. Atomic DMA has no completion operation, so placement
// follows what lowering and insert-atlas-dma-waits do: a DMA completes before
// a boundary tile or block end, before a later transfer that may touch the
// same DRAM bytes while either writes, and before its load's first use; it
// stays in flight across a PACK, whose relayout touches only its scratch. A
// load keeps its window until that first use, where its staging VLOADs read
// it, or the block end. A load prefers the load channel and a store the store
// channel, else the lowest free channel, and the lowest free window. With no
// channel free, the oldest transfer's DMA completes first; with no window
// free, the oldest store's, else the oldest load's, whose staging VLOADs
// lowering then emits before this launch instead of at the tile's first use.
LogicalResult VirtualAllocationPlan::placeDMA(Block &block,
                                              unsigned &nextTransfer) {
  struct InFlight {
    Operation *op;
    Value loaded;
    unsigned channel, window;
    bool holdsChannel = true, holdsWindow = true;
  };
  SmallVector<InFlight, kAtlasDMAChannels> inFlight;
  // The transfer's DMA completes; a load keeps its window for its VLOADs.
  auto completeDMA = [](InFlight &t) {
    t.holdsChannel = false;
    if (!t.loaded)
      t.holdsWindow = false;
  };
  auto release = [&] {
    llvm::erase_if(inFlight, [](const InFlight &t) { return !t.holdsChannel && !t.holdsWindow; });
  };
  for (Operation &op : block) {
    if (op.hasTrait<OpTrait::IsTerminator>()) {
      inFlight.clear();
      continue;
    }
    for (Value operand : op.getOperands())
      for (InFlight &t : inFlight)
        if (t.loaded && t.loaded == operand)
          t.holdsChannel = t.holdsWindow = false;
    if (isa<VirtualInputBF16Op, VirtualInputBF16RowOp, VirtualInputFP8Op, VirtualOutputBF16Op>(op))
      for (InFlight &t : inFlight)
        completeDMA(t);
    bool load = isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op, VirtualDMALoadSlotOp>(op);
    if (!load && !isa<VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp>(op)) {
      release();
      continue;
    }
    for (InFlight &t : inFlight)
      if (t.holdsChannel && virtualDMAConflict(t.op, &op))
        completeDMA(t);
    release();
    auto channelHeld = [&](unsigned channel) {
      return llvm::any_of(inFlight, [&](const InFlight &t) { return t.holdsChannel && t.channel == channel; });
    };
    auto windowHeld = [&](unsigned window) {
      return llvm::any_of(inFlight, [&](const InFlight &t) { return t.holdsWindow && t.window == window; });
    };
    unsigned channel = load ? fixedResources.loadChannel : fixedResources.storeChannel;
    if (channelHeld(channel)) {
      channel = 0;
      while (channel < kAtlasDMAChannels && channelHeld(channel))
        ++channel;
    }
    if (channel == kAtlasDMAChannels) {
      InFlight &oldest = *llvm::find_if(inFlight, [](const InFlight &t) { return t.holdsChannel; });
      channel = oldest.channel;
      completeDMA(oldest);
    }
    if (auto direct = dyn_cast<VirtualDMALoadSlotOp>(op)) {
      release();
      dmaTransfers[op.getResult(0)] = {channel, 1, nextTransfer++, direct.getSlot().getDefiningOp<VirtualSlotOp>().getSlotWord(),
                                       fixedResources.dmaBaseReg, fixedResources.dmaDramReg, fixedResources.dmaSizeReg};
      inFlight.push_back({&op, Value(), channel, 0, /*holdsChannel=*/true, /*holdsWindow=*/false});
      continue;
    }
    unsigned window = 0;
    while (window < kAtlasDMAChannels && windowHeld(window))
      ++window;
    if (window == kAtlasDMAChannels) {
      auto store = llvm::find_if(inFlight, [](const InFlight &t) { return t.holdsWindow && !t.loaded; });
      InFlight &oldest = store != inFlight.end() ? *store : *llvm::find_if(inFlight, [](const InFlight &t) { return t.holdsWindow; });
      window = oldest.window;
      oldest.holdsChannel = oldest.holdsWindow = false;
    }
    release();
    unsigned halves =
        isa<VirtualDMALoadBF16Op, VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp>(op) ? 2 : 1;
    uint32_t stagingWord =
        fixedResources.stagingWord + window * kStagingWindowWords;
    dmaTransfers[op.getResult(0)] = {channel,
                                     halves,
                                     nextTransfer++,
                                     stagingWord,
                                     fixedResources.dmaBaseReg,
                                     fixedResources.dmaDramReg,
                                     fixedResources.dmaSizeReg};
    inFlight.push_back({&op, load ? op.getResult(1) : Value(), channel, window});
  }
  return success();
}

// A load's tile is in VMEM until its staging VLOADs write its registers,
// right before its first use in the block, a later launch given its staging
// window (placeDMA), or the block's terminator: where lowering emits them. Its
// registers are taken from there, not from the launch.
void VirtualAllocationPlan::stageLoads() {
  stagedBefore.clear();
  for (Block &block : function.getBody()) {
    SmallVector<Value> pending;
    auto stage = [&](Operation &op, auto shouldStage) {
      for (auto it = pending.begin(); it != pending.end();) {
        if (shouldStage(*it)) {
          stagedBefore[&op].push_back(*it);
          it = pending.erase(it);
        } else {
          ++it;
        }
      }
    };
    for (Operation &op : block) {
      if (op.hasTrait<OpTrait::IsTerminator>()) {
        stage(op, [](Value) { return true; });
        continue;
      }
      if (isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op, VirtualDMAStoreFP8Op,
              VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp>(op)) {
        uint32_t window = dmaTransfers.lookup(op.getResult(0)).stagingWord;
        stage(op, [&](Value tile) {
          return dmaTransfers.lookup(tile.getDefiningOp()->getResult(0)).stagingWord == window;
        });
      }
      stage(op, [&](Value tile) { return llvm::is_contained(op.getOperands(), tile); });
      if (isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op>(op))
        pending.push_back(op.getResult(1));
    }
  }
}

Operation *VirtualAllocationPlan::stagingPoint(Value tile) const {
  for (const auto &[op, tiles] : stagedBefore)
    if (llvm::is_contained(tiles, tile))
      return op;
  return nullptr;
}

LogicalResult VirtualAllocationPlan::colorValues(RegisterKind kind) {
  AtlasWorkBudget work(function, "register-allocation", &workExhausted);
  using Set = llvm::DenseSet<Value>;
  auto selected = [&](Value value) { return registerKindOf(value) == kind; };
  SmallVector<Value> values;
  llvm::DenseMap<Block *, Set> uses, defs, liveIn, liveOut;
  for (Block &block : function.getBody()) {
    Set &defined = defs[&block];
    Set &used = uses[&block];
    for (BlockArgument arg : block.getArguments())
      if (selected(arg)) {
        values.push_back(arg);
        defined.insert(arg);
      }
    for (Operation &op : block) {
      // A branch's tile/block-argument operands are edge uses, not uses on
      // both paths. They enter the fixed-point equation below per successor.
      if (auto branch = dyn_cast<cf::CondBranchOp>(op)) {
        Value condition = branch.getCondition();
        if (selected(condition) && !defined.contains(condition))
          used.insert(condition);
      } else if (!isa<cf::BranchOp>(op))
        for (Value operand : op.getOperands())
          if (selected(operand) && !defined.contains(operand))
            used.insert(operand);
      for (Value result : op.getResults())
        if (selected(result)) {
          values.push_back(result);
          defined.insert(result);
        }
    }
  }
  auto same = [](const Set &a, const Set &b) {
    if (a.size() != b.size())
      return false;
    for (Value value : a)
      if (!b.contains(value))
        return false;
    return true;
  };
  bool changed;
  do {
    changed = false;
    for (Block &block : llvm::reverse(function.getBody())) {
      if (failed(work.charge())) return failure();
      Set out;
      auto edge = [&](Block *successor, ValueRange operands) {
        // Charge the entire set before iteration so hash order cannot alter
        // accounting or the exhaustion point.
        if (failed(work.charge(liveIn[successor].size() + operands.size()))) return;
        for (Value value : liveIn[successor])
          out.insert(value);
        for (Value operand : operands)
          if (selected(operand))
            out.insert(operand);
      };
      Operation *terminator = block.getTerminator();
      if (auto branch = dyn_cast<cf::BranchOp>(terminator))
        edge(branch.getDest(), branch.getDestOperands());
      if (auto branch = dyn_cast<cf::CondBranchOp>(terminator)) {
        edge(branch.getTrueDest(), branch.getTrueDestOperands());
        edge(branch.getFalseDest(), branch.getFalseDestOperands());
      }
      if (work.exhausted()) return failure();
      if (failed(work.charge(out.size()))) return failure();
      Set in = uses[&block];
      for (Value value : out)
        if (!defs[&block].contains(value))
          in.insert(value);
      if (!same(out, liveOut[&block]) || !same(in, liveIn[&block])) {
        liveOut[&block] = std::move(out);
        liveIn[&block] = std::move(in);
        changed = true;
      }
    }
  } while (changed);

  RegisterPressure &demand = pressure[static_cast<unsigned>(kind)];
  demand = {};
  demand.capacity = capacity(kind, mixedFp8, hasPack);
  Set peakValues;
  auto note = [&](const Set &live, Operation *at) {
    if (live.size() > demand.peak) {
      demand.peak = live.size();
      demand.peakAt = at;
      peakValues.clear();
    }
    if (live.size() == demand.peak)
      peakValues.insert(live.begin(), live.end());
  };

  llvm::DenseMap<Value, Set> neighbors;
  for (Value value : values)
    neighbors[value];
  auto interfere = [&](Value first, Value second) {
    if (first == second)
      return;
    neighbors[first].insert(second);
    neighbors[second].insert(first);
  };
  auto clique = [&](const Set &set) {
    if (failed(work.charge(uint64_t(set.size()) * set.size()))) return;
    for (Value first : set)
      for (Value second : set)
        interfere(first, second);
  };
  // Live values already form a clique. Removing values preserves it; only
  // newly inserted values need edges to the remaining live values.
  auto insertLive = [&](Set &live, Value value) {
    if (live.insert(value).second) {
      if (failed(work.charge(live.size()))) return;
      for (Value other : live)
        interfere(value, other);
    }
  };
  // All runtime controls are loaded from the mailbox before the entry
  // block executes. Their physical registers therefore overlap at staging,
  // even if their SSA uses are disjoint later in the CFG.
  if (kind == RegisterKind::Scalar) {
    Set stagedArguments;
    for (BlockArgument arg : function.getArguments())
      if (selected(arg)) stagedArguments.insert(arg);
    clique(stagedArguments);
    if (work.exhausted()) return failure();
  }
  // Staging VLOADs write a loaded tile's registers right before `op`, while
  // every value live there is held.
  auto stage = [&](Set &live, Operation &op) {
    for (Value tile : stagedBefore.lookup(&op)) {
      if (!selected(tile))
        continue;
      live.insert(tile);
      note(live, &op);
      if (failed(work.charge(live.size()))) return;
      for (Value other : live)
        interfere(tile, other);
      live.erase(tile);
    }
  };
  for (Block &block : function.getBody()) {
    Set live = liveOut[&block];
    clique(live);
    if (work.exhausted()) return failure();
    note(live, block.getTerminator());
    for (Operation &op : llvm::reverse(block.getOperations())) {
      if (work.exhausted() || failed(work.charge())) return failure();
      if (auto branch = dyn_cast<cf::CondBranchOp>(op)) {
        Value condition = branch.getCondition();
        if (selected(condition)) {
          insertLive(live, condition);
          note(live, &op);
        }
        stage(live, op);
        continue;
      }
      if (isa<cf::BranchOp>(op)) {
        stage(live, op);
        continue;
      }
      SmallVector<Value> results, operands;
      // A loaded tile is defined where it is staged.
      for (Value result : op.getResults())
        if (selected(result) && !isVirtualDMALoadedTile(result))
          results.push_back(result);
      for (Value operand : op.getOperands())
        if (selected(operand))
          operands.push_back(operand);
      // No result reuses an operand's register, so both are held at once.
      Set held = live;
      held.insert(results.begin(), results.end());
      held.insert(operands.begin(), operands.end());
      note(held, &op);
      if (failed(work.charge(uint64_t(results.size()) * (live.size() + operands.size())))) return failure();
      for (Value result : results) {
        for (Value other : live)
          interfere(result, other);
        // No in-place tensor or scalar update is assumed by this allocator.
        for (Value operand : operands)
          interfere(result, operand);
        live.erase(result);
      }
      for (Value operand : operands)
        insertLive(live, operand);
      stage(live, op);
    }
    SmallVector<Value> args;
    for (BlockArgument arg : block.getArguments())
      if (selected(arg))
        args.push_back(arg);
    if (work.exhausted() || failed(work.charge(uint64_t(args.size()) * (live.size() + args.size())))) return failure();
    for (Value arg : args)
      for (Value other : live)
        interfere(arg, other);
    for (Value first : args)
      for (Value second : args)
        interfere(first, second);
    live.insert(args.begin(), args.end());
    note(live, &block.front());
  }
  demand.peakValues.assign(peakValues.begin(), peakValues.end());

  // A binary VPU operation reads both operands in the same cycle, so two values cannot come from one bank.
  llvm::DenseMap<Value, SmallVector<Value>> readTogether;
  if (kind == RegisterKind::BF16)
    function.walk([&](VirtualVPUBinaryOp op) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (lhs != rhs) {
        readTogether[lhs].push_back(rhs);
        readTogether[rhs].push_back(lhs);
      }
    });

  // Stable degree-first coloring reduces pressure without depending on
  // textual SSA names. Any coloring is checked against the graph below.
  std::stable_sort(values.begin(), values.end(), [&](Value a, Value b) {
    return neighbors[a].size() > neighbors[b].size();
  });
  llvm::DenseMap<Value, unsigned> colors;
  unsigned firstScalar = firstScalarValue(fixedResources, hasPack);
  unsigned count = demand.capacity;
  unsigned used = 0;
  for (Value value : values) {
    bool assigned = false, banked = false;
    for (unsigned color = 0; color < count; ++color) {
      if (failed(work.charge(neighbors[value].size() + 1))) return failure();
      bool conflict = llvm::any_of(neighbors[value], [&](Value other) {
        auto found = colors.find(other);
        return found != colors.end() && found->second == color;
      });
      if (!conflict)
        banked |= conflict = llvm::any_of(readTogether[value], [&](Value other) {
          auto found = colors.find(other);
          return found != colors.end() && found->second % kTensorBankPairs == color % kTensorBankPairs;
        });
      if (!conflict) {
        colors[value] = color;
        used = std::max(used, color + 1);
        assigned = true;
        break;
      }
    }
    if (!assigned) {
      // The spill pass recovers a bank conflict from the operands that cause it.
      if (banked) {
        demand.bankConflict.push_back(value);
        llvm::copy_if(readTogether[value], std::back_inserter(demand.bankConflict),
                      [&](Value other) { return colors.contains(other); });
      }
      InFlightDiagnostic diag = function.emitOpError();
      if (kind == RegisterKind::BF16)
        diag << (mixedFp8 ? "mixed " : "") << "virtual BF16 interference exceeds "
             << count << " physical pairs"
             << (banked ? ", because operands read in the same cycle cannot share a bank" : "");
      else if (kind == RegisterKind::FP8)
        diag << "virtual FP8 interference exceeds " << count << " physical registers";
      else
        diag << "virtual control interference exceeds " << count
             << " scalar registers" << (hasPack ? " with FP8 pack" : "");
      return diag;
    }
  }
  for (Value value : values) {
    for (Value other : neighbors[value])
      if (colors[value] == colors[other])
        return function.emitOpError("internal register-coloring overlap");
    if (kind == RegisterKind::BF16)
      tileRegs[value] = (mixedFp8 ? kFP8Registers : 0) + 2 * colors[value];
    else if (kind == RegisterKind::FP8)
      fp8Regs[value] = colors[value];
    else
      scalarRegs[value] = firstScalar + colors[value];
  }
  demand.used = used;
  return success();
}

LogicalResult VirtualAllocationPlan::verify() const {
  SmallVector<VirtualRegisterAssignment> assignments;
  for (const auto &[value, reg] : tileRegs)
    assignments.push_back({value, reg});
  for (const auto &[value, reg] : fp8Regs)
    assignments.push_back({value, reg});
  for (const auto &[value, reg] : scalarRegs)
    assignments.push_back({value, reg});
  SmallVector<VirtualDMAAssignment> dmaAssignments;
  for (const auto &[transfer, placement] : dmaTransfers)
    dmaAssignments.push_back({transfer, placement});
  if (failed(verifyAtlasRegisterAllocation(function, assignments, fixedResources,
                                         scalarArgumentRegs, dmaAssignments)))
    return failure();
  SmallVector<VirtualMXUAssignment> mxuAssignments;
  for (const auto &[handle, placement] : mxuResources)
    mxuAssignments.push_back({handle, placement});
  return verifyAtlasMXUAllocation(function, mxuAssignments, fixedResources);
}

unsigned VirtualAllocationPlan::tile(Value value) const {
  return tileRegs.find(value)->second;
}

unsigned VirtualAllocationPlan::fp8(Value value) const {
  return fp8Regs.find(value)->second;
}

unsigned VirtualAllocationPlan::scalar(Value value) const {
  return scalarRegs.find(value)->second;
}

MXUPlacement VirtualAllocationPlan::mxu(Value value) const {
  return mxuResources.find(value)->second;
}

const DMATransferPlacement &VirtualAllocationPlan::dma(Value value) const {
  return dmaTransfers.find(value)->second;
}

llvm::ArrayRef<int32_t> VirtualAllocationPlan::scalarArguments() const {
  return scalarArgumentRegs;
}

const FixedResourcePlacement &VirtualAllocationPlan::fixed() const {
  return fixedResources;
}

llvm::json::Object VirtualAllocationPlan::report() const {
  using llvm::json::Array;
  using llvm::json::Object;
  func::FuncOp function = this->function;
  static constexpr const char *kKindNames[] = {"bf16", "fp8", "scalar"};
  Object registers;
  for (unsigned kind = 0; kind < pressure.size(); ++kind) {
    const RegisterPressure &demand = pressure[kind];
    Object entry{{"capacity", demand.capacity}, {"peak_live", demand.peak}};
    if (demand.peakAt)
      entry["peak_at"] = locationText(demand.peakAt->getLoc()) + " " +
                         demand.peakAt->getName().getStringRef().str();
    entry["used"] = demand.used ? llvm::json::Value(*demand.used) : nullptr;
    entry["fits"] = demand.used.has_value();
    registers[kKindNames[kind]] = std::move(entry);
  }

  // Each placed value, named as the function prints it.
  AsmState names(function.getOperation());
  Array values;
  std::array<std::array<unsigned, 2>, 2> slotsUsed{};
  unsigned windowsUsed = 0;
  auto place = [&](Value value) {
    std::string name;
    llvm::raw_string_ostream os(name);
    value.printAsOperand(os, names);
    Object entry{{"value", name}, {"loc", locationText(value.getLoc())}};
    auto registersOf = [&](const llvm::DenseMap<Value, unsigned> &placed,
                           StringRef kind, unsigned width) {
      entry["kind"] = kind;
      // A value of a kind that did not fit has no register.
      auto found = placed.find(value);
      if (found == placed.end())
        return;
      Array regs;
      for (unsigned half = 0; half < width; ++half)
        regs.push_back(found->second + half);
      entry["registers"] = std::move(regs);
    };
    Type type = value.getType();
    if (isa<VirtualBF16Type>(type)) {
      registersOf(tileRegs, "bf16", 2);
    } else if (isa<VirtualFP8Type>(type)) {
      registersOf(fp8Regs, "fp8", 1);
    } else if (isVirtualDMAImmediate(value)) {
      entry["kind"] = "dma_immediate"; // built in the command register at each launch
    } else if (isVirtualScalarImmediate(value)) {
      entry["kind"] = "scalar_immediate"; // checked literal at each consuming ALU
    } else if (isAtlasMemoryControl(value)) {
      entry["kind"] = "memory_control"; // read from the control buffer where used
    } else if (registerKindOf(value) == RegisterKind::Scalar) {
      registersOf(scalarRegs, "scalar", 1);
    } else if (auto mxu = mxuResources.find(value); mxu != mxuResources.end()) {
      bool weight = isa<VirtualMXUWeightType>(type);
      entry["kind"] = weight ? "mxu_weight" : "mxu_acc";
      entry["unit"] = mxu->second.unit;
      entry["slot"] = mxu->second.slot;
      unsigned &used = slotsUsed[mxu->second.unit][weight ? 0 : 1];
      used = std::max(used, mxu->second.slot + 1);
    } else if (auto dma = dmaTransfers.find(value); dma != dmaTransfers.end()) {
      // Windows are taken lowest first, so the most in use is the most in
      // flight at once.
      unsigned window = (dma->second.stagingWord - fixedResources.stagingWord) /
                        kStagingWindowWords;
      entry["kind"] = "dma";
      entry["transfer"] = dma->second.id;
      entry["channel"] = dma->second.channel;
      entry["staging_window"] = window;
      windowsUsed = std::max(windowsUsed, window + 1);
    } else {
      return;
    }
    values.push_back(std::move(entry));
  };
  for (Block &block : function.getBody()) {
    for (BlockArgument arg : block.getArguments())
      place(arg);
    for (Operation &op : block)
      for (Value result : op.getResults())
        place(result);
  }

  // Legacy matmul and synchronous I/O have no SSA resource handles, but
  // still occupy fixed MXU slots and DMA channels during their expansion.
  std::array<bool, kAtlasDMAChannels> synchronousChannels{};
  if (function.getNumArguments())
    synchronousChannels[fixedResources.loadChannel] = true;
  function.walk([&](Operation *op) {
    if (auto matmul = dyn_cast<VirtualMXUMatmulOp>(op)) {
      auto &used = slotsUsed[matmul.getUnit()];
      used[0] = std::max(used[0], fixedResources.mxuWeightSlot + 1);
      used[1] = std::max(used[1], fixedResources.mxuAccSlot + 1);
    }
    if (isa<VirtualInputBF16Op, VirtualInputBF16RowOp, VirtualInputFP8Op>(op))
      synchronousChannels[fixedResources.loadChannel] = true;
    if (isa<VirtualOutputBF16Op>(op))
      synchronousChannels[fixedResources.storeChannel] = true;
  });
  Array implicitChannels;
  for (unsigned channel = 0; channel < kAtlasDMAChannels; ++channel)
    if (synchronousChannels[channel])
      implicitChannels.push_back(channel);
  unsigned peakInFlight =
      std::max(windowsUsed, implicitChannels.empty() ? 0u : 1u);

  Array units;
  for (const auto &used : slotsUsed)
    units.push_back(
        Object{{"weight_slots_used", used[0]}, {"acc_slots_used", used[1]}});

  // VMEM in 4-byte words, as the lowering addresses it.
  SmallVector<std::tuple<uint32_t, std::string, uint32_t>> windows;
  if (function.getNumArguments())
    windows.push_back({fixedResources.mailboxWord, "control mailbox", kAtlasRegisterWords});
  function.walk([&](Operation *op) {
    if (auto slot = dyn_cast<VirtualSlotOp>(op))
      windows.push_back({slot.getSlotWord(), slot.getPurpose().str(), unsigned(slot.getWords())});
    if (isAtlasSpillStore(op))
      windows.push_back({uint32_t(op->getAttrOfType<IntegerAttr>("slot_word").getInt()),
                         "spill", atlasSpillWords(op)});
    if (isa<VirtualInputBF16Op, VirtualInputBF16RowOp>(op)) {
      unsigned index = op->getAttrOfType<IntegerAttr>("index").getInt();
      windows.push_back({fixedResources.inputWord + index * kAtlasBF16TileWords,
                         llvm::formatv("input {0}", index), kAtlasBF16TileWords});
    } else if (auto input = dyn_cast<VirtualInputFP8Op>(op))
      windows.push_back({fixedResources.inputWord + input.getIndex() * kAtlasBF16TileWords,
                         llvm::formatv("input {0}", input.getIndex()), kAtlasRegisterWords});
    else if (auto output = dyn_cast<VirtualOutputBF16Op>(op))
      windows.push_back({fixedResources.outputWord + output.getIndex() * kAtlasBF16TileWords,
                         llvm::formatv("output {0}", output.getIndex()), kAtlasBF16TileWords});
  });
  if (hasPack) {
    windows.push_back({fixedResources.packWord, "pack", kAtlasRegisterWords});
    windows.push_back({fixedResources.packRelayoutWord, "pack relayout", kAtlasRegisterWords});
  }
  for (unsigned window = 0; window < windowsUsed; ++window)
    windows.push_back(
        {fixedResources.stagingWord + window * kStagingWindowWords,
         llvm::formatv("DMA staging {0}", window), kStagingWindowWords});
  llvm::sort(windows);
  windows.erase(std::unique(windows.begin(), windows.end()), windows.end());
  Array vmem;
  for (const auto &[word, use, words] : windows)
    vmem.push_back(Object{{"use", use}, {"word", word}, {"words", words}});

  return Object{
      {"registers", std::move(registers)},
      {"mxu", Object{{"slots_per_unit", kVirtualMXUSlots},
                     {"units", std::move(units)}}},
      {"dma", Object{{"channels", kAtlasDMAChannels},
                     {"staging_windows", kAtlasDMAChannels},
                     {"synchronous_channels", std::move(implicitChannels)},
                     {"peak_in_flight", peakInFlight}}},
      {"vmem", std::move(vmem)},
      {"values", std::move(values)}};
}
