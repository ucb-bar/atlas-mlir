// Pre-allocation scheduling of virtual Atlas operations. Each block is list
// scheduled onto the functional units its operations occupy, keeping every
// SSA and implicit-state dependence. Costs are rough on purpose: registers
// and delays do not exist until the virtual-to-machine lowering, nor delay
// slots until the stream scheduler, which times the real instructions.

#include "Atlas/AtlasVirtualScheduling.h"
#include "Atlas/AtlasWorkBudget.h"
#include "Atlas/AtlasImmutableWeightReuse.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasSpilling.h"
#include "Atlas/AtlasTarget.h"
#include "Atlas/AtlasTiming.h"
#include "Atlas/AtlasVirtualAllocation.h"
#include "Atlas/AtlasVirtualVerification.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <tuple>

using namespace mlir;
using namespace mlir::atlas;

namespace {

// Ordering obligations the IR does not express as SSA, as pseudo-registers.
enum Pseudo : unsigned {
  kUnit0, // all of MXU0 or MXU1, which a legacy matmul takes
  kUnit1,
  kPack,    // the pack's VMEM scratch and relayout registers
  kBarrier, // read by every operation, written by unknown ones
  kNumPseudo
};

constexpr uint32_t bit(unsigned r) { return 1u << r; }

struct Effects {
  uint32_t reads = 0, writes = 0;
};

unsigned unitOf(Type type) {
  if (auto weight = dyn_cast<VirtualMXUWeightType>(type))
    return weight.getUnit();
  return cast<VirtualMXUAccType>(type).getUnit();
}

// Atomic virtual DMA: a load returns its tile, a store completes in place.
bool isDMA(Operation *op) {
  return isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op, VirtualDMAStoreFP8Op,
             VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp>(op);
}

// Boundary tiles move memory through helper DMA, beside which the generated
// stream admits no explicit transfer: explicit DMA keeps its source order
// around them, and insert-atlas-dma-waits completes every transfer before one.
// A PACK is no such barrier; transfers stay in flight across its relayout.
bool isImplicitMemory(Operation *op) {
  return isa<VirtualInputBF16Op, VirtualInputBF16RowOp, VirtualInputFP8Op, VirtualOutputBF16Op>(op);
}

// An explicit table, finer than the ops' declared memory effects: a PACK
// writes only its scratch and a legacy matmul only its unit, so transfers and
// other work can move across them. DMA ordering and slot limits are edges of
// their own (buildGraph, SlotPool). An operation missing from the table is a
// full barrier.
Effects effectsOf(Operation *op, bool enhancedVirtualScheduling) {
  Effects e;
  e.reads = bit(kBarrier);
  if (isa<VirtualPackFP8Op, VirtualPackRoundTripBF16Op, VirtualRawPackFP8Op>(op))
    e.writes = bit(kPack);
  else if (auto load = dyn_cast<VirtualMXULoadWeightOp>(op))
    e.reads |= bit(kUnit0 + unitOf(load.getWeight().getType()));
  else if (isa<VirtualMXULoadAccFP8Op, VirtualMXULoadAccBF16Op,
               VirtualMXUResetOp>(op))
    e.reads |= bit(kUnit0 + unitOf(op->getResult(1).getType()));
  else if (auto acc = dyn_cast<VirtualMXUAccumulateOp>(op))
    e.reads |= bit(kUnit0 + unitOf(acc.getAcc().getType()));
  else if (Value acc = virtualMXUReadoutAcc(op))
    e.reads |= bit(kUnit0 + unitOf(acc.getType()));
  else if (auto matmul = dyn_cast<VirtualMXUMatmulOp>(op))
    e.writes = bit(kUnit0 + matmul.getUnit());
  else if (!isDMA(op) &&
           !isa<VirtualInputBF16Op, VirtualInputBF16RowOp, VirtualInputFP8Op, VirtualOutputBF16Op,
                VirtualVPUUnaryOp, VirtualVPUBinaryOp, VirtualVPUReduceOp,
                VirtualVPUSplatOp, VirtualXLUTransposeOp, VirtualStaticRawPackFP8Op,
                VirtualScaleConstantOp, VirtualSlotOp,
                arith::ConstantOp, arith::AddIOp, arith::CmpIOp,
                arith::SubIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
                arith::ShLIOp, arith::ShRUIOp, arith::ExtUIOp>(op) &&
           !(enhancedVirtualScheduling &&
             isa<VirtualSaveOp, VirtualRestoreOp, VirtualSlotCopyOp>(op)))
    e.writes = bit(kNumPseudo) - 1;
  return e;
}

// A resource with a few interchangeable slots: the weights or accumulators
// of one MXU unit. Along the source
// order each holder takes the slot freed longest ago, and the next holder of
// a slot waits for every last use of the one before. An order keeping these
// edges never needs more slots than there are.
class SlotPool {
public:
  explicit SlotPool(unsigned count) : slots(count) {}

  // `node` takes a slot for a holder last used by `lastUses`, all after it.
  // False when every slot is still held at `node`.
  template <typename Edge>
  bool acquire(unsigned node, ArrayRef<unsigned> lastUses, Edge &&edge) {
    Slot *oldest = nullptr;
    for (Slot &slot : slots)
      if (slot.freeAfter < static_cast<int>(node) &&
          (!oldest || slot.freeAfter < oldest->freeAfter))
        oldest = &slot;
    if (!oldest)
      return false;
    for (unsigned use : oldest->lastUses)
      edge(use, node);
    oldest->lastUses.assign(lastUses.begin(), lastUses.end());
    oldest->freeAfter = node;
    for (unsigned use : lastUses)
      oldest->freeAfter = std::max(oldest->freeAfter, static_cast<int>(use));
    return true;
  }

private:
  struct Slot {
    int freeAfter = -1;
    SmallVector<unsigned, 2> lastUses;
  };
  SmallVector<Slot, 2> slots;
};

// The dependence graph of one block's free operations. Every edge runs from
// an earlier to a later source position.
struct BlockGraph {
  SmallVector<Operation *> nodes;
  std::vector<SmallVector<unsigned, 4>> preds, succs;
};

// The operations a schedule may move: all but the start and the terminator.
SmallVector<Operation *> freeOperations(Block &block) {
  SmallVector<Operation *> ops;
  for (Operation &op : block)
    if (!isa<VirtualStartOp>(op) && !op.hasTrait<OpTrait::IsTerminator>())
      ops.push_back(&op);
  return ops;
}

// Fails, with an error, on a block whose transfers or MXU chains break the
// rules the verifier enforces, since no order of it could be checked.
FailureOr<BlockGraph> buildGraph(Block &block, bool enhancedVirtualScheduling,
                                 AtlasWorkBudget &work) {
  BlockGraph g;
  g.nodes = freeOperations(block);
  if (failed(work.charge(g.nodes.size()))) return failure();
  unsigned n = g.nodes.size();
  g.preds.assign(n, {});
  g.succs.assign(n, {});
  llvm::DenseMap<Operation *, unsigned> index;
  for (unsigned i = 0; i < n; ++i)
    index[g.nodes[i]] = i;
  llvm::DenseSet<std::pair<unsigned, unsigned>> seen;
  auto edge = [&](unsigned from, unsigned to) {
    assert(from < to && "dependences follow source order");
    if (seen.insert({from, to}).second) {
      g.succs[from].push_back(to);
      g.preds[to].push_back(from);
    }
  };
  // Data, except the state token, which records source order only.
  for (unsigned i = 0; i < n; ++i)
    for (Value operand : g.nodes[i]->getOperands()) {
      if (isa<VirtualStateType>(operand.getType()))
        continue;
      auto found = index.find(operand.getDefiningOp());
      if (found != index.end())
        edge(found->second, i);
    }
  // Read-after-write, write-after-read, and write-after-write on each
  // pseudo-register. An operation that reads and writes one, as a barrier
  // does, orders after its last writer and every reader since.
  std::vector<Effects> effects;
  for (Operation *op : g.nodes)
    effects.push_back(effectsOf(op, enhancedVirtualScheduling));
  for (unsigned r = 0; r < kNumPseudo; ++r) {
    std::optional<unsigned> writer;
    SmallVector<unsigned> readers;
    for (unsigned i = 0; i < n; ++i) {
      bool reads = effects[i].reads & bit(r);
      bool writes = effects[i].writes & bit(r);
      if (writer && (reads || writes))
        edge(*writer, i);
      if (writes) {
        for (unsigned reader : readers)
          edge(reader, i);
        readers.clear();
        writer = i;
      } else if (reads) {
        readers.push_back(i);
      }
    }
  }
  if (enhancedVirtualScheduling) {
    // Mutable VMEM slots are separate logical allocations for the entire
    // invocation. The input verifier rejects overlapping assigned slots, and
    // placement keeps unassigned slots disjoint from each other and DMA staging.
    // Preserve RAW, WAR and WAW order on each slot, including both sides of a
    // copy. Independent slot traffic need not serialize DMA or MXU work.
    // Scalar indexed accesses remain full barriers, but participate here too so
    // their dependencies stay explicit if their scheduling policy later changes.
    struct SlotUses {
      std::optional<unsigned> writer;
      SmallVector<unsigned> readers;
    };
    llvm::DenseMap<Value, SlotUses> slots;
    auto accessSlot = [&](Value slot, unsigned node, bool write) {
      SlotUses &uses = slots[slot];
      if (uses.writer)
        edge(*uses.writer, node);
      if (write) {
        for (unsigned reader : uses.readers)
          edge(reader, node);
        uses.readers.clear();
        uses.writer = node;
      } else {
        uses.readers.push_back(node);
      }
    };
    for (unsigned i = 0; i < n; ++i) {
      Operation *op = g.nodes[i];
      if (!isAtlasSlotAccess(op))
        continue;
      accessSlot(atlasAccessedSlot(op), i,
                 isa<VirtualSaveOp, VirtualSlotStoreOp>(op));
      if (auto copy = dyn_cast<VirtualSlotCopyOp>(op))
        accessSlot(copy.getDst(), i, true);
    }
  }
  auto cannotOrder = [](Operation *op, const Twine &why) {
    return op->emitError("schedule-atlas-virtual cannot order this block: ")
           << why;
  };
  auto nodeOf = [&](Operation *op) -> std::optional<unsigned> {
    auto found = index.find(op);
    if (found == index.end())
      return std::nullopt;
    return found->second;
  };
  // Each user of `value`, all of which must be operations of this block.
  auto usersOf = [&](Value value) -> std::optional<SmallVector<unsigned, 2>> {
    SmallVector<unsigned, 2> users;
    for (Operation *user : value.getUsers()) {
      std::optional<unsigned> node = nodeOf(user);
      if (!node)
        return std::nullopt;
      users.push_back(*node);
    }
    return users;
  };
  // The readout ending the accumulator chain `acc` starts. Each version is
  // used once, by the accumulate that replaces it or the readout.
  auto chainEnd = [&](Value acc) -> std::optional<unsigned> {
    while (acc.hasOneUse()) {
      if (failed(work.charge())) return std::nullopt;
      Operation *user = *acc.user_begin();
      if (auto next = dyn_cast<VirtualMXUAccumulateOp>(user)) {
        acc = next.getNextAcc();
        continue;
      }
      if (isa<VirtualMXUReadoutBF16Op, VirtualMXUReadoutFP8Op>(user))
        return nodeOf(user);
      return std::nullopt;
    }
    return std::nullopt;
  };

  // Atomic DMA keeps its state order around boundary tiles, and between two
  // operations that may touch the same DRAM bytes while one writes. Any
  // other DMA may move; insert-atlas-dma-waits completes it where needed.
  SmallVector<unsigned> transfers, implicit;
  for (unsigned i = 0; i < n; ++i) {
    if (isDMA(g.nodes[i]))
      transfers.push_back(i);
    else if (isImplicitMemory(g.nodes[i]))
      implicit.push_back(i);
  }
  for (unsigned m : implicit)
    for (unsigned d : transfers) {
      if (failed(work.charge())) return failure();
      edge(std::min(m, d), std::max(m, d));
    }
  for (unsigned a = 0; a < transfers.size(); ++a)
    for (unsigned b = a + 1; b < transfers.size(); ++b) {
      if (failed(work.charge())) return failure();
      if (virtualDMAConflict(g.nodes[transfers[a]], g.nodes[transfers[b]]))
        edge(transfers[a], transfers[b]);
    }

  // Slot limits. A weight is last used by its users, or by its load if it has
  // none, and an accumulator chain by the readout that ends it.
  std::array<SlotPool, 2> weights = {SlotPool(kVirtualMXUSlots),
                                     SlotPool(kVirtualMXUSlots)};
  std::array<SlotPool, 2> accumulators = {SlotPool(kVirtualMXUSlots),
                                          SlotPool(kVirtualMXUSlots)};
  for (unsigned i = 0; i < n; ++i) {
    Operation *op = g.nodes[i];
    if (auto load = dyn_cast<VirtualMXULoadWeightOp>(op)) {
      std::optional<SmallVector<unsigned, 2>> users =
          usersOf(load.getWeight());
      if (!users)
        return cannotOrder(op, "its weight is used outside it");
      if (users->empty())
        users->push_back(i);
      if (!weights[unitOf(load.getWeight().getType())].acquire(i, *users,
                                                                edge))
        return cannotOrder(op, "it holds more weights at once than the "
                               "verifier allows");
    } else if (isa<VirtualMXULoadAccFP8Op, VirtualMXULoadAccBF16Op,
                   VirtualMXUResetOp>(op)) {
      Value acc = op->getResult(1);
      std::optional<unsigned> end = chainEnd(acc);
      if (!end)
        return cannotOrder(op, "its accumulator chain does not end in a "
                               "readout in it");
      if (!accumulators[unitOf(acc.getType())].acquire(i, {*end}, edge))
        return cannotOrder(op, "it holds more accumulators at once than the "
                               "verifier allows");
    }
  }
  return g;
}

// The functional units an operation can occupy. Each MXU pushes weights
// through its own stream, beside its array.
enum class Unit { Scalar, Lsu, Vpu, Xlu, Dma, Mxu0, Mxu1, Weights0, Weights1 };
constexpr unsigned kUnits = static_cast<unsigned>(Unit::Weights1) + 1;

// What an operation costs: it holds one functional unit for `busy` cycles,
// its results are ready after `latency`, and the in-order frontend issues the
// next operation `frontend` cycles after it starts.
struct Cost {
  Unit unit;
  int busy;
  int latency;
  int frontend = 1;
  // An atomic DMA lowers to a launch the frontend issues without waiting for
  // the engine; its transfer (`busy` cycles) queues behind earlier ones after
  // `frontend` staging cycles, and `latency` counts from the transfer start.
  bool queuedDMA = false;
  // Every explicit transfer completes first (isImplicitMemory).
  bool drains = false;
};

// Explicit transfers in flight at once: one per DMA channel and staging window.
constexpr unsigned kMaxQueuedDMA = kAtlasDMAChannels;

// A machine operation's timing by the rules of AtlasTiming.h: cycles until its
// work is done, and until the same operation on other registers and slots can
// issue behind it on its unit.
struct MachineTiming {
  int latency;
  int interval;
};

MachineTiming timingOf(const std::string &name) {
  auto instruction = [&](int rd, int rs1, int rs2) {
    timing::Instr in;
    in.op = timing::findOp(name);
    assert(in.op && "the timing model knows every machine operation");
    in.rd = rd;
    in.rs1 = rs1;
    in.rs2 = rs2;
    return in;
  };
  // Two instances that share no register, slot, or BF16 pair.
  timing::Instr first = instruction(0, 2, 4), second = instruction(6, 8, 10);
  switch (first.op->opClass) {
  case timing::OpClass::WeightPush:
  case timing::OpClass::AccPushFp8:
  case timing::OpClass::AccPushBf16:
  case timing::OpClass::MatMul:
  case timing::OpClass::MatMulAcc:
  case timing::OpClass::PopFp8:
  case timing::OpClass::PopBf16:
    // MXU slot operands are 0 or 1.
    first = instruction(0, 0, 0);
    second = instruction(1, 2, 1);
    break;
  default:
    break;
  }
  timing::Footprint firstFootprint =
      timing::footprintOf(first, timing::unknownRegs());
  timing::Footprint secondFootprint =
      timing::footprintOf(second, timing::unknownRegs());
  timing::ReservationTable table;
  table.reserve(first, firstFootprint, 0);
  int interval = 1;
  while (!table.conflict(second, secondFootprint, interval).empty())
    ++interval;
  return {firstFootprint.doneAge + 1, interval};
}

// A tile is 32 x 32 elements: one M register of FP8 or a pair of BF16.
int registersOf(bool fp8) { return fp8 ? 1 : 2; }

Cost onMxu(StringRef name, unsigned unit) {
  MachineTiming t = timingOf((name + ".mxu" + Twine(unit)).str());
  return {unit ? Unit::Mxu1 : Unit::Mxu0, t.interval, t.latency};
}

Cost onVpu(const std::string &name) {
  MachineTiming t = timingOf(name);
  return {Unit::Vpu, t.interval, t.latency};
}

// Work that holds the frontend from start to finish.
Cost blocking(Unit unit, int cycles) { return {unit, cycles, cycles, cycles}; }

// A VMEM store or load of `halves` tile registers, back to back, as a spill
// save or reload issues them.
int vmemCycles(unsigned halves, bool store) {
  static const MachineTiming vload = timingOf("vload");
  static const MachineTiming vstore = timingOf("vstore");
  const MachineTiming &timing = store ? vstore : vload;
  return (halves - 1) * timing.interval + timing.latency;
}

// A scalar slot save or restore.
constexpr int kScalarSlotCycles = 8;

// An operation costs the machine operations it lowers to, as they issue in
// order on the unit doing its work.
Cost costOf(Operation *op, bool enhancedVirtualScheduling) {
  static const MachineTiming vload = timingOf("vload");
  static const MachineTiming vstore = timingOf("vstore");
  static const int registerLoad = timing::dmaTransferCycles(kAtlasRegisterBytes, false);
  static const int registerStore = timing::dmaTransferCycles(kAtlasRegisterBytes, true);
  // Boundary tiles move one register at a time, each transfer waited for
  // before the next instruction issues.
  if (isa<VirtualInputBF16RowOp>(op))
    return blocking(Unit::Dma, timingOf("vli.all").latency + 2 * vstore.latency +
                                   2 * timing::dmaTransferCycles(kAtlasBF16RowBytes / 2, false) +
                                   3 * vload.latency + 2 * timingOf("vredmax.bf16").latency);
  if (isa<VirtualInputBF16Op, VirtualInputFP8Op>(op))
    return blocking(Unit::Dma, registersOf(isa<VirtualInputFP8Op>(op)) *
                                   (registerLoad + vload.latency));
  if (isa<VirtualOutputBF16Op>(op))
    return blocking(Unit::Dma,
                    registersOf(false) * (vstore.latency + registerStore));
  // An atomic load's tile is ready once its transfer lands and its VLOADs
  // (one per register) finish. A consumer cannot start before then, so the
  // list scheduler puts independent work between the load and its MXU, VPU,
  // pack or store user, where insert-atlas-dma-waits will put the DMA.WAIT.
  if (isa<VirtualDMALoadBF16Op, VirtualDMALoadFP8Op>(op)) {
    int registers = registersOf(isa<VirtualDMALoadFP8Op>(op));
    int cycles = timing::dmaTransferCycles(registers * kAtlasRegisterBytes, false);
    int loaded = (registers - 1) * vload.interval + vload.latency;
    Cost cost{Unit::Dma, cycles, cycles + loaded};
    cost.queuedDMA = true;
    return cost;
  }
  if (isa<VirtualDMALoadSlotOp>(op))
    return blocking(Unit::Dma, registerLoad);
  if (isa<VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp, VirtualDMAStoreFP8Op>(op)) {
    // VSTOREs into the staging window, then the transfer once they land.
    int registers = registersOf(isa<VirtualDMAStoreFP8Op>(op));
    int staged = (registers - 1) * vstore.interval + vstore.latency;
    int cycles = timing::dmaTransferCycles(registers * kAtlasRegisterBytes, true);
    Cost cost{Unit::Dma, cycles, cycles, staged + 1};
    cost.queuedDMA = true;
    return cost;
  }
  if (isAtlasSpillStore(op) || isAtlasSpillLoad(op)) {
    Operation *writer = atlasSpillSaved(op).getDefiningOp();
    return blocking(Unit::Dma, vmemCycles(atlasSpillWords(writer) / kAtlasRegisterWords, isAtlasSpillStore(op)));
  }
  if (isAtlasSlotAccess(op)) {
    auto slot = atlasAccessedSlot(op).getDefiningOp<VirtualSlotOp>();
    unsigned words = slot.getWords();
    if (enhancedVirtualScheduling && words > 1 &&
        isa<VirtualSaveOp, VirtualRestoreOp>(op)) {
      // A tile save/restore occupies LSU, not the DRAM engine. The frontend
      // can issue other work after its last register instruction; only users
      // of this slot/value wait for completion.
      const MachineTiming &t = isa<VirtualSaveOp>(op) ? vstore : vload;
      unsigned registers = words / kAtlasRegisterWords;
      int issued = (registers - 1) * t.interval;
      return {Unit::Lsu, int(registers) * t.interval, issued + t.latency, issued + 1};
    }
    unsigned cycles = words == 1 ? kScalarSlotCycles : (words / kAtlasRegisterWords) * (vload.latency + vstore.latency);
    return blocking(Unit::Dma, cycles);
  }
  if (auto load = dyn_cast<VirtualMXULoadWeightOp>(op)) {
    unsigned unit = unitOf(load.getWeight().getType());
    Cost push = onMxu("vmatpush.weight", unit);
    push.unit = unit ? Unit::Weights1 : Unit::Weights0;
    return push;
  }
  if (isa<VirtualMXULoadAccFP8Op, VirtualMXULoadAccBF16Op>(op))
    return onMxu(isa<VirtualMXULoadAccFP8Op>(op) ? "vmatpush.acc.fp8"
                                                 : "vmatpush.acc.bf16",
                 unitOf(op->getResult(1).getType()));
  if (auto reset = dyn_cast<VirtualMXUResetOp>(op))
    return onMxu("vmatmul", unitOf(reset.getAcc().getType()));
  if (auto acc = dyn_cast<VirtualMXUAccumulateOp>(op))
    return onMxu("vmatmul.acc", unitOf(acc.getAcc().getType()));
  if (Value acc = virtualMXUReadoutAcc(op))
    return onMxu(isa<VirtualMXUReadoutBF16Op>(op) ? "vmatpop.bf16.acc"
                                                  : "vmatpop.fp8.acc",
                 unitOf(acc.getType()));
  if (auto matmul = dyn_cast<VirtualMXUMatmulOp>(op)) {
    // Push, multiply, and pop, each waiting for the one before.
    unsigned unit = matmul.getUnit();
    return blocking(unit ? Unit::Mxu1 : Unit::Mxu0,
                    onMxu("vmatpush.weight", unit).latency +
                        onMxu("vmatmul", unit).latency +
                        onMxu("vmatpop.bf16.acc", unit).latency);
  }
  if (isa<VirtualVPUUnaryOp, VirtualVPUBinaryOp, VirtualVPUReduceOp>(op))
    return onVpu(
        timing::vpuMnemonic(op->getAttrOfType<StringAttr>("kind").str()));
  if (isa<VirtualVPUSplatOp>(op))
    return onVpu("vli.all");
  if (isa<VirtualXLUTransposeOp>(op)) {
    MachineTiming t = timingOf("vtrpose.xlu");
    return {Unit::Xlu, t.interval, t.latency};
  }
  if (isa<VirtualPackRoundTripBF16Op>(op))
    // Both conversions use the reserved tensor temporary and scratch ERF.
    return blocking(Unit::Vpu,
        timingOf("vpack.bf16.fp8").latency + timingOf("vunpack.fp8.bf16").latency + 2 * timingOf("seli").latency);
  if (isa<VirtualStaticRawPackFP8Op>(op))
    return onVpu("vpack.bf16.fp8");
  if (isa<VirtualPackFP8Op>(op)) {
    // Pack, then relayout the FP8 tile through VMEM in a scalar loop of eight
    // words a row (lowerPack). Each store hides behind the next word's load,
    // so a row takes a load per load-path interval, then the last word's load
    // and store, and the back-edge, whose delay slot takes the destination step.
    static const MachineTiming lw = timingOf("lw"), sw = timingOf("sw");
    constexpr int rowWords = kPackRelayoutRowWords, rowControl = 2;
    int rows = registersOf(true) * kAtlasRegisterBytes / 4 / rowWords;
    int row = (rowWords - 1) * lw.interval + lw.latency + sw.latency + rowControl;
    return blocking(Unit::Lsu, timingOf("vpack.bf16.fp8").latency +
                                   vstore.latency + rows * row + vload.latency);
  }
  // Scalar control, a DMA wait, or nothing at all.
  return {Unit::Scalar, 1, timingOf("addi").latency};
}

// Register kinds as the allocator colors them; counts are indexed by kind.
constexpr std::array<RegisterKind, 3> kKinds = {
    RegisterKind::BF16, RegisterKind::FP8, RegisterKind::Scalar};
using KindCounts = std::array<int, kKinds.size()>;

unsigned indexOf(RegisterKind kind) { return static_cast<unsigned>(kind); }

// What spilling one value of `kind` costs: a save and `reloads` reloads, as
// costOf charges the operations --spill-atlas-virtual inserts.
int spillCycles(RegisterKind kind, int reloads) {
  switch (kind) {
  case RegisterKind::BF16:
    return vmemCycles(2, true) + reloads * vmemCycles(2, false);
  case RegisterKind::FP8:
    return vmemCycles(1, true) + reloads * vmemCycles(1, false);
  case RegisterKind::Scalar:
    return (1 + reloads) * kScalarSlotCycles;
  }
  llvm_unreachable("unknown register kind");
}

SmallVector<Value, 4> distinctOperands(Operation *op) {
  SmallVector<Value, 4> values;
  for (Value operand : op->getOperands())
    if (!llvm::is_contained(values, operand))
      values.push_back(operand);
  return values;
}

// Live values of each kind as a block's operations are placed, counted as
// the allocator's interference graph counts them: an operation's results
// interfere with its operands, and a loaded tile holds registers from its
// first use, where lowering stages it. Values beyond `capacity` are spilled.
class Pressure {
public:
  Pressure(Block &block, ArrayRef<Operation *> nodes, const Liveness &liveness,
           const KindCounts &capacity)
      : capacity(capacity) {
    for (auto [index, op] : llvm::enumerate(nodes))
      for (Value operand : distinctOperands(op)) {
        ++remaining[operand];
        lastUse[operand] = index;
      }
    // Values the block hands on stay live throughout.
    kept.insert(liveness.getLiveOut(&block).begin(),
                liveness.getLiveOut(&block).end());
    for (Value operand : block.getTerminator()->getOperands())
      kept.insert(operand);
    llvm::DenseSet<Value> entry(liveness.getLiveIn(&block).begin(),
                                liveness.getLiveIn(&block).end());
    entry.insert(block.args_begin(), block.args_end());
    for (Value value : entry)
      if (needed(value))
        enter(value);
  }

  // Live values while `op` runs, if it is placed next.
  KindCounts during(Operation *op) const {
    KindCounts counts = live;
    for (Value result : op->getResults())
      if (!isVirtualDMALoadedTile(result))
        count(counts, result, 1);
    for (Value operand : distinctOperands(op))
      if (staging.contains(operand))
        count(counts, operand, 1);
    return counts;
  }

  bool fitsRegisters(Operation *op) const {
    KindCounts counts = during(op);
    for (unsigned k = 0; k < kKinds.size(); ++k)
      if (counts[k] > capacity[k])
        return false;
    return true;
  }

  // Live values once `op` has run, if it is placed next.
  KindCounts after(Operation *op) const {
    KindCounts counts = live;
    for (Value operand : distinctOperands(op)) {
      bool dies = remaining.lookup(operand) == 1 && !kept.contains(operand);
      if (staging.contains(operand) != dies)
        count(counts, operand, dies ? -1 : 1);
    }
    for (Value result : op->getResults())
      if (needed(result) && !isVirtualDMALoadedTile(result))
        count(counts, result, 1);
    return counts;
  }

  // The spill cycles placing `op` next adds: for each value live while it
  // runs beyond both the registers and this order's peak so far (whose
  // spills are already counted), --spill-atlas-virtual saves the
  // longest-lived value and reloads it before each of its uses. The live
  // value of that kind used last in source order stands in for it.
  int spillCost(Operation *op) const {
    KindCounts counts = during(op);
    int cycles = 0;
    for (unsigned k = 0; k < kKinds.size(); ++k) {
      int spills = counts[k] - std::max(capacity[k], peak[k]);
      if (spills <= 0)
        continue;
      // The last use, then the uses left, so a tie does not follow the order
      // of the set, which changes from run to run.
      std::pair<unsigned, unsigned> victim;
      for (Value value : values)
        if (registerKindOf(value) == kKinds[k])
          victim = std::max(victim, std::pair(lastUse.lookup(value),
                                              remaining.lookup(value)));
      cycles += spills * spillCycles(kKinds[k], std::max(1u, victim.second));
    }
    return cycles;
  }

  void place(Operation *op) {
    spilled += spillCost(op);
    KindCounts counts = during(op);
    for (unsigned k = 0; k < kKinds.size(); ++k)
      peak[k] = std::max(peak[k], counts[k]);
    live = after(op);
    for (Value operand : distinctOperands(op)) {
      if (remaining.lookup(operand) == 1 && !kept.contains(operand))
        values.erase(operand);
      else if (staging.contains(operand))
        values.insert(operand);
      staging.erase(operand);
    }
    for (Value result : op->getResults())
      if (needed(result) && isVirtualDMALoadedTile(result))
        staging.insert(result);
      else if (needed(result) && hasRegister(result))
        values.insert(result);
    for (Value operand : distinctOperands(op))
      --remaining[operand];
  }

  // The spill cycles of the operations placed so far.
  int spilled = 0;

private:
  bool needed(Value value) const {
    return kept.contains(value) || remaining.lookup(value) > 0;
  }

  static bool hasRegister(Value value) { return registerKindOf(value).has_value(); }

  static void count(KindCounts &counts, Value value, int delta) {
    if (std::optional<RegisterKind> kind = registerKindOf(value))
      counts[indexOf(*kind)] += delta;
  }

  void enter(Value value) {
    count(live, value, 1);
    if (hasRegister(value))
      values.insert(value);
  }

  KindCounts capacity;
  llvm::DenseMap<Value, unsigned> remaining;
  // Each value's last user, by its index in source order.
  llvm::DenseMap<Value, unsigned> lastUse;
  llvm::DenseSet<Value> kept;
  // The values `live` counts, and the loaded tiles not yet used.
  llvm::DenseSet<Value> values, staging;
  KindCounts live{};
  KindCounts peak{};
};

// In-order issue onto functional units: an operation starts once the one
// before it has issued, everything it depends on has finished, and its unit
// is free.
class Machine {
public:
  Machine(const BlockGraph &g, ArrayRef<Cost> costs, AtlasWorkBudget &work)
      : g(g), work(work), costs(costs), finished(g.nodes.size(), 0) {}

  int start(unsigned node) const {
    if (failed(work.charge(1 + g.preds[node].size() + transfers.size()))) return 0;
    const Cost &cost = costs[node];
    int cycle = cost.queuedDMA ? frontend : std::max(frontend, unitFree[unit(node)]);
    if (cost.drains)
      for (int end : transfers)
        cycle = std::max(cycle, end);
    for (unsigned pred : g.preds[node])
      cycle = std::max(cycle, finished[pred]);
    if (cost.queuedDMA) {
      // With every channel busy, a launch issues once the earliest ends.
      SmallVector<int, kMaxQueuedDMA> busy;
      for (int end : transfers)
        if (end > cycle)
          busy.push_back(end);
      if (busy.size() >= kMaxQueuedDMA) {
        llvm::sort(busy);
        cycle = busy[busy.size() - kMaxQueuedDMA];
      }
    }
    return cycle;
  }

  // When the frontend can issue again if `node` starts at `cycle`.
  int frontendAfter(unsigned node, int cycle) const {
    return cycle + costs[node].frontend;
  }

  void place(unsigned node) {
    int cycle = start(node);
    const Cost &cost = costs[node];
    // A queued transfer starts after its staging and every earlier transfer.
    int work = cost.queuedDMA
                   ? std::max(cycle + cost.frontend - 1, unitFree[unit(node)])
                   : cycle;
    finished[node] = work + cost.latency;
    unitFree[unit(node)] = work + cost.busy;
    if (cost.queuedDMA)
      transfers.push_back(work + cost.busy);
    frontend = frontendAfter(node, cycle);
    makespan = std::max(makespan, finished[node]);
    // Every later candidate starts at or after this monotone frontend time.
    // Completed transfers cannot delay a drain or occupy a DMA channel, so
    // retaining them only makes every subsequent candidate rescan history.
    if (failed(this->work.charge(transfers.size()))) return;
    llvm::erase_if(transfers, [&](int end) { return end <= frontend; });
  }

  int makespan = 0;

private:
  unsigned unit(unsigned node) const {
    return static_cast<unsigned>(costs[node].unit);
  }

  const BlockGraph &g;
  AtlasWorkBudget &work;
  ArrayRef<Cost> costs;
  std::vector<int> finished;
  std::array<int, kUnits> unitFree{};
  // Completion times of explicit transfers still in flight at the frontend.
  SmallVector<int> transfers;
  int frontend = 0;
};

class BlockScheduler {
public:
  BlockScheduler(Block &block, const BlockGraph &g, const Liveness &liveness,
                 bool enhancedVirtualScheduling, AtlasWorkBudget &work)
      : block(block), g(g), liveness(liveness), work(work),
        enhancedVirtualScheduling(enhancedVirtualScheduling) {
    unsigned n = g.nodes.size();
    for (Operation *op : g.nodes) {
      Cost cost = costOf(op, enhancedVirtualScheduling);
      cost.drains = isImplicitMemory(op);
      costs.push_back(cost);
    }
    // Default output priority follows SSA operands. The opt-in scheduler also
    // follows scratch hazards, so a saved tile feeds its later restores without
    // an SSA tensor edge. Among equal starts, prefer the earliest output.
    firstOutput.assign(n, n);
    llvm::DenseMap<Operation *, unsigned> index;
    if (!enhancedVirtualScheduling)
      for (unsigned i = 0; i < n; ++i)
        index[g.nodes[i]] = i;
    for (unsigned i = n; i-- > 0;) {
      Operation *op = g.nodes[i];
      if (isa<VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp,
              VirtualOutputBF16Op>(op))
        firstOutput[i] = i;
      if (enhancedVirtualScheduling) {
        // Edges point forward, so each successor's priority is already known.
        for (unsigned successor : g.succs[i])
          firstOutput[i] = std::min(firstOutput[i], firstOutput[successor]);
      } else {
        for (Value operand : op->getOperands()) {
          if (isa<VirtualStateType>(operand.getType()))
            continue;
          auto found = index.find(operand.getDefiningOp());
          if (found != index.end())
            firstOutput[found->second] =
                std::min(firstOutput[found->second], firstOutput[i]);
        }
      }
    }
    // The longest path from each node to the block's end, counting its own
    // work. Edges point forward, so successors are done first.
    heights.assign(n, 0);
    for (unsigned i = n; i-- > 0;) {
      int below = 0;
      for (unsigned s : g.succs[i])
        below = std::max(below, heights[s]);
      heights[i] = costs[i].latency + below;
    }
  }

  int makespan(ArrayRef<unsigned> order) const {
    Machine machine(g, costs, work);
    for (unsigned node : order) {
      machine.place(node);
      if (work.exhausted()) return 0;
    }
    return machine.makespan;
  }

  // The spill cycles `order` needs (Pressure::spillCost).
  int spillCost(ArrayRef<Operation *> order, const KindCounts &capacity) const {
    Pressure pressure(block, g.nodes, liveness, capacity);
    for (Operation *op : order)
      pressure.place(op);
    return pressure.spilled;
  }

  // Of the operations whose dependences are placed, take the one that starts
  // first, counting the spills it adds as delay: a value beyond `capacity`
  // costs VMEM saves and reloads, worth it only when the alternatives wait
  // longer (Pressure::spillCost). Then the one feeding the earliest output;
  // then the one that frees the frontend first, so a blocking transfer waits
  // for work that can run beside it; then the one with the longest path to the
  // block's end; then the earliest in source order.
  // A load starts as soon as the frontend is free, so with `lookahead` loaded
  // tiles awaiting their first use, another load waits while anything else
  // is ready: a boundary tile must not drain transfers whose users all come
  // after it, and each holds a staging window until its first use. Tensor
  // restores count too: unlike DMA tiles they already occupy registers, and
  // the spiller cannot recursively spill another explicit restore.
  std::vector<unsigned> listSchedule(const KindCounts &capacity,
                                     unsigned lookahead) const {
    Pressure pressure(block, g.nodes, liveness, capacity);
    llvm::SmallDenseSet<Value> unused;
    auto isLoad = [&](Operation *op) {
      if (enhancedVirtualScheduling)
        if (auto restore = dyn_cast<VirtualRestoreOp>(op))
          return isa<VirtualBF16Type, VirtualFP8Type>(restore.getValue().getType());
      return isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op>(op);
    };
    return build([&](const Machine &machine, ArrayRef<unsigned> ready) {
      auto held = [&](unsigned node) {
        return unused.size() >= lookahead && isLoad(g.nodes[node]);
      };
      SmallVector<unsigned> eligible;
      llvm::copy_if(ready, std::back_inserter(eligible),
                    [&](unsigned node) {
                      return !held(node) &&
                             (!enhancedVirtualScheduling ||
                              pressure.fitsRegisters(g.nodes[node]));
                    });
      // Computing future DMA addresses during a long transfer looks cheap,
      // but their proof witnesses cannot generally be spilled. Explicit
      // restores cannot be spilled recursively either. Prefer work that fits
      // the registers, even if it exceeds the soft prefetch lookahead. Only
      // relax this when every ready operation needs a spill.
      if (enhancedVirtualScheduling && eligible.empty())
        llvm::copy_if(ready, std::back_inserter(eligible), [&](unsigned node) {
          return pressure.fitsRegisters(g.nodes[node]);
        });
      if (eligible.empty())
        eligible.assign(ready.begin(), ready.end());
      auto key = [&](unsigned node) {
        Operation *op = g.nodes[node];
        int start = machine.start(node);
        return std::tuple(start + pressure.spillCost(op), firstOutput[node],
                          machine.frontendAfter(node, start), -heights[node],
                          node);
      };
      unsigned best = eligible.front();
      auto bestKey = key(best);
      for (unsigned node : ArrayRef(eligible).drop_front()) {
        auto nodeKey = key(node);
        if (nodeKey < bestKey) {
          best = node;
          bestKey = nodeKey;
        }
      }
      Operation *op = g.nodes[best];
      for (Value operand : op->getOperands())
        unused.erase(operand);
      if (isLoad(op))
        unused.insert(op->getResult(1));
      pressure.place(op);
      return best;
    });
  }

  // A uniformly random legal order, for soundness testing.
  std::vector<unsigned> randomOrder(unsigned seed) const {
    std::mt19937 rng(seed);
    return build([&](const Machine &, ArrayRef<unsigned> ready) {
      return ready[std::uniform_int_distribution<size_t>(0, ready.size() - 1)(
          rng)];
    });
  }

private:
  // Place every node in the order `pick` chooses from the ready ones.
  template <typename Pick>
  std::vector<unsigned> build(Pick pick) const {
    unsigned n = g.nodes.size();
    std::vector<unsigned> waiting(n), order;
    SmallVector<unsigned> ready;
    for (unsigned i = 0; i < n; ++i)
      if ((waiting[i] = g.preds[i].size()) == 0)
        ready.push_back(i);
    Machine machine(g, costs, work);
    while (!ready.empty()) {
      if (failed(work.charge(ready.size()))) return {};
      unsigned node = pick(machine, ready);
      if (work.exhausted()) return {};
      ready.erase(llvm::find(ready, node));
      machine.place(node);
      order.push_back(node);
      for (unsigned s : g.succs[node])
        if (--waiting[s] == 0)
          ready.push_back(s);
    }
    assert(order.size() == n && "the dependence graph is acyclic");
    return order;
  }

  Block &block;
  const BlockGraph &g;
  const Liveness &liveness;
  AtlasWorkBudget &work;
  bool enhancedVirtualScheduling;
  std::vector<Cost> costs;
  std::vector<int> heights;
  std::vector<unsigned> firstOutput;
};

// Move `ops` before the terminator in order, and rethread the state chain
// through the new order.
void reorder(Block &block, ArrayRef<Operation *> ops) {
  Operation *terminator = block.getTerminator();
  for (Operation *op : ops)
    op->moveBefore(terminator);
  Value state;
  if (!block.isEntryBlock())
    state = block.getArgument(0);
  for (Operation &op : block) {
    for (OpOperand &operand : op.getOpOperands())
      if (isa<VirtualStateType>(operand.get().getType()))
        operand.set(state);
    for (Value result : op.getResults())
      if (isa<VirtualStateType>(result.getType()))
        state = result;
  }
}

// Reorder one block when the list schedule is estimated to finish before the
// source order, spills included: --spill-atlas-virtual recovers pressure
// beyond the registers, at a cost. The schedule is the best list schedule
// over a few load lookaheads. A random order is taken as it is.
LogicalResult scheduleBlock(Block &block, unsigned index,
                            const Liveness &liveness,
                            const KindCounts &capacity,
                            std::optional<unsigned> randomSeed,
                            bool enhancedVirtualScheduling,
                            bool mustFit = false) {
  AtlasWorkBudget work(block.getParentOp(), "virtual-scheduling");
  FailureOr<BlockGraph> graph = buildGraph(block, enhancedVirtualScheduling, work);
  if (failed(graph))
    return failure();
  const BlockGraph &g = *graph;
  if (work.exhausted()) return failure();
  BlockScheduler scheduler(block, g, liveness, enhancedVirtualScheduling, work);
  auto opsOf = [&](ArrayRef<unsigned> order) {
    SmallVector<Operation *> ops;
    for (unsigned node : order)
      ops.push_back(g.nodes[node]);
    return ops;
  };
  if (randomSeed) {
    auto order = scheduler.randomOrder(*randomSeed + index);
    if (work.exhausted()) return failure();
    reorder(block, opsOf(order));
    return success();
  }

  auto cycles = [&](ArrayRef<unsigned> order) {
    return scheduler.makespan(order) + scheduler.spillCost(opsOf(order), capacity);
  };
  std::vector<unsigned> order;
  int best = 0;
  for (unsigned lookahead : {1u, 2u, 4u, kMaxQueuedDMA}) {
    std::vector<unsigned> candidate = scheduler.listSchedule(capacity, lookahead);
    if (work.exhausted()) return failure();
    int estimate = cycles(candidate);
    if (work.exhausted()) return failure();
    if (order.empty() || estimate < best) {
      order = std::move(candidate);
      best = estimate;
    }
  }
  // A restored tile cannot be spilled, so the other mode takes such a block.
  if (mustFit && scheduler.spillCost(opsOf(order), capacity))
    return scheduleBlock(block, index, liveness, capacity, randomSeed, false);
  std::vector<unsigned> source(g.nodes.size());
  std::iota(source.begin(), source.end(), 0u);
  int sourceCycles = cycles(source);
  if (work.exhausted()) return failure();
  if (best < sourceCycles)
    reorder(block, opsOf(order));
  return success();
}

struct ScheduleAtlasVirtualPass
    : PassWrapper<ScheduleAtlasVirtualPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScheduleAtlasVirtualPass)

  ScheduleAtlasVirtualPass() = default;
  ScheduleAtlasVirtualPass(const ScheduleAtlasVirtualPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "schedule-atlas-virtual"; }
  StringRef getDescription() const final {
    return "Reorder each virtual Atlas block onto its functional units before "
           "spilling and register allocation";
  }

  Option<bool> enhancedVirtualScheduling{
      *this, "enhanced-virtual-scheduling", llvm::cl::init(false),
      llvm::cl::desc("Enable register-aware scheduling and address sinking")};
  Option<int> randomSeed{
      *this, "random-seed",
      llvm::cl::desc("Pick a random legal order instead, for soundness "
                     "testing; negative disables"),
      llvm::cl::init(-1)};

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(verifyAtlasVirtualModule(module)))
      return signalPassFailure();
    std::optional<unsigned> seed;
    if (randomSeed >= 0)
      seed = static_cast<unsigned>(randomSeed);
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      if (failed(reuseAtlasImmutableWeights(function)))
        return signalPassFailure();
      KindCounts capacity;
      RegisterCapacities capacities = registerCapacities(function);
      for (RegisterKind kind : kKinds)
        capacity[indexOf(kind)] = capacities[indexOf(kind)];
      Liveness liveness(function);
      unsigned index = 0;
      // A loop restores its held tiles at every step, and only the enhanced
      // mode lets the next load run beside a restore. That takes more
      // instructions, and the timing check compares those of each block pair
      // by pair within one work limit, so a loop of large blocks goes without.
      bool loop = !enhancedVirtualScheduling && !seed &&
                  function->hasAttr(kAtlasProductLoop) &&
                  llvm::all_of(function.getBody(), [](Block &block) {
                    return block.getOperations().size() <= 4096;
                  });
      for (Block &block : function.getBody())
        if (failed(scheduleBlock(block, index++, liveness, capacity, seed,
                                 enhancedVirtualScheduling || loop, loop)))
          return signalPassFailure();
    }
    // Every order the dependence graph allows must verify, so a failure here
    // is a dependence the graph is missing.
    if (failed(verifyAtlasVirtualModule(module))) {
      module.emitError("schedule-atlas-virtual produced an order that does "
                       "not verify");
      return signalPassFailure();
    }
  }
};

} // namespace

void mlir::atlas::registerScheduleAtlasVirtualPass() {
  PassRegistration<ScheduleAtlasVirtualPass>();
}

std::unique_ptr<Pass>
mlir::atlas::createScheduleAtlasVirtualPass(bool enhancedVirtualScheduling) {
  auto pass = std::make_unique<ScheduleAtlasVirtualPass>();
  pass->enhancedVirtualScheduling = enhancedVirtualScheduling;
  return pass;
}
