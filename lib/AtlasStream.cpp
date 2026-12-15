#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasWorkBudget.h"
#include "Atlas/AtlasBranchRelaxation.h"
#include "Atlas/AtlasEncoding.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasVerificationContext.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringSwitch.h"
#include <atomic>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <set>

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas::timing;

namespace {

int64_t signedValue(IntegerAttr attr) { return attr.getValue().getSExtValue(); }

FailureOr<Instr> toInstr(Operation *op) {
  Instr in;
  if (Attribute raw = op->getAttr("atlas.complete")) {
    auto complete = dyn_cast<BoolAttr>(raw);
    if (!complete)
      return op->emitOpError("atlas.complete requires a boolean completion annotation");
    in.release = complete.getValue();
  }
  std::string name;
  auto mxu = [](uint32_t unit) { return ".mxu" + std::to_string(unit); };
  auto ch = [](uint32_t channel) { return ".ch" + std::to_string(channel); };
  if (auto x = dyn_cast<VLoadOp>(op)) {
    name = "vload";
    in.rd = x.getDst();
    in.rs1 = x.getBase();
    in.imm = signedValue(x.getOffsetAttr());
  } else if (auto x = dyn_cast<VStoreOp>(op)) {
    name = "vstore";
    in.rd = x.getSrc();
    in.rs1 = x.getBase();
    in.imm = signedValue(x.getOffsetAttr());
  } else if (auto x = dyn_cast<DMAOp>(op)) {
    // Register fields as in encodeMachineWord.
    bool store = x.getDirection() == "store";
    name = (store ? "dma.store" : "dma.load") + ch(x.getChannel());
    in.rd = store ? x.getDram() : x.getReg();
    in.rs1 = store ? x.getReg() : x.getDram();
    in.rs2 = x.getSize();
  } else if (auto x = dyn_cast<DMAWaitOp>(op)) {
    name = "dma.wait" + ch(x.getChannel());
  } else if (auto x = dyn_cast<DMAConfigOp>(op)) {
    name = "dma.config" + ch(x.getChannel());
    in.rs1 = x.getBaseReg();
  } else if (auto x = dyn_cast<MXUPushOp>(op)) {
    name = llvm::StringSwitch<std::string>(x.getKind())
               .Case("weight_fp8", "vmatpush.weight")
               .Case("acc_fp8", "vmatpush.acc.fp8")
               .Default("vmatpush.acc.bf16") +
           mxu(x.getUnit());
    in.rd = x.getSlot();
    in.rs1 = x.getSrc();
  } else if (auto x = dyn_cast<MXUMatmulOp>(op)) {
    name = (x.getAccumulate() ? "vmatmul.acc" : "vmatmul") + mxu(x.getUnit());
    in.rd = x.getAccSlot();
    in.rs1 = x.getSrc();
    in.rs2 = x.getWeightSlot();
  } else if (auto x = dyn_cast<MXUPopOp>(op)) {
    name = (x.getFormat() == "fp8" ? "vmatpop.fp8.acc" : "vmatpop.bf16.acc") +
           mxu(x.getUnit());
    in.rd = x.getDst();
    in.rs2 = x.getSlot();
    in.rs1 = x.getScaleReg();
  } else if (auto x = dyn_cast<VPUBinaryOp>(op)) {
    name = vpuMnemonic(x.getKind().str());
    in.rd = x.getDst();
    in.rs1 = x.getLhs();
    in.rs2 = x.getRhs();
  } else if (auto x = dyn_cast<VPUUnaryOp>(op)) {
    name = vpuMnemonic(x.getKind().str());
    in.rd = x.getDst();
    in.rs1 = x.getSrc();
  } else if (auto x = dyn_cast<VPUPackOp>(op)) {
    name = x.getDirection() == "bf16_to_fp8" ? "vpack.bf16.fp8"
                                             : "vunpack.fp8.bf16";
    in.rd = x.getDst();
    in.rs2 = x.getSrc();
    in.rs1 = x.getScaleReg();
  } else if (auto x = dyn_cast<VPUReduceOp>(op)) {
    name = vpuMnemonic(x.getKind().str());
    in.rd = x.getDst();
    in.rs1 = x.getSrc();
  } else if (auto x = dyn_cast<VLIOp>(op)) {
    name = "vli." + x.getMode().str();
    in.rd = x.getDst();
    in.imm = x.getImmediate();
  } else if (auto x = dyn_cast<XLUTransposeOp>(op)) {
    name = "vtrpose.xlu";
    in.rd = x.getDst();
    in.rs1 = x.getSrc();
  } else if (auto x = dyn_cast<ALURegOp>(op)) {
    name = x.getKind().str();
    in.rd = x.getDst();
    in.rs1 = x.getLhs();
    in.rs2 = x.getRhs();
  } else if (auto x = dyn_cast<ALUImmOp>(op)) {
    name = x.getKind().str();
    in.rd = x.getDst();
    in.rs1 = x.getSrc();
    in.imm = signedValue(x.getImmediateAttr());
  } else if (auto x = dyn_cast<BranchOp>(op)) {
    name = x.getKind().str();
    in.rs1 = x.getLhs();
    in.rs2 = x.getRhs();
  } else if (auto x = dyn_cast<JumpOp>(op)) {
    name = x.getKind().str();
    in.rd = x.getDst();
    in.rs1 = x.getBase();
    in.imm = signedValue(x.getOffsetAttr());
  } else if (auto x = dyn_cast<UpperOp>(op)) {
    name = x.getKind().str();
    in.rd = x.getDst();
    in.imm = x.getImmediate();
  } else if (auto x = dyn_cast<CSROp>(op)) {
    name = "cs" + x.getKind().str(); // rrw -> csrrw
    in.rd = x.getDst();
    in.rs1 = x.getSource();
    in.imm = x.getAddress();
    // The selected ABI publishes completion through this CSR. Dropping an
    // optional annotation cannot turn an actual publication into an ordinary op.
    if (x.getAddress() == 0xc10 &&
        (x.getKind() == "rrw" || x.getKind() == "rrwi" || x.getSource() != 0))
      in.release = true;
  } else if (auto x = dyn_cast<TrapOp>(op)) {
    name = x.getKind().str();
  } else if (auto x = dyn_cast<DelayOp>(op)) {
    name = "delay";
    in.imm = x.getCycles();
  } else if (isa<FenceOp>(op)) {
    name = "fence";
  } else if (auto x = dyn_cast<ScalarLoadOp>(op)) {
    name = x.getKind().str();
    in.rd = x.getDst();
    in.rs1 = x.getBase();
    in.imm = signedValue(x.getOffsetAttr());
  } else if (auto x = dyn_cast<ScalarStoreOp>(op)) {
    name = x.getKind().str();
    in.rs2 = x.getSrc();
    in.rs1 = x.getBase();
    in.imm = signedValue(x.getOffsetAttr());
  }
  in.op = findOp(name);
  if (!in.op)
    return op->emitOpError("has no entry in the timing model");
  return in;
}

} // namespace

bool mlir::atlas::isNop(Operation *op) {
  if (auto alu = dyn_cast<ALUImmOp>(op))
    return alu.getDst() == 0;
  if (auto alu = dyn_cast<ALURegOp>(op))
    return alu.getDst() == 0;
  return false;
}

Instr mlir::atlas::atlasNopInstr() {
  Instr nop;
  nop.op = findOp("addi");
  return nop;
}

static Operation *createNop(OpBuilder &builder, Location loc, Value state) {
  return ALUImmOp::create(builder, loc, StateType::get(builder.getContext()),
                          state, builder.getStringAttr("addi"),
                          builder.getI32IntegerAttr(0),
                          builder.getI32IntegerAttr(0),
                          builder.getI32IntegerAttr(0));
}

// delay N stalls N + 1 cycles, and N has 12 bits.
std::vector<uint32_t> mlir::atlas::idleDelays(int idle) {
  std::vector<uint32_t> out;
  while (idle > 0) {
    int n = std::min(idle, 4096);
    out.push_back(n - 1);
    idle -= n;
  }
  return out;
}

static bool mergeInto(RegValues &into, const RegValues &from, int first = 1) {
  bool changed = false;
  for (int r = first; r < 32; r++) {
    if (into[r] && (!from[r] || *from[r] != *into[r])) {
      into[r].reset();
      changed = true;
    }
  }
  return changed;
}

size_t AtlasStream::blockEnd(size_t block) const {
  return block + 1 < starts.size() ? starts[block + 1] : ops.size();
}

bool AtlasStream::endsInBranch(size_t block) const {
  size_t end = blockEnd(block), width = delaySlots ? 2 : 1;
  return end - starts[block] >= width && isControlFlow(*instrs[end - width].op);
}

size_t AtlasStream::redirectOf(size_t block) const {
  assert(endsInBranch(block) && "the block ends in a branch or jump");
  return blockEnd(block) - (delaySlots ? 2 : 1);
}

bool AtlasStream::endsInHalt(size_t block) const {
  return instrs[blockEnd(block) - 1].op->opClass == OpClass::Halt;
}

bool AtlasStream::usesSuccessorAge(size_t block) const {
  if (endsInBranch(block)) {
    size_t redirect = redirectOf(block);
    if (!targetOf.lookup(ops[redirect]) ||
        (instrs[redirect].op->opClass == OpClass::Branch && blockEnd(block) == ops.size()))
      return false;
  } else if (!fallsThrough(block)) {
    return false;
  }
  return llvm::none_of(succs[block], [&](size_t successor) {
    return instrs[starts[successor]].op->opClass == OpClass::Halt;
  });
}

bool AtlasStream::fallsThrough(size_t block) const {
  return blockEnd(block) < ops.size() && !endsInBranch(block) &&
         !endsInHalt(block);
}

const AtlasLoop *AtlasStream::loop(size_t block) const {
  const AtlasLoop *loop = findAtlasLoopAt(loops, starts[block]);
  return loop && loop->begin == starts[block] ? loop : nullptr;
}

const AtlasLoopFacts &AtlasStream::factsOf(const AtlasLoop &loop) const {
  assert(&loop >= loops.data() && &loop < loops.data() + loops.size() &&
         "facts exist for this stream's own loops");
  return loopFacts[&loop - loops.data()];
}

bool AtlasStream::dmaMayCross(size_t block) const {
  if (block + 1 >= starts.size())
    return false;
  return loop(block) || (fallsThrough(block) && loop(block + 1));
}

static std::atomic<unsigned> decodeCount{0};

unsigned mlir::atlas::atlasStreamDecodeCount() { return decodeCount; }

FailureOr<AtlasStream> mlir::atlas::readAtlasStream(
    ModuleOp module, AtlasStreamReadMode mode,
    llvm::SmallVectorImpl<uint32_t> *words) {
  AtlasWorkBudget budget(module, "stream-scalar-dataflow");
  bool verification = mode == AtlasStreamReadMode::Verification;
  ++decodeCount;
  SmallVector<uint32_t> local;
  SmallVectorImpl<uint32_t> &encoded = words ? *words : local;
  if (failed(verification ? encodeAtlasWords(module, encoded)
                          : verifyAtlasArtifact(module, /*llvmBlock=*/false, encoded)))
    return failure();
  AtlasStream s;
  s.delaySlots = atlasHasDelaySlots(module);
  SmallVector<Operation *> &ops = s.ops;
  for (Operation &op : module.getBody()->getOperations())
    if (!isa<StartOp>(op))
      ops.push_back(&op);

  for (Operation *op : ops) {
    if (!verification && isa<DelayOp>(op))
      return op->emitOpError(
          "is not allowed in the input; delays come from the timing model");
    if (auto upper = dyn_cast<UpperOp>(op);
        !verification && upper && upper.getKind() == "auipc")
      return op->emitOpError(
          "reads its own instruction index, which inserting delays changes");
    if (auto jump = dyn_cast<JumpOp>(op)) {
      if (jump.getKind() == "jalr")
        return op->emitOpError(
            verification ? "has an unproven JALR target for DMA memory verification"
                         : "has a register target that inserting delays could invalidate");
      if (!verification && jump.getDst() != 0)
        return op->emitOpError(
            "writes a link value that inserting delays changes");
    }
  }

  // Targets kept as operations survive insertion; nullptr is the stream end.
  llvm::DenseMap<Operation *, Operation *> &targetOf = s.targetOf;
  for (auto [index, op] : llvm::enumerate(ops)) {
    int64_t offset;
    if (auto branch = dyn_cast<BranchOp>(op))
      offset = signedValue(branch.getOffsetBytesAttr());
    else if (auto jump = dyn_cast<JumpOp>(op))
      offset = signedValue(jump.getOffsetAttr());
    else
      continue;
    // ScalarCore.scala applies the byte displacement >> 1 to its word PC.
    int64_t target = static_cast<int64_t>(index) + offset / 2;
    int64_t size = static_cast<int64_t>(ops.size());
    if (target < 0 || target > size)
      return op->emitOpError("targets outside the instruction stream");
    targetOf[op] = target == size ? nullptr : ops[target];
  }

  size_t n = ops.size();
  llvm::DenseMap<Operation *, size_t> indexOf;
  std::vector<Instr> &instrs = s.instrs;
  for (auto [index, op] : llvm::enumerate(ops)) {
    indexOf[op] = index;
    auto in = toInstr(op);
    if (failed(in))
      return failure();
    instrs.push_back(*in);
  }
  auto targetIndex = [&](size_t i) {
    Operation *target = targetOf.lookup(ops[i]);
    return target ? indexOf.lookup(target) : n;
  };

  std::set<size_t> leaders = {0};
  for (size_t i = 0; i < n; ++i) {
    if (isControlFlow(*instrs[i].op)) {
      size_t target = targetIndex(i);
      if (s.delaySlots && target > 0 && target < n &&
          isControlFlow(*instrs[target - 1].op))
        return ops[i]->emitOpError("targets a delay slot");
      leaders.insert(target);
      leaders.insert(i + (s.delaySlots ? 2 : 1));
    }
    if (instrs[i].op->opClass == OpClass::Halt)
      leaders.insert(i + 1);
  }
  std::vector<size_t> &starts = s.starts;
  for (size_t leader : leaders)
    if (leader < n)
      starts.push_back(leader);
  size_t blocks = starts.size();
  if (!blocks)
    return s;
  std::vector<size_t> blockAt(n);
  for (size_t b = 0; b < blocks; ++b)
    blockAt[starts[b]] = b;

  s.succs.resize(blocks);
  std::vector<SmallVector<size_t, 2>> &succs = s.succs;
  for (size_t b = 0; b < blocks; ++b) {
    size_t e = s.blockEnd(b);
    if (s.endsInBranch(b)) {
      size_t redirect = s.redirectOf(b);
      if (targetIndex(redirect) < n)
        succs[b].push_back(blockAt[targetIndex(redirect)]);
      if (instrs[redirect].op->opClass == OpClass::Branch && e < n)
        succs[b].push_back(blockAt[e]);
    } else if (instrs[e - 1].op->opClass != OpClass::Halt && e < n) {
      succs[b].push_back(blockAt[e]);
    }
  }

  // A restarted core keeps its registers.
  s.entry.assign(blocks, unknownRegs());
  std::vector<RegValues> &entry = s.entry;
  std::vector<bool> reached(blocks, false);
  reached[0] = true;
  std::deque<size_t> work = {0};
  while (!work.empty()) {
    if (failed(budget.charge())) return failure();
    size_t b = work.front();
    work.pop_front();
    RegValues regs = entry[b];
    for (size_t i = starts[b]; i < s.blockEnd(b); ++i) {
      if (failed(budget.charge())) return failure();
      applyScalar(instrs[i], regs);
    }
    for (size_t next : succs[b]) {
      if (!reached[next]) {
        entry[next] = regs;
        reached[next] = true;
        work.push_back(next);
      } else if (mergeInto(entry[next], regs)) {
        work.push_back(next);
      }
    }
  }

  // A loop's back-edge target and the instruction after it and its delay slot
  // are leaders, and nothing between them can be, so each loop fills one block.
  for (const AtlasLoop &loop : findAtlasLoops(ops, s.delaySlots)) {
    size_t block = blockAt[loop.begin];
    assert(s.blockEnd(block) == loop.end() && "an analyzed loop fills one block");
    AtlasLoopFacts facts;
    if (block > 0 && s.fallsThrough(block - 1)) {
      facts.entry = entry[block - 1];
      for (size_t i = starts[block - 1]; i < loop.begin; ++i)
        applyScalar(instrs[i], facts.entry);
    }
    facts.access = proveAtlasLoopAccess(s, loop, facts.entry);
    s.loops.push_back(loop);
    s.loopFacts.push_back(std::move(facts));
  }
  return s;
}

// DMA_CONFIG writes one shared ScalarCore register, irrespective of channel.
// Its value, like the scalar operands, must agree on every incoming CFG edge.
std::vector<std::optional<uint32_t>>
mlir::atlas::atlasDMAUpperWordEntries(const AtlasStream &s) {
  auto transfer = [&](size_t block, std::optional<uint32_t> &base) {
    RegValues regs = s.entry[block];
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i) {
      if (auto config = dyn_cast<DMAConfigOp>(s.ops[i]))
        base = regs[config.getBaseReg()];
      applyScalar(s.instrs[i], regs);
    }
    return success();
  };
  // Unknown sticks: a disagreeing edge resets the entry for good.
  auto join = [](std::optional<uint32_t> &into, const std::optional<uint32_t> &incoming) {
    if (!into || into == incoming)
      return false;
    into.reset();
    return true;
  };
  return std::move(atlasForwardEntries<std::optional<uint32_t>>(s, std::nullopt, transfer, join)->entries);
}

void mlir::atlas::applyAtlasScaleRegister(const Instr &in, RegValues &regs) {
  if (in.op->opClass == OpClass::ScaleImm)
    regs[in.rd] = static_cast<uint32_t>(in.imm) & 0xff;
  else if (in.op->opClass == OpClass::ScaleLoad)
    regs[in.rd].reset();
}

std::vector<RegValues>
mlir::atlas::atlasScaleRegisterEntries(const AtlasStream &s) {
  auto transfer = [&](size_t block, RegValues &regs) {
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i)
      applyAtlasScaleRegister(s.instrs[i], regs);
    return success();
  };
  auto join = [](RegValues &into, const RegValues &incoming) { return mergeInto(into, incoming, /*first=*/0); };
  return std::move(atlasForwardEntries(s, RegValues{}, transfer, join)->entries);
}

bool mlir::atlas::atlasBlockExits(const AtlasStream &s, size_t block) {
  if (s.succs[block].empty())
    return true;
  if (!s.endsInBranch(block))
    return false;
  size_t redirect = s.redirectOf(block);
  return !s.targetOf.lookup(s.ops[redirect]) || (s.instrs[redirect].op->opClass == OpClass::Branch && s.blockEnd(block) == s.ops.size());
}

namespace {
using KnownWords = std::map<uint32_t, uint32_t>;

// These are explicit invocation assumptions, never facts inferred from a kit
// identity or an observed execution. Only the built-in provider has the memory
// address semantics used by the transfer below.
FailureOr<KnownWords> dramContract(const AtlasStream &s,
                                  const TimingProvider &provider) {
  ModuleOp module = s.ops.front()->getParentOfType<ModuleOp>();
  Attribute raw = module->getAttr("atlas.dram_contract");
  if (!raw)
    return KnownWords{};
  if (provider.id != kAtlasStaticTimingProviderId)
    return module.emitOpError("DRAM contracts require the built-in timing provider");
  auto contract = dyn_cast<DictionaryAttr>(raw);
  auto name = contract ? contract.getAs<StringAttr>("name") : StringAttr{};
  auto words = contract ? contract.getAs<ArrayAttr>("words") : ArrayAttr{};
  if (!name || name.getValue().empty() || !words || words.empty() ||
      contract.size() != 2)
    return module.emitOpError("atlas.dram_contract requires a nonempty name and words array");
  KnownWords result;
  for (Attribute entry : words) {
    auto word = dyn_cast<DictionaryAttr>(entry);
    auto address = word ? word.getAs<IntegerAttr>("address") : IntegerAttr{};
    auto value = word ? word.getAs<IntegerAttr>("value") : IntegerAttr{};
    auto u32 = [](IntegerAttr a) {
      return a && a.getType().isInteger(64) && a.getInt() >= 0 &&
             uint64_t(a.getInt()) <= UINT32_MAX;
    };
    if (!word || word.size() != 2 || !u32(address) || !u32(value) ||
        (address.getInt() & 3) ||
        !result.emplace(uint32_t(address.getInt()), uint32_t(value.getInt())).second)
      return module.emitOpError("DRAM contract words require unique aligned uint32 addresses and uint32 values, encoded as i64");
  }
  return result;
}

struct PendingDMA {
  RegValues regs;
  std::optional<uint32_t> upper;
  bool operator<(const PendingDMA &b) const {
    return std::tie(regs, upper) <
           std::tie(b.regs, b.upper);
  }
};

// A disjunction of singleton intervals retains correlations such as the two
// ping-pong buffer bases. Unknown is the full RV32 interval, including on a
// restarted core. DMA snapshots describe operands at launch, never at use.
struct DMAState {
  RegValues regs = unknownRegs();
  std::map<size_t, PendingDMA> pending;
  std::optional<uint32_t> upper;
  // Missing words are unknown, including every word at invocation entry.
  std::shared_ptr<const KnownWords> memory = std::make_shared<KnownWords>();
  // A widened pending key need not have executed on every represented path.
  // Never use a may-pending transfer to establish a must-known memory word.
  bool widened = false;
  // Each position tracks its possible pending channel owners.
  std::optional<unsigned> nextSlot = 0;
  std::array<unsigned, kAtlasDMALaunchWindow> slotOwners{};
};

bool joinDMA(DMAState &a, const DMAState &b) {
  bool changed = mergeInto(a.regs, b.regs);
  if (b.widened && !a.widened) {
    a.widened = true;
    changed = true;
  }
  if (a.upper && a.upper != b.upper) {
    a.upper.reset();
    changed = true;
  }
  if (a.memory != b.memory) {
    KnownWords common;
    for (const auto &[address, value] : *a.memory) {
      auto it = b.memory->find(address);
      if (it != b.memory->end() && it->second == value)
        common.emplace(address, value);
    }
    if (common != *a.memory) {
      a.memory = std::make_shared<KnownWords>(std::move(common));
      changed = true;
    }
  }
  if (a.nextSlot && a.nextSlot != b.nextSlot) {
    a.nextSlot.reset();
    changed = true;
  }
  for (unsigned slot = 0; slot < a.slotOwners.size(); ++slot) {
    unsigned owners = a.slotOwners[slot] | b.slotOwners[slot];
    changed |= owners != a.slotOwners[slot];
    a.slotOwners[slot] = owners;
  }
  for (const auto &[i, captured] : b.pending) {
    auto [it, inserted] = a.pending.try_emplace(i, captured);
    if (inserted) {
      changed = true;
    } else {
      changed |= mergeInto(it->second.regs, captured.regs);
      if (it->second.upper && it->second.upper != captured.upper) {
        it->second.upper.reset();
        changed = true;
      }
    }
  }
  return changed;
}

void forgetWrittenWords(DMAState &state, const Footprint &f) {
  std::shared_ptr<KnownWords> updated;
  for (const Access &a : f.accesses) {
    if (a.res != Res::Vmem || !a.write)
      continue;
    const KnownWords &words = updated ? *updated : *state.memory;
    bool overlaps = llvm::any_of(words, [&](const auto &word) {
      int line = word.first / kLineBytes;
      return a.anywhere || (line >= a.first && line - a.first < a.count);
    });
    if (!overlaps)
      continue;
    if (!updated)
      updated = std::make_shared<KnownWords>(*state.memory);
    for (auto it = updated->begin(); it != updated->end();) {
      int line = it->first / kLineBytes;
      if (a.anywhere || (line >= a.first && line - a.first < a.count))
        it = updated->erase(it);
      else
        ++it;
    }
  }
  if (updated)
    state.memory = std::move(updated);
}

// A matching wait establishes the copy, not the launch. Unknown operands,
// upper words, and unaligned sources supply no constant-memory facts.
void completeKnownLoad(DMAState &state, const Instr &in,
                       const PendingDMA &captured, const KnownWords &dram) {
  const RegValues &r = captured.regs;
  if (state.widened || in.op->opClass != OpClass::DmaLoad || captured.upper != 0 ||
      !r[in.rs1] || !r[in.rd] || !r[in.rs2])
    return;
  uint64_t source = *r[in.rs1], bytes = *r[in.rs2];
  uint64_t dest = uint64_t(*r[in.rd]) * 4;
  if ((source | dest | bytes) & 31 || bytes == 0 || bytes >= 8192 ||
      source + bytes > (uint64_t(1) << 32) || dest + bytes > kAtlasVmemBytes)
    return;
  auto first = dram.lower_bound(uint32_t(source));
  if (first == dram.end() || first->first >= source + bytes)
    return;
  auto memory = std::make_shared<KnownWords>(*state.memory);
  for (auto it = first; it != dram.end() && it->first < source + bytes; ++it)
    (*memory)[uint32_t(dest + it->first - source)] = it->second;
  state.memory = std::move(memory);
}

bool storeMayChangeContract(const Instr &in, const DMAState &state,
                            const KnownWords &dram) {
  if (in.op->opClass != OpClass::DmaStore || dram.empty())
    return false;
  if (state.upper != 0 || !state.regs[in.rd] || !state.regs[in.rs2])
    return true;
  // Conservatively include the entire first and last DRAM beat.
  uint64_t first = uint64_t(*state.regs[in.rd]) & ~uint64_t(31);
  uint64_t end = (uint64_t(*state.regs[in.rd]) + *state.regs[in.rs2] + 31) & ~uint64_t(31);
  auto it = dram.lower_bound(uint32_t(first));
  return it != dram.end() && it->first < end;
}

// Positive whitelist audited against timing::footprintOf. If an existing
// class there starts consulting RegValues, remove it here. Memory classes
// and future instruction classes must recompute their state-dependent rules.
bool registerIndependentFootprint(OpClass kind) {
  switch (kind) {
  case OpClass::Alu:
  case OpClass::Csr:
  case OpClass::Branch:
  case OpClass::Jump:
  case OpClass::Delay:
  case OpClass::Halt:
  case OpClass::Fence:
  case OpClass::DmaWait:
  case OpClass::ScaleImm:
  case OpClass::DmaConfig:
  case OpClass::WeightPush:
  case OpClass::AccPushFp8:
  case OpClass::AccPushBf16:
  case OpClass::PopFp8:
  case OpClass::PopBf16:
  case OpClass::MatMul:
  case OpClass::MatMulAcc:
  case OpClass::VpuElementwise:
  case OpClass::VpuPack:
  case OpClass::VpuUnpack:
  case OpClass::VpuRowReduce:
  case OpClass::VpuColReduce:
  case OpClass::VpuLoadImmPair:
  case OpClass::VpuLoadImmSingle:
  case OpClass::Transpose:
    return true;
  default:
    return false;
  }
}

} // namespace

LogicalResult mlir::atlas::checkAtlasDMACFG(
    const AtlasStream &s, const TimingProvider &provider, size_t maxDisjuncts) {
  if (maxDisjuncts == 0)
    return failure();
  if (s.ops.empty())
    return failure();
  AtlasWorkBudget budget(s.ops.front(), "dma-cfg-dataflow");
  std::string missing = validateTimingProvider(provider);
  if (!missing.empty())
    return s.ops.front()->emitOpError(missing);
  std::string scope = provider.validateScope(s);
  if (!scope.empty())
    return s.ops.front()->emitOpError(scope);
  auto assumed = dramContract(s, provider);
  if (failed(assumed))
    return failure();
  const KnownWords &dram = *assumed;

  // This readonly invocation owns the cache: no footprint survives a stream
  // mutation or another check. A provider's name cannot establish purity;
  // even a same-name wrapper must execute its own callback on every visit.
  using BuiltinFootprint = Footprint (*)(const Instr &, const RegValues &);
  auto builtin = provider.footprint.target<BuiltinFootprint>();
  bool canCache = builtin && *builtin == &footprintOf;
  std::vector<std::optional<Footprint>> footprints(s.instrs.size());
  auto footprint = [&](size_t index, const RegValues &regs,
                       Footprint &temporary) -> const Footprint & {
    bool independent = canCache &&
                       registerIndependentFootprint(s.instrs[index].op->opClass);
    if (independent && footprints[index]) return *footprints[index];
    temporary = provider.footprint(s.instrs[index], regs);
    if (!independent || !temporary.error.empty()) return temporary;
    footprints[index] = std::move(temporary);
    return *footprints[index];
  };

  // At the bound, replace the entire disjunction by its interval hull and
  // union of pending launches. Subsequent updates only ascend this finite
  // lattice: each register becomes unknown at most once, each launch is added
  // at most once, and each launch-window owner mask gains at most one bit per
  // channel.
  // A bound never causes an unchecked path to be accepted.
  auto lessState = [](const DMAState &a, const DMAState &b) {
    return std::tie(a.regs, a.pending, a.nextSlot, a.slotOwners, a.upper, a.widened, *a.memory) <
           std::tie(b.regs, b.pending, b.nextSlot, b.slotOwners, b.upper, b.widened, *b.memory);
  };
  struct Entry {
    std::set<DMAState, decltype(lessState)> states;
    std::optional<DMAState> hull;
    explicit Entry(decltype(lessState) less) : states(less) {}
  };
  std::vector<Entry> entries(s.starts.size(), Entry(lessState));
  bool unsupportedWidening = false;
  std::deque<std::pair<size_t, DMAState>> work;
  auto enqueue = [&](size_t block, const DMAState &state) {
    Entry &e = entries[block];
    if (e.hull) {
      if (joinDMA(*e.hull, state))
        work.emplace_back(block, *e.hull);
      return;
    }
    if (e.states.count(state))
      return;
    if (e.states.size() < maxDisjuncts) {
      e.states.insert(state);
      work.emplace_back(block, state);
      return;
    }
    if (provider.id != kAtlasStaticTimingProviderId) {
      unsupportedWidening = true;
      return;
    }
    DMAState hull = state;
    hull.widened = true;
    for (const DMAState &old : e.states)
      joinDMA(hull, old);
    e.states.clear();
    e.hull = hull;
    work.emplace_back(block, std::move(hull));
  };
  enqueue(0, DMAState{});
  llvm::DenseMap<Operation *, size_t> blockOf;
  for (size_t b = 0; b < s.starts.size(); ++b)
    blockOf[s.ops[s.starts[b]]] = b;

  while (!work.empty()) {
    if (failed(budget.charge())) return failure();
    if (unsupportedWidening)
      return s.ops.front()->emitOpError("DMA CFG disjunction limit requires a provider with conservative interval footprints");
    auto [b, state] = std::move(work.front());
    work.pop_front();
    std::optional<bool> taken;
    for (size_t i = s.starts[b]; i < s.blockEnd(b); ++i) {
      if (failed(budget.charge())) return failure();
      const Instr &in = s.instrs[i];
      const OpInfo &op = *in.op;
      Footprint temporary;
      const Footprint &f = footprint(i, state.regs, temporary);
      if (!f.error.empty())
        return s.ops[i]->emitOpError(f.error);
      if (f.doneAge < 0)
        return s.ops[i]->emitOpError("timing provider returned a negative completion age");
      if (s.delaySlots && i > s.starts[b] && isControlFlow(*s.instrs[i - 1].op) &&
          (f.doneAge > 0 || op.opClass == OpClass::Halt))
        return s.ops[i]->emitOpError("delay-slot instruction must be single-cycle scalar work");
      if (in.release && !state.pending.empty())
        return s.ops[i]->emitOpError("completion publication requires DMA.WAIT for pending channel ")
               << s.instrs[state.pending.begin()->first].op->channel;
      bool command = op.opClass == OpClass::DmaLoad || op.opClass == OpClass::DmaStore;
      if (storeMayChangeContract(in, state, dram))
        return s.ops[i]->emitOpError("DMA store may violate the immutable DRAM contract");
      if (command)
        for (const auto &[k, captured] : state.pending)
          if (s.instrs[k].op->channel == op.channel)
            // RTL clears the channel's busy bit when any slot retires, so a
            // single wait cannot cover multiple outstanding launches on it.
            return s.ops[i]->emitOpError()
                   << "reuses DMA channel " << op.channel << " while "
                   << s.ops[k]->getName()
                   << " may still be in flight; add atlas.dma_wait first, "
                      "which a delay cannot replace";
      if (command) {
        bool occupied = state.nextSlot
                            ? state.slotOwners[*state.nextSlot] != 0
                            : llvm::any_of(state.slotOwners, [](unsigned owners) { return owners != 0; });
        if (occupied)
          return s.ops[i]->emitOpError()
                 << "may issue before the DMA launch " << kAtlasDMALaunchWindow
                 << " launches earlier completes, so the pending DMA command ring slot can be reused; "
                    "add atlas.dma_wait for its owner first";
      }
      for (const auto &[k, captured] : state.pending) {
        Footprint dmaTemporary;
        const Footprint &dma = footprint(k, captured.regs, dmaTemporary);
        if (!dma.error.empty())
          return s.ops[k]->emitOpError(dma.error);
        auto conflict = provider.dmaConflict(dma, f);
        if (!conflict.error.empty())
          return s.ops[i]->emitOpError(conflict.error);
        if (conflict.value.conflict)
          return s.ops[i]->emitOpError()
                 << edgeKindName(conflict.value.kind) << " conflict with "
                 << s.ops[k]->getName() << " on channel " << s.instrs[k].op->channel
                 << ", which may still be in flight; a delay cannot cover "
                    "a DMA transfer, so add atlas.dma_wait first";
      }
      if (op.opClass == OpClass::Halt && !state.pending.empty())
        return s.ops[i]->emitOpError("halts while DMA channel ")
               << s.instrs[state.pending.begin()->first].op->channel
               << " may still be in flight; add atlas.dma_wait first";
      forgetWrittenWords(state, f);
      if (op.opClass == OpClass::DmaWait) {
        for (auto it = state.pending.begin(); it != state.pending.end();) {
          if (s.instrs[it->first].op->channel == op.channel) {
            completeKnownLoad(state, s.instrs[it->first], it->second, dram);
            it = state.pending.erase(it);
          } else
            ++it;
        }
        for (unsigned &owners : state.slotOwners)
          owners &= ~(1u << op.channel);
        // With no live slots, rotate the coordinate system to the next slot.
        // This is not a hardware index reset; only relative indices matter.
        if (state.pending.empty())
          state.nextSlot = 0;
      }
      if (command) {
        state.pending.emplace(i, PendingDMA{state.regs, state.upper});
        if (state.nextSlot) {
          state.slotOwners[*state.nextSlot] = 1u << op.channel;
          state.nextSlot = (*state.nextSlot + 1) % kAtlasDMALaunchWindow;
        } else {
          for (unsigned &owners : state.slotOwners)
            owners |= 1u << op.channel;
        }
      }
      // The redirect reads its operands before its delay slot executes.
      if (op.opClass == OpClass::Branch)
        taken = atlasBranchTaken(cast<BranchOp>(s.ops[i]), state.regs);
      std::optional<uint32_t> loaded;
      if (!dram.empty() && op.opClass == OpClass::ScalarLoad && op.name == "lw") {
        ScalarAccess access = scalarAccess(in, state.regs);
        if (access.first) {
          auto it = state.memory->find(uint32_t(*access.first));
          if (it != state.memory->end())
            loaded = it->second;
        }
      }
      if (!dram.empty() && op.opClass == OpClass::DmaConfig)
        state.upper = state.regs[in.rs1];
      applyScalar(in, state.regs);
      if (op.opClass == OpClass::ScalarLoad && in.rd != 0 && loaded)
        state.regs[in.rd] = loaded;
    }
    auto edge = [&](Operation *target) -> LogicalResult {
      if (target) {
        enqueue(blockOf.lookup(target), state);
        return success();
      }
      if (!state.pending.empty())
        return s.ops[state.pending.begin()->first]->emitOpError(
            "may still be in flight at stream exit; add atlas.dma_wait first");
      return success();
    };
    if (s.endsInBranch(b)) {
      size_t redirect = s.redirectOf(b);
      bool conditional = s.instrs[redirect].op->opClass == OpClass::Branch;
      if ((!conditional || !taken || *taken) &&
          failed(edge(s.targetOf.lookup(s.ops[redirect]))))
        return failure();
      if (conditional && (!taken || !*taken) &&
          failed(edge(s.blockEnd(b) < s.ops.size() ? s.ops[s.blockEnd(b)] : nullptr)))
        return failure();
    } else if (failed(edge(s.blockEnd(b) < s.ops.size() && !s.endsInHalt(b)
                               ? s.ops[s.blockEnd(b)] : nullptr))) {
      return failure();
    }
  }
  if (unsupportedWidening)
    return s.ops.front()->emitOpError("DMA CFG disjunction limit requires a provider with conservative interval footprints");
  return success();
}

// Scheduler preflight retains its one-block DMA scope. Final verification uses
// the CFG proof above; this does not broaden the scheduler transformation.
LogicalResult mlir::atlas::checkAtlasStream(
    const AtlasStream &s, const TimingProvider &provider) {
  if (s.ops.empty())
    return failure();
  AtlasWorkBudget budget(s.ops.front(), "stream-dma-preflight");
  std::string missing = validateTimingProvider(provider);
  if (!missing.empty())
    return s.ops.front()->emitOpError(missing);
  std::string scope = provider.validateScope(s);
  if (!scope.empty())
    return s.ops.front()->emitOpError(scope);
  auto name = [&](size_t i) {
    return s.ops[i]->getName().getStringRef().str();
  };
  // Transfers stay in flight across a block boundary only into and out of an
  // analyzed loop (AtlasStream::dmaMayCross), so a block starts with the
  // transfers the block before it ended with.
  std::array<std::vector<std::pair<size_t, Footprint>>, kAtlasDMAChannels> pending;
  auto anyPending = [&] { return llvm::any_of(pending, [](const auto &p) { return !p.empty(); }); };
  auto meetsPending = [&](size_t i, const Footprint &f) -> LogicalResult {
    for (int ch = 0; ch < kAtlasDMAChannels; ++ch)
      for (const auto &[k, dma] : pending[ch]) {
        auto conflict = provider.dmaConflict(dma, f);
        if (!conflict.error.empty())
          return s.ops[i]->emitOpError(conflict.error);
        if (conflict.value.conflict)
          return s.ops[i]->emitOpError()
                 << edgeKindName(conflict.value.kind) << " conflict with " << name(k)
                 << " on channel " << ch
                 << ", which may still be in flight; a delay cannot cover "
                    "a DMA transfer, so add atlas.dma_wait first";
      }
    return success();
  };
  for (size_t b = 0; b < s.starts.size(); ++b) {
    RegValues regs = s.entry[b];
    // An analyzed loop's addresses change with each iteration, so its instructions
    // meet the pending transfers as it runs from the registers it is entered
    // with, not once with the registers its block joins.
    const AtlasLoop *loop = s.loop(b);
    if (loop && anyPending()) {
      RegValues iteration = s.factsOf(*loop).entry;
      auto exit = runAtlasLoop(
          s.ops, *loop, [&]() -> const RegValues & { return iteration; },
          [&](size_t i) -> LogicalResult {
            Footprint f = provider.footprint(s.instrs[i], iteration);
            applyScalar(s.instrs[i], iteration);
            if (!f.error.empty())
              return s.ops[i]->emitOpError(f.error);
            return meetsPending(i, f);
          });
      if (failed(exit))
        return failure();
      if (*exit != AtlasLoopExit::Exited)
        return s.ops[loop->branch]->emitOpError(
            "analyzed loop beside a pending DMA transfer has no decidable exit");
    }
    for (size_t i = s.starts[b]; i < s.blockEnd(b); ++i) {
      if (failed(budget.charge())) return failure();
      const Instr &in = s.instrs[i];
      const OpInfo &op = *in.op;
      Footprint f = provider.footprint(in, regs);
      if (!f.error.empty())
        return s.ops[i]->emitOpError(f.error);
      if (f.doneAge < 0)
        return s.ops[i]->emitOpError("timing provider returned a negative completion age");
      if (s.delaySlots && i > s.starts[b] && isControlFlow(*s.instrs[i - 1].op) &&
          (f.doneAge > 0 || op.opClass == OpClass::Halt))
        return s.ops[i]->emitOpError(
            "delay-slot instruction must be single-cycle scalar work");
      if (in.release)
        for (int ch = 0; ch < kAtlasDMAChannels; ++ch)
          if (!pending[ch].empty())
            return s.ops[i]->emitOpError("completion publication requires DMA.WAIT for pending channel ") << ch;
      if (!loop && failed(meetsPending(i, f)))
        return failure();
      bool command = op.opClass == OpClass::DmaLoad || op.opClass == OpClass::DmaStore;
      if (command && !pending[op.channel].empty())
        s.ops[i]->emitWarning()
            << "reuses DMA channel " << op.channel << " while "
            << name(pending[op.channel].back().first)
            << " may still be in flight; the timing model needs an "
               "atlas.dma_wait here, which a delay cannot replace";
      if (op.opClass == OpClass::Halt)
        for (int ch = 0; ch < kAtlasDMAChannels; ++ch)
          if (!pending[ch].empty())
            return s.ops[i]->emitOpError()
                   << "halts while DMA channel " << ch
                   << " may still be in flight; add atlas.dma_wait first";
      if (op.opClass == OpClass::DmaWait)
        pending[op.channel].clear();
      if (command)
        pending[op.channel].push_back({i, f});
      applyScalar(in, regs);
    }
    // Timing is checked one block at a time, so elsewhere a transfer must
    // complete in the block that starts it, as verifyAtlasTimedStream requires.
    if (!s.dmaMayCross(b))
      for (int ch = 0; ch < kAtlasDMAChannels; ++ch)
        if (!pending[ch].empty())
          return s.ops[pending[ch].back().first]->emitOpError(
              "may still be in flight when its block ends; timing requires DMA "
              "completion before a block boundary, so add atlas.dma_wait in "
              "this block");
  }
  return success();
}

LogicalResult mlir::atlas::writeAtlasStream(ModuleOp module,
                                            const AtlasStream &s,
                                            ArrayRef<size_t> order,
                                            ArrayRef<DelayInsertion> before,
                                            ArrayRef<DelayInsertion> after,
                                            StringRef timedBy) {
  assert((after.empty() || after.size() == s.starts.size()) &&
         "trailing delays are given per block");
  OpBuilder builder(module.getContext());
  Type stateType = StateType::get(module.getContext());
  Operation *prev = &module.getBody()->front();
  Value state = prev->getResult(0);
  std::vector<Operation *> emittedFirst(s.ops.size(), nullptr);
  size_t current = 0;
  auto append = [&](Operation *op) {
    if (!emittedFirst[current])
      emittedFirst[current] = op;
    op->moveAfter(prev);
    op->setOperand(0, state);
    prev = op;
    state = op->getResult(0);
  };
  // Padding takes the CFG ownership of the op it serves, so it lies in that
  // op's source block (and edge) region.
  auto carryCFGOwner = [&](Operation *owner, Operation *padding) {
    for (StringRef name : {kAtlasTagCFGBlock, kAtlasTagCFGEdge, kAtlasTagCFGHelper})
      if (Attribute value = owner->getAttr(name))
        padding->setAttr(name, value);
  };
  auto emitPadding = [&](const DelayInsertion &insertion, Operation *owner) {
    StringAttr reason = builder.getStringAttr(insertion.reason);
    for (uint32_t cycles : insertion.delays) {
      builder.setInsertionPointAfter(prev);
      auto delay =
          DelayOp::create(builder, owner->getLoc(), stateType, state, cycles);
      delay->setAttr("atlas.reason", reason);
      carryCFGOwner(owner, delay);
      append(delay);
    }
    if (insertion.guard) {
      builder.setInsertionPointAfter(prev);
      Operation *nop = createNop(builder, owner->getLoc(), state);
      nop->setAttr("atlas.reason", builder.getStringAttr(
                                       "a halt does not wait for a delay"));
      carryCFGOwner(owner, nop);
      append(nop);
    }
  };
  bool fillSlots = !s.delaySlots && !timedBy.empty();
  size_t block = 0;
  for (size_t position = 0; position < order.size(); ++position) {
    size_t i = order[position];
    current = i;
    Operation *op = s.ops[i];
    emitPadding(before[i], op);
    append(op);
    // A block's trailing delays follow its last op and belong to it, so a
    // branch to the next block skips them.
    if (position + 1 == s.blockEnd(block)) {
      bool redirectLast = s.endsInBranch(block) && i == s.redirectOf(block);
      assert((s.delaySlots || !s.endsInBranch(block) || redirectLast ||
              (fillSlots && order[position - 1] == s.redirectOf(block))) &&
             "a pending delay slot is filled by the op after its redirect");
      if (fillSlots && redirectLast) {
        builder.setInsertionPointAfter(prev);
        Operation *nop = createNop(builder, op->getLoc(), state);
        nop->setAttr("atlas.reason", builder.getStringAttr(
                                         "no instruction can fill the delay slot"));
        carryCFGOwner(op, nop);
        append(nop);
      }
      if (!after.empty())
        emitPadding(after[block], op);
      ++block;
    }
  }

  llvm::DenseMap<Operation *, int64_t> word;
  int64_t count = 0;
  for (Operation &op : module.getBody()->getOperations())
    if (!isa<StartOp>(op))
      word[&op] = count++;
  // A target starts a block, and reordering may put another op first.
  llvm::DenseMap<Operation *, Operation *> first;
  for (size_t start : s.starts)
    first[s.ops[start]] = emittedFirst[order[start]];
  for (auto [op, target] : s.targetOf) {
    int64_t aim = target ? word[first.lookup(target)] : count;
    int64_t offset = 2 * (aim - word[op]);
    if (auto branch = dyn_cast<BranchOp>(op))
      branch.setOffsetBytesAttr(builder.getI32IntegerAttr(offset));
    else
      cast<JumpOp>(op).setOffsetAttr(builder.getI32IntegerAttr(offset));
  }

  if (fillSlots)
    module->removeAttr(kAtlasDelaySlotsPending);
  if (failed(relaxAtlasBranches(module))) return failure();

  bool timed = !timedBy.empty();
  module->setAttr(kAtlasTimingState, builder.getStringAttr(timed ? "timed" : "untimed"));
  if (timed)
    module->setAttr(kAtlasTimingProvider, builder.getStringAttr(timedBy));
  else
    module->removeAttr(kAtlasTimingProvider);
  SmallVector<uint32_t> words;
  return verifyAtlasArtifact(module, /*llvmBlock=*/false, words);
}

LogicalResult mlir::atlas::verifyAtlasTimingState(ModuleOp module, bool requireTimed) {
  Attribute rawState = module->getAttr(kAtlasTimingState);
  Attribute rawProvider = module->getAttr(kAtlasTimingProvider);
  if (!rawState) {
    if (rawProvider)
      return module.emitOpError("timing provider requires an explicit timing state");
    return success();
  }
  auto state = dyn_cast<StringAttr>(rawState);
  if (!state || (state.getValue() != "untimed" && state.getValue() != "timed"))
    return module.emitOpError("unknown Atlas timing state");
  if (rawProvider) {
    auto provider = dyn_cast<StringAttr>(rawProvider);
    if (!provider || provider.getValue().empty())
      return module.emitOpError("Atlas timing provider must be a nonempty string");
  }
  if (state.getValue() == "timed" && !rawProvider)
    return module.emitOpError("timed Atlas stream requires its timing provider");
  if (state.getValue() == "timed" && !atlasHasDelaySlots(module))
    return module.emitOpError("timed Atlas stream requires its delay slots");
  if (requireTimed && state.getValue() != "timed")
    return module.emitOpError("untimed Atlas stream requires scheduling or delay insertion before executable emission");
  return success();
}

LogicalResult mlir::atlas::verifyAtlasTimedStream(
    const AtlasStream &s, const TimingProvider &provider) {
  if (failed(checkAtlasDMACFG(s, provider)))
    return failure();
  AtlasWorkBudget budget(s.ops.front(), "stream-timing-verification");
  struct Issued { size_t index; Footprint footprint; int cycle; };
  for (size_t block = 0; block < s.starts.size(); ++block) {
    RegValues regs = s.entry[block];
    auto reservations = provider.createReservations();
    if (!reservations.error.empty())
      return s.ops[s.starts[block]]->emitOpError(reservations.error);
    if (!reservations.value)
      return s.ops[s.starts[block]]->emitOpError("timing provider returned no reservation state");
    TimingReservations &table = *reservations.value;
    std::vector<Issued> issued;
    int cycle = 0;
    int drained = 0;
    int boundaryDrain = 0;
    bool useSuccessorAge = s.usesSuccessorAge(block);
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i) {
      const Instr &in = s.instrs[i];
      Footprint f = provider.footprint(in, regs);
      if (!f.error.empty())
        return s.ops[i]->emitOpError(f.error);
      if (f.doneAge < 0 || f.doneAge >= std::numeric_limits<int>::max() - cycle)
        return s.ops[i]->emitOpError("timing provider completion age exceeds nonnegative cycle domain");
      if (f.lastAgeBeforeSuccessor() < 0 || f.lastAgeBeforeSuccessor() > f.doneAge)
        return s.ops[i]->emitOpError("timing provider successor age exceeds completion range");
      for (const Issued &prior : issued) {
        if (failed(budget.charge())) return failure();
        auto rule = provider.dependence(s.instrs[prior.index], prior.footprint, in, f);
        if (!rule.error.empty())
          return s.ops[i]->emitOpError(rule.error);
        const Dependence &d = rule.value;
        if (d.distance < 0)
          return s.ops[i]->emitOpError("timing provider returned a negative issue distance");
        if (cycle - prior.cycle < d.distance)
          return s.ops[i]->emitOpError("insufficient issue spacing: ") << d.reason
                 << "; requires " << d.distance << ", got " << cycle - prior.cycle;
      }
      auto conflict = table.conflict(in, f, cycle);
      if (!conflict.error.empty())
        return s.ops[i]->emitOpError(conflict.error);
      if (!conflict.value.empty())
        return s.ops[i]->emitOpError("timing resource conflict: ") << conflict.value;
      if (in.release && cycle < drained)
        return s.ops[i]->emitOpError("completion publication precedes fixed-latency completion");
      if (in.op->opClass == OpClass::Halt) {
        if (i > 0 && isa<DelayOp>(s.ops[i - 1]))
          return s.ops[i]->emitOpError("halt does not wait for a preceding DELAY; require a scalar guard instruction");
        if (cycle < drained)
          return s.ops[i]->emitOpError("halt precedes completion of in-flight fixed-latency work");
      }
      if (isControlFlow(*in.op) && int64_t(cycle) + 2 < boundaryDrain)
        return s.ops[i]->emitOpError("redirect reaches a successor before fixed-latency work drains");
      std::string reservationError = table.reserve(in, f, cycle);
      if (reservationError.empty() && in.op->opClass == OpClass::DmaWait)
        reservationError = table.onWait(in, cycle);
      if (!reservationError.empty())
        return s.ops[i]->emitOpError(reservationError);
      issued.push_back({i, f, cycle});
      drained = std::max(drained, cycle + f.doneAge + 1);
      int boundaryAge = useSuccessorAge ? f.lastAgeBeforeSuccessor() : f.doneAge;
      boundaryDrain = std::max(boundaryDrain, cycle + boundaryAge + 1);
      applyScalar(in, regs);
      auto gap = provider.issueGap(in);
      if (!gap.error.empty())
        return s.ops[i]->emitOpError(gap.error);
      if (gap.value <= 0 || cycle > std::numeric_limits<int>::max() - gap.value)
        return s.ops[i]->emitOpError("timing provider issue gap exceeds positive cycle domain");
      cycle += gap.value;
    }
    if (!s.endsInBranch(block) && !s.endsInHalt(block)) {
      int idle = 0;
      if (s.fallsThrough(block))
        for (size_t i = s.blockEnd(block); i < s.ops.size() && isa<DelayOp>(s.ops[i]); ++i) {
          auto gap = provider.issueGap(s.instrs[i]);
          if (!gap.error.empty())
            return s.ops[i]->emitOpError(gap.error);
          if (gap.value <= 0 || idle > std::numeric_limits<int>::max() - gap.value)
            return s.ops[i]->emitOpError("timing provider boundary gap exceeds positive cycle domain");
          idle += gap.value;
        }
      if (int64_t(boundaryDrain) > int64_t(cycle) + idle)
        return s.ops[s.blockEnd(block) - 1]->emitOpError("fixed-latency work remains live across a block boundary or stream end");
    }
  }
  return success();
}

LogicalResult mlir::atlas::verifyAtlasTiming(
    const AtlasVerificationContext &ctx, const TimingProvider &provider) {
  ModuleOp module = ctx.module;
  if (failed(verifyAtlasTimingState(module)))
    return failure();
  if (auto selected = module->getAttrOfType<StringAttr>(kAtlasTimingProvider);
      selected && selected.getValue() != provider.id)
    return module.emitOpError("supplied timing policy disagrees with retained provider identity");
  assert(ctx.stream && "a timed stream is decoded");
  return verifyAtlasTimedStream(*ctx.stream, provider);
}

LogicalResult mlir::atlas::verifyAtlasTiming(
    ModuleOp module, const TimingProvider &provider) {
  auto ctx = buildAtlasVerificationContext(module, /*generated=*/false, /*requireStream=*/true);
  return failed(ctx) ? failure() : verifyAtlasTiming(*ctx, provider);
}

FailureOr<TimingProvider> mlir::atlas::selectAtlasTimingProvider(
    ModuleOp module, StringRef requested) {
  auto retained = module->getAttrOfType<StringAttr>(kAtlasTimingProvider);
  if (!requested.empty() && retained && retained.getValue() != requested)
    return module.emitOpError("supplied timing policy disagrees with retained provider identity");
  std::string id = !requested.empty() ? requested.str() : retained ? retained.getValue().str() : kAtlasStaticTimingProviderId.str();
  auto provider = lookupTimingProvider(id, module);
  if (!provider.error.empty())
    return module.emitOpError(provider.error);
  return std::move(provider.value);
}

LogicalResult mlir::atlas::verifyAtlasTiming(const AtlasVerificationContext &ctx) {
  auto provider = selectAtlasTimingProvider(ctx.module);
  return failed(provider) ? failure() : verifyAtlasTiming(ctx, *provider);
}

LogicalResult mlir::atlas::verifyAtlasTiming(ModuleOp module) {
  auto ctx = buildAtlasVerificationContext(module, /*generated=*/false, /*requireStream=*/true);
  return failed(ctx) ? failure() : verifyAtlasTiming(*ctx);
}

void mlir::atlas::recordAtlasVerifiedTiming(ModuleOp module, StringRef provider) {
  Builder builder(module.getContext());
  module->setAttr(kAtlasTimingState, builder.getStringAttr("timed"));
  module->setAttr(kAtlasTimingProvider, builder.getStringAttr(provider));
  if (auto contract = module->getAttrOfType<DictionaryAttr>("atlas.dram_contract"))
    module->setAttr("atlas.timing_assumptions", builder.getArrayAttr({
        builder.getStringAttr("immutable-dram:" + contract.getAs<StringAttr>("name").getValue().str())}));
  else
    module->removeAttr("atlas.timing_assumptions");
}

namespace {
struct VerifyAtlasTimingPass
    : PassWrapper<VerifyAtlasTimingPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyAtlasTimingPass)
  VerifyAtlasTimingPass() = default;
  VerifyAtlasTimingPass(const VerifyAtlasTimingPass &other) : PassWrapper(other) {}
  Option<std::string> provider{*this, "provider",
                               llvm::cl::desc("Registered timing provider id (default: the retained atlas.timing_provider, else atlas-static-timing-v1)"),
                               llvm::cl::init("")};
  StringRef getArgument() const final { return "verify-atlas-timing"; }
  StringRef getDescription() const final {
    return "Check actual issue spacing using the selected registered timing provider";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<uint32_t> words;
    if (failed(verifyAtlasArtifact(module, /*llvmBlock=*/false, words)))
      return signalPassFailure();
    auto selected = selectAtlasTimingProvider(module, provider.getValue());
    if (failed(selected) || failed(verifyAtlasTiming(module, *selected)))
      return signalPassFailure();
    recordAtlasVerifiedTiming(module, selected->id);
  }
};
}

void mlir::atlas::registerVerifyAtlasTimingPass() {
  PassRegistration<VerifyAtlasTimingPass>();
}

std::unique_ptr<Pass> mlir::atlas::createVerifyAtlasTimingPass() {
  return std::make_unique<VerifyAtlasTimingPass>();
}
