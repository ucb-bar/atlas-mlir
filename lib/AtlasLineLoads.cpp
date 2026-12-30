#include "Atlas/AtlasLineLoads.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasVerificationContext.h"
#include "Atlas/AtlasWorkBudget.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas::timing;
using line_loads::Piece, line_loads::Run;

namespace {
constexpr uint32_t kTile = kAtlasRegisterBytes, kHalf = kAtlasDRAMLineBytes / 2, kChannels = kAtlasDRAMLinesInFlight;
static_assert(kHalf == kLineBytes, "half a DRAM line is one line of VMEM");
static_assert(kTile % (kChannels * kAtlasDRAMLineBytes) == 0, "a tile is a whole number of passes of the loop");

// The place of the instructions before the first pass of the loop, where work before the run may still be under way.
Location headOf(ModuleOp module) { return NameLoc::get(StringAttr::get(module.getContext(), "head of the line loads")); }
} // namespace

Run line_loads::follow(const AtlasStream &s, size_t start, size_t end, uint32_t size) {
  Run run;
  auto fail = [&](StringRef error) { run.error = error; return run; };
  for (int r = 1; r < 32; ++r)
    run.regs[r].first = {r};
  uint32_t flying = 0;
  std::optional<size_t> later; // where a redirect goes behind its delay slot
  size_t pc = start;
  for (unsigned steps = 0; steps < 1u << 20; ++steps) {
    if (pc == end)
      return later || flying ? fail("a redirect or a load is still under way at its end") : run;
    if (pc < start || pc > end)
      return fail("a redirect leaves it");
    const Instr &in = s.instrs[pc];
    const auto &[aBase, a] = run.regs[in.rs1];
    const auto &[bBase, b] = run.regs[in.rs2];
    std::pair<line_loads::Base, uint32_t> result;
    std::optional<size_t> target;
    uint32_t channel = 1u << (in.op->channel & 31);
    if (in.op->name == "lui") {
      result.second = uint32_t(in.imm) << 12;
    } else if (in.op->name == "addi") {
      result = {aBase, a + uint32_t(in.imm)};
    } else if (in.op->name == "add") {
      result = {aBase, a + b};
      result.first.append(bBase);
      llvm::sort(result.first);
    } else if (in.op->name == "bne") {
      if (!aBase.empty() || !bBase.empty())
        return fail("a branch depends on a register that is not known");
      int32_t offset = cast<BranchOp>(s.ops[pc]).getOffsetBytes();
      target = a != b ? pc + offset / 2 : pc + 2;
    } else if (in.op->opClass == OpClass::DmaWait) {
      flying &= ~channel;
    } else if (in.op->opClass == OpClass::DmaLoad) {
      const auto &[slotBase, slot] = run.regs[in.rd];
      uint32_t vmem = 4 * slot;
      if (!slotBase.empty() || !bBase.empty() || b != size || a % size || vmem % size || a > uint32_t(0) - size)
        return fail("a load has another size or place");
      flying |= channel;
      for (uint32_t at = 0; at < size; at += kHalf)
        run.pieces.emplace_back(aBase, a + at, vmem + at);
    } else {
      return fail("an instruction is neither a load nor scalar work for one");
    }
    if (in.op->opClass == OpClass::Alu && in.rd)
      run.regs[in.rd] = result;
    pc = later.value_or(pc + 1);
    later = target;
  }
  return fail("it does not end");
}

FailureOr<std::string> line_loads::check(ModuleOp module, const Run &was, const Targets &targets, size_t start, size_t size,
                                         uint32_t live) {
  auto ctx = buildAtlasVerificationContext(module, /*generated=*/false);
  auto provider = selectAtlasTimingProvider(module);
  if (failed(verify(module)) || failed(ctx) || failed(provider))
    return failure();
  const AtlasStream &s = *ctx->stream;
  Run now = follow(s, start, start + size, kHalf);
  llvm::sort(now.pieces);
  std::string wrong = now.error.str();
  if (wrong.empty() && now.pieces != was.pieces)
    wrong = "it does not load each piece of its run once";
  for (int r = 1; r < 32 && wrong.empty(); ++r)
    if (live >> r & 1 && !(was.regs[r] == now.regs[r]))
      wrong = "x" + std::to_string(r) + " is read behind it and has another value";
  for (auto [op, target] : targets)
    if (s.targetOf.lookup(op) != target)
      wrong = "a branch around it has another target";
  if (!wrong.empty())
    return module.emitError("the loop of half lines is wrong: ") << wrong;

  bool atHead = false;
  std::string refusal;
  {
    ScopedDiagnosticHandler handler(module.getContext(), [&](Diagnostic &diagnostic) {
      atHead = diagnostic.getLocation() == headOf(module);
      refusal = diagnostic.str();
      return success();
    });
    if (succeeded(verifyAtlasTiming(*ctx, *provider)))
      return std::string();
  }
  if (atHead && !AtlasWorkBudget::anyExhausted())
    return "right behind " + s.ops[start - 1]->getName().getStringRef().str() + ", " + refusal;
  return module.emitError("the loop of half lines is refused: ") << refusal;
}

namespace {
// Replaces the run of `module`. Returns why the run stays, or nothing. Fails if the loop is wrong.
FailureOr<std::string> loadLines(ModuleOp module) {
  auto stream = readAtlasStream(module, AtlasStreamReadMode::Verification);
  if (failed(stream))
    return failure();
  const AtlasStream &s = *stream;
  size_t n = s.ops.size(), start = n, end = 0;
  llvm::DenseMap<Operation *, size_t> indexOf = {{nullptr, n}};
  std::vector<uint32_t> read(n), written(n), live(n + 1); // the scalar registers of each instruction, a bit for each
  for (auto [pc, op] : llvm::enumerate(s.ops)) {
    indexOf[op] = pc;
    for (const Access &access : footprintOf(s.instrs[pc], unknownRegs()).accesses)
      if (access.res == Res::XReg)
        (access.write ? written : read)[pc] |= 1u << access.first;
    if (op->hasAttr(kAtlasTagDMASlotLoad)) {
      start = std::min(start, pc);
      end = pc + 1;
    }
    if (s.instrs[pc].op->name == "auipc" || (isa<JumpOp>(op) && written[pc]))
      return std::string("an instruction reads its own place");
  }
  if (llvm::any_of(s.starts, [&](size_t leader) { return start < leader && leader < end; }))
    return std::string("the run is no straight code");

  Run was = line_loads::follow(s, start, end, kTile);
  if (!was.error.empty())
    return was.error.str();
  if (was.pieces.empty())
    return std::string("the run loads no tile");
  auto [base, dram, vmem] = was.pieces.front();
  uint32_t size = was.pieces.size() * kHalf;
  for (uint32_t at = 0; at < size; at += kHalf)
    if (was.pieces[at / kHalf] != Piece(base, dram + at, vmem + at))
      return std::string("the tiles of the run are no neighbors");

  // The scalar registers that some path from each instruction reads before it writes them.
  for (size_t pass = 0; pass <= s.starts.size(); ++pass)
    for (size_t block = s.starts.size(); block-- > 0;) {
      uint32_t now = 0;
      for (size_t next : s.succs[block])
        now |= live[s.starts[next]];
      for (size_t pc = s.blockEnd(block); pc-- > s.starts[block];)
        live[pc] = now = (now & ~written[pc]) | read[pc];
    }
  // The scalar work before `stop` that sets the `wanted` registers, which become those that it needs itself.
  auto slice = [&](size_t stop, uint32_t &wanted) {
    SmallVector<size_t> kept;
    for (size_t pc = stop; pc-- > start;)
      if (written[pc] & wanted) {
        wanted = (wanted & ~written[pc]) | read[pc];
        kept.insert(kept.begin(), pc);
      }
    return kept;
  };
  size_t first = llvm::find_if(ArrayRef(s.ops).drop_front(start), llvm::IsaPred<DMAOp>) - s.ops.begin();
  int source = s.instrs[first].rs1;
  uint32_t origin = 1u << source, inputs = live[end];
  SmallVector<size_t> setup = slice(first, origin), kept = slice(end, inputs);
  uint32_t used = 1u | 1u << source | live[end] | inputs;
  for (size_t pc : llvm::concat<size_t>(setup, kept))
    used |= read[pc] | written[pc];
  auto free = llvm::to_vector(llvm::make_filter_range(llvm::seq(1, 32), [&](int r) { return !(used >> r & 1); }));
  if (free.size() < 6)
    return std::string("the loop needs six registers that nothing behind the run reads");
  int length = free[0], hosts[] = {free[1], free[2]}, slots[] = {free[3], free[4]}, stop = free[5];

  OpBuilder b(module.getContext());
  b.setInsertionPointAfter(s.ops[end - 1]);
  Location loc = s.ops[first]->getLoc();
  Type type = StateType::get(module.getContext());
  Value state = s.ops[start]->getOperand(0);
  SmallVector<Operation *> loop;
  auto put = [&](Operation *op) {
    op->setOperand(0, state);
    state = op->getResult(0);
    loop.push_back(op);
  };
  auto addi = [&](int dst, int src, int32_t value) {
    put(ALUImmOp::create(b, loc, type, state, "addi", dst, src, value));
  };
  auto number = [&](int dst, uint32_t value) {
    uint32_t upper = (value + 0x800) >> 12;
    if (upper)
      put(UpperOp::create(b, loc, type, state, "lui", dst, upper));
    if (value & 0xFFF || !upper)
      addi(dst, upper ? dst : 0, signExtend(value & 0xFFF, 12));
  };
  auto wait = [&](unsigned channel) { put(DMAWaitOp::create(b, loc, type, state, channel)); };
  for (size_t pc : setup)
    put(b.clone(*s.ops[pc]));
  addi(length, 0, kHalf);
  for (int half : {0, 1})
    addi(hosts[half], source, half * kHalf);
  number(slots[0], vmem / 4);
  addi(slots[1], slots[0], kHalf / 4);
  number(stop, (vmem + size) / 4);
  for (Operation *op : loop)
    op->setLoc(headOf(module));
  // Finish both halves of each group while keeping a different line on each channel.
  size_t top = loop.size();
  for (int half : {0, 1}) {
    for (unsigned channel = 0; channel < kChannels; ++channel) {
      if (channel)
        addi(hosts[half], hosts[half], kAtlasDRAMLineBytes);
      wait(channel);
      put(DMAOp::create(b, loc, type, state, "load", channel, slots[half], hosts[half], length));
      addi(slots[half], slots[half], kAtlasDRAMLineBytes / 4);
    }
    if (half) {
      int32_t back = 2 * (int32_t(top) - int32_t(loop.size()));
      put(BranchOp::create(b, loc, type, state, "bne", slots[0], stop, back));
    }
    addi(hosts[half], hosts[half], kAtlasDRAMLineBytes); // the second increment fills the delay slot
  }
  for (unsigned channel = 0; channel < kChannels; ++channel)
    wait(channel);
  for (size_t pc : kept)
    put(b.clone(*s.ops[pc]));
  if (loop.size() >= end - start)
    return std::string("the loop takes as many instructions as the run");

  s.ops[end - 1]->getResult(0).replaceAllUsesWith(state);
  for (size_t pc = end; pc-- > start;)
    s.ops[pc]->erase();
  auto moved = [&](size_t pc) { return int64_t(pc < end ? pc : pc - (end - start) + loop.size()); };
  auto targets = s.targetOf;
  for (auto &[op, target] : targets) {
    auto offset = b.getI32IntegerAttr(2 * (moved(indexOf[target]) - moved(indexOf[op])));
    if (auto branch = dyn_cast<BranchOp>(op))
      branch.setOffsetBytesAttr(offset);
    else
      cast<JumpOp>(op).setOffsetAttr(offset);
    if (indexOf[target] == start)
      target = loop.front();
  }
  dropAtlasGeneratedContracts(module);
  return line_loads::check(module, was, targets, start, loop.size(), live[end]);
}

struct LoadAtlasLinesPass : PassWrapper<LoadAtlasLinesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LoadAtlasLinesPass)
  StringRef getArgument() const final { return "load-atlas-lines"; }
  StringRef getDescription() const final { return "Load a marked run of tiles by half DRAM lines on four channels"; }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto ops = module.getOps();
    auto run = llvm::find_if(ops, [](Operation &op) { return op.hasAttr(kAtlasTagDMASlotLoad); });
    if (run == ops.end())
      return;
    OwningOpRef<ModuleOp> copy = module.clone(); // The run stays with its contracts if it cannot become a loop.
    auto kept = loadLines(*copy);
    if (failed(kept))
      return signalPassFailure();
    if (kept->empty()) {
      module->setAttrs((*copy)->getAttrDictionary());
      module.getBodyRegion().takeBody(copy->getBodyRegion());
      return;
    }
    module->setAttr(kAtlasLineLoadsKept, StringAttr::get(module.getContext(), *kept));
    module.emitRemark("loads its tiles whole: ") << *kept;
  }
};
} // namespace

void mlir::atlas::registerLoadAtlasLinesPass() { PassRegistration<LoadAtlasLinesPass>(); }
