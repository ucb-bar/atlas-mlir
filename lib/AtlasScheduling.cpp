#include "Atlas/AtlasScheduling.h"
#include "Atlas/AtlasWorkBudget.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasContractAttr.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasGeneratedSchedule.h"
#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasVerificationContext.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/BitVector.h"
#include <algorithm>
#include <climits>
#include <numeric>

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas::timing;

namespace {

constexpr int kMaxIdle = 100000;

// scheduleBlock from atlas-compiler-experiments src/passes/schedule.cpp.
// Fixed-latency engines drain between blocks; DMA uses waits.
LogicalResult scheduleBlock(const AtlasStream &s, size_t block, bool generated,
                            bool fillSlots, std::vector<size_t> &order,
                            std::vector<DelayInsertion> &before,
                            int &tailIdle) {
  size_t begin = s.starts[block];
  size_t end = s.blockEnd(block);
  bool branch = s.endsInBranch(block);
  bool halt = s.endsInHalt(block);
  // A pending delay slot is timed as a NOP after the block's ops, and when
  // filled may take one of them once they are scheduled.
  bool pendingSlot = branch && !s.delaySlots;
  std::vector<Instr> nodes(s.instrs.begin() + begin, s.instrs.begin() + end);
  if (pendingSlot)
    nodes.push_back(atlasNopInstr());
  int n = static_cast<int>(nodes.size());
  int nb = n - (branch ? 2 : halt ? 1 : 0);
  int term = branch || halt ? nb : -1;
  int slot = branch ? nb + 1 : -1;
  auto op = [&](int i) { return s.ops[begin + i]; };
  auto name = [&](int i) { return op(i)->getName().getStringRef().str(); };

  AtlasWorkBudget work(s.ops[begin], "machine-scheduling");
  DepGraph g = buildGraph(nodes, s.entry[block], nullptr, &work);
  if (work.exhausted()) return failure();
  if (generated) {
    // Preserve the generated DMA interval policy while allowing its permitted
    // compute to overlap. Transfers on several channels may be pending at
    // once, so a launch, or an instruction that cannot overlap a transfer,
    // stays after every wait before it, as in the source. Commands outside an
    // interval cannot move into it.
    std::vector<int> waits, outside;
    // A displaced staging load can issue without an intervening scalar
    // pointer write. Keep all halves of its virtual tile after the DMA wait,
    // including a prefilled suffix outside the DMA's hardware footprint.
    llvm::DenseSet<int32_t> displacedLoads;
    for (size_t pc = begin; pc < end; ++pc) {
      if (auto load = dyn_cast<VLoadOp>(s.ops[pc]); load && load.getOffset() != 0)
        if (auto source = contractTag(s.ops[pc], kAtlasTagCFGSource))
          displacedLoads.insert(*source);
    }
    llvm::DenseMap<int32_t, int> waitBySource;
    auto edge = [&](int from, int to) {
      int index = static_cast<int>(g.edges.size());
      g.edges.push_back({from, to, 1, EdgeKind::Order,
                         "generated DMA lifecycle"});
      g.out[from].push_back(index);
      g.in[to].push_back(index);
    };
    for (int i = 0; i < static_cast<int>(end - begin); ++i) {
      auto source = contractTag(op(i), kAtlasTagCFGSource);
      if (source && isa<VLoadOp>(op(i))) {
        auto wait = waitBySource.find(*source);
        if (wait != waitBySource.end())
          edge(wait->second, i);
      }
      if (nodes[i].op->opClass == OpClass::DmaWait) {
        if (source && displacedLoads.contains(*source) && op(i)->hasAttr(kAtlasTagDMATransfer))
          waitBySource[*source] = i;
        waits.push_back(i);
      } else if (nodes[i].op->opClass == OpClass::DmaLoad ||
                 nodes[i].op->opClass == OpClass::DmaStore) {
        for (int wait : waits)
          edge(wait, i);
        for (int previous : outside)
          edge(previous, i);
        outside.clear();
      } else if (!canOverlapAtlasGeneratedDMA(s.ops, s.loops, begin + i)) {
        for (int wait : waits)
          edge(wait, i);
        outside.push_back(i);
      }
    }
  }
  for (int i = 0; i < n; i++) {
    std::string alone =
        ReservationTable().conflict(nodes[i], g.footprints[i], 0);
    if (!alone.empty())
      return op(i)->emitOpError("can never issue: ") << alone;
  }

  std::vector<int> height = criticalHeights(g);
  std::vector<int> earliest(n, 0), waitingPreds(n, 0), issue(n, -1);
  std::vector<std::string> why(n), reason(n);
  for (const Edge &e : g.edges)
    waitingPreds[e.to]++;
  // Keep the original index order for every priority tie, but visit only
  // graph-ready body instructions. Repeatedly scanning already issued nodes
  // makes large generated blocks quadratic even when very little is ready.
  llvm::BitVector ready(nb);
  for (int i = 0; i < nb; ++i) {
    if (failed(work.charge())) return failure();
    if (!waitingPreds[i]) ready.set(i);
  }

  // npu_model's DMA timing only decides when to issue a dma.wait; after the
  // wait the schedule assumes nothing.
  int channelRelease[kAtlasDMAChannels] = {};
  int dmaQueueEnd = 0;
  auto release = [&](int i) { return channelRelease[nodes[i].op->channel]; };
  auto isWait = [&](int i) {
    return nodes[i].op->opClass == OpClass::DmaWait;
  };

  ReservationTable table;
  int cycle = 0, placed = 0, nextFree = 0, lastPlaced = 0;
  while (placed < nb) {
    if (failed(work.charge())) return failure();
    // Take the ready instruction on the longest path that fits this cycle.
    int best = -1, bestWait = -1;
    bool otherWork = false;
    for (int i = ready.find_first(); i >= 0; i = ready.find_next(i)) {
      if (failed(work.charge())) return failure();
      if (!isWait(i))
        otherWork = true;
      if (earliest[i] > cycle)
        continue;
      if (isWait(i)) {
        if (bestWait < 0 || release(i) < release(bestWait))
          bestWait = i;
        continue;
      }
      if (best >= 0 && height[i] <= height[best])
        continue;
      if (!table.conflict(nodes[i], g.footprints[i], cycle).empty())
        continue;
      best = i;
    }
    // Prefer independent work until DMA is expected to finish, then critical
    // waits, or a wait that unlocks a DMA launch overlapping ALU work.
    bool unlocksDma = false;
    if (bestWait >= 0 && release(bestWait) == 0 && best >= 0 &&
        nodes[best].op->opClass == OpClass::Alu)
      for (int e : g.out[bestWait]) {
        int t = g.edges[e].to;
        if (t < nb && waitingPreds[t] == 1 && earliest[t] <= cycle + 1 &&
            nodes[t].op->engine == Engine::Dma && !isWait(t))
          unlocksDma = true;
      }
    bool readyCriticalWait =
        bestWait >= 0 && best >= 0 && height[bestWait] > height[best] &&
        ((release(bestWait) > 0 && cycle >= release(bestWait)) || unlocksDma);
    if ((best < 0 || readyCriticalWait) && bestWait >= 0 &&
        (!otherWork || cycle >= release(bestWait))) {
      // Idle cycles before a wait overlap the transfer and those after it do
      // not, so issue the wait just before its most critical user can go.
      int firstUse = INT_MAX, critical = -1;
      for (int e : g.out[bestWait]) {
        int t = g.edges[e].to;
        if (t >= nb || waitingPreds[t] != 1)
          continue;
        int c = std::max(cycle + 1, earliest[t]);
        for (;;) {
          if (failed(work.charge())) return failure();
          if (table.conflict(nodes[t], g.footprints[t], c).empty()) break;
          c++;
        }
        if (critical < 0 || height[t] > height[critical] ||
            (height[t] == height[critical] && c < firstUse)) {
          critical = t;
          firstUse = c;
        }
      }
      // Without a non-terminator successor for which this wait is the last
      // missing predecessor, defer it while graph-ready non-wait work remains,
      // even if that work must wait for an engine or register.
      if ((firstUse == INT_MAX && !otherWork) || firstUse - 1 <= cycle)
        best = bestWait;
    }
    if (best < 0) {
      cycle++;
      if (cycle - lastPlaced > kMaxIdle)
        return op(0)->emitOpError("scheduler made no progress");
      continue;
    }

    if (cycle > nextFree) {
      std::string busy =
          table.conflict(nodes[best], g.footprints[best], cycle - 1);
      if (earliest[best] == cycle)
        reason[best] = why[best];
      else if (!busy.empty())
        reason[best] = busy;
      else
        reason[best] = isWait(best) ? "dma.wait issues just before its user"
                                    : "list scheduler priority";
    }
    issue[best] = cycle;
    ready.reset(best);
    table.reserve(nodes[best], g.footprints[best], cycle);
    if (isWait(best))
      table.extendForWait(cycle);
    if (g.footprints[best].dmaCycles > 0) {
      // Transfers run one at a time, in issue order.
      int latency = g.footprints[best].dmaCycles;
      dmaQueueEnd = std::max(cycle + latency - 1, dmaQueueEnd + latency);
      channelRelease[nodes[best].op->channel] = dmaQueueEnd + 2;
    }
    for (int e : g.out[best]) {
      const Edge &ed = g.edges[e];
      if (cycle + ed.distance > earliest[ed.to]) {
        earliest[ed.to] = cycle + ed.distance;
        why[ed.to] = ed.reason + " after " + name(best);
      }
      waitingPreds[ed.to]--;
      if (ed.to < nb && !waitingPreds[ed.to]) ready.set(ed.to);
    }
    nextFree = cycle + naturalGap(nodes[best]);
    lastPlaced = cycle;
    cycle = nextFree;
    placed++;
  }

  std::vector<int> body(nb);
  std::iota(body.begin(), body.end(), 0);
  std::stable_sort(body.begin(), body.end(),
                   [&](int a, int b) { return issue[a] < issue[b]; });
  if (pendingSlot && fillSlots) {
    // The slot takes the last-issued scalar ALU work that nothing after it
    // depends on: it still runs after the rest of the block, on both paths.
    auto filler = llvm::find_if(llvm::reverse(body), [&](int i) {
      return isAtlasDelaySlotWork(op(i)) && g.out[i].empty() &&
             g.footprints[i].doneAge == 0;
    });
    if (filler != body.rend()) {
      slot = *filler;
      body.erase(std::next(filler).base());
      // Keep the chosen order, but reclaim the filler's old issue cycle.
      table = ReservationTable();
      nextFree = 0;
      earliest.assign(n, 0);
      why.assign(n, "");
      for (int i : body) {
        cycle = std::max(nextFree, earliest[i]);
        reason[i] = cycle > nextFree ? why[i] : "";
        for (;;) {
          if (failed(work.charge())) return failure();
          std::string busy = table.conflict(nodes[i], g.footprints[i], cycle);
          if (busy.empty())
            break;
          cycle++;
          reason[i] = busy;
          if (cycle - nextFree > kMaxIdle)
            return op(i)->emitOpError("scheduler made no progress");
        }
        issue[i] = cycle;
        table.reserve(nodes[i], g.footprints[i], cycle);
        if (isWait(i))
          table.extendForWait(cycle);
        for (int e : g.out[i]) {
          const Edge &ed = g.edges[e];
          if (cycle + ed.distance > earliest[ed.to]) {
            earliest[ed.to] = cycle + ed.distance;
            why[ed.to] = ed.reason + " after " + name(i);
          }
        }
        nextFree = cycle + naturalGap(nodes[i]);
      }
    }
  }

  int drain = 0;
  for (int i : body)
    drain = std::max(drain, issue[i] + g.footprints[i].doneAge + 1);

  int termCycle = nextFree;
  std::string termReason;
  if (term >= 0) {
    auto raise = [&](int c, const std::string &why) {
      if (c > termCycle) {
        termCycle = c;
        termReason = why;
      }
    };
    raise(earliest[term], why[term]);
    // With a delay slot, the next block starts two cycles after the branch.
    raise(halt ? drain : drain - 2,
          halt ? "halt waits for this block to finish"
               : "this block finishes before the branch's successors start");
    if (slot >= 0)
      raise(earliest[slot] - 1, "delay slot: " + why[slot]);
    for (;;) {
      if (failed(work.charge())) return failure();
      std::string busy =
          table.conflict(nodes[term], g.footprints[term], termCycle);
      if (busy.empty() && slot >= 0) {
        busy = table.conflict(nodes[slot], g.footprints[slot], termCycle + 1);
        if (!busy.empty())
          busy = "delay slot: " + busy;
      }
      if (busy.empty())
        break;
      termCycle++;
      termReason = busy;
    }
  }

  int free = 0;
  for (int i : body) {
    if (issue[i] > free)
      before[begin + i] = {idleDelays(issue[i] - free), false, reason[i]};
    order.push_back(begin + i);
    free = issue[i] + naturalGap(nodes[i]);
  }
  if (term >= 0) {
    int idle = termCycle - free;
    size_t last = !body.empty() ? order.back() : 0;
    if (idle > 0 && halt && !body.empty() && isNop(s.ops[last]) &&
        before[last].delays.empty())
      before[last] = {idleDelays(idle), false, termReason};
    else if (idle > 0 && halt)
      before[begin + term] = {idleDelays(idle - 1), true, termReason};
    else if (idle > 0)
      before[begin + term] = {idleDelays(idle), false, termReason};
    order.push_back(begin + term);
    // writeAtlasStream fills a pending slot that took no op with a NOP.
    if (slot >= 0 && begin + slot < end)
      order.push_back(begin + slot);
  } else {
    // No branch or halt: the block drains before the next one, or the
    // stream's end.
    tailIdle = std::max(0, drain - free);
  }
  return success();
}

LogicalResult scheduleStream(ModuleOp module, bool insertDelays, StringRef requested) {
  FailureOr<TimingProvider> provider = selectAtlasTimingProvider(module, requested);
  if (failed(provider))
    return failure();
  FailureOr<AtlasStream> stream = readAtlasStream(module);
  if (failed(stream) || failed(checkAtlasStream(*stream, *provider)))
    return failure();
  auto kind = classifyAtlasGeneratedArtifact(module);
  if (failed(kind))
    return failure();
  std::vector<size_t> order;
  std::vector<DelayInsertion> before(stream->ops.size());
  std::vector<int> tailIdle(stream->starts.size(), 0);
  for (size_t b = 0; b < stream->starts.size(); ++b)
    if (failed(scheduleBlock(*stream, b, *kind == AtlasArtifactKind::Generated,
                             insertDelays, order, before, tailIdle[b])))
      return failure();
  // A block without a branch or halt drains as its own trailing delays, so a
  // branch into the next block does not run them.
  std::vector<DelayInsertion> after(stream->starts.size());
  for (size_t b = 0; b < stream->starts.size(); ++b)
    if (tailIdle[b] > 0)
      after[b] = {idleDelays(tailIdle[b]), false,
                  stream->fallsThrough(b)
                      ? "this block finishes before the next one starts"
                      : "work finishes before the stream ends"};
  if (!insertDelays) {
    before.assign(stream->ops.size(), DelayInsertion{});
    after.clear();
  }
  if (failed(writeAtlasStream(module, *stream, order, before, after,
                              insertDelays ? StringRef(provider->id) : StringRef())))
    return failure();
  // The list scheduler spaces work with the npu-model graph; a timed result
  // under any other provider must pass that provider's verification.
  if (insertDelays && provider->id != kNpuModelTimingProviderId)
    return verifyAtlasTiming(module, *provider);
  return success();
}

struct ScheduleAtlasStreamPass
    : PassWrapper<ScheduleAtlasStreamPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScheduleAtlasStreamPass)
  ScheduleAtlasStreamPass() = default;
  ScheduleAtlasStreamPass(const ScheduleAtlasStreamPass &other) : PassWrapper(other) {}
  Option<bool> insertDelays{*this, "insert-delays",
                           llvm::cl::desc("Insert timing delays after reordering"),
                           llvm::cl::init(true)};
  Option<std::string> provider{*this, "provider",
                               llvm::cl::desc("Registered timing provider id (default: the retained atlas.timing_provider, else npu-model-rtl-match-v1)"),
                               llvm::cl::init("")};

  StringRef getArgument() const final { return "schedule-atlas-stream"; }
  StringRef getDescription() const final {
    return "Reorder each basic block with the list scheduler ported from "
           "atlas-compiler-experiments and insert the delays it needs";
  }

  void runOnOperation() override {
    if (failed(scheduleStream(getOperation(), insertDelays, provider.getValue())))
      signalPassFailure();
  }
};

} // namespace

void mlir::atlas::registerScheduleAtlasStreamPass() {
  PassRegistration<ScheduleAtlasStreamPass>();
}

std::unique_ptr<Pass> mlir::atlas::createScheduleAtlasStreamPass() {
  return std::make_unique<ScheduleAtlasStreamPass>();
}
