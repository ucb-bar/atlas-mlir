#include "Atlas/AtlasLineLoads.h"
#include "VerificationTestSupport.h"

using namespace mlir;
using namespace mlir::atlas;
using namespace atlas_test;

namespace {
constexpr unsigned kTiles = 16, kPerTile = 8; // the tiles of the run, and the instructions that load one of them

// Two rounds that load the tiles from x5 into VMEM word 0x8000 on. The words behind the run read x4, x5, x6, x7, and x9.
struct Program {
  std::vector<std::string> ops;
  size_t start = 0, end = 0;

  size_t add(llvm::StringRef name, llvm::StringRef fields, bool tagged = false) {
    ops.push_back(("\"atlas." + name + "\"(%S) <{" + fields + "}>" + (tagged ? " {atlas.dma_slot_load}" : "")).str());
    return ops.size() - 1;
  }
  void addi(int dst, int src, int value, bool tagged = false) {
    add("alu_imm", "kind = \"addi\", dst = " + std::to_string(dst) + " : i32, src = " + std::to_string(src) +
                       " : i32, immediate = " + std::to_string(value) + " : i32", tagged);
  }
  void lui(int dst, unsigned value, bool tagged = false) {
    add("upper", "kind = \"lui\", dst = " + std::to_string(dst) + " : i32, immediate = " + std::to_string(value) + " : i32", tagged);
  }
  // `before` are the instructions right before the run, `gap` moves the tiles from the fourth on, in DRAM or in VMEM.
  explicit Program(unsigned tiles = kTiles, std::vector<std::pair<std::string, std::string>> before = {},
                   unsigned dramGap = 0, unsigned vmemGap = 0) {
    lui(5, 0x90000);
    addi(6, 0, 2);
    add("dma_config", "channel = 0 : i32, base_reg = 0 : i32");
    size_t round = ops.size();
    for (auto &[name, fields] : before)
      add(name, fields);
    start = ops.size();
    for (unsigned tile = 0; tile < tiles; ++tile) {
      unsigned dram = tile * 1024 + (tile > 2) * dramGap, vmem = 0x8000 + tile * 256 + (tile > 2) * vmemGap;
      std::string channel = "channel = " + std::to_string(tile % 4) + " : i32";
      auto low = [](unsigned value) { return int(value & 0xFFF) - (value & 0x800 ? 0x1000 : 0); };
      lui(7, (dram + 0x800) >> 12, true);
      addi(7, 7, low(dram), true);
      add("alu_reg", "kind = \"add\", dst = 7 : i32, lhs = 7 : i32, rhs = 5 : i32", true);
      lui(4, (vmem + 0x800) >> 12, true);
      addi(4, 4, low(vmem), true);
      addi(9, 0, 1024, true);
      add("dma", "direction = \"load\", " + channel + ", reg = 4 : i32, dram = 7 : i32, size = 9 : i32", true);
      add("dma_wait", channel, true);
    }
    end = ops.size();
    addi(10, 7, 0);
    addi(11, 4, 0);
    addi(5, 5, 1024);
    addi(6, 6, -1);
    addi(9, 9, 1);
    add("branch", "kind = \"bne\", lhs = 6 : i32, rhs = 0 : i32, offset_bytes = " + std::to_string(2 * (int(round) - int(ops.size()))) + " : i32");
    addi(0, 0, 0);
    add("trap", "kind = \"ecall\"");
    addi(0, 0, 0);
  }
  std::string text() const {
    std::string body = "module attributes {atlas.timing_provider = \"atlas-static-timing\", atlas.timing_state = \"timed\"} {\n"
                       "  %0 = \"atlas.start\"() : () -> !atlas.state\n";
    for (auto [at, op] : llvm::enumerate(ops)) {
      std::string line = op;
      line.replace(line.find("%S"), 2, "%" + std::to_string(at));
      body += "  %" + std::to_string(at + 1) + " = " + line + " : (!atlas.state) -> !atlas.state\n";
    }
    return body + "}\n";
  }
};

AtlasStream streamOf(ModuleOp module) { return *readAtlasStream(module, AtlasStreamReadMode::Verification); }

void set(Operation *op, StringRef name, int value) {
  op->setAttr(name, IntegerAttr::get(IntegerType::get(op->getContext(), 32), value));
}

// A run that is no loop of half lines stays as it is, and the module says why.
void keeps(MLIRContext &context, StringRef name, const Program &program, StringRef reason) {
  auto module = runPipeline(context, program.text(), "load-atlas-lines");
  if (!module)
    return;
  auto kept = (*module)->getAttrOfType<StringAttr>(kAtlasLineLoadsKept);
  check(kept && kept.getValue().contains(reason), name, kept ? kept.getValue() : "it became a loop");
  check(streamOf(*module).ops.size() == program.ops.size(), name.str() + ", with all of its instructions");
}
} // namespace

void atlas_test::runLineLoads(MLIRContext &context) {
  Program program;
  auto whole = parse(context, program.text(), "a run of whole tiles");
  auto module = runPipeline(context, program.text(), "load-atlas-lines");
  if (!whole || !module)
    return;
  AtlasStream loop = streamOf(*module);
  size_t size = loop.ops.size() + program.end - program.start - program.ops.size();
  const size_t loopSize = size;
  check(size < kTiles * kPerTile / 2 && !(*module)->hasAttr(kAtlasLineLoadsKept), "the run becomes a shorter loop");
  line_loads::Run was = line_loads::follow(streamOf(*whole), program.start, program.end, 1024);
  check(was.error.empty() && was.pieces.size() == kTiles * 32, "the run loads each half line once", was.error);
  uint32_t live = 1u << 4 | 1u << 5 | 1u << 6 | 1u << 7 | 1u << 9;
  // The loads that stand together take neighboring lines, and four of them are under way.
  line_loads::Run now = line_loads::follow(loop, program.start, program.start + size, 32);
  check(now.error.empty() && now.pieces.size() == was.pieces.size(), "the loop loads all pieces", now.error);
  for (size_t at = 0; at < now.pieces.size(); ++at) {
    size_t piece = at / 8 * 8 + at % 4 * 2 + at % 8 / 4;
    check(piece < was.pieces.size() && now.pieces[at] == was.pieces[piece], "the two halves of four lines in order");
  }

  // Plants a fault in the finished loop. `fragments` are of the error, and none if the loop stays right.
  auto planted = [&](StringRef name, ArrayRef<StringRef> fragments, function_ref<void(ArrayRef<Operation *>)> plant) {
    OwningOpRef<ModuleOp> copy = module->clone();
    AtlasStream before = streamOf(*copy);
    plant(ArrayRef(before.ops).slice(program.start, loopSize));
    size_t grown = streamOf(*copy).ops.size() - before.ops.size();
    expectVerified(name, fragments.empty(), fragments, [&]() -> LogicalResult {
      return line_loads::check(*copy, was, before.targetOf, program.start, size + grown, live);
    });
  };
  auto nth = [](ArrayRef<Operation *> ops, unsigned count, function_ref<bool(Operation *)> is) {
    for (Operation *op : ops)
      if (is(op) && !count--)
        return op;
    llvm_unreachable("the loop has another form");
  };
  auto isWait = [](Operation *op) { return isa<DMAWaitOp>(op); };
  auto isLoad = [](Operation *op) { return isa<DMAOp>(op); };
  auto isBranch = [](Operation *op) { return isa<BranchOp>(op); };
  // The addition of `value` to a register, for the `same` one or for another.
  auto adds = [](uint32_t value, bool same) {
    return [=](Operation *op) {
      auto add = dyn_cast<ALUImmOp>(op);
      return add && add.getSrc() && add.getImmediate() == value && (add.getDst() == add.getSrc()) == same;
    };
  };
  auto idle = [](Operation *op) {
    OpBuilder b(op);
    op->replaceAllUsesWith(ALUImmOp::create(b, op->getLoc(), op->getResult(0).getType(), op->getOperand(0), "addi", 0, 0, 0));
    op->erase();
  };
  using Loop = ArrayRef<Operation *>;
  StringRef pieces = "does not load each piece of its run once";
  planted("the loop as it is", {}, [](Loop) {});
  planted("a wrong stride in DRAM", pieces, [&](Loop ops) { set(nth(ops, 0, adds(64, true)), "immediate", 128); });
  planted("a wrong stride in VMEM", StringRef("it does not end"), [&](Loop ops) { set(nth(ops, 0, adds(16, true)), "immediate", 8); });
  planted("the left halves twice", pieces, [&](Loop ops) { set(nth(ops, 0, adds(32, false)), "immediate", 0); });
  planted("a loop that ends after one pass", pieces, [&](Loop ops) {
    Operation *branch = nth(ops, 0, isBranch);
    set(branch, "lhs", 0);
    set(branch, "rhs", 0);
  });
  planted("no wait for the last load", StringRef("still under way"), [&](Loop ops) { idle(nth(ops, 11, isWait)); });
  planted("a register with another value", StringRef("read behind it and has another value"),
          [&](Loop ops) { set(ops.back(), "immediate", 7); });

  // The run of the loop moves the bytes of a load at once. The checks of a timed stream see what it does not.
  planted("no wait before a load", StringRef("reuses DMA channel 2"), [&](Loop ops) { idle(nth(ops, 2, isWait)); });
  planted("a channel for two loads", StringRef("reuses DMA channel 0"), [&](Loop ops) { set(nth(ops, 1, isLoad), "channel", 0); });
  planted("an operand out of its range", StringRef("size must be in [0, 31]"), [&](Loop ops) { set(nth(ops, 1, isLoad), "size", 99); });
  // Only work before the run may keep it. The same refusal for slow work anywhere else is an error. Here it stands in place
  // of the last instruction, x9 = 1024, and the comparison ends before it.
  live &= ~(1u << 9);
  --size;
  planted("slow work behind the head of the loop", StringRef("the loop of half lines is refused"), [&](Loop ops) {
    OpBuilder b(ops.back());
    Value state = ops.back()->getOperand(0);
    ops.back()->replaceAllUsesWith(VLoadOp::create(b, ops.back()->getLoc(), state.getType(), state, 3, 0, 0, "raw"));
    ops.back()->erase();
  });

  keeps(context, "two tiles", Program(2), "as many instructions as the run");
  keeps(context, "a gap in DRAM", Program(kTiles, {}, 1024), "no neighbors");
  keeps(context, "a gap in VMEM", Program(kTiles, {}, 0, 256), "no neighbors");
  keeps(context, "a vector load right before the run",
        Program(kTiles, {{"vload", "base = 0 : i32, dst = 3 : i32, format = \"raw\", offset = 0 : i32"}}), "right behind atlas.vload");
  keeps(context, "an instruction that reads its place",
        Program(kTiles, {{"upper", "kind = \"auipc\", dst = 20 : i32, immediate = 0 : i32"}}), "reads its own place");
  Program empty(2);
  empty.ops.erase(empty.ops.begin() + empty.start, empty.ops.begin() + empty.end - 1); // the last wait stays
  std::string &again = empty.ops[empty.ops.size() - 4];
  size_t back = again.find("offset_bytes = ") + 15;
  again.replace(back, again.find(" :", back) - back, std::to_string(std::stoi(again.substr(back)) + 2 * (2 * int(kPerTile) - 1)));
  keeps(context, "a run without a load", empty, "loads no tile");
  // The branch of the round goes into the run.
  Program entered;
  std::string &branch = entered.ops[entered.ops.size() - 4];
  size_t at = branch.find("offset_bytes = ") + 15;
  branch.replace(at, branch.find(" :", at) - at, std::to_string(std::stoi(branch.substr(at)) + 2 * kPerTile));
  keeps(context, "a branch into the run", entered, "no straight code");
}
