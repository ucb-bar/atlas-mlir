#include "Atlas/AtlasTiming.h"
#include "llvm/ADT/StringSwitch.h"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

using namespace mlir::atlas;
using namespace mlir::atlas::timing;

namespace {

// Per-unit timing in cycles after issue. defUseLatency is the earliest issue gap for a consumer of the whole result;
// a CycleWindow is an inclusive [from, to] reservation of a unit, port or bank.
constexpr int kDefaultUnitCapacity = 1;

struct CycleWindow {
  int from, to;
};
struct RowStream {
  int firstAge;
  int secondAge = 0;
  int step = 1;
};

// ALU and SELI write the scalar port in the issue cycle.
struct ScalarTiming {
  int defUseLatency;
  CycleWindow resourceOccupancy;
};
constexpr ScalarTiming kScalarTiming = {1, {0, 0}};

// Scalar load and store; only loads use the load path and the scalar write port.
struct ScalarLsuTiming {
  int sourceReadAge, memoryAccessAge;
  CycleWindow bank;
  int loadDefUseLatency;
  CycleWindow loadPath, loadWriteback;
};
constexpr ScalarLsuTiming kScalarLsuTiming = {0, 1, {1, 1}, 4, {0, 2}, {3, 3}};

// VLOAD and VSTORE. resultWriteAge is the first destination row.
struct VloadTiming {
  int memoryAccessAge, resultWriteAge, defUseLatency;
  CycleWindow path, bank;
};
struct VstoreTiming {
  int sourceReadAge, memoryAccessAge, sourceReadRelease;
  CycleWindow path, bank;
};
constexpr VloadTiming kVloadTiming = {1, 3, 35, {0, 34}, {1, 32}};
constexpr VstoreTiming kVstoreTiming = {1, 3, 34, {0, 34}, {3, 34}};

// MXU0 is the systolic array, MXU1 the inner-product trees. A matmul writes accumulator rows from accumulatorRow0 - 1
// for 32 cycles and holds its in-flight slot until the last of those writes. weightOverwriteAfterCompute is the
// sequencer's earliest weight push into a slot that a matmul is still reading.
struct MxuTiming {
  struct {
    int accumulatorRow0, poppedMreg;
  } defUseLatency;
  int weightReadAge, sourceReadRelease, computeCapacity, weightOverwriteAfterCompute;
  struct {
    CycleWindow sourcePorts, resultPorts, pushStream, accumulatorRead;
  } resourceOccupancy;
};
constexpr MxuTiming kMxuTiming[] = {
    // {accumulatorRow0, poppedMreg}, weightReadAge, sourceReadRelease, computeCapacity, weightOverwriteAfterCompute,
    // {sourcePorts, resultPorts, pushStream, accumulatorRead}
    {{64, 33}, 1, 32, 3, 63, {{0, 31}, {0, 31}, {1, 32}, {0, 31}}}, // MXU0
    {{4, 33}, 1, 32, 2, 32, {{0, 31}, {0, 31}, {1, 32}, {0, 31}}},  // MXU1
};
constexpr int kMxuSourceReadAge = 0, kMxuPushResultAge = 1, kMxuPopResultAge = 1;
// MXU1's sequencer also blocks a weight or accumulator slot while a push into it is still writing.
constexpr int kMxu1WeightUseAfterPush = 32, kMxu1AccumulatorUseAfterPush = 33;

// VPU. An instruction holds its issue slot through its last destination write, one cycle before defUseLatency
// (npu_model vpu.py issue_cycles).
struct VpuTiming {
  RowStream sourceReads, resultWrites;
  int sourceReadRelease, defUseLatency;
};
constexpr VpuTiming kVpuElementwiseTiming = {{0, 32}, {2, 34}, 63, 66};
constexpr VpuTiming kVpuPackTiming = {{0, 32}, {3, 0, 2}, 63, 66};
constexpr VpuTiming kVpuUnpackTiming = {{0}, {3, 35}, 31, 67};
constexpr VpuTiming kVpuRowSumTiming = {{0, 0}, {7, 7}, 31, 39};
constexpr VpuTiming kVpuRowMinMaxTiming = {{0, 0}, {2, 2}, 31, 34};
constexpr VpuTiming kVpuColReduceTiming = {{0, 32}, {66, 98}, 127, 130};
constexpr VpuTiming kVpuLoadImmPairTiming = {{0}, {1, 33}, 0, 65};
constexpr VpuTiming kVpuLoadImmSingleTiming = {{0}, {1}, 0, 33};
constexpr int kVpuColReducePassInterval = 64;
constexpr unsigned kVpuIssueSlots = 2;

// XLU transpose: 32-row fill, transpose, 32-row result stream.
struct XluTiming {
  int sourceReadAge, resultWriteAge, sourceReadRelease, defUseLatency;
  CycleWindow resourceOccupancy;
};
constexpr XluTiming kXluTiming = {1, 34, 33, 66, {0, 65}};

// DMA cost calibrated on npu_model 337e9f2, not an RTL latency. For 1 KiB the formula gives 781 cycles to load and
// 724 to store; npu_model measured 781 and 723.
struct DmaTiming {
  long long coreMHz, readPeakMBps, writePeakMBps, startCycles, beatBytes;
};
constexpr DmaTiming kDmaTiming = {500, 682, 738, 30, 32};

} // namespace

static std::vector<OpInfo> buildTable() {
  std::vector<OpInfo> t;
  auto add = [&](const std::string &name, const char *operands, OpClass c,
                 Engine e) { t.push_back(OpInfo{name, operands, c, e}); };
  for (const char *n :
       {"add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and"})
    add(n, "xd x1 x2", OpClass::Alu, Engine::Scalar);
  for (const char *n : {"addi", "slti", "sltiu", "xori", "ori", "andi", "slli",
                        "srli", "srai"})
    add(n, "xd x1 i", OpClass::Alu, Engine::Scalar);
  add("lui", "xd i", OpClass::Alu, Engine::Scalar);
  add("auipc", "xd i", OpClass::Alu, Engine::Scalar);
  for (const char *n :
       {"csrrw", "csrrs", "csrrc", "csrrwi", "csrrsi", "csrrci"})
    add(n, "xd x1 i", OpClass::Csr, Engine::Scalar);
  for (const char *n : {"beq", "bne", "blt", "bge", "bltu", "bgeu"})
    add(n, "x1 x2 t", OpClass::Branch, Engine::Scalar);
  add("jal", "xd t", OpClass::Jump, Engine::Scalar);
  add("jalr", "xd x1 i", OpClass::Jump, Engine::Scalar);
  add("delay", "i", OpClass::Delay, Engine::Scalar);
  add("ecall", "", OpClass::Halt, Engine::Scalar);
  add("ebreak", "", OpClass::Halt, Engine::Scalar);
  add("fence", "", OpClass::Fence, Engine::Scalar);
  add("seli", "ed i", OpClass::ScaleImm, Engine::Scalar);

  for (const char *n : {"lb", "lh", "lw", "lbu", "lhu"})
    add(n, "xd @", OpClass::ScalarLoad, Engine::Lsu);
  for (const char *n : {"sb", "sh", "sw"})
    add(n, "x2 @", OpClass::ScalarStore, Engine::Lsu);
  add("seld", "ed @", OpClass::ScaleLoad, Engine::Lsu);
  add("vload", "md @", OpClass::VLoad, Engine::Lsu);
  add("vstore", "md @", OpClass::VStore, Engine::Lsu);

  for (int m = 0; m < 2; m++) {
    Engine e = m == 0 ? Engine::Mxu0 : Engine::Mxu1;
    std::string s = ".mxu" + std::to_string(m);
    add("vmatpush.weight" + s, "wd m1", OpClass::WeightPush, e);
    add("vmatpush.acc.fp8" + s, "ad m1", OpClass::AccPushFp8, e);
    add("vmatpush.acc.bf16" + s, "ad m1", OpClass::AccPushBf16, e);
    add("vmatpop.fp8.acc" + s, "md a2 e1", OpClass::PopFp8, e);
    add("vmatpop.bf16.acc" + s, "md a2", OpClass::PopBf16, e);
    add("vmatmul" + s, "ad m1 w2", OpClass::MatMul, e);
    add("vmatmul.acc" + s, "ad m1 w2", OpClass::MatMulAcc, e);
    for (int i = static_cast<int>(t.size()) - 7;
         i < static_cast<int>(t.size()); i++)
      t[i].mxu = m;
  }

  for (const char *n : {"vadd.bf16", "vsub.bf16", "vmul.bf16",
                        "vminimum.bf16", "vmaximum.bf16"}) {
    add(n, "md m1 m2", OpClass::VpuElementwise, Engine::Vpu);
    t.back().twoInput = true;
  }
  for (const char *n : {"vmov", "vrecip.bf16", "vexp.bf16", "vexp2.bf16",
                        "vrelu.bf16", "vsin.bf16", "vcos.bf16", "vtanh.bf16",
                        "vlog2.bf16", "vsqrt.bf16", "vsquare.bf16",
                        "vcube.bf16"})
    add(n, "md m1", OpClass::VpuElementwise, Engine::Vpu);
  for (const char *n :
       {"vredsum.row.bf16", "vredmin.row.bf16", "vredmax.row.bf16"})
    add(n, "md m1", OpClass::VpuRowReduce, Engine::Vpu);
  for (const char *n : {"vredsum.bf16", "vredmin.bf16", "vredmax.bf16"})
    add(n, "md m1", OpClass::VpuColReduce, Engine::Vpu);
  add("vpack.bf16.fp8", "md m2 e1", OpClass::VpuPack, Engine::Vpu);
  add("vunpack.fp8.bf16", "md m2 e1", OpClass::VpuUnpack, Engine::Vpu);
  for (const char *n : {"vli.all", "vli.row"})
    add(n, "md i", OpClass::VpuLoadImmPair, Engine::Vpu);
  for (const char *n : {"vli.col", "vli.one"})
    add(n, "md i", OpClass::VpuLoadImmSingle, Engine::Vpu);
  add("vtrpose.xlu", "md m1", OpClass::Transpose, Engine::Xlu);

  for (int ch = 0; ch < kAtlasDMAChannels; ch++) {
    std::string s = ".ch" + std::to_string(ch);
    add("dma.load" + s, "xd x1 x2", OpClass::DmaLoad, Engine::Dma);
    add("dma.store" + s, "xd x1 x2", OpClass::DmaStore, Engine::Dma);
    add("dma.config" + s, "x1", OpClass::DmaConfig, Engine::Dma);
    add("dma.wait" + s, "", OpClass::DmaWait, Engine::Dma);
    for (int i = static_cast<int>(t.size()) - 4;
         i < static_cast<int>(t.size()); i++)
      t[i].channel = ch;
  }
  return t;
}

const OpInfo *mlir::atlas::timing::findOp(const std::string &name) {
  static const std::vector<OpInfo> table = buildTable();
  static const std::map<std::string, const OpInfo *> byName = [] {
    std::map<std::string, const OpInfo *> m;
    for (const OpInfo &op : table)
      m[op.name] = &op;
    return m;
  }();
  auto it = byName.find(name);
  return it == byName.end() ? nullptr : it->second;
}

std::string mlir::atlas::timing::vpuMnemonic(const std::string &kind) {
  if (kind == "mov")
    return "vmov";
  if (kind == "min")
    return "vminimum.bf16";
  if (kind == "max")
    return "vmaximum.bf16";
  // row_max -> vredmax.row.bf16, col_sum -> vredsum.bf16.
  if (kind.rfind("row_", 0) == 0)
    return "vred" + kind.substr(4) + ".row.bf16";
  if (kind.rfind("col_", 0) == 0)
    return "vred" + kind.substr(4) + ".bf16";
  return "v" + kind + ".bf16";
}

bool mlir::atlas::timing::isControlFlow(const OpInfo &op) {
  return op.opClass == OpClass::Branch || op.opClass == OpClass::Jump;
}

long long mlir::atlas::timing::signExtend(long long value, int bits) {
  value &= (1LL << bits) - 1;
  if (value & (1LL << (bits - 1)))
    value -= 1LL << bits;
  return value;
}

static std::vector<std::string> tokenize(const std::string &s) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == ',' || std::isspace(static_cast<unsigned char>(c))) {
      if (!cur.empty()) {
        out.push_back(cur);
        cur.clear();
      }
    } else {
      cur += c;
    }
  }
  if (!cur.empty())
    out.push_back(cur);
  return out;
}

bool mlir::atlas::timing::hasOperand(const OpInfo &op,
                                     const std::string &token) {
  std::vector<std::string> spec = tokenize(op.operands);
  return std::find(spec.begin(), spec.end(), token) != spec.end();
}

int mlir::atlas::timing::naturalGap(const Instr &in) {
  if (in.op->opClass != OpClass::Delay)
    return 1;
  return 1 + static_cast<int>(in.imm & 0xFFF);
}

RegValues mlir::atlas::timing::unknownRegs() {
  RegValues r;
  r[0] = 0;
  return r;
}

// RV32 semantics of npu_model's isa_definition.py, masked to 32 bits.
std::optional<uint32_t> mlir::atlas::timing::aluResult(const Instr &in,
                                                       const RegValues &regs) {
  const std::string &n = in.op->name;
  if (n == "lui")
    return static_cast<uint32_t>((in.imm & 0xFFFFF) << 12);
  if (!regs[in.rs1])
    return std::nullopt;
  uint32_t a = *regs[in.rs1];
  int32_t sa = static_cast<int32_t>(a);
  if (hasOperand(*in.op, "i")) {
    uint32_t imm = static_cast<uint32_t>(signExtend(in.imm, 12));
    int shamt = static_cast<int>(in.imm & 0x1F);
    return llvm::StringSwitch<std::optional<uint32_t>>(n)
        .Case("addi", a + imm)
        .Case("slti", sa < static_cast<int32_t>(imm) ? 1u : 0u)
        .Case("sltiu", a < imm ? 1u : 0u)
        .Case("xori", a ^ imm)
        .Case("ori", a | imm)
        .Case("andi", a & imm)
        .Case("slli", a << shamt)
        .Case("srli", a >> shamt)
        .Case("srai", static_cast<uint32_t>(sa >> shamt))
        .Default(std::nullopt);
  }
  if (!regs[in.rs2])
    return std::nullopt;
  uint32_t b = *regs[in.rs2];
  int32_t sb = static_cast<int32_t>(b);
  return llvm::StringSwitch<std::optional<uint32_t>>(n)
      .Case("add", a + b)
      .Case("sub", a - b)
      .Case("sll", a << (b & 0x1F))
      .Case("slt", sa < sb ? 1u : 0u)
      .Case("sltu", a < b ? 1u : 0u)
      .Case("xor", a ^ b)
      .Case("srl", a >> (b & 0x1F))
      .Case("sra", static_cast<uint32_t>(sa >> (b & 0x1F)))
      .Case("or", a | b)
      .Case("and", a & b)
      .Default(std::nullopt);
}

void mlir::atlas::timing::applyScalar(const Instr &in, RegValues &regs) {
  OpClass c = in.op->opClass;
  bool writesX = c == OpClass::Alu || c == OpClass::Csr ||
                 c == OpClass::Jump || c == OpClass::ScalarLoad;
  if (!writesX || in.rd == 0)
    return;
  regs[in.rd] = c == OpClass::Alu ? aluResult(in, regs) : std::nullopt;
}

int mlir::atlas::timing::dmaTransferCycles(long long bytes, bool store) {
  const DmaTiming &t = kDmaTiming;
  long long beats = std::max(1LL, (bytes + t.beatBytes - 1) / t.beatBytes);
  long long peak = store ? t.writePeakMBps : t.readPeakMBps;
  return static_cast<int>(t.startCycles + (beats * t.beatBytes * t.coreMHz + peak - 1) / peak);
}

int mlir::atlas::timing::unitCapacity(Unit u, int index) {
  if (u == Unit::MxuCompute)
    return kMxuTiming[index == 0 ? 0 : 1].computeCapacity;
  return kDefaultUnitCapacity;
}

const char *mlir::atlas::timing::unitName(Unit u) {
  static const char *names[] = {
      "scalar load path", "scalar write port", "VLOAD path", "VSTORE path",
      "VMEM bank", "XLU", "MXU port", "MXU in-flight matmuls",
      "accumulator read", "accumulator write", "weight push stream",
      "accumulator push stream"};
  return names[static_cast<int>(u)];
}

const char *mlir::atlas::timing::edgeKindName(EdgeKind k) {
  static const char *names[] = {"RAW", "WAR", "WAW", "rule", "order"};
  return names[static_cast<int>(k)];
}

bool mlir::atlas::timing::isBarrier(const Instr &in) {
  OpClass c = in.op->opClass;
  return c == OpClass::Csr || c == OpClass::Fence;
}

bool mlir::atlas::timing::vpuUsesBothSlots(const OpInfo &op) {
  return op.twoInput || op.opClass == OpClass::VpuRowReduce;
}

// Lane-logic groups from npu_model's vpu.py; members cannot overlap.
static int vpuLogicGroup(const std::string &name) {
  static const std::vector<std::vector<std::string>> groups = {
      {"vadd.bf16", "vsub.bf16", "vredsum.row.bf16"},
      {"vexp.bf16", "vexp2.bf16"},
      {"vsin.bf16", "vcos.bf16"},
      {"vsquare.bf16", "vcube.bf16"},
      {"vmaximum.bf16", "vredmax.bf16"},
      {"vminimum.bf16", "vredmin.bf16"},
      {"vli.all", "vli.row", "vli.col", "vli.one"},
  };
  for (size_t g = 0; g < groups.size(); g++)
    for (const std::string &n : groups[g])
      if (n == name)
        return static_cast<int>(g);
  return -1;
}

bool mlir::atlas::timing::vpuCanOverlap(const OpInfo &a, const OpInfo &b) {
  if (vpuUsesBothSlots(a) || vpuUsesBothSlots(b))
    return false;
  if (a.name == b.name)
    return false;
  int ga = vpuLogicGroup(a.name);
  return ga < 0 || ga != vpuLogicGroup(b.name);
}

namespace {

struct Builder {
  Footprint f;

  void x(int reg, bool write, int age, bool atCompletion = false) {
    if (reg == 0)
      return;
    Access a{Res::XReg, write, reg, 1, age, 1};
    a.atCompletion = atCompletion;
    f.accesses.push_back(a);
  }
  void e(int reg, bool write, int age) {
    f.accesses.push_back({Res::EReg, write, reg, 1, age, 1});
  }
  void mrows(int reg, bool write, int age, int step = 1) {
    if (reg < 0 || reg > 63) {
      f.error = "register pair runs past m63";
      return;
    }
    f.accesses.push_back({Res::MReg, write, reg * 32, 32, age, step});
  }
  void mxuRows(Res res, int mxu, int index, bool write, int age) {
    f.accesses.push_back({res, write, (mxu * 2 + index) * 32, 32, age, 1});
  }
  void hold(Unit u, int index, int from, int to, int alt = -1) {
    f.holds.push_back({u, index, from, to, alt});
  }
  void hold(Unit u, int index, CycleWindow w, int alt = -1) { hold(u, index, w.from, w.to, alt); }
  void needEven(int reg, const char *what) {
    if (reg & 1)
      f.error = std::string(what) + " must name an even register (m" +
                std::to_string(reg) + ")";
  }

  void vmem(std::optional<long long> byteAddr, std::optional<long long> bytes,
            bool write, int age, int step, bool atCompletion = false) {
    if (bytes && *bytes <= 0)
      return;
    Access a{Res::Vmem, write, 0, 1, age, step};
    a.atCompletion = atCompletion;
    if (!byteAddr || !bytes) {
      a.anywhere = true;
      a.count = bytes ? static_cast<int>((*bytes + kLineBytes - 1) / kLineBytes)
                       : 1;
    } else {
      long long firstLine = *byteAddr / kLineBytes;
      long long lastLine = (*byteAddr + *bytes - 1) / kLineBytes;
      a.first = static_cast<int>(firstLine);
      a.count = static_cast<int>(lastLine - firstLine + 1);
      if (*byteAddr + *bytes > kAtlasVmemBytes)
        f.error = "VMEM access past the end of VMEM";
    }
    f.accesses.push_back(a);
  }
  void bankHold(std::optional<long long> byteAddr, int from, int to) {
    if (byteAddr) {
      hold(Unit::VmemBank, static_cast<int>(*byteAddr / kVmemBankBytes), from,
           to);
    } else {
      for (int b = 0; b < kVmemBanks; b++)
        hold(Unit::VmemBank, b, from, to);
    }
  }
  void bankHold(std::optional<long long> byteAddr, CycleWindow w) { bankHold(byteAddr, w.from, w.to); }
};

std::optional<long long> reg(const RegValues &regs, int r) {
  if (!regs[r])
    return std::nullopt;
  return static_cast<long long>(*regs[r]);
}

// ScalarCore keeps only the VMEM bits of a scalar byte address.
std::optional<long long> scalarAddress(const Instr &in, const RegValues &regs) {
  auto base = reg(regs, in.rs1);
  if (!base)
    return std::nullopt;
  return (*base + signExtend(in.imm, 12)) & 0x1FFFFF;
}

// VLS bases are word addresses; the immediate counts 32 words and the LSU
// drops the three low word bits to get a 32-byte line.
std::optional<long long> vectorAddress(const Instr &in, const RegValues &regs) {
  auto base = reg(regs, in.rs1);
  if (!base)
    return std::nullopt;
  long long alu = *base + signExtend(in.imm, 12) * 32;
  return ((alu >> 3) & 0xFFFF) * kLineBytes;
}

void scalarRegs(Builder &b, const Instr &in) {
  const OpInfo &op = *in.op;
  // csrr*i encodes an immediate in rs1.
  bool immediateCsr = op.opClass == OpClass::Csr && op.name.back() == 'i';
  if (hasOperand(op, "x1") && !immediateCsr)
    b.x(in.rs1, false, 0);
  if (hasOperand(op, "x2"))
    b.x(in.rs2, false, 0);
  if (hasOperand(op, "xd")) {
    b.x(in.rd, true, kScalarTiming.defUseLatency - 1);
    if (in.rd != 0)
      b.hold(Unit::ScalarWriteback, 0, kScalarTiming.resourceOccupancy);
  }
}

} // namespace

ScalarAccess mlir::atlas::timing::scalarAccess(const Instr &in, const RegValues &regs) {
  bool store = in.op->opClass == OpClass::ScalarStore;
  int bytes = !store ? 4 : in.op->name == "sb" ? 1 : in.op->name == "sh" ? 2 : 4;
  std::optional<long long> first;
  if (auto address = scalarAddress(in, regs))
    first = *address & ~static_cast<long long>(bytes - 1);
  return {first, bytes, store};
}

Footprint mlir::atlas::timing::footprintOf(const Instr &in,
                                           const RegValues &regs) {
  Builder b;
  const OpInfo &op = *in.op;
  if (in.release && op.opClass != OpClass::Csr) {
    b.f.error = "atlas.complete is only valid on a CSR instruction";
    return b.f;
  }
  int mxu = op.mxu;
  const MxuTiming &mt = kMxuTiming[mxu == 0 ? 0 : 1];
  const auto &occ = mt.resourceOccupancy;

  switch (op.opClass) {
  case OpClass::Alu:
  case OpClass::Csr:
  case OpClass::Branch:
  case OpClass::Jump:
    scalarRegs(b, in);
    break;
  case OpClass::Delay:
  case OpClass::Halt:
  case OpClass::Fence:
  case OpClass::DmaWait:
    break;
  case OpClass::ScaleImm:
    b.e(in.rd, true, kScalarTiming.defUseLatency - 1);
    b.hold(Unit::ScalarWriteback, 0, kScalarTiming.resourceOccupancy);
    break;

  case OpClass::ScalarLoad:
  case OpClass::ScaleLoad: {
    const ScalarLsuTiming &t = kScalarLsuTiming;
    ScalarAccess access = scalarAccess(in, regs);
    b.x(in.rs1, false, t.sourceReadAge);
    b.vmem(access.first, access.bytes, false, t.memoryAccessAge, 1);
    if (op.opClass == OpClass::ScaleLoad)
      b.e(in.rd, true, t.loadDefUseLatency - 1);
    else
      b.x(in.rd, true, t.loadDefUseLatency - 1);
    b.hold(Unit::ScalarLoad, 0, t.loadPath);
    b.hold(Unit::ScalarWriteback, 0, t.loadWriteback);
    b.bankHold(access.first, t.bank);
    break;
  }
  case OpClass::ScalarStore: {
    const ScalarLsuTiming &t = kScalarLsuTiming;
    ScalarAccess access = scalarAccess(in, regs);
    b.x(in.rs1, false, t.sourceReadAge);
    b.x(in.rs2, false, t.sourceReadAge);
    b.vmem(access.first, access.bytes, true, t.memoryAccessAge, 1);
    b.bankHold(access.first, t.bank);
    break;
  }
  case OpClass::VLoad:
  case OpClass::VStore: {
    bool load = op.opClass == OpClass::VLoad;
    auto addr = vectorAddress(in, regs);
    if (addr && (*addr % kAtlasRegisterBytes != 0 ||
                 *addr / kVmemBankBytes != (*addr + kAtlasRegisterBytes - 1) / kVmemBankBytes))
      b.f.error =
          "vload/vstore address must be 1 KiB aligned inside one VMEM bank";
    b.x(in.rs1, false, 0);
    if (load) {
      const VloadTiming &t = kVloadTiming;
      b.vmem(addr, kAtlasRegisterBytes, false, t.memoryAccessAge, 1);
      b.mrows(in.rd, true, t.resultWriteAge);
      b.f.mregWrites = {in.rd};
      b.f.writeRelease = t.defUseLatency - 1;
      b.f.writeDuringRead = true;
      b.hold(Unit::VloadPath, 0, t.path);
      b.bankHold(addr, t.bank);
    } else {
      const VstoreTiming &t = kVstoreTiming;
      b.mrows(in.rd, false, t.sourceReadAge);
      b.vmem(addr, kAtlasRegisterBytes, true, t.memoryAccessAge, 1);
      b.f.mregReads = {in.rd};
      b.f.readRelease = b.f.writeRelease = t.sourceReadRelease;
      b.hold(Unit::VstorePath, 0, t.path);
      b.bankHold(addr, t.bank);
    }
    break;
  }

  case OpClass::WeightPush:
    b.mrows(in.rs1, false, kMxuSourceReadAge);
    b.mxuRows(Res::Weight, mxu, in.rd, true, kMxuPushResultAge);
    b.f.mregReads = {in.rs1};
    b.f.readRelease = b.f.writeRelease = mt.sourceReadRelease;
    b.hold(Unit::MxuPort, mxu * 4 + 1, occ.sourcePorts, mxu * 4 + 0);
    b.hold(Unit::MxuWeightStream, mxu, occ.pushStream);
    break;
  case OpClass::AccPushFp8:
  case OpClass::AccPushBf16: {
    bool pair = op.opClass == OpClass::AccPushBf16;
    b.mrows(in.rs1, false, kMxuSourceReadAge);
    if (pair)
      b.mrows(in.rs1 + 1, false, kMxuSourceReadAge);
    b.mxuRows(Res::Acc, mxu, in.rd, true, kMxuPushResultAge);
    b.f.mregReads = pair ? std::vector<int>{in.rs1, in.rs1 + 1}
                         : std::vector<int>{in.rs1};
    b.f.readRelease = b.f.writeRelease = mt.sourceReadRelease;
    if (pair) {
      b.hold(Unit::MxuPort, mxu * 4 + 0, occ.sourcePorts);
      b.hold(Unit::MxuPort, mxu * 4 + 1, occ.sourcePorts);
    } else {
      b.hold(Unit::MxuPort, mxu * 4 + 1, occ.sourcePorts, mxu * 4 + 0);
    }
    b.hold(Unit::MxuAccStream, mxu, occ.pushStream);
    b.hold(Unit::MxuAccWrite, mxu * 2 + in.rd, occ.pushStream);
    break;
  }
  case OpClass::PopFp8:
  case OpClass::PopBf16: {
    bool pair = op.opClass == OpClass::PopBf16;
    b.mxuRows(Res::Acc, mxu, in.rs2, false, kMxuSourceReadAge);
    if (!pair)
      b.e(in.rs1, false, kMxuSourceReadAge);
    b.mrows(in.rd, true, kMxuPopResultAge);
    if (pair)
      b.mrows(in.rd + 1, true, kMxuPopResultAge);
    b.f.mregWrites = pair ? std::vector<int>{in.rd, in.rd + 1}
                          : std::vector<int>{in.rd};
    b.f.readRelease = mt.sourceReadRelease;
    b.f.writeRelease = mt.defUseLatency.poppedMreg - 1;
    b.hold(Unit::MxuPort, mxu * 4 + 2, occ.resultPorts);
    if (pair)
      b.hold(Unit::MxuPort, mxu * 4 + 3, occ.resultPorts);
    b.hold(Unit::MxuAccRead, mxu * 2 + in.rs2, occ.accumulatorRead);
    break;
  }
  case OpClass::MatMul:
  case OpClass::MatMulAcc: {
    CycleWindow accumulatorWrite = {mt.defUseLatency.accumulatorRow0 - 1, mt.defUseLatency.accumulatorRow0 + 30};
    b.mrows(in.rs1, false, kMxuSourceReadAge);
    b.mxuRows(Res::Weight, mxu, in.rs2, false, mt.weightReadAge);
    if (op.opClass == OpClass::MatMulAcc)
      b.mxuRows(Res::Acc, mxu, in.rd, false, kMxuSourceReadAge);
    b.mxuRows(Res::Acc, mxu, in.rd, true, accumulatorWrite.from);
    b.f.mregReads = {in.rs1};
    b.f.readRelease = b.f.writeRelease = mt.sourceReadRelease;
    b.hold(Unit::MxuPort, mxu * 4 + 0, occ.sourcePorts);
    b.hold(Unit::MxuCompute, mxu, 0, accumulatorWrite.to);
    if (op.opClass == OpClass::MatMulAcc)
      b.hold(Unit::MxuAccRead, mxu * 2 + in.rd, occ.accumulatorRead);
    b.hold(Unit::MxuAccWrite, mxu * 2 + in.rd, accumulatorWrite);
    break;
  }

  case OpClass::VpuElementwise: {
    const VpuTiming &t = kVpuElementwiseTiming;
    std::vector<int> sources = {in.rs1};
    if (op.twoInput)
      sources.push_back(in.rs2);
    for (int s : sources) {
      b.needEven(s, "BF16 source");
      b.mrows(s, false, t.sourceReads.firstAge);
      b.mrows(s + 1, false, t.sourceReads.secondAge);
      b.f.mregReads.push_back(s);
      b.f.mregReads.push_back(s + 1);
    }
    b.needEven(in.rd, "BF16 destination");
    b.mrows(in.rd, true, t.resultWrites.firstAge, t.resultWrites.step);
    b.mrows(in.rd + 1, true, t.resultWrites.secondAge);
    b.f.mregWrites = {in.rd, in.rd + 1};
    b.f.readRelease = t.sourceReadRelease;
    b.f.writeRelease = t.defUseLatency - 1;
    break;
  }
  case OpClass::VpuPack: {
    const VpuTiming &t = kVpuPackTiming;
    b.needEven(in.rs2, "BF16 source");
    b.mrows(in.rs2, false, t.sourceReads.firstAge);
    b.mrows(in.rs2 + 1, false, t.sourceReads.secondAge);
    b.e(in.rs1, false, 0);
    b.mrows(in.rd, true, t.resultWrites.firstAge, t.resultWrites.step);
    b.f.mregReads = {in.rs2, in.rs2 + 1};
    b.f.mregWrites = {in.rd};
    b.f.readRelease = t.sourceReadRelease;
    b.f.writeRelease = t.defUseLatency - 1;
    break;
  }
  case OpClass::VpuUnpack: {
    const VpuTiming &t = kVpuUnpackTiming;
    b.needEven(in.rd, "BF16 destination");
    b.mrows(in.rs2, false, t.sourceReads.firstAge);
    b.e(in.rs1, false, 0);
    b.mrows(in.rd, true, t.resultWrites.firstAge, t.resultWrites.step);
    b.mrows(in.rd + 1, true, t.resultWrites.secondAge);
    b.f.mregReads = {in.rs2};
    b.f.mregWrites = {in.rd, in.rd + 1};
    b.f.readRelease = t.sourceReadRelease;
    b.f.writeRelease = t.defUseLatency - 1;
    break;
  }
  case OpClass::VpuRowReduce: {
    const VpuTiming &t = op.name == "vredsum.row.bf16" ? kVpuRowSumTiming : kVpuRowMinMaxTiming;
    b.needEven(in.rs1, "BF16 source");
    b.needEven(in.rd, "BF16 destination");
    b.mrows(in.rs1, false, t.sourceReads.firstAge);
    b.mrows(in.rs1 + 1, false, t.sourceReads.secondAge);
    b.mrows(in.rd, true, t.resultWrites.firstAge, t.resultWrites.step);
    b.mrows(in.rd + 1, true, t.resultWrites.secondAge);
    b.f.mregReads = {in.rs1, in.rs1 + 1};
    b.f.mregWrites = {in.rd, in.rd + 1};
    b.f.readRelease = t.sourceReadRelease;
    b.f.writeRelease = t.defUseLatency - 1;
    break;
  }
  case OpClass::VpuColReduce: {
    const VpuTiming &t = kVpuColReduceTiming;
    b.needEven(in.rs1, "BF16 source");
    b.needEven(in.rd, "BF16 destination");
    for (int pass = 0; pass < 2; pass++) {
      b.mrows(in.rs1, false, pass * kVpuColReducePassInterval + t.sourceReads.firstAge);
      b.mrows(in.rs1 + 1, false, pass * kVpuColReducePassInterval + t.sourceReads.secondAge);
    }
    b.mrows(in.rd, true, t.resultWrites.firstAge, t.resultWrites.step);
    b.mrows(in.rd + 1, true, t.resultWrites.secondAge);
    b.f.mregReads = {in.rs1, in.rs1 + 1};
    b.f.mregWrites = {in.rd, in.rd + 1};
    b.f.readRelease = t.sourceReadRelease;
    b.f.writeRelease = t.defUseLatency - 1;
    break;
  }
  case OpClass::VpuLoadImmPair: {
    const VpuTiming &t = kVpuLoadImmPairTiming;
    b.needEven(in.rd, "BF16 destination");
    b.mrows(in.rd, true, t.resultWrites.firstAge, t.resultWrites.step);
    b.mrows(in.rd + 1, true, t.resultWrites.secondAge);
    b.f.mregWrites = {in.rd, in.rd + 1};
    b.f.writeRelease = t.defUseLatency - 1;
    break;
  }
  case OpClass::VpuLoadImmSingle: {
    const VpuTiming &t = kVpuLoadImmSingleTiming;
    b.mrows(in.rd, true, t.resultWrites.firstAge, t.resultWrites.step);
    b.f.mregWrites = {in.rd};
    b.f.writeRelease = t.defUseLatency - 1;
    break;
  }
  case OpClass::Transpose:
    b.mrows(in.rs1, false, kXluTiming.sourceReadAge);
    b.mrows(in.rd, true, kXluTiming.resultWriteAge);
    b.f.mregReads = {in.rs1};
    b.f.mregWrites = {in.rd};
    b.f.readRelease = kXluTiming.sourceReadRelease;
    b.f.writeRelease = kXluTiming.defUseLatency - 1;
    b.hold(Unit::Xlu, 0, kXluTiming.resourceOccupancy);
    break;

  case OpClass::DmaLoad:
  case OpClass::DmaStore: {
    // ScalarCore captures XRF operands and the shared upper address at launch;
    // VMEM contents remain owned by the transfer until its matching wait.
    bool load = op.opClass == OpClass::DmaLoad;
    int vmemReg = load ? in.rd : in.rs1;
    // AtlasCore.scala takes the DMA VMEM address in words, as for VLS bases.
    auto addr = reg(regs, vmemReg);
    if (addr)
      *addr *= 4;
    auto bytes = reg(regs, in.rs2);
    // RTL captures only 13 size bits and requires complete 32-byte beats.
    // Zero beats can underflow its last-beat counter, so never model them as
    // an empty access. Unknown sizes retain the conservative anywhere access.
    if (bytes && (*bytes == 0 || *bytes % 32 != 0 || *bytes >= 8192)) {
      b.f.error = "DMA size must be nonzero, a multiple of 32 bytes, and less than 8192 bytes";
      break;
    }
    // Store VMEM reads do not observe the 128-beat queue's enqueue readiness;
    // TileLink backpressure can fill it before a larger command finishes.
    if (!load && bytes && *bytes > 4096) {
      b.f.error = "DMA store size must not exceed 4096 bytes";
      break;
    }
    b.x(in.rd, false, 0);
    b.x(in.rs1, false, 0);
    b.x(in.rs2, false, 0);
    Access base{Res::DmaBase, false, 0, 1, 0, 1};
    b.f.accesses.push_back(base);
    b.vmem(addr, bytes, load, 0, 0, true);
    if (addr && (*addr % 32 != 0))
      b.f.error = "DMA VMEM address must be 32-byte aligned";
    b.f.dmaCycles = dmaTransferCycles(bytes ? *bytes : kAtlasRegisterBytes, !load);
    break;
  }
  case OpClass::DmaConfig: {
    b.x(in.rs1, false, 0);
    Access base{Res::DmaBase, true, 0, 1, 0, 1};
    b.f.accesses.push_back(base);
    break;
  }
  }

  Footprint &f = b.f;
  if (op.engine == Engine::Vpu)
    f.vpuLive = f.writeRelease;
  f.doneAge = std::max(f.readRelease, f.writeRelease);
  for (const Access &a : f.accesses)
    if (!a.atCompletion)
      f.doneAge = std::max(f.doneAge, a.lastAge());
  for (const Hold &h : f.holds)
    f.doneAge = std::max(f.doneAge, h.to);
  return f;
}

static std::string elementName(Res res, int element) {
  switch (res) {
  case Res::XReg:
    return "x" + std::to_string(element);
  case Res::EReg:
    return "e" + std::to_string(element);
  case Res::MReg:
    return "m" + std::to_string(element / 32);
  case Res::Acc:
    return "mxu" + std::to_string(element / 64) + ".acc" +
           std::to_string(element / 32 % 2);
  case Res::Weight:
    return "mxu" + std::to_string(element / 64) + ".w" +
           std::to_string(element / 32 % 2);
  case Res::Vmem: {
    char buf[32];
    snprintf(buf, sizeof buf, "VMEM 0x%x", element * kLineBytes);
    return buf;
  }
  case Res::DmaBase:
    return "dma.base";
  }
  return "?";
}

// INT_MIN when the two accesses cannot touch the same element.
static int dataDistance(const Access &x, const Access &y, int &element) {
  auto ageY = [&](long long e) {
    return y.atCompletion ? 0LL : y.age + (e - y.first) * y.step;
  };
  auto ageX = [&](long long e) { return x.age + (e - x.first) * x.step; };
  if (x.anywhere || y.anywhere) {
    element = x.anywhere ? y.first : x.first;
    int minY = y.atCompletion ? 0 : y.age;
    return x.lastAge() - minY + 1;
  }
  long long lo = std::max(x.first, y.first);
  long long hi = std::min(x.first + x.count - 1, y.first + y.count - 1);
  if (lo > hi)
    return INT_MIN;
  element = static_cast<int>(lo);
  return static_cast<int>(std::max(ageX(lo) - ageY(lo), ageX(hi) - ageY(hi))) +
         1;
}

static bool contains(const std::vector<int> &v, int x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

// MXU sequencer operands: the accumulator and weight slot an instruction
// names, or -1.
static bool isCompute(const OpInfo &o) {
  return o.opClass == OpClass::MatMul || o.opClass == OpClass::MatMulAcc;
}
static bool isAccPush(const OpInfo &o) {
  return o.opClass == OpClass::AccPushFp8 || o.opClass == OpClass::AccPushBf16;
}
static int accOf(const Instr &in) {
  const OpInfo &o = *in.op;
  if (isCompute(o) || isAccPush(o))
    return in.rd;
  if (o.opClass == OpClass::PopBf16 || o.opClass == OpClass::PopFp8)
    return in.rs2;
  return -1;
}
static int slotOf(const Instr &in) {
  if (isCompute(*in.op))
    return in.rs2;
  if (in.op->opClass == OpClass::WeightPush)
    return in.rd;
  return -1;
}

Dependence mlir::atlas::timing::dependence(const Instr &a, const Footprint &fa,
                                           const Instr &b,
                                           const Footprint &fb) {
  Dependence best;
  // Reasons are built only for a distance that raises the best so far.
  auto consider = [&](int d, EdgeKind kind, auto why) {
    if (d > best.distance)
      best = {d, kind, why()};
  };
  const OpInfo &A = *a.op;
  const OpInfo &B = *b.op;

  if (isBarrier(a))
    consider(1, EdgeKind::Order,
             [&] { return std::string(A.name + " is a barrier"); });
  if (isBarrier(b))
    consider(1, EdgeKind::Order,
             [&] { return std::string(B.name + " is a barrier"); });
  if (b.release)
    consider(fa.doneAge + 1, EdgeKind::Order,
             [&] { return std::string("atlas.complete waits for prior fixed-latency work to complete"); });

  if (A.engine == Engine::Dma && B.engine == Engine::Dma) {
    bool aWait = A.opClass == OpClass::DmaWait,
         bWait = B.opClass == OpClass::DmaWait;
    if (!aWait && !bWait)
      consider(1, EdgeKind::Order,
             [&] { return std::string("DMA queue order"); });
    else if (A.channel == B.channel)
      consider(1, EdgeKind::Order,
             [&] { return std::string("DMA channel " + std::to_string(A.channel)); });
  }

  for (const Access &x : fa.accesses) {
    if (x.atCompletion)
      continue;
    for (const Access &y : fb.accesses) {
      if (x.res != y.res || (!x.write && !y.write))
        continue;
      int element = 0;
      int d = dataDistance(x, y, element);
      if (d == INT_MIN)
        continue;
      EdgeKind kind = x.write && y.write ? EdgeKind::WAW
                      : x.write          ? EdgeKind::RAW
                                         : EdgeKind::WAR;
      consider(std::max(d, 1), kind,
             [&] { return std::string(std::string(edgeKindName(kind)) + " on " +
                   elementName(x.res, element)); });
    }
  }

  for (int r : fa.mregWrites) {
    if (contains(fb.mregReads, r))
      consider(fa.writeRelease + 1, EdgeKind::RAW,
             [&] { return std::string("m" + std::to_string(r) + " reserved for writing until age " +
                   std::to_string(fa.writeRelease)); });
    if (contains(fb.mregWrites, r))
      consider(fa.writeRelease + 1, EdgeKind::WAW,
             [&] { return std::string("m" + std::to_string(r) + " reserved for writing until age " +
                   std::to_string(fa.writeRelease)); });
  }
  if (!fb.writeDuringRead)
    for (int r : fa.mregReads)
      if (contains(fb.mregWrites, r))
        consider(fa.readRelease + 1, EdgeKind::WAR,
             [&] { return std::string("m" + std::to_string(r) + " reserved for reading until age " +
                     std::to_string(fa.readRelease)); });

  // npu_model mxu.py sequencer rules.
  if (A.mxu >= 0 && A.mxu == B.mxu) {
    int m = A.mxu;
    const MxuTiming &mt = kMxuTiming[m];
    auto mx = [m] { return "MXU" + std::to_string(m) + ": "; };
    bool bWeight = B.opClass == OpClass::WeightPush;
    if (isCompute(A) && !bWeight && accOf(a) == accOf(b))
      consider(mt.defUseLatency.accumulatorRow0, EdgeKind::Rule,
             [&] { return std::string(mx() + "wait until row 0 of the matmul on acc" +
                   std::to_string(accOf(a)) + " is written"); });
    if (m == 0 && isCompute(A) && bWeight && slotOf(a) == slotOf(b))
      consider(mt.weightOverwriteAfterCompute, EdgeKind::Rule,
             [&] { return std::string(mx() + "weight slot still feeding the systolic array"); });
    if (m == 1) {
      bool aWeight = A.opClass == OpClass::WeightPush;
      if (aWeight && (bWeight || isCompute(B)) && slotOf(a) == slotOf(b))
        consider(kMxu1WeightUseAfterPush, EdgeKind::Rule,
             [&] { return std::string(mx() + "weight push still active on w" +
                     std::to_string(slotOf(a))); });
      if (isCompute(A) && bWeight && slotOf(a) == slotOf(b))
        consider(mt.weightOverwriteAfterCompute, EdgeKind::Rule,
             [&] { return std::string(mx() + "matmul still reading w" + std::to_string(slotOf(a))); });
      if (isAccPush(A) && (isCompute(B) || B.opClass == OpClass::AccPushFp8) &&
          accOf(a) == accOf(b))
        consider(kMxu1AccumulatorUseAfterPush, EdgeKind::Rule,
             [&] { return std::string(mx() + "accumulator push still active on acc" +
                     std::to_string(accOf(a))); });
    }
  }
  return best;
}

static bool overlaps(const Access &x, const Access &y) {
  if (x.res != y.res)
    return false;
  if (x.anywhere || y.anywhere)
    return true;
  return x.first < y.first + y.count && y.first < x.first + x.count;
}

bool mlir::atlas::timing::conflictsAtCompletion(const Footprint &dma,
                                                const Footprint &f,
                                                EdgeKind &kind) {
  for (const Access &x : dma.accesses) {
    if (!x.atCompletion)
      continue;
    for (const Access &y : f.accesses) {
      // The model forbids queued VMEM overlap, even between stores.
      bool queuedVmem = x.res == Res::Vmem && y.atCompletion;
      if (!overlaps(x, y) || (!x.write && !y.write && !queuedVmem))
        continue;
      if (x.res == Res::DmaBase && y.atCompletion)
        continue;
      kind = x.write && y.write ? EdgeKind::WAW
             : x.write          ? EdgeKind::RAW
             : y.write          ? EdgeKind::WAR
                                : EdgeKind::Order;
      return true;
    }
  }
  return false;
}

namespace {
// Adds an edge, or raises the distance of an existing edge between the nodes.
struct EdgeSet {
  std::vector<Edge> &edges;
  std::unordered_map<uint64_t, int> index;

  void add(int from, int to, int distance, EdgeKind kind,
           const std::string &reason) {
    uint64_t key = (static_cast<uint64_t>(from) << 32) | static_cast<uint32_t>(to);
    auto [it, fresh] = index.try_emplace(key, static_cast<int>(edges.size()));
    if (fresh)
      edges.push_back({from, to, distance, kind, reason});
    else if (distance > edges[it->second].distance)
      edges[it->second] = {from, to, distance, kind, reason};
  }
};

// The edges of the all-pairs scan: dependence() for every ordered pair, then
// DMA completion and incoming-wait guards. buildGraph must produce exactly
// these, in this order; ATLAS_TIMING_GRAPH_SELFCHECK=1 compares the two.
std::vector<Edge> allPairsEdges(const DepGraph &g,
                                const IncomingDma *incomingDma) {
  std::vector<Edge> out;
  EdgeSet edges{out, {}};
  int n = static_cast<int>(g.nodes.size());
  for (int b = 0; b < n; b++)
    for (int a = 0; a < b; a++) {
      Dependence d =
          dependence(g.nodes[a], g.footprints[a], g.nodes[b], g.footprints[b]);
      if (d.distance > 0)
        edges.add(a, b, d.distance, d.kind, d.reason);
    }
  for (int d = 0; d < n; d++) {
    const OpInfo &op = *g.nodes[d].op;
    if (op.opClass != OpClass::DmaLoad && op.opClass != OpClass::DmaStore)
      continue;
    int wait = -1;
    for (int k = d + 1; k < n && wait < 0; k++)
      if (g.nodes[k].op->opClass == OpClass::DmaWait &&
          g.nodes[k].op->channel == op.channel)
        wait = k;
    for (int k = d + 1; k < n; k++) {
      EdgeKind kind;
      if (k == wait ||
          !conflictsAtCompletion(g.footprints[d], g.footprints[k], kind))
        continue;
      if (wait >= 0 && wait < k)
        edges.add(wait, k, 1, kind,
                  std::string(edgeKindName(kind)) + " with " + op.name +
                      " (done once the wait issues)");
      else
        edges.add(d, k, 1, EdgeKind::Order,
                  op.name + " may still be in flight (no dma.wait in between)");
    }
  }
  for (int w = 0; w < n; w++) {
    const OpInfo &op = *g.nodes[w].op;
    if (op.opClass != OpClass::DmaWait)
      continue;
    bool local = false;
    for (int d = 0; d < w; d++)
      if ((g.nodes[d].op->opClass == OpClass::DmaLoad ||
           g.nodes[d].op->opClass == OpClass::DmaStore) &&
          g.nodes[d].op->channel == op.channel)
        local = true;
    if (local)
      continue;
    for (int k = w + 1; k < n; k++) {
      bool guarded = g.nodes[k].op->opClass == OpClass::DmaLoad ||
                     g.nodes[k].op->opClass == OpClass::DmaStore;
      if (incomingDma) {
        guarded = guarded && g.nodes[k].op->channel == op.channel;
        for (const Footprint &dma : (*incomingDma)[op.channel]) {
          EdgeKind kind;
          guarded |= conflictsAtCompletion(dma, g.footprints[k], kind);
        }
      } else {
        for (const Access &a : g.footprints[k].accesses)
          if (a.res == Res::Vmem)
            guarded = true;
      }
      if (guarded)
        edges.add(w, k, 1, EdgeKind::Order,
                  op.name + " guards a transfer started in an earlier block");
    }
  }
  return out;
}

// Instructions listed under every key an access may touch. Keys are coarse
// (one per register, MXU row group or 1 KiB of VMEM), so two overlapping
// accesses always share a key; an access at an unknown place is listed apart
// and meets every access to its resource. Lists hold ascending instruction
// indices.
struct AccessIndex {
  struct Lists {
    std::vector<int> all, writers;
  };
  static constexpr int kResources = static_cast<int>(Res::DmaBase) + 1;
  std::array<std::unordered_map<int, Lists>, kResources> keyed;
  std::array<Lists, kResources> anywhere, any;

  static int shift(Res r) {
    return r == Res::MReg || r == Res::Acc || r == Res::Weight ||
                   r == Res::Vmem
               ? 5
               : 0;
  }
  static void push(std::vector<int> &v, int i) {
    if (v.empty() || v.back() != i)
      v.push_back(i);
  }
  static void put(Lists &l, int i, bool write) {
    push(l.all, i);
    if (write)
      push(l.writers, i);
  }
  void add(int i, const Access &x) {
    int r = static_cast<int>(x.res);
    put(any[r], i, x.write);
    if (x.anywhere) {
      put(anywhere[r], i, x.write);
      return;
    }
    int s = shift(x.res);
    for (int k = x.first >> s, last = (x.first + x.count - 1) >> s; k <= last;
         k++)
      put(keyed[r][k], i, x.write);
  }
  // Calls f on each listed instruction after `after` whose access may overlap
  // y, only writers when writersOnly.
  template <typename F>
  void visit(const Access &y, bool writersOnly, int after, F f) const {
    int r = static_cast<int>(y.res);
    auto each = [&](const Lists &l) {
      const std::vector<int> &v = writersOnly ? l.writers : l.all;
      for (auto it = std::upper_bound(v.begin(), v.end(), after);
           it != v.end(); ++it)
        f(*it);
    };
    if (y.anywhere) {
      each(any[r]);
      return;
    }
    each(anywhere[r]);
    int s = shift(y.res);
    for (int k = y.first >> s, last = (y.first + y.count - 1) >> s; k <= last;
         k++) {
      auto it = keyed[r].find(k);
      if (it != keyed[r].end())
        each(it->second);
    }
  }
};

bool isTransfer(const OpInfo &op) {
  return op.opClass == OpClass::DmaLoad || op.opClass == OpClass::DmaStore;
}
} // namespace

// The all-pairs edges, found by indexing each instruction's resources: only
// pairs that share a register, MXU row group, VMEM range, DMA queue or
// channel, MXU accumulator or weight slot, or that involve a barrier or
// atlas.complete can depend, and dependence() and conflictsAtCompletion()
// decide each such pair exactly as before.
DepGraph mlir::atlas::timing::buildGraph(const std::vector<Instr> &instrs,
                                         const RegValues &entry,
                                         const IncomingDma *incomingDma) {
  DepGraph g;
  g.nodes = instrs;
  int n = static_cast<int>(instrs.size());
  RegValues regs = entry;
  for (const Instr &in : instrs) {
    g.footprints.push_back(footprintOf(in, regs));
    applyScalar(in, regs);
  }

  EdgeSet edges{g.edges, {}};
  std::vector<int> stamp(n, -1), cand;
  auto take = [&](int owner) {
    return [&, owner](int a) {
      if (stamp[a] != owner) {
        stamp[a] = owner;
        cand.push_back(a);
      }
    };
  };

  // Earlier instructions by what dependence() compares.
  AccessIndex earlier;
  std::vector<int> barriers, queued;
  std::map<int, std::vector<int>> dmaByChannel, waitsByChannel;
  std::unordered_map<int, std::vector<int>> mregWriters, mregReaders;
  std::map<std::pair<int, int>, std::vector<int>> mxuSlot, mxuAcc;
  auto record = [](std::vector<int> &v, int i) { AccessIndex::push(v, i); };
  for (int b = 0; b < n; b++) {
    const Instr &in = g.nodes[b];
    const OpInfo &B = *in.op;
    const Footprint &fb = g.footprints[b];
    cand.clear();
    auto add = take(b);
    auto addAll = [&](const std::vector<int> &v) {
      for (int a : v)
        add(a);
    };
    bool dmaWait = B.opClass == OpClass::DmaWait;
    if (isBarrier(in) || in.release) {
      for (int a = 0; a < b; a++)
        cand.push_back(a);
    } else {
      addAll(barriers);
      if (B.engine == Engine::Dma) {
        if (dmaWait) {
          addAll(dmaByChannel[B.channel]);
        } else {
          addAll(queued);
          addAll(waitsByChannel[B.channel]);
        }
      }
      for (const Access &y : fb.accesses)
        earlier.visit(y, !y.write, -1, add);
      for (int r : fb.mregReads)
        addAll(mregWriters[r]);
      for (int r : fb.mregWrites) {
        addAll(mregWriters[r]);
        addAll(mregReaders[r]);
      }
      if (B.mxu >= 0) {
        if (slotOf(in) >= 0)
          addAll(mxuSlot[{B.mxu, slotOf(in)}]);
        if (accOf(in) >= 0)
          addAll(mxuAcc[{B.mxu, accOf(in)}]);
      }
      std::sort(cand.begin(), cand.end());
    }
    for (int a : cand) {
      Dependence d = dependence(g.nodes[a], g.footprints[a], in, fb);
      if (d.distance > 0)
        edges.add(a, b, d.distance, d.kind, d.reason);
    }

    if (isBarrier(in))
      barriers.push_back(b);
    if (B.engine == Engine::Dma) {
      dmaByChannel[B.channel].push_back(b);
      (dmaWait ? waitsByChannel[B.channel] : queued).push_back(b);
    }
    for (const Access &x : fb.accesses)
      if (!x.atCompletion)
        earlier.add(b, x);
    for (int r : fb.mregWrites)
      record(mregWriters[r], b);
    for (int r : fb.mregReads)
      record(mregReaders[r], b);
    if (B.mxu >= 0) {
      if (slotOf(in) >= 0)
        record(mxuSlot[{B.mxu, slotOf(in)}], b);
      if (accOf(in) >= 0)
        record(mxuAcc[{B.mxu, accOf(in)}], b);
    }
  }

  // A DMA's completion is known only once its dma.wait issues, so later
  // conflicting accesses wait for that dma.wait.
  AccessIndex every;
  for (int k = 0; k < n; k++)
    for (const Access &y : g.footprints[k].accesses)
      every.add(k, y);
  std::vector<int> nextWait(n, -1);
  std::map<int, int> upcoming;
  for (int k = n - 1; k >= 0; k--) {
    const OpInfo &op = *g.nodes[k].op;
    if (isTransfer(op)) {
      auto it = upcoming.find(op.channel);
      nextWait[k] = it == upcoming.end() ? -1 : it->second;
    } else if (op.opClass == OpClass::DmaWait) {
      upcoming[op.channel] = k;
    }
  }
  for (int d = 0; d < n; d++) {
    const OpInfo &op = *g.nodes[d].op;
    if (!isTransfer(op))
      continue;
    int wait = nextWait[d];
    cand.clear();
    auto add = take(n + d);
    for (const Access &x : g.footprints[d].accesses)
      if (x.atCompletion)
        every.visit(x, false, d, add);
    std::sort(cand.begin(), cand.end());
    for (int k : cand) {
      EdgeKind kind;
      if (k == wait ||
          !conflictsAtCompletion(g.footprints[d], g.footprints[k], kind))
        continue;
      if (wait >= 0 && wait < k)
        edges.add(wait, k, 1, kind,
                  std::string(edgeKindName(kind)) + " with " + op.name +
                      " (done once the wait issues)");
      else
        edges.add(d, k, 1, EdgeKind::Order,
                  op.name + " may still be in flight (no dma.wait in between)");
    }
  }

  // A wait for a transfer from an earlier block guards conflicting accesses
  // and channel reuse.
  std::map<int, int> firstTransfer;
  for (int d = n - 1; d >= 0; d--)
    if (isTransfer(*g.nodes[d].op))
      firstTransfer[g.nodes[d].op->channel] = d;
  for (int w = 0; w < n; w++) {
    const OpInfo &op = *g.nodes[w].op;
    if (op.opClass != OpClass::DmaWait)
      continue;
    auto first = firstTransfer.find(op.channel);
    if (first != firstTransfer.end() && first->second < w)
      continue;
    for (int k = w + 1; k < n; k++) {
      bool guarded = isTransfer(*g.nodes[k].op);
      if (incomingDma) {
        guarded = guarded && g.nodes[k].op->channel == op.channel;
        for (const Footprint &dma : (*incomingDma)[op.channel]) {
          EdgeKind kind;
          guarded |= conflictsAtCompletion(dma, g.footprints[k], kind);
        }
      } else {
        // The transfer latched its registers at launch, so only the VMEM it
        // moves at completion may conflict.
        for (const Access &a : g.footprints[k].accesses)
          if (a.res == Res::Vmem)
            guarded = true;
      }
      if (guarded)
        edges.add(w, k, 1, EdgeKind::Order,
                  op.name + " guards a transfer started in an earlier block");
    }
  }

  static const bool selfCheck = [] {
    const char *v = std::getenv("ATLAS_TIMING_GRAPH_SELFCHECK");
    return v && *v && std::string(v) != "0";
  }();
  if (selfCheck) {
    std::vector<Edge> reference = allPairsEdges(g, incomingDma);
    bool same = reference.size() == g.edges.size();
    for (size_t e = 0; same && e < reference.size(); e++) {
      const Edge &x = reference[e], &y = g.edges[e];
      same = x.from == y.from && x.to == y.to && x.distance == y.distance &&
             x.kind == y.kind && x.reason == y.reason;
    }
    if (!same) {
      fprintf(stderr,
              "atlas timing graph self-check: indexed edges differ from the "
              "all-pairs scan (%zu vs %zu edges, %d nodes)\n",
              g.edges.size(), reference.size(), n);
      abort();
    }
  }

  g.in.assign(n, {});
  g.out.assign(n, {});
  for (int e = 0; e < static_cast<int>(g.edges.size()); e++) {
    g.out[g.edges[e].from].push_back(e);
    g.in[g.edges[e].to].push_back(e);
  }
  return g;
}

std::vector<int> mlir::atlas::timing::criticalHeights(const DepGraph &g) {
  int n = static_cast<int>(g.nodes.size());
  std::vector<int> height(n, 0);
  for (int i = n - 1; i >= 0; i--) {
    height[i] = g.footprints[i].doneAge + 1;
    for (int e : g.out[i]) {
      const Edge &ed = g.edges[e];
      int d = ed.distance;
      // A dma.wait holds the frontend until the transfer completes.
      const Instr &to = g.nodes[ed.to];
      if (to.op->opClass == OpClass::DmaWait &&
          to.op->channel == g.nodes[i].op->channel)
        d = std::max(d, g.footprints[i].dmaCycles + 2);
      height[i] = std::max(height[i], d + height[ed.to]);
    }
  }
  return height;
}

static int unitKey(Unit u, int index) {
  return static_cast<int>(u) * 64 + index;
}

bool ReservationTable::unitFree(Unit u, int index, int from, int to) const {
  auto it = units_.find(unitKey(u, index));
  if (it == units_.end())
    return true;
  int cap = unitCapacity(u, index);
  for (auto c = it->second.lower_bound(from);
       c != it->second.end() && c->first <= to; ++c)
    if (c->second >= cap)
      return false;
  return true;
}

int ReservationTable::chooseIndex(const Hold &h, int cycle) const {
  if (unitFree(h.unit, h.index, cycle + h.from, cycle + h.to))
    return h.index;
  if (h.alt >= 0 && unitFree(h.unit, h.alt, cycle + h.from, cycle + h.to))
    return h.alt;
  return -1;
}

std::vector<ReservationTable::PortRequest>
ReservationTable::portRequests(const Instr &in, const Footprint &f,
                               int cycle) const {
  std::vector<PortRequest> out;
  for (const Access &a : f.accesses) {
    if (a.res != Res::MReg)
      continue;
    for (int i = 0; i < a.count; i++) {
      int element = a.first + i;
      int reg = element / 32, row = element % 32;
      bool shareable = !a.write && in.op->engine == Engine::Vpu;
      out.push_back({(reg % 32) * 2 + (a.write ? 1 : 0),
                     cycle + a.age + i * a.step, reg, row, shareable});
    }
  }
  return out;
}

std::string ReservationTable::conflict(const Instr &in, const Footprint &f,
                                       int cycle) const {
  for (const Hold &h : f.holds)
    if (chooseIndex(h, cycle) < 0)
      return std::string(unitName(h.unit)) + " " + std::to_string(h.index) +
             " busy";

  if (f.vpuLive > 0) {
    auto it = vpu_.find(cycle);
    if (it != vpu_.end()) {
      if (it->second.size() >= kVpuIssueSlots)
        return "both VPU slots busy";
      for (const OpInfo *other : it->second)
        if (!vpuCanOverlap(*other, *in.op))
          return "VPU busy with " + other->name;
    }
  }

  std::vector<PortRequest> requests = portRequests(in, f, cycle);
  for (size_t i = 0; i < requests.size(); i++) {
    const PortRequest &p = requests[i];
    int bank = p.key / 2;
    auto shares = [&](const PortUse &u) {
      return u.shareable && p.shareable && u.reg == p.reg && u.row == p.row;
    };
    auto same = ports_.find(p.key);
    if (same != ports_.end()) {
      auto u = same->second.find(p.cycle);
      if (u != same->second.end() && !shares(u->second))
        return "MREG bank " + std::to_string(bank) + " port busy (m" +
               std::to_string(p.reg) + ")";
    }
    auto other = ports_.find(p.key ^ 1);
    if (other != ports_.end()) {
      auto u = other->second.find(p.cycle);
      if (u != other->second.end() &&
          (u->second.reg < 0 || u->second.reg == p.reg) &&
          (u->second.row < 0 || u->second.row == p.row))
        return "same-row read/write on m" + std::to_string(p.reg);
    }
    for (size_t j = 0; j < i; j++) {
      const PortRequest &q = requests[j];
      if (q.cycle != p.cycle)
        continue;
      if (q.key == p.key &&
          !(q.shareable && p.shareable && q.reg == p.reg && q.row == p.row))
        return "instruction needs MREG bank " + std::to_string(bank) +
               " twice in one cycle";
      if ((q.key ^ 1) == p.key && q.reg == p.reg && q.row == p.row)
        return "instruction reads and writes the same MREG row in one cycle";
    }
  }
  return "";
}

void ReservationTable::reserve(const Instr &in, const Footprint &f,
                               int cycle) {
  for (const Hold &h : f.holds) {
    int index = chooseIndex(h, cycle);
    if (index < 0)
      index = h.index;
    int key = unitKey(h.unit, index);
    for (int c = cycle + h.from; c <= cycle + h.to; c++)
      units_[key][c]++;
    unitWindows_.push_back({key, cycle + h.from, cycle + h.to});
  }
  for (int age = 0; age < f.vpuLive; age++)
    vpu_[cycle + age].push_back(in.op);

  std::map<int, PortWindow> windows;
  for (const PortRequest &p : portRequests(in, f, cycle)) {
    ports_[p.key][p.cycle] = {p.reg, p.row, p.shareable};
    auto it = windows.find(p.key);
    if (it == windows.end()) {
      windows[p.key] = {p.key, p.cycle, p.cycle};
    } else {
      it->second.from = std::min(it->second.from, p.cycle);
      it->second.to = std::max(it->second.to, p.cycle);
    }
  }
  for (auto &[key, w] : windows)
    portWindows_.push_back(w);
}

void ReservationTable::extendForWait(int cycle) {
  for (UnitWindow &w : unitWindows_) {
    if (w.to < cycle || w.from <= cycle)
      continue;
    for (int c = cycle; c < w.from; c++)
      units_[w.key][c]++;
    w.from = cycle;
  }
  for (PortWindow &w : portWindows_) {
    if (w.to < cycle)
      continue;
    for (int c = cycle; c <= w.to; c++)
      ports_[w.key][c] = PortUse{};
    w.from = std::min(w.from, cycle);
  }
}
