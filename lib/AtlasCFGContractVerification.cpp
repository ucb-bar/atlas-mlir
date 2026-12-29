#include "Atlas/AtlasProofWork.h"
#include "Atlas/AtlasWorkBudget.h"
#include "Atlas/AtlasCFGContractVerification.h"
#include "Atlas/AtlasContractAttr.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasSpilling.h"
#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasTarget.h"
#include "Atlas/AtlasTileContractVerification.h"
#include "Atlas/AtlasVerificationContext.h"
#include "Atlas/AtlasVirtualAllocation.h"
#include "Atlas/AtlasVirtualVerification.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/SparseBitVector.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>
#include <array>
#include <deque>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::atlas;
namespace {
// A CFG value is one that takes a register.
bool tracked(Value v) { return registerKindOf(v).has_value() || isVirtualScalarImmediate(v); }
// A source operation that issues nothing of its own and so has no record.
bool issuesNothing(Operation &op) {
  return isa<VirtualStartOp, VirtualScaleConstantOp, VirtualSlotOp>(op) ||
         (isa<arith::ConstantOp>(op) && (isVirtualDMAImmediate(op.getResult(0)) ||
                                      isVirtualScalarImmediate(op.getResult(0))));
}
std::string typeName(Type t) { return t.isInteger(1) ? "i1" : t.isInteger(32) ? "i32" : isa<VirtualBF16Type>(t) ? "bf16" : "fp8"; }
struct ValueRecord {
  int32_t id, block, reg;
  std::string type, def, kind;
  std::vector<int32_t> operands;
  uint32_t constant = 0;
  int32_t predicate = -1;
};
struct BlockRecord {
  int32_t id, condition;
  std::vector<int32_t> args, live, operations, edges;
};
struct EdgeRecord { int32_t id, from, to; std::vector<int32_t> incoming; };

// Expression roots are checked SSA origins, not recursively expanded source
// expressions. Joining differing physical expressions loses information rather
// than choosing one path. This bounds the state even through helper cycles.
struct Expr;
using E = std::shared_ptr<const Expr>;
struct Expr { std::string key, kind; E a, b; uint32_t literal = 0; int32_t id = -1; };
E node(std::string kind, E a = {}, E b = {}, uint32_t literal = 0, int32_t id = -1) {
  auto e = std::make_shared<Expr>(); e->kind = kind; e->a = a; e->b = b; e->literal = literal; e->id = id;
  e->key = kind + ":" + std::to_string(literal) + ":" + std::to_string(id) + "(" + (a ? a->key : "?") + "," + (b ? b->key : "?") + ")";
  return e;
}
E origin(int id) { return node("origin", {}, {}, 0, id); }
E literal(uint32_t n) { return node("literal", {}, {}, n); }
bool same(E a, E b) { return (!a && !b) || (a && b && a->key == b->key); }
bool isLiteral(E e, uint32_t v) { return e && e->kind == "literal" && e->literal == v; }
E compare(std::string kind, E a, E b) {
  if (!a || !b) return {};
  if (kind == "eq" || kind == "ne") if (a->key > b->key) std::swap(a, b);
  return node(kind, a, b);
}
E invert(E e) {
  if (!e) return {};
  static const std::map<std::string, std::string> opposite = {{"eq","ne"},{"ne","eq"},{"slt","sge"},{"sge","slt"},{"ult","uge"},{"uge","ult"}};
  auto it = opposite.find(e->kind);
  return it == opposite.end() ? node("xor", e, literal(1)) : compare(it->second, e->a, e->b);
}
E binary(std::string kind, E a, E b) {
  if (!a || !b) return {};
  // Scalar addresses are wrapping i32 sums. Canonicalize their terms so a
  // cached base plus indexed offset has the same independently checked origin.
  if (kind == "add") {
    std::vector<E> terms, pending{a, b};
    uint32_t constant = 0;
    while (!pending.empty()) {
      E term = pending.back(); pending.pop_back();
      if (term->kind == "add") { pending.push_back(term->a); pending.push_back(term->b); }
      else if (term->kind == "literal") constant += term->literal;
      else terms.push_back(term);
    }
    if (constant || terms.empty()) terms.push_back(literal(constant));
    std::sort(terms.begin(), terms.end(), [](E x, E y) { return x->key < y->key; });
    E sum = terms.front();
    for (unsigned i = 1; i < terms.size(); ++i) sum = node("add", sum, terms[i]);
    return sum;
  }
  if (kind == "add" && isLiteral(b, 0)) return a;
  if (kind == "add" && isLiteral(a, 0)) return b;
  if (kind == "xor" && isLiteral(b, 1)) return invert(a);
  if (kind == "xor" && isLiteral(a, 1)) return invert(b);
  if (kind == "ult" && isLiteral(b, 1) && a->kind == "xor") return compare("eq", a->a, a->b);
  if (kind == "ult" && isLiteral(a, 0) && b->kind == "xor") return compare("ne", b->a, b->b);
  if (a->kind == "literal" && b->kind == "literal") {
    uint32_t x = a->literal, y = b->literal;
    if (kind == "add") return literal(x + y);
    if (kind == "sub") return literal(x - y);
    if (kind == "or") return literal(x | y);
    if (kind == "sll") return literal(x << (y & 31));
    if (kind == "srl") return literal(x >> (y & 31));
    if (kind == "xor") return literal(x ^ y);
    if (kind == "and") return literal(x & y);
    if (kind == "slt") return literal(int32_t(x) < int32_t(y));
    if (kind == "ult") return literal(x < y);
  }
  if (kind == "add" || kind == "xor" || kind == "and" || kind == "or") if (a->key > b->key) std::swap(a, b);
  return node(kind, a, b);
}
E sourceCompare(int p, E a, E b) {
  switch (arith::CmpIPredicate(p)) {
  case arith::CmpIPredicate::eq: return compare("eq", a, b);
  case arith::CmpIPredicate::ne: return compare("ne", a, b);
  case arith::CmpIPredicate::slt: return compare("slt", a, b);
  case arith::CmpIPredicate::sgt: return compare("slt", b, a);
  case arith::CmpIPredicate::sle: return compare("sge", b, a);
  case arith::CmpIPredicate::sge: return compare("sge", a, b);
  case arith::CmpIPredicate::ult: return compare("ult", a, b);
  case arith::CmpIPredicate::ugt: return compare("ult", b, a);
  case arith::CmpIPredicate::ule: return compare("uge", b, a);
  case arith::CmpIPredicate::uge: return compare("uge", a, b);
  }
  return {};
}
struct SlotAccess {
  int32_t command, source;
  uint64_t first, end;
  bool write;
};
// Reconstruct the literal expression independently from captured source
// definitions. No lowering choice or generated immediate is trusted here.
struct CapturedImmediate { unsigned operand; E expression; };
std::optional<CapturedImmediate> capturedImmediate(const ValueRecord &v,
                                                const std::vector<ValueRecord> &values) {
  if (v.operands.size() != 2) return std::nullopt;
  bool comparison = v.def == "arith.cmpi";
  bool shift = v.def == "arith.shli" || v.def == "arith.shrui";
  std::string kind = v.def == "arith.addi" ? "add" : v.def == "arith.andi" ? "and" :
      v.def == "arith.ori" ? "or" : v.def == "arith.xori" ? "xor" :
      v.def == "arith.shli" ? "sll" : v.def == "arith.shrui" ? "srl" : "";
  if (!comparison && kind.empty()) return std::nullopt;
  if (values[v.operands[0]].type != "i32" &&
      kind != "and" && kind != "or" && kind != "xor") return std::nullopt;
  for (unsigned index : {1u, 0u}) {
    if (index == 0 && shift) continue;
    const auto &constant = values[v.operands[index]];
    if (constant.def != "arith.constant") continue;
    int64_t threshold = int32_t(constant.constant);
    std::string operation = kind, finish;
    if (comparison) {
      int predicate = v.predicate;
      // CmpIPredicate encodes eq,ne,slt,sle,sgt,sge,ult,ule,ugt,uge.
      static constexpr int swapped[] = {0,1,4,5,2,3,8,9,6,7};
      if (index == 0) predicate = swapped[predicate];
      if (predicate < 2) { operation = "xor"; finish = predicate == 0 ? "eq" : "ne"; }
      else if (predicate < 6) {
        operation = "slt";
        if (predicate == 3 || predicate == 4) ++threshold;
        if (predicate == 4 || predicate == 5) finish = "invert";
      } else {
        operation = "ult";
        if (predicate == 7 || predicate == 8) {
          if (constant.constant == UINT32_MAX) continue;
          threshold = int32_t(constant.constant + 1);
        }
        if (predicate == 8 || predicate == 9) finish = "invert";
      }
    }
    if (shift ? constant.constant > 31 : threshold < -2048 || threshold > 2047) continue;
    E expression = binary(operation, origin(v.operands[1-index]), literal(uint32_t(threshold)));
    if (finish == "invert") expression = invert(expression);
    else if (finish == "eq") expression = binary("ult", expression, literal(1));
    else if (finish == "ne") expression = binary("ult", literal(0), expression);
    return CapturedImmediate{index, expression};
  }
  return std::nullopt;
}
struct State {
  std::array<E, 32> x{};
  std::array<int32_t, kAtlasTensorRegisters> tensor;
  llvm::SparseBitVector<> done;
  // Possible issued accesses; overlapping writes preserve source order.
  std::vector<SlotAccess> slotOrder;
  int32_t chosen = -1;
  State() { x[0] = literal(0); tensor.fill(-1); }
};
bool merge(State &to, const State &from) {
  bool change = false;
  for (unsigned i = 1; i < 32; ++i) if (to.x[i] && !same(to.x[i], from.x[i])) { to.x[i].reset(); change = true; }
  for (unsigned i = 0; i < kAtlasTensorRegisters; ++i) if (to.tensor[i] != -1 && to.tensor[i] != from.tensor[i]) { to.tensor[i] = -1; change = true; }
  for (const auto &access : from.slotOrder)
    if (llvm::none_of(to.slotOrder, [&](const SlotAccess &old) { return old.command == access.command; })) {
      to.slotOrder.push_back(access); change = true;
    }
  auto common = to.done;
  common &= from.done;
  if (common != to.done) { to.done = std::move(common); change = true; }
  if (to.chosen != from.chosen && to.chosen != -2) { to.chosen = -2; change = true; }
  return change;
}
}

FailureOr<DictionaryAttr> mlir::atlas::buildAtlasCFGContract(
    func::FuncOp function, ArrayRef<VirtualRegisterAssignment> registers,
    ArrayRef<VirtualDMAAssignment> dmaAssignments) {
  AtlasWorkBudget budget(function, "cfg-contract-liveness");
  Builder b(function.getContext());
  auto reusedPrefills = findAtlasReusedDMAPrefills(function, dmaAssignments);
  DenseMap<Value, int32_t> ids, regs;
  DenseMap<Block *, int32_t> blocks;
  DenseMap<Operation *, int32_t> operations;
  int32_t nextValue = 0, nextBlock = 0, nextOperation = 0;
  bool memoryControls = function->hasAttr("atlas.memory_controls");
  int32_t nextTile = function.getNumArguments() ? kMailboxPreludeCommands + (memoryControls ? 0 : function.getNumArguments()) : 0, nextMXU = 0;
  for (auto r : registers) {
    if (!r.value || !tracked(r.value) || regs.count(r.value)) return function.emitOpError("CFG contract invalid placement claim");
    regs[r.value] = r.reg;
  }
  for (Block &block : function.getBody()) {
    blocks[&block] = nextBlock++;
    for (Value arg : block.getArguments()) if (tracked(arg)) ids[arg] = nextValue++;
    for (Operation &op : block) {
      operations[&op] = nextOperation++;
      for (Value v : op.getResults()) if (tracked(v)) ids[v] = nextValue++;
    }
  }
  if (regs.size() != ids.size()) return function.emitOpError("CFG contract requires every source scalar and tensor placement");
  auto i = [&](int32_t n) { return b.getI32IntegerAttr(n); };
  auto dictionary = [&](SmallVector<NamedAttribute> fields) { return b.getDictionaryAttr(fields); };
  auto field = [&](StringRef name, Attribute value) { return b.getNamedAttr(name, value); };
  SmallVector<Attribute> values, blockRecords, edgeRecords, operationRecords;
  std::vector<std::set<int32_t>> uses(nextBlock), defs(nextBlock), live(nextBlock);
  std::vector<BlockRecord> summaries(nextBlock);
  std::vector<EdgeRecord> edges;
  auto valueRecord = [&](Value value) -> LogicalResult {
    if (!regs.count(value)) return function.emitOpError("CFG contract missing source placement");
    std::string type = typeName(value.getType());
    unsigned reg = regs.lookup(value), width = type == "bf16" ? 2 : 1;
    bool scalar = value.getType().isInteger(1) || value.getType().isInteger(32);
    if ((scalar && ((reg == 0 && !isVirtualScalarImmediate(value)) || reg >= 32)) || (!scalar && (reg + width > kAtlasTensorRegisters || (width == 2 && reg % 2)))) return function.emitOpError("CFG contract invalid register geometry");
    Operation *op = value.getDefiningOp();
    SmallVector<int32_t> operands;
    if (op) for (Value v : op->getOperands()) if (tracked(v)) operands.push_back(ids.lookup(v));
    SmallVector<NamedAttribute> f = {field("id",i(ids.lookup(value))), field("block",i(blocks.lookup(value.getParentBlock()))), field("reg",i(reg)), field("type",b.getStringAttr(type)), field("def",b.getStringAttr(op ? op->getName().getStringRef() : "argument")), field("operands",b.getDenseI32ArrayAttr(operands))};
    if (auto c = dyn_cast_or_null<arith::ConstantOp>(op)) f.push_back(field("constant",i(uint32_t(cast<IntegerAttr>(c.getValue()).getValue().getZExtValue()))));
    if (auto control = dyn_cast_or_null<VirtualControlOp>(op)) f.push_back(field("constant", control.getIndexAttr()));
    if (auto splat = dyn_cast_or_null<VirtualVPUSplatOp>(op))
      f.push_back(field("constant", i(splat.getBits())));
    if (auto cmp = dyn_cast_or_null<arith::CmpIOp>(op)) f.push_back(field("predicate",i(int32_t(cmp.getPredicate()))));
    if (op) if (auto kind = op->getAttrOfType<StringAttr>("kind")) f.push_back(field("kind",kind));
    values.push_back(dictionary(f));
    return success();
  };
  for (Block &block : function.getBody()) {
    int32_t id = blocks.lookup(&block);
    BlockRecord &r = summaries[id]; r.id = id; r.condition = -1;
    for (Value arg : block.getArguments()) if (tracked(arg)) { if (failed(valueRecord(arg))) return failure(); r.args.push_back(ids.lookup(arg)); defs[id].insert(ids.lookup(arg)); }
    for (Operation &op : block) {
      for (Value v : op.getOperands()) if (tracked(v) && !defs[id].count(ids.lookup(v))) uses[id].insert(ids.lookup(v));
      for (Value v : op.getResults()) if (tracked(v)) { if (failed(valueRecord(v))) return failure(); defs[id].insert(ids.lookup(v)); }
      if (!op.hasTrait<OpTrait::IsTerminator>() && !issuesNothing(op)) {
        r.operations.push_back(operations.lookup(&op));
        SmallVector<int32_t> operands, results;
        for (Value v : op.getOperands()) if (tracked(v)) operands.push_back(ids.lookup(v));
        for (Value v : op.getResults()) if (tracked(v)) results.push_back(ids.lookup(v));
        // Source format and lifecycle determine command expansion counts;
        // neither planned instructions nor issued tags supply these facts.
        unsigned tileCount = atlasTileExpansion(&op).commands;
        if (reusedPrefills.contains(&op))
          tileCount -= isa<VirtualDMALoadBF16Op>(op) ? 2 : 1;
        unsigned mxuCount = isa<VirtualMXUMatmulOp>(op) ? 3 :
            isa<VirtualMXULoadWeightOp,VirtualMXULoadAccFP8Op,VirtualMXULoadAccBF16Op,
                VirtualMXUResetOp,VirtualMXUAccumulateOp,VirtualMXUReadoutBF16Op,
                VirtualMXUReadoutFP8Op>(op) ? 1 : 0;
        SmallVector<int32_t> tileCommands, mxuCommands;
        for (unsigned n = 0; n < tileCount; ++n) tileCommands.push_back(nextTile++);
        for (unsigned n = 0; n < mxuCount; ++n) mxuCommands.push_back(nextMXU++);
        SmallVector<NamedAttribute> record{field("id",i(operations.lookup(&op))),field("block",i(id)),field("name",b.getStringAttr(op.getName().getStringRef())),field("operands",b.getDenseI32ArrayAttr(operands)),field("results",b.getDenseI32ArrayAttr(results)),field("tile_commands",b.getDenseI32ArrayAttr(tileCommands)),field("mxu_commands",b.getDenseI32ArrayAttr(mxuCommands))};
        if (auto roundtrip = dyn_cast<VirtualPackRoundTripBF16Op>(op))
          record.push_back(field("scale_code", roundtrip.getScaleCodeAttr()));
        if (auto pack = dyn_cast<VirtualStaticRawPackFP8Op>(op))
          record.push_back(field("scale_code", pack.getScaleCodeAttr()));
        if (auto store = dyn_cast<VirtualDMAStoreBF16SliceOp>(op))
          record.push_back(field("tile_byte_offset", store.getTileByteOffsetAttr()));
        auto direct = dyn_cast<VirtualDMALoadSlotOp>(op);
        if (direct || isAtlasSlotAccess(&op)) {
          auto slot = (direct ? direct.getSlot() : atlasAccessedSlot(&op)).getDefiningOp<VirtualSlotOp>();
          record.push_back(field("slot_word", slot.getSlotWordAttr()));
          record.push_back(field("slot_words", slot.getWordsAttr()));
          record.push_back(field("slot_kind", slot.getKindAttr()));
          if (isa<VirtualSlotLoadOp, VirtualSlotStoreOp>(op)) {
            record.push_back(field("kind", op.getAttr("kind")));
            record.push_back(field("byte_offset", op.getAttr("byte_offset")));
          }
          if (auto copy = dyn_cast<VirtualSlotCopyOp>(op))
            record.push_back(field("destination_word", copy.getDst().getDefiningOp<VirtualSlotOp>().getSlotWordAttr()));
        }
        operationRecords.push_back(dictionary(record));
      }
    }
    auto edge = [&](Block *dest, ValueRange operands) {
      EdgeRecord e{int32_t(edges.size()), id, blocks.lookup(dest), {}};
      for (Value v : operands) if (tracked(v)) e.incoming.push_back(ids.lookup(v));
      r.edges.push_back(e.id); edges.push_back(e);
    };
    if (auto br = dyn_cast<cf::BranchOp>(block.getTerminator())) edge(br.getDest(), br.getDestOperands());
    else if (auto br = dyn_cast<cf::CondBranchOp>(block.getTerminator())) { r.condition = ids.lookup(br.getCondition()); edge(br.getTrueDest(), br.getTrueDestOperands()); edge(br.getFalseDest(), br.getFalseDestOperands()); }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (int32_t id = nextBlock - 1; id >= 0; --id) {
      if (failed(budget.charge())) return failure();
      auto incoming = uses[id];
      for (int32_t edge : summaries[id].edges) {
        auto &e = edges[edge];
        if (failed(budget.charge(live[e.to].size() + e.incoming.size()))) return failure();
        for (int32_t v : live[e.to]) if (!defs[id].count(v)) incoming.insert(v);
        for (int32_t v : e.incoming) if (!defs[id].count(v)) incoming.insert(v);
      }
      if (incoming != live[id]) { live[id] = std::move(incoming); changed = true; }
    }
  }
  for (auto &r : summaries) {
    SmallVector<int32_t> l(live[r.id].begin(), live[r.id].end());
    blockRecords.push_back(dictionary({field("id",i(r.id)), field("condition",i(r.condition)), field("args",b.getDenseI32ArrayAttr(r.args)), field("live_in",b.getDenseI32ArrayAttr(l)), field("operations",b.getDenseI32ArrayAttr(r.operations)), field("edges",b.getDenseI32ArrayAttr(r.edges))}));
  }
  for (auto &e : edges) edgeRecords.push_back(dictionary({field("id",i(e.id)),field("from",i(e.from)),field("to",i(e.to)),field("incoming",b.getDenseI32ArrayAttr(e.incoming))}));
  SmallVector<NamedAttribute> records{field("values",b.getArrayAttr(values)),field("blocks",b.getArrayAttr(blockRecords)),field("edges",b.getArrayAttr(edgeRecords)),field("operations",b.getArrayAttr(operationRecords))};
  if (memoryControls) records.push_back(field("control_count", i(function.getNumArguments())));
  if (auto bytes = function->getAttr("atlas.output_dram_bytes"))
    records.push_back(field("output_buffer", b.getDictionaryAttr({
        field("base", function->getAttr("atlas.output_dram_base")), field("bytes", bytes)})));
  return dictionary(records);
}

LogicalResult mlir::atlas::verifyAtlasGeneratedCFGContract(
    const AtlasVerificationContext &ctx) {
  atlasProofInvocation(AtlasProofKind::CFG);
  ModuleOp module = ctx.module;
  AtlasWorkBudget budget(module, "cfg-contract-verification");
  if (failed(requireAtlasGeneratedArtifact(module)))
    return failure();
  auto contract = dyn_cast<DictionaryAttr>(module->getAttr(kAtlasCFGContract));
  auto bad = [&]() { return module.emitOpError("CFG contract malformed source records"); };
  if (!contract) return bad();
  auto controlCount = contractI32(contract, "control_count");
  unsigned fields = 4 + unsigned(bool(controlCount)) + unsigned(bool(contract.get("output_buffer")));
  if (contract.size() != fields || (controlCount && (*controlCount < 1 || *controlCount > 256))) return bad();
  auto vr = contract.getAs<ArrayAttr>("values"), br = contract.getAs<ArrayAttr>("blocks"), er = contract.getAs<ArrayAttr>("edges");
  auto opRecords = contract.getAs<ArrayAttr>("operations");
  if (!vr || !br || !er || !opRecords || br.empty()) return bad();
  std::map<int32_t, DictionaryAttr> sourceOperations;
  std::vector<ValueRecord> values;
  std::vector<BlockRecord> blocks;
  std::vector<EdgeRecord> edges;
  for (Attribute raw : vr) {
    atlasProofRecord(AtlasProofKind::CFG);
    auto d = dyn_cast<DictionaryAttr>(raw); if (!d) return bad();
    auto id = contractI32(d,"id"), block = contractI32(d,"block"), reg = contractI32(d,"reg");
    std::string type = contractString(d,"type").str(), def = contractString(d,"def").str();
    if (!id || *id != int32_t(values.size()) || !block || *block < 0 || *block >= int32_t(br.size()) || !reg || def.empty() || !d.getAs<DenseI32ArrayAttr>("operands")) return bad();
    if ((type == "i1" || type == "i32") ? (*reg < 0 || *reg >= 32 || (*reg == 0 && def != "arith.constant")) : (type != "bf16" && type != "fp8") || *reg < 0 || *reg + (type == "bf16" ? 2 : 1) > kAtlasTensorRegisters || (type == "bf16" && *reg % 2)) return bad();
    ValueRecord r{*id,*block,*reg,type,def,contractString(d,"kind").str(),contractI32Array(d,"operands")};
    if (def == "arith.constant" || def == "atlas.virtual_vpu_splat" || def == "atlas.virtual_control") {
      auto n = contractI32(d, "constant");
      if (!n || !r.operands.empty())
        return bad();
      if (def == "arith.constant" && type == "i1" && *n != 0 && *n != 1) return bad();
      r.constant = uint32_t(*n);
      if (def == "atlas.virtual_control" && (!controlCount || *n < 0 || *n >= *controlCount)) return bad();
    }
    if (def == "arith.cmpi") { auto p = contractI32(d,"predicate"); if (!p || *p < 0 || *p > 9 || r.operands.size() != 2) return bad(); r.predicate = *p; }
    if ((def == "arith.addi" || def == "arith.subi" || def == "arith.andi" ||
         def == "arith.ori" || def == "arith.xori" || def == "arith.shli" ||
         def == "arith.shrui") && r.operands.size() != 2) return bad();
    if (def == "arith.extui" && r.operands.size() != 1) return bad();
    values.push_back(r);
  }
  for (auto &v : values) for (int32_t operand : v.operands) if (operand < 0 || operand >= int32_t(values.size())) return bad();
  std::set<int32_t> expectedOperations;
  for (Attribute raw : br) {
    atlasProofRecord(AtlasProofKind::CFG);
    auto d = dyn_cast<DictionaryAttr>(raw); if (!d || d.size() != 6) return bad();
    auto id = contractI32(d,"id"), condition = contractI32(d,"condition");
    for (StringRef name : {"args","live_in","operations","edges"}) if (!d.getAs<DenseI32ArrayAttr>(name)) return bad();
    if (!id || *id != int32_t(blocks.size()) || !condition || *condition < -1 || *condition >= int32_t(values.size())) return bad();
    BlockRecord r{*id,*condition,contractI32Array(d,"args"),contractI32Array(d,"live_in"),contractI32Array(d,"operations"),contractI32Array(d,"edges")};
    if (r.edges.size() > 2 || ((*condition >= 0) != (r.edges.size() == 2))) return bad();
    for (int32_t v : r.args) if (v < 0 || v >= int32_t(values.size()) || values[v].block != *id || values[v].def != "argument") return bad();
    for (int32_t v : r.live) if (v < 0 || v >= int32_t(values.size())) return bad();
    for (int32_t op : r.operations) if (op < 0 || !expectedOperations.insert(op).second) return bad();
    if (*condition >= 0 && values[*condition].type != "i1") return bad();
    blocks.push_back(r);
  }
  for (Attribute raw : er) {
    atlasProofRecord(AtlasProofKind::CFG);
    auto d = dyn_cast<DictionaryAttr>(raw); if (!d || d.size() != 4) return bad();
    auto id = contractI32(d,"id"), from = contractI32(d,"from"), to = contractI32(d,"to");
    if (!id || *id != int32_t(edges.size()) || !from || *from < 0 || *from >= int32_t(blocks.size()) || !to || *to < 0 || *to >= int32_t(blocks.size()) || !d.getAs<DenseI32ArrayAttr>("incoming")) return bad();
    EdgeRecord e{*id,*from,*to,contractI32Array(d,"incoming")};
    if (e.incoming.size() != blocks[e.to].args.size()) return bad();
    for (size_t n = 0; n < e.incoming.size(); ++n) if (e.incoming[n] < 0 || e.incoming[n] >= int32_t(values.size()) || values[e.incoming[n]].type != values[blocks[e.to].args[n]].type) return bad();
    edges.push_back(e);
  }
  std::set<int32_t> ownedEdges;
  for (auto &b : blocks) for (int32_t e : b.edges) if (e < 0 || e >= int32_t(edges.size()) || edges[e].from != b.id || !ownedEdges.insert(e).second) return bad();
  if (ownedEdges.size() != edges.size()) return bad();
  for (Attribute raw : opRecords) {
    atlasProofRecord(AtlasProofKind::CFG);
    auto d = dyn_cast<DictionaryAttr>(raw); if (!d) return bad();
    StringRef sourceName = contractString(d,"name");
    unsigned fields = sourceName == "atlas.virtual_pack_roundtrip_bf16" ||
                              sourceName == "atlas.virtual_static_raw_pack_fp8" ||
                              sourceName == "atlas.virtual_dma_store_bf16_slice" ? 8 :
        sourceName == "atlas.virtual_slot_copy" ? 11 :
        sourceName == "atlas.virtual_slot_load" || sourceName == "atlas.virtual_slot_store" ? 12 :
        sourceName == "atlas.virtual_save" || sourceName == "atlas.virtual_restore" ||
                              sourceName == "atlas.virtual_dma_load_slot" ? 10 : 7;
    if (d.size() != fields) return bad();
    auto id = contractI32(d,"id"), owner = contractI32(d,"block");
    if (!id || !expectedOperations.count(*id) || !owner || *owner < 0 || *owner >= int32_t(blocks.size()) || contractString(d,"name").empty() || !d.getAs<DenseI32ArrayAttr>("operands") || !d.getAs<DenseI32ArrayAttr>("results") || !d.getAs<DenseI32ArrayAttr>("tile_commands") || !d.getAs<DenseI32ArrayAttr>("mxu_commands") || !sourceOperations.emplace(*id,d).second) return bad();
    for (StringRef key : {"operands","results"})
      for (int32_t v : contractI32Array(d,key)) if (v < 0 || v >= int32_t(values.size())) return bad();
  }
  if (sourceOperations.size() != expectedOperations.size()) return bad();
  std::set<int32_t> inlineUses;
  for (auto [id, record] : sourceOperations) {
    auto operands = contractI32Array(record,"operands"), results = contractI32Array(record,"results");
    for (unsigned index = 0; index < operands.size(); ++index) {
      if (values[operands[index]].reg != 0 || values[operands[index]].def != "arith.constant") continue;
      if (results.size() != 1) return bad();
      const auto &result = values[results[0]];
      auto immediate = capturedImmediate(result,values);
      if (!immediate || immediate->operand != index || result.operands != operands ||
          contractString(record,"name") != result.def) return bad();
      inlineUses.insert(operands[index]);
    }
    for (int32_t result : results)
      if (values[result].reg == 0 && values[result].def == "arith.constant") return bad();
  }
  for (const auto &edge : edges) for (int32_t id : edge.incoming)
    if (values[id].reg == 0 && values[id].def == "arith.constant") return bad();
  for (const auto &block : blocks)
    if (block.condition >= 0 && values[block.condition].reg == 0) return bad();
  for (const auto &value : values)
    if (value.reg == 0 && value.def == "arith.constant" && !inlineUses.count(value.id)) return bad();
  assert(ctx.stream && "a CFG-contract stream is decoded");
  const std::optional<AtlasStream> &stream = ctx.stream;
  auto &ops = stream->ops;
  if (ops.empty())
    return module.emitOpError("CFG contract requires a nonempty issued instruction stream");
  std::vector<size_t> starts(blocks.size(), ops.size()), edgeStarts(edges.size(), ops.size());
  std::set<int32_t> seenOperations, seenResults, seenBranches, seenEdges;
  for (size_t pc = 0; pc < ops.size(); ++pc) {
    atlasProofRecord(AtlasProofKind::CFG);
    Operation *op = ops[pc];
    for (StringRef name : {kAtlasTagCFGBlock,kAtlasTagCFGEdge,kAtlasTagCFGBranch,kAtlasTagCFGSource,kAtlasTagCFGOperation,kAtlasTagScalarResult,kAtlasTagTensorResult,kAtlasTagScalarArgument}) if (op->hasAttr(name) && !contractTag(op,name)) return op->emitOpError("CFG contract tags require nonnegative i32 identities");
    auto owner = contractTag(op,kAtlasTagCFGBlock);
    if (!owner) { if (!isa<DelayOp>(op) && !isNop(op)) return op->emitOpError("CFG contract instruction lacks source block ownership"); continue; }
    if (*owner >= int32_t(blocks.size())) return bad();
    starts[*owner] = std::min(starts[*owner],pc);
    if (auto e = contractTag(op,kAtlasTagCFGEdge)) { if (*e >= int32_t(edges.size()) || edges[*e].from != *owner) return bad(); edgeStarts[*e] = std::min(edgeStarts[*e],pc); if (isa<JumpOp>(op) && !seenEdges.insert(*e).second) return op->emitOpError("CFG contract repeated edge redirect"); }
    if (auto id = contractTag(op,kAtlasTagCFGSource))
      if (!sourceOperations.count(*id) || contractI32(sourceOperations[*id],"block") != *owner) return bad();
    if (auto id = contractTag(op,kAtlasTagCFGOperation)) if (contractTag(op,kAtlasTagCFGSource) != id || !expectedOperations.count(*id) || !seenOperations.insert(*id).second || std::find(blocks[*owner].operations.begin(),blocks[*owner].operations.end(),*id) == blocks[*owner].operations.end()) return op->emitOpError("CFG contract invalid or duplicate source operation identity");
    for (StringRef name : {kAtlasTagScalarResult,kAtlasTagTensorResult}) if (auto id = contractTag(op,name)) {
      if (*id >= int32_t(values.size()) ||
          (values[*id].reg == 0 && values[*id].def == "arith.constant") || values[*id].block != *owner ||
          !seenResults.insert(*id).second ||
          ((name == kAtlasTagScalarResult) != (values[*id].type == "i1" || values[*id].type == "i32")))
        return op->emitOpError("CFG contract invalid or duplicate source result identity");
      auto &v = values[*id];
      auto source = contractTag(op,kAtlasTagCFGSource);
      if (v.def == "argument") {
        if (v.block != 0 || name != kAtlasTagScalarResult || source)
          return op->emitOpError("CFG contract invalid argument result site");
      } else {
        if (!source || !sourceOperations.count(*source))
          return op->emitOpError("CFG contract result lacks its source producer");
        auto results = contractI32Array(sourceOperations[*source],"results");
        if (std::find(results.begin(),results.end(),*id) == results.end())
          return op->emitOpError("CFG contract result belongs to another source producer");
      }
      int32_t destination = -1;
      if (name == kAtlasTagScalarResult) {
        if (auto a = dyn_cast<ALURegOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<ALUImmOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<UpperOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<ScalarLoadOp>(op); a && (a.getKind() == "lw" || a.getKind() == "lhu" || a.getKind() == "lbu")) destination = a.getDst();
      } else {
        if (auto a = dyn_cast<VPUUnaryOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<VPUBinaryOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<VPUReduceOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<VLIOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<XLUTransposeOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<MXUPopOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<VPUPackOp>(op)) destination = a.getDst();
        else if (auto a = dyn_cast<VLoadOp>(op)) destination = int32_t(a.getDst()) - (v.type == "bf16" ? 1 : 0);
      }
      if (destination != v.reg)
        return op->emitOpError("CFG contract result tag does not identify its physical producer destination");
    }
    for (auto binding : {std::pair<StringRef,StringRef>{kAtlasTagTileCommand,"tile_commands"}, {kAtlasTagMXUCommand,"mxu_commands"}}) {
      if (auto command = contractTag(op,binding.first)) {
        auto source = contractTag(op,kAtlasTagCFGSource);
        if (source) {
          auto commands = contractI32Array(sourceOperations[*source],binding.second);
          if (std::find(commands.begin(),commands.end(),*command) == commands.end())
            return op->emitOpError("CFG contract issued command belongs to another source operation");
        } else if (binding.first != kAtlasTagTileCommand || *owner != 0 ||
                   (blocks[0].args.empty() && !controlCount) ||
                   *command >= int32_t(kMailboxPreludeCommands + blocks[0].args.size())) {
          return op->emitOpError("CFG contract issued command lacks its source operation");
        }
      }
    }
    if (auto id = contractTag(op,kAtlasTagCFGBranch)) if (!isa<BranchOp>(op) || *id != *owner || blocks[*id].condition < 0 || !seenBranches.insert(*id).second) return op->emitOpError("CFG contract invalid source branch identity");
    if (Attribute h = op->getAttr(kAtlasTagCFGHelper)) {
      auto name = dyn_cast<StringAttr>(h);
      if (!name || name.getValue() != "pack")
        return op->emitOpError("CFG contract unsupported helper scope");
      auto source = contractTag(op,kAtlasTagCFGSource);
      if (source) {
        if (!sourceOperations.count(*source) ||
            contractString(sourceOperations[*source],"name") != "atlas.virtual_pack_fp8")
          return op->emitOpError("CFG contract PACK helper requires an actual source PACK operation");
      } else if (!isa<DelayOp>(op) && !isNop(op)) {
        return op->emitOpError("CFG contract PACK helper instruction lacks its source PACK ownership");
      }
    }
  }
  if (starts[0] != 0 || contractTag(ops[0],kAtlasTagCFGBlock) != 0)
    return module.emitOpError("CFG contract emitted entry must be source block zero");
  if (seenOperations != expectedOperations || seenEdges.size() != edges.size()) return module.emitOpError("CFG contract requires exactly one issued operation and edge site for every source record");
  for (auto &b : blocks) if (starts[b.id] == ops.size() || (b.condition >= 0 && !seenBranches.count(b.id))) return module.emitOpError("CFG contract missing source block or branch site");
  for (auto &v : values) if (!(v.reg == 0 && v.def == "arith.constant") && (v.def != "argument" || v.block == 0) && !seenResults.count(v.id)) return module.emitOpError("CFG contract missing source result site");
  // These register-only helpers have no buffer-contract record. Verify their exact expansion here, independently of
  // instruction tags claiming a result; the buffer contract checks conversion-time scale values in its ERF walk.
  for (auto [id, record] : sourceOperations) {
    atlasProofRecord(AtlasProofKind::CFG);
    StringRef name = contractString(record,"name");
    bool raw = name == "atlas.virtual_static_raw_pack_fp8";
    if (!raw && name != "atlas.virtual_pack_roundtrip_bf16") continue;
    auto operands = contractI32Array(record,"operands"), results = contractI32Array(record,"results");
    auto scale = contractI32(record,"scale_code");
    if (!scale || *scale < 0 || *scale > 255 || operands.size() != 1 || results.size() != 1
        || values[operands[0]].type != "bf16" || values[results[0]].type != (raw ? "fp8" : "bf16")
        || values[results[0]].def != name || values[results[0]].operands != operands
        || !contractI32Array(record,"tile_commands").empty() || !contractI32Array(record,"mxu_commands").empty())
        return bad();
    SmallVector<Operation *> issued;
    for (Operation *op : ops) {
      atlasProofRecord(AtlasProofKind::CFG);
      if (contractTag(op,kAtlasTagCFGSource) == id && !isa<DelayOp>(op)
          && !isNop(op)) issued.push_back(op);
    }
    if (raw) {
      auto load = issued.size() == 2 ? dyn_cast<ScalarLoadOp>(issued[0]) : ScalarLoadOp{};
      auto pack = load ? dyn_cast<VPUPackOp>(issued[1]) : VPUPackOp{};
      unsigned scaleReg = VirtualAllocationPlan().fixed().scaleReg;
      if (!pack || load.getKind() != "seli" || load.getDst() != scaleReg || load.getBase() != 0
          || load.getOffset() != *scale || pack.getDirection() != "bf16_to_fp8" || pack.getScaleReg() != scaleReg
          || pack.getSrc() != unsigned(values[operands[0]].reg) || pack.getDst() != unsigned(values[results[0]].reg)
          || contractTag(pack,kAtlasTagTensorResult) != results[0] || contractTag(pack,kAtlasTagCFGOperation) != id)
        return module.emitOpError("CFG contract static raw PACK fields differ from source conversion");
      continue;
    }
    if (issued.size() != 4)
      return module.emitOpError("CFG contract PACK roundtrip requires two scale loads and two conversions");
    auto firstScale = dyn_cast<ScalarLoadOp>(issued[0]), unitScale = dyn_cast<ScalarLoadOp>(issued[2]);
    auto pack = dyn_cast<VPUPackOp>(issued[1]), unpack = dyn_cast<VPUPackOp>(issued[3]);
    auto fixed = VirtualAllocationPlan().fixed();
    if (!firstScale || !unitScale || !pack || !unpack || firstScale.getKind() != "seli"
        || firstScale.getDst() != fixed.scaleReg || firstScale.getBase() != 0 || firstScale.getOffset() != *scale
        || unitScale.getKind() != "seli" || unitScale.getDst() != fixed.scaleReg || unitScale.getBase() != 0
        || unitScale.getOffset() != 127 || pack.getDirection() != "bf16_to_fp8" || pack.getScaleReg() != fixed.scaleReg
        || pack.getSrc() != unsigned(values[operands[0]].reg) || pack.getDst() != fixed.tensorTemporary
        || unpack.getDirection() != "fp8_to_bf16" || unpack.getScaleReg() != fixed.scaleReg || unpack.getSrc() !=
        fixed.tensorTemporary || unpack.getDst() != unsigned(values[results[0]].reg) || values[operands[0]].reg + 1 >=
        int32_t(fixed.tensorTemporary) || values[results[0]].reg + 1 >= int32_t(fixed.tensorTemporary)
        || contractTag(unpack,kAtlasTagTensorResult) != results[0] || contractTag(unpack,kAtlasTagCFGOperation) != id)
        return module.emitOpError("CFG contract PACK roundtrip fields differ from source quantization");
  }
  // Bind raw runtime-scale PACK to the source scalar and tensor operands.
  // Tile and buffer contracts separately prove its scratch address and reader.
  for (auto [id, record] : sourceOperations) {
    atlasProofRecord(AtlasProofKind::CFG);
    if (contractString(record,"name") != "atlas.virtual_raw_pack_fp8") continue;
    auto operands = contractI32Array(record,"operands"), results = contractI32Array(record,"results");
    if (operands.size() != 2 || results.size() != 1 ||
        values[operands[0]].type != "bf16" || values[operands[1]].type != "i32" ||
        values[results[0]].type != "fp8") return bad();
    SmallVector<Operation *> issued;
    for (Operation *op : ops) {
      atlasProofRecord(AtlasProofKind::CFG);
      if (contractTag(op,kAtlasTagCFGSource) == id &&
          !isa<DelayOp>(op) && !isNop(op)) issued.push_back(op);
    }
    auto fixed = VirtualAllocationPlan().fixed();
    if (issued.size() != 4) return module.emitOpError("CFG contract raw PACK requires address, scalar store, scale load and conversion");
    auto address = dyn_cast<UpperOp>(issued[0]);
    auto store = dyn_cast<ScalarStoreOp>(issued[1]);
    auto scale = dyn_cast<ScalarLoadOp>(issued[2]);
    auto pack = dyn_cast<VPUPackOp>(issued[3]);
    if (!address || address.getKind() != "lui" || address.getDst() != fixed.outputBaseReg ||
        address.getImmediate() != fixed.packWord * 4 / 4096 || !store || !scale || !pack ||
        store.getKind() != "sw" || store.getSrc() != unsigned(values[operands[1]].reg) ||
        store.getBase() != fixed.outputBaseReg || store.getOffset() != 0 ||
        scale.getKind() != "seld" || scale.getDst() != fixed.scaleReg ||
        scale.getBase() != fixed.outputBaseReg || scale.getOffset() != 0 ||
        pack.getDirection() != "bf16_to_fp8" || pack.getScaleReg() != fixed.scaleReg ||
        pack.getSrc() != unsigned(values[operands[0]].reg) || pack.getDst() != unsigned(values[results[0]].reg))
      return module.emitOpError("CFG contract raw PACK fields differ from source conversion");
  }
  auto target = [&](Operation *op) { Operation *t = stream->targetOf.lookup(op); return t ? ctx.pcOf.lookup(t) : ops.size(); };
  // A redirect's fall-through, after its delay slot if the stream has them.
  size_t width = stream->delaySlots ? 2 : 1;
  auto matches = [&](const State &s, const ValueRecord &v, int32_t expected) {
    // An independently validated immediate-only literal has no physical
    // register to preserve across this edge; every consumer checks its bits.
    if (v.reg == 0 && v.def == "arith.constant") return true;
    return v.type == "i1" || v.type == "i32" ? same(s.x[v.reg],origin(expected)) :
        s.tensor[v.reg] == expected && (v.type != "bf16" || s.tensor[v.reg+1] == expected);
  };
  auto install = [&](State &s, const ValueRecord &v) { if (v.type == "i1" || v.type == "i32") { if (v.reg) s.x[v.reg] = origin(v.id); } else { s.tensor[v.reg] = v.id; if (v.type == "bf16") s.tensor[v.reg+1] = v.id; } };
  for (auto &block : blocks) {
    State initial;
    for (int32_t v : block.live) install(initial,values[v]);
    if (block.id != 0) for (int32_t v : block.args) install(initial,values[v]);
    // Each source block visits only its own machine expansion. Materialize
    // states lazily rather than constructing a whole-program state vector
    // once per source block.
    llvm::DenseMap<size_t, State> entries; std::vector<bool> reached(ops.size(),false);
    std::deque<size_t> work; entries[starts[block.id]] = initial; reached[starts[block.id]] = true; work.push_back(starts[block.id]);
    auto propagate = [&](size_t pc, const State &s) { if (pc >= ops.size()) return; if (!reached[pc]) { reached[pc] = true; entries[pc] = s; work.push_back(pc); } else if (merge(entries[pc],s)) work.push_back(pc); };
    auto transfer = [&](size_t pc, State &s, bool diagnose) -> LogicalResult {
      if (failed(budget.charge())) return failure();
      atlasProofTransfer(AtlasProofKind::CFG);
      Operation *op = ops[pc];
      auto error = [&](StringRef message) -> LogicalResult {
        if (diagnose) return op->emitOpError("CFG contract ") << message;
        return failure();
      };
      auto owner = contractTag(op,kAtlasTagCFGBlock); if (owner && *owner != block.id) return error("path changes source block without its source edge");
      const State before = s;
      auto tensorRead = [&](unsigned reg, int32_t id) {
        if (id < 0 || id >= int32_t(values.size()) || reg >= kAtlasTensorRegisters) return false;
        return before.tensor[reg] == id && (values[id].type != "bf16" || (reg + 1 < kAtlasTensorRegisters && before.tensor[reg+1] == id));
      };
      // Every actual tensor write kills the previous physical origin, even
      // when the instruction has no source identity. These widths follow the
      // machine opcode geometry, independently of timing-provider policies.
      auto killTensor = [&](unsigned reg, unsigned width) {
        for (unsigned half = 0; half < width && reg + half < kAtlasTensorRegisters; ++half)
          s.tensor[reg + half] = -1;
      };
      if (auto write = dyn_cast<VLoadOp>(op)) killTensor(write.getDst(),1);
      else if (auto write = dyn_cast<VPUUnaryOp>(op)) killTensor(write.getDst(),2);
      else if (auto write = dyn_cast<VPUBinaryOp>(op)) killTensor(write.getDst(),2);
      else if (auto write = dyn_cast<VPUReduceOp>(op)) killTensor(write.getDst(),2);
      else if (auto write = dyn_cast<XLUTransposeOp>(op)) killTensor(write.getDst(),1);
      else if (auto write = dyn_cast<VLIOp>(op))
        killTensor(write.getDst(),write.getMode() == "all" || write.getMode() == "row" ? 2 : 1);
      else if (auto write = dyn_cast<MXUPopOp>(op))
        killTensor(write.getDst(),write.getFormat() == "bf16" ? 2 : 1);
      else if (auto write = dyn_cast<VPUPackOp>(op))
        killTensor(write.getDst(),write.getDirection() == "fp8_to_bf16" ? 2 : 1);
      if (auto source = contractTag(op,kAtlasTagCFGSource)) {
        auto record = sourceOperations[*source];
        auto operands = contractI32Array(record,"operands"), results = contractI32Array(record,"results");
        std::string name = contractString(record,"name").str();
        bool slotRead = isa<ScalarLoadOp, VLoadOp>(op);
        bool slotWrite = isa<ScalarStoreOp, VStoreOp>(op);
        if ((slotRead || slotWrite) &&
            (name == "atlas.virtual_save" || name == "atlas.virtual_restore" ||
             name == "atlas.virtual_slot_copy" || name == "atlas.virtual_slot_load" ||
             name == "atlas.virtual_slot_store")) {
          auto command = contractTag(op, kAtlasTagTileCommand);
          auto tiles = module->getAttrOfType<ArrayAttr>(kAtlasTileContract);
          if (!command || !tiles || *command >= int32_t(tiles.size()))
            return error("slot access lacks its source memory range");
          auto tile = dyn_cast<DictionaryAttr>(tiles[*command]);
          auto first = contractI32(tile, "vmem_byte"), bytes = contractI32(tile, "bytes");
          if (!first || !bytes || *bytes <= 0) return error("invalid slot memory range");
          SlotAccess access{*command, *source, uint32_t(*first), uint64_t(uint32_t(*first)) + uint32_t(*bytes), slotWrite};
          for (const auto &old : s.slotOrder)
            if (old.source > access.source && (old.write || access.write) &&
                old.first < access.end && access.first < old.end)
              return error("mutable slot access changes source memory order");
          if (llvm::none_of(s.slotOrder, [&](const SlotAccess &old) { return old.command == access.command; }))
            s.slotOrder.push_back(access);
        }
        if (auto dma = dyn_cast<DMAOp>(op)) {
          auto transfer = contractTag(op,kAtlasTagDMATransfer);
          auto records = module->getAttrOfType<ArrayAttr>(kAtlasDMAContract);
          if (transfer && records) for (Attribute a : records) {
            atlasProofRecord(AtlasProofKind::CFG);
            auto d = dyn_cast<DictionaryAttr>(a);
            if (!d || contractI32(d,"id") != transfer) continue;
            if (auto address = contractI32(d,"dram_value")) {
              bool store = StringRef(name).starts_with("atlas.virtual_dma_store_");
              size_t index = store ? 1 : 0;
              if (operands.size() <= index || operands[index] != *address ||
                  !same(before.x[dma.getDram()],origin(*address)))
                return error("DMA pointer differs from its source scalar origin");
            }
          }
        }
        if (auto push = dyn_cast<MXUPushOp>(op)) {
          size_t n = name == "atlas.virtual_mxu_matmul" && push.getKind() == "weight_fp8" ? 1 : 0;
          if (n >= operands.size() || !tensorRead(push.getSrc(),operands[n])) return error("MXU producer read lost its source tensor origin");
        }
        if (auto matmul = dyn_cast<MXUMatmulOp>(op))
          if (operands.empty() || !tensorRead(matmul.getSrc(),operands[0])) return error("MXU multiply read lost its source tensor origin");
        if (name == "atlas.virtual_input_bf16_row") {
          auto commands = contractI32Array(record, "tile_commands");
          using Row = BF16RowCommands;
          if (commands.size() != Row::Count || results.size() != 1) return error("invalid BF16 row expansion");
          const auto &v = values[results[0]];
          auto command = contractTag(op, kAtlasTagTileCommand);
          unsigned tmp = VirtualAllocationPlan().fixed().tensorTemporary;
          if (v.type != "bf16" || v.def != name || unsigned(v.reg) >= tmp) return error("invalid BF16 row result");
          // Keep intermediate origins distinct from complete SSA values and unknown (-1).
          auto partial = [&](unsigned i) { return -2 - commands[i]; };
          if (auto dma = dyn_cast<DMAOp>(op)) {
            // A row at a given address comes from that value. The tile contract checks the constant of any other row.
            auto tiles = module->getAttrOfType<ArrayAttr>(kAtlasTileContract);
            auto tile = command && tiles ? dyn_cast<DictionaryAttr>(tiles[*command]) : DictionaryAttr();
            if (!tile || bool(tile.get("dram_span_bytes")) != !operands.empty() ||
                (!operands.empty() && !same(before.x[dma.getDram()], binary("add", origin(operands[0]),
                    literal(command == commands[Row::HighDMA] ? kAtlasBF16RowBytes / 2 : 0)))))
              return error("BF16 row address differs from its source scalar origin");
          } else if (auto fill = dyn_cast<VLIOp>(op)) {
            if (fill.getDst() != tmp || fill.getMode() != "all" || fill.getImmediate() != Row::PadBits)
              return error("BF16 row padding differs");
            s.tensor[tmp] = s.tensor[tmp + 1] = partial(Row::Pad);
          } else if (auto store = dyn_cast<VStoreOp>(op)) {
            auto expected = command == commands[Row::Pad] ? Row::Pad : Row::SaveHigh;
            if (before.tensor[store.getSrc()] != partial(expected))
              return error("BF16 row store lost its source");
          } else if (auto load = dyn_cast<VLoadOp>(op)) {
            if (command == commands[Row::RestoreHigh]) {
              if (contractTag(op, kAtlasTagTensorResult) != v.id) return error("missing BF16 row result");
            } else {
              if (load.getDst() != tmp || (command != commands[Row::HighLoad] && command != commands[Row::LowLoad]))
                return error("BF16 half-row load differs");
              s.tensor[tmp] = partial(command == commands[Row::HighLoad] ? Row::HighLoad : Row::LowLoad);
            }
          } else if (auto reduce = dyn_cast<VPUReduceOp>(op)) {
            bool high = before.tensor[tmp] == partial(Row::HighLoad);
            if (reduce.getKind() != "col_max" || reduce.getSrc() != tmp ||
                reduce.getDst() != unsigned(v.reg) || before.tensor[tmp + 1] != partial(Row::Pad) ||
                (!high && before.tensor[tmp] != partial(Row::LowLoad)))
              return error("BF16 row broadcast fields or origins differ");
            if (high) s.tensor[v.reg + 1] = partial(Row::SaveHigh);
            else s.tensor[v.reg] = v.id;
          }
        } else if (auto store = dyn_cast<VStoreOp>(op)) {
          int32_t expected = -1;
          if (name == "atlas.virtual_pack_fp8" && !results.empty()) expected = results[0];
          else if (!operands.empty()) expected = operands[0];
          if (name != "atlas.virtual_slot_copy" && !StringRef(name).starts_with("atlas.virtual_dma_load_") &&
              (expected < 0 || store.getSrc() >= kAtlasTensorRegisters || before.tensor[store.getSrc()] != expected)) return error("memory store read lost its source tensor origin");
          if (name == "atlas.virtual_dma_store_bf16" || name == "atlas.virtual_dma_store_bf16_slice") {
            auto offset = contractI32(record, "tile_byte_offset");
            bool slice = name == "atlas.virtual_dma_store_bf16_slice";
            if (slice ? !offset : bool(record.get("tile_byte_offset")))
              return error("BF16 slice store source offset requires an i32 on its slice operation");
            int32_t first = offset.value_or(0);
            auto commands = contractI32Array(record, "tile_commands");
            auto command = contractTag(op, kAtlasTagTileCommand);
            if ((first != 0 && first != kAtlasRegisterBytes) ||
                (slice && commands.size() != 3) ||
                commands.size() < 3 || commands.size() > unsigned(4 - first / kAtlasRegisterBytes) ||
                !command || *command < commands.front() ||
                *command - commands.front() >= int32_t(commands.size()) - 2 ||
                store.getSrc() != unsigned(values[expected].reg + first / kAtlasRegisterBytes +
                                           *command - commands.front()))
              return error("BF16 store register half differs from its source offset");
          }
        }
        if (auto store = dyn_cast<ScalarStoreOp>(op); store && (name == "atlas.virtual_save" || name == "atlas.virtual_slot_store"))
          if ((operands.size() != 1 && !(name == "atlas.virtual_slot_store" && operands.size() == 2)) || values[operands[0]].reg != int32_t(store.getSrc()) ||
              !matches(before, values[operands[0]], operands[0]))
            return error("spill store read lost its source scalar origin");
        if (name == "atlas.virtual_slot_load" || name == "atlas.virtual_slot_store") {
          auto load = dyn_cast<ScalarLoadOp>(op);
          auto store = dyn_cast<ScalarStoreOp>(op);
          if (load || store) {
            bool write = name == "atlas.virtual_slot_store";
            bool indexed = operands.size() == (write ? 2u : 1u);
            auto word = contractI32(record,"slot_word"), offset = contractI32(record,"byte_offset");
            if (!word || !offset || operands.size() != (write ? 1u : 0u) + unsigned(indexed) ||
                (write ? !store : !load)) return error("slot address source geometry differs");
            StringRef kind = contractString(record,"kind");
            unsigned shift = kind == "lw" || kind == "sw" ? 2 : kind == "lhu" || kind == "sh" ? 1 : 0;
            E expected = literal(uint32_t(*word)*4 + uint32_t(*offset));
            if (indexed) {
              E index = origin(operands[write ? 1 : 0]);
              if (shift) index = binary("sll",index,literal(shift));
              expected = binary("add",expected,index);
            }
            unsigned base = load ? load.getBase() : store.getBase();
            auto immediate = load ? load.getOffsetAttr() : store.getOffsetAttr();
            E address = binary("add",before.x[base],literal(uint32_t(immediate.getValue().getSExtValue())));
            if (!same(address,expected)) return error("slot address differs from its source element index and byte offset");
          }
        }
        if (auto store = dyn_cast<ScalarStoreOp>(op); store && name == "atlas.virtual_raw_pack_fp8")
          if (operands.size() != 2 || !same(before.x[store.getSrc()],origin(operands[1])))
            return error("raw PACK scale store lost its source scalar origin");
        if (auto pack = dyn_cast<VPUPackOp>(op)) {
          bool roundtripUnpack = name == "atlas.virtual_pack_roundtrip_bf16" && pack.getDirection() == "fp8_to_bf16";
          bool sourceMatches = roundtripUnpack ? !results.empty() && before.tensor[pack.getSrc()] == results[0]
              : !operands.empty() && tensorRead(pack.getSrc(),operands[0]);
          if (results.empty() || !sourceMatches) return error("PACK read lost its source tensor origin");
          // The owned relayout preserves the logical result identity; the
          // buffer contract checks its conversion scale and memory layout.
        }
      }
      E produced;
      if (auto alu = dyn_cast<ALURegOp>(op)) {
        std::string kind = alu.getKind().str(); if (kind == "sltu") kind = "ult";
        produced = binary(kind,s.x[alu.getLhs()],s.x[alu.getRhs()]); if (alu.getDst()) s.x[alu.getDst()] = produced;
      } else if (auto alu = dyn_cast<ALUImmOp>(op)) {
        std::string kind = alu.getKind().str(); kind = kind == "addi" ? "add" : kind == "xori" ? "xor" : kind == "andi" ? "and" : kind == "ori" ? "or" : kind == "slli" ? "sll" : kind == "srli" ? "srl" : kind == "sltiu" ? "ult" : kind == "slti" ? "slt" : kind;
        produced = binary(kind,s.x[alu.getSrc()],literal(uint32_t(alu.getImmediateAttr().getValue().getSExtValue()))); if (alu.getDst()) s.x[alu.getDst()] = produced;
      } else if (auto upper = dyn_cast<UpperOp>(op)) { produced = upper.getKind() == "lui" ? literal(upper.getImmediate() << 12) : E{}; if (upper.getDst()) s.x[upper.getDst()] = produced; }
      else if (auto load = dyn_cast<ScalarLoadOp>(op)) {
        // Every XRF load replaces its previous source origin. SELI and SELD
        // write the separate scale bank and leave scalar origins intact.
        if (load.getKind() != "seli" && load.getKind() != "seld" && load.getDst())
          s.x[load.getDst()].reset();
        if (auto id = contractTag(op,kAtlasTagScalarArgument)) {
          if (*id >= int32_t(values.size()) || values[*id].def != "argument" || values[*id].block != 0 || load.getKind() != "lw" || load.getDst() != unsigned(values[*id].reg) || contractTag(op,kAtlasTagTileCommand) != kMailboxPreludeCommands + *id) return error("invalid mailbox scalar origin");
          produced = node("mailbox",{}, {},0,*id); s.x[load.getDst()] = produced;
        }
        if (auto source = contractTag(op,kAtlasTagCFGSource);
            source && (contractString(sourceOperations[*source],"name") == "atlas.virtual_restore" ||
                       contractString(sourceOperations[*source],"name") == "atlas.virtual_slot_load")) {
          auto results = contractI32Array(sourceOperations[*source],"results");
          if (results.size() != 1 ||
              load.getKind() != (contractString(sourceOperations[*source],"name") == "atlas.virtual_slot_load" ? contractString(sourceOperations[*source],"kind") : StringRef("lw")) ||
              load.getDst() != unsigned(values[results[0]].reg)) return error("invalid scalar spill reload");
          produced = node("slot",{}, {},0,results[0]); s.x[load.getDst()] = produced;
        }
        if (auto source = contractTag(op,kAtlasTagCFGSource);
            source && contractString(sourceOperations[*source],"name") == "atlas.virtual_control") {
          auto results = contractI32Array(sourceOperations[*source],"results");
          if (results.size() != 1 || load.getKind() != "lw" ||
              load.getDst() != unsigned(values[results[0]].reg)) return error("invalid memory control load");
          produced = node("control",{}, {},0,values[results[0]].constant); s.x[load.getDst()] = produced;
        }
      } else if (auto csr = dyn_cast<CSROp>(op)) { if (csr.getDst()) s.x[csr.getDst()].reset(); }
      else if (auto unary = dyn_cast<VPUUnaryOp>(op)) {
        if (unary.getKind() == "mov") {
          s.tensor[unary.getDst()] = before.tensor[unary.getSrc()];
          s.tensor[unary.getDst()+1] = before.tensor[unary.getSrc()+1];
        }
      } else if (auto load = dyn_cast<VLoadOp>(op)) {
        if (auto source = contractTag(op,kAtlasTagCFGSource)) {
          auto results = contractI32Array(sourceOperations[*source],"results");
          if (contractString(sourceOperations[*source],"name") == "atlas.virtual_slot_copy")
            return success();
          if (contractString(sourceOperations[*source],"name") == "atlas.virtual_input_bf16_row" &&
              !op->hasAttr(kAtlasTagTensorResult))
            return success();
          if (results.size() != 1) return error("tensor load has no unique source result");
          auto &v = values[results[0]];
          if (load.getDst() < unsigned(v.reg) || load.getDst() >= unsigned(v.reg + (v.type == "bf16" ? 2 : 1)))
            return error("tensor load destination differs from its source result");
          s.tensor[load.getDst()] = v.id;
        }
      }
      else if (auto pack = dyn_cast<VPUPackOp>(op)) {
        if (auto source = contractTag(op,kAtlasTagCFGSource)) {
          auto results = contractI32Array(sourceOperations[*source],"results");
          if (!results.empty()) {
            s.tensor[pack.getDst()] = results[0];
            if (pack.getDirection() == "fp8_to_bf16") s.tensor[pack.getDst()+1] = results[0];
          }
        }
      }
      if (auto id = contractTag(op,kAtlasTagScalarResult)) {
        auto &v = values[*id]; E expected;
        if (v.def == "arith.constant") expected = literal(v.constant);
        else if (v.def == "arith.addi") expected = binary("add",origin(v.operands[0]),origin(v.operands[1]));
        else if (v.def == "arith.subi") expected = binary("sub",origin(v.operands[0]),origin(v.operands[1]));
        else if (v.def == "arith.andi") expected = binary("and",origin(v.operands[0]),origin(v.operands[1]));
        else if (v.def == "arith.ori") expected = binary("or",origin(v.operands[0]),origin(v.operands[1]));
        else if (v.def == "arith.xori") expected = binary("xor",origin(v.operands[0]),origin(v.operands[1]));
        else if (v.def == "arith.shli") expected = binary("sll",origin(v.operands[0]),origin(v.operands[1]));
        else if (v.def == "arith.shrui") expected = binary("srl",origin(v.operands[0]),origin(v.operands[1]));
        else if (v.def == "arith.extui") expected = binary("and", origin(v.operands[0]), literal(1));
        else if (v.def == "arith.cmpi") expected = sourceCompare(v.predicate,origin(v.operands[0]),origin(v.operands[1]));
        else if ((v.def == "atlas.virtual_restore" || v.def == "atlas.virtual_slot_load")) expected = node("slot",{}, {},0,v.id);
        else if (v.def == "atlas.virtual_control") {
          expected = node("control",{}, {},0,v.constant);
          if (v.type == "i1") expected = binary("and",expected,literal(1));
        }
        else if (v.def == "argument") { expected = node("mailbox",{}, {},0,v.id); if (v.type == "i1") expected = binary("and",expected,literal(1)); }
        if (!expected || !same(s.x[v.reg],expected)) {
          auto immediate = capturedImmediate(v,values);
          if (!immediate || !same(s.x[v.reg],immediate->expression))
            return error("issued scalar expression differs from source definition");
        }
        install(s,v);
      }
      if (auto id = contractTag(op,kAtlasTagTensorResult)) {
        auto &v = values[*id];
        if (v.def == "atlas.virtual_vpu_unary") {
          auto unary = dyn_cast<VPUUnaryOp>(op); if (!unary || unary.getDst() != unsigned(v.reg) || unary.getKind() != v.kind || v.operands.size() != 1) return error("tensor source unary fields differ");
          // The producer may overwrite its source only when placement permits;
          // compare the entry state before the physical write below.
          if (!tensorRead(unary.getSrc(),v.operands[0])) return error("tensor unary operand lost its source origin");
        } else if (v.def == "atlas.virtual_vpu_binary") {
          auto binary = dyn_cast<VPUBinaryOp>(op); if (!binary || binary.getDst() != unsigned(v.reg) || binary.getKind() != v.kind || v.operands.size() != 2 || !tensorRead(binary.getLhs(),v.operands[0]) || !tensorRead(binary.getRhs(),v.operands[1])) return error("tensor binary fields or origins differ");
        } else if (v.def == "atlas.virtual_vpu_reduce") {
          auto reduce = dyn_cast<VPUReduceOp>(op);
          if (!reduce || reduce.getDst() != unsigned(v.reg) ||
              reduce.getKind() != v.kind || v.operands.size() != 1 ||
              !tensorRead(reduce.getSrc(), v.operands[0]))
            return error("tensor reduce fields or origins differ");
        } else if (v.def == "atlas.virtual_vpu_splat") {
          auto vli = dyn_cast<VLIOp>(op);
          if (!vli || vli.getDst() != unsigned(v.reg) ||
              vli.getMode() != "all" || vli.getImmediate() != v.constant)
            return error("tensor splat fields differ");
        } else if (v.def == "atlas.virtual_raw_pack_fp8" || v.def == "atlas.virtual_static_raw_pack_fp8") {
          auto pack = dyn_cast<VPUPackOp>(op);
          if (!pack || pack.getDst() != unsigned(v.reg) || pack.getDirection() != "bf16_to_fp8" ||
              v.operands.size() != (v.def == "atlas.virtual_raw_pack_fp8" ? 2u : 1u) ||
              !tensorRead(pack.getSrc(),v.operands[0]))
            return error("raw PACK tensor fields or source differ");
        } else if (v.def == "atlas.virtual_pack_roundtrip_bf16") {
          auto unpack = dyn_cast<VPUPackOp>(op);
          if (!unpack || unpack.getDirection() != "fp8_to_bf16" ||
              !matches(s,v,v.id)) return error("PACK roundtrip result lacks both BF16 halves");
        } else if (v.def == "atlas.virtual_xlu_transpose") {
          auto xlu = dyn_cast<XLUTransposeOp>(op);
          if (!xlu || xlu.getDst() != unsigned(v.reg) ||
              v.operands.size() != 1 || !tensorRead(xlu.getSrc(), v.operands[0]))
            return error("tensor transpose fields or origins differ");
        } else if (!isa<VLoadOp,MXUPopOp>(op)) return error("unsupported tensor source result site");
        if (isa<VLoadOp>(op) && !matches(s,v,v.id))
          return error("tensor result is claimed before all of its halves are produced");
        install(s,v);
      }
      if (auto id = contractTag(op,kAtlasTagCFGOperation)) { if (s.done.test(*id)) return error("source operation repeats inside one source block visit"); s.done.set(*id); }
      if (auto branch = dyn_cast<BranchOp>(op)) {
        if (contractTag(op,kAtlasTagCFGBranch)) {
          bool relaxed = op->hasAttr("atlas.relaxed_branch");
          Operation *redirect = relaxed ? ops[pc+width] : op;
          if (block.edges.size() != 2 || branch.getKind() != (relaxed ? "beq" : "bne") || branch.getRhs() != 0 || !same(s.x[branch.getLhs()],origin(block.condition)) || target(redirect) != edgeStarts[block.edges[0]]) return error("source branch condition, polarity or true target differs");
          size_t fallthrough = pc + (relaxed ? 2*width : width); if (fallthrough != edgeStarts[block.edges[1]]) return error("source branch false target differs");
        } else if (!op->hasAttr(kAtlasTagCFGHelper)) return error("unowned conditional redirect changes source visits");
      }
      if (auto jump = dyn_cast<JumpOp>(op)) {
        if (op->hasAttr("atlas.branch_trampoline")) return success();
        auto id = contractTag(op,kAtlasTagCFGEdge); if (!id || jump.getKind() != "jal" || jump.getDst() != 0 || edges[*id].from != block.id || target(op) != starts[edges[*id].to]) return error("source edge target differs or redirect is unowned");
      }
      if (isa<TrapOp>(op)) { if (!block.edges.empty()) return error("source block exits before its source edge"); for (int32_t expected : block.operations) if (!s.done.test(expected)) return error("source return skips an operation"); }
      return success();
    };
    // A redirect's delay slot runs on each path out of it, and a jump takes
    // its source edge after the slot.
    auto step = [&](size_t pc, State &s, bool diagnose) -> LogicalResult {
      Operation *op = ops[pc];
      if (failed(transfer(pc,s,diagnose))) return failure();
      if (width == 2 && isa<BranchOp,JumpOp>(op) && failed(transfer(pc+1,s,diagnose))) return failure();
      if (!isa<JumpOp>(op) || op->hasAttr("atlas.branch_trampoline")) return success();
      auto error = [&](StringRef message) -> LogicalResult {
        if (diagnose) return op->emitOpError("CFG contract ") << message;
        return failure();
      };
      int32_t id = *contractTag(op,kAtlasTagCFGEdge);
      if (block.condition >= 0 && s.chosen != id) return error("source conditional edge does not match branch outcome");
      for (int32_t expected : block.operations) if (!s.done.test(expected)) return error("source operation is skipped before source edge");
      auto &edge = edges[id]; auto &dest = blocks[edge.to];
      for (size_t n = 0; n < edge.incoming.size(); ++n) if (!matches(s,values[dest.args[n]],edge.incoming[n])) return error("simultaneous source edge copy lost its incoming origin");
      for (int32_t v : dest.live) if (!matches(s,values[v],v)) return error("source edge clobbers a live-through origin");
      return success();
    };
    while (!work.empty()) {
      if (failed(budget.charge())) return failure();
      size_t pc = work.front(); work.pop_front(); State s = entries[pc];
      if (failed(step(pc,s,false))) {
        if (budget.exhausted()) return failure();
        continue;
      }
      Operation *op = ops[pc];
      if (isa<JumpOp,TrapOp>(op)) {
        if (op->hasAttr("atlas.branch_trampoline")) propagate(target(op),s);
        continue;
      }
      if (isa<BranchOp>(op)) {
        State taken = s, fall = s;
        if (contractTag(op,kAtlasTagCFGBranch)) { taken.chosen = block.edges[0]; fall.chosen = block.edges[1]; }
        bool relaxed = contractTag(op,kAtlasTagCFGBranch) && op->hasAttr("atlas.relaxed_branch");
        propagate(target(relaxed ? ops[pc+width] : op),taken); propagate(pc+(relaxed ? 2*width : width),fall);
      } else propagate(pc+1,s);
    }
    for (size_t pc = 0; pc < ops.size(); ++pc) if (reached[pc]) { State s = entries[pc]; if (failed(step(pc,s,true))) return failure(); }
    if (block.edges.empty()) {
      bool returned = false;
      for (size_t pc = 0; pc < ops.size(); ++pc)
        returned |= reached[pc] && isa<TrapOp>(ops[pc]);
      if (!returned) return module.emitOpError("CFG contract source return has no emitted exit");
    }
    for (int32_t e : block.edges) {
      bool visited = false; for (size_t pc = 0; pc < ops.size(); ++pc) if (reached[pc] && isa<JumpOp>(ops[pc]) && contractTag(ops[pc],kAtlasTagCFGEdge) == e) visited = true;
      if (!visited) return module.emitOpError("CFG contract source edge has no emitted execution path");
    }
  }
  return success();
}

LogicalResult mlir::atlas::verifyAtlasGeneratedCFGContract(ModuleOp module) {
  auto ctx = buildAtlasVerificationContext(module, /*generated=*/false, /*requireStream=*/true);
  return failed(ctx) ? failure() : verifyAtlasGeneratedCFGContract(*ctx);
}
