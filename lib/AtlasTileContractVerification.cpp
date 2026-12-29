#include "Atlas/AtlasProofWork.h"
#include "Atlas/AtlasWorkBudget.h"
#include "Atlas/AtlasTileContractVerification.h"
#include "Atlas/AtlasAddressAnalysis.h"
#include "Atlas/AtlasContractAttr.h"
#include "Atlas/AtlasDMAContractVerification.h"
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasSpilling.h"
#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasTarget.h"
#include "Atlas/AtlasVerificationContext.h"
#include "Atlas/AtlasVirtualVerification.h"
#include "mlir/IR/Builders.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include <limits>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas::timing;

namespace {
struct Record {
  int32_t id = -1;
  StringRef kind;
  int32_t reg = -1;
  uint32_t vmemByte = 0, dramByte = 0, bytes = 0;
  int32_t channel = -1, transfer = -1;
  uint32_t dramSpan = 0;
  SmallVector<int32_t, 2> after;
};

bool isVector(const Record &r) { return r.kind == "vload" || r.kind == "vstore"; }
bool isDMA(const Record &r) { return r.kind == "dma_load" || r.kind == "dma_store"; }

bool validRecord(const Record &r) {
  if (r.id < 0 || r.transfer < -1)
    return false;
  if (r.kind == "dma_wait")
    return r.reg == -1 && r.vmemByte == 0 && r.dramByte == 0 &&
           r.bytes == 0 && r.channel >= 0 && r.channel < kAtlasDMAChannels;
  if (isDMA(r))
    return r.reg == -1 && r.channel >= 0 && r.channel < kAtlasDMAChannels &&
           validDMATileGeometry(r.vmemByte, r.dramByte, r.bytes);
  if (r.channel != -1 || r.dramByte != 0)
    return false;
  if (isVector(r))
    return r.reg >= 0 && r.reg < kAtlasTensorRegisters && r.bytes == kAtlasRegisterBytes &&
           r.vmemByte % kAtlasRegisterBytes == 0 && uint64_t(r.vmemByte) + kAtlasRegisterBytes <= kAtlasVmemBytes &&
           r.vmemByte / kVmemBankBytes == (r.vmemByte + kAtlasRegisterBytes - 1) / kVmemBankBytes;
  if (r.kind == "slot_index_load" || r.kind == "slot_index_store")
    return r.reg > 0 && r.reg < 32 && r.transfer == -1 && r.bytes > 0 &&
           uint64_t(r.vmemByte) + r.bytes <= kAtlasVmemBytes;
  return (r.kind == "mailbox_load" || r.kind == "slot_load" || r.kind == "slot_store" || r.kind == "scale_load") && r.reg > 0 && r.reg < 32 &&
         r.transfer == -1 && (r.bytes == 1 || r.bytes == 2 || r.bytes == 4) && r.vmemByte % r.bytes == 0 &&
         uint64_t(r.vmemByte) + r.bytes <= kAtlasVmemBytes;
}

DictionaryAttr encodeRecord(Builder &builder, const Record &r) {
  SmallVector<NamedAttribute> fields{
      namedI32(builder, "id", r.id), builder.getNamedAttr("kind", builder.getStringAttr(r.kind)),
      namedI32(builder, "reg", r.reg), namedI32(builder, "vmem_byte", r.vmemByte),
      namedI32(builder, "dram_byte", r.dramByte), namedI32(builder, "bytes", r.bytes),
      namedI32(builder, "channel", r.channel), namedI32(builder, "transfer", r.transfer),
      builder.getNamedAttr("after", builder.getDenseI32ArrayAttr(r.after))};
  if (r.dramSpan) fields.push_back(namedI32(builder,"dram_span_bytes",r.dramSpan));
  return builder.getDictionaryAttr(fields);
}

FailureOr<Record> parseRecord(ModuleOp module, Attribute attr) {
  auto dictionary = dyn_cast<DictionaryAttr>(attr);
  bool dynamic = dictionary && dictionary.get("dram_span_bytes");
  if (!dictionary || dictionary.size() != (dynamic ? 10u : 9u))
    return module.emitOpError("tile contract record requires exactly the v2 fields");
  Record r;
  if (failed(readI32Fields<int32_t>(module, dictionary, "tile", {
          {"id", &r.id}, {"reg", &r.reg}, {"channel", &r.channel}, {"transfer", &r.transfer}})) ||
      failed(readI32Fields<uint32_t>(module, dictionary, "tile", {
          {"vmem_byte", &r.vmemByte}, {"dram_byte", &r.dramByte}, {"bytes", &r.bytes}})))
    return failure();
  auto kind = dictionary.getAs<StringAttr>("kind");
  auto after = dictionary.getAs<DenseI32ArrayAttr>("after");
  if (!kind || !after)
    return module.emitOpError("tile contract requires string kind and dense i32 after fields");
  r.kind = kind.getValue();
  r.after.append(after.asArrayRef().begin(), after.asArrayRef().end());
  if (dynamic && (failed(readI32Fields<uint32_t>(module,dictionary,"bounded tile",{
      {"dram_span_bytes",&r.dramSpan}})) || !isDMA(r) ||
      r.dramSpan < r.bytes || uint64_t(r.dramByte)+r.dramSpan > (1ULL<<32)))
    return module.emitOpError("invalid bounded tile address fields");
  if (!validRecord(r))
    return module.emitOpError("tile contract record has invalid v2 fields or geometry");
  return r;
}

LogicalResult checkReferences(ModuleOp module, ArrayRef<Record> records) {
  llvm::DenseSet<int32_t> slotReads, rowLoads, rowTransfers;
  if (auto cfg = module->getAttrOfType<DictionaryAttr>(kAtlasCFGContract))
    if (auto operations = cfg.getAs<ArrayAttr>("operations"))
      for (Attribute attr : operations) {
        atlasProofRecord(AtlasProofKind::Tile);
        auto op = dyn_cast<DictionaryAttr>(attr);
        if (!op) continue;
        StringRef name = contractString(op, "name");
        if (name == VirtualInputBF16RowOp::getOperationName()) {
          auto commands = contractI32Array(op, "tile_commands");
          using Row = BF16RowCommands;
          if (commands.size() != Row::Count)
            return module.emitOpError("expected two padded half-row loads and a saved half");
          rowLoads.insert(commands[Row::HighLoad]);
          rowLoads.insert(commands[Row::LowLoad]);
          rowTransfers.insert(commands[Row::HighDMA]);
          rowTransfers.insert(commands[Row::LowDMA]);
        }
        if (name == "atlas.virtual_restore" || name == "atlas.virtual_slot_copy" || name == "atlas.virtual_slot_load" || name == "atlas.virtual_slot_store") {
          auto commands = contractI32Array(op, "tile_commands");
          for (unsigned n = 0; n < commands.size(); n += name == "atlas.virtual_slot_copy" ? 2 : 1)
            slotReads.insert(commands[n]);
        }
      }
  auto contains = [](const Record &outer, const Record &inner) {
    return outer.vmemByte <= inner.vmemByte &&
           uint64_t(inner.vmemByte) + inner.bytes <=
               uint64_t(outer.vmemByte) + outer.bytes;
  };
  for (const Record &r : records) {
    atlasProofRecord(AtlasProofKind::Tile);
    if (r.dramSpan && r.transfer < 0 && !rowTransfers.contains(r.id))
      return module.emitOpError("invalid bounded tile address fields");
    bool valid = false;
    if (r.kind == "scale_load") {
      valid = r.after.size() == 1 && records[r.after[0]].kind == "slot_store" &&
              records[r.after[0]].vmemByte == r.vmemByte && records[r.after[0]].bytes == 4;
    } else if (r.kind == "dma_load" || r.kind == "vstore" || r.kind == "slot_store" ||
        ((r.kind == "slot_index_load" || r.kind == "slot_index_store") && slotReads.count(r.id)) ||
        ((r.kind == "slot_load" || r.kind == "vload") && slotReads.count(r.id))) {
      valid = r.after.empty();
    } else if (r.kind == "dma_store") {
      uint64_t cursor = r.vmemByte;
      valid = !r.after.empty();
      for (int32_t id : r.after) {
        const Record &store = records[id];
        if (store.kind != "vstore" || store.transfer != r.transfer ||
            store.vmemByte != cursor) { valid = false; break; }
        cursor += store.bytes;
      }
      valid &= cursor >= uint64_t(r.vmemByte) + r.bytes;
    } else if (r.kind == "dma_wait") {
      if (r.after.size() == 1) {
        const Record &launch = records[r.after[0]];
        valid = isDMA(launch) && launch.channel == r.channel &&
                launch.transfer == r.transfer;
      }
    } else if (r.after.size() == 1) {
      const Record &predecessor = records[r.after[0]];
      if (r.kind == "vload" && predecessor.kind == "vstore") {
        // PACK's vector endpoints bracket its scalar relayout. Endpoint
        // ordering alone does not prove that relayout.
        valid = r.transfer == -1 && predecessor.transfer == -1 &&
                (r.reg == predecessor.reg ||
                 (r.vmemByte == predecessor.vmemByte && r.bytes == predecessor.bytes));
      } else if (predecessor.kind == "dma_wait") {
        // Earlier records have already passed their launch-reference check.
        // A zero prefill may belong to an earlier transfer sharing this
        // window. The buffer contract checks its surviving word origins,
        // including intervening writes and control-flow dominance.
        const Record &launch = records[predecessor.after[0]];
        valid = launch.kind == "dma_load" && r.transfer == launch.transfer &&
                (contains(launch, r) || rowLoads.contains(r.id) || (r.kind == "vload" && launch.transfer >= 0 &&
                 llvm::any_of(records, [&](const Record &prefill) {
                   return prefill.id < launch.id && prefill.kind == "vstore" &&
                          contains(prefill, r);
                 }))) && (r.kind == "vload" || r.kind == "mailbox_load");
      }
    }
    if (!valid)
      return module.emitOpError("tile contract has incompatible source expansion predecessors at command ")
             << r.id;
  }
  return success();
}

// Static must-executed facts establish necessary ordering through emitted CFG
// joins and PACK's generated loop. They do not prove iteration correspondence.
LogicalResult checkDependencies(const AtlasStream &s, ArrayRef<Record> records,
                                const llvm::DenseMap<Operation *, int32_t> &tags) {
  AtlasWorkBudget budget(s.ops.front(), "tile-contract-dataflow");
  auto transfer = [&](size_t block, llvm::BitVector &facts) {
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i) {
      atlasProofTransfer(AtlasProofKind::Tile);
      if (auto found = tags.find(s.ops[i]); found != tags.end())
        facts.set(found->second);
    }
    return success();
  };
  auto join = [](llvm::BitVector &into, const llvm::BitVector &incoming) {
    llvm::BitVector before = into;
    into &= incoming;
    return into != before;
  };
  // Unreached blocks keep the empty entry.
  auto paths = atlasForwardEntries(s, llvm::BitVector(records.size()), transfer, join,
      [&](size_t block) -> llvm::ArrayRef<size_t> { return s.succs[block]; }, &budget);
  if (failed(paths)) return failure();
  for (size_t block = 0; block < s.starts.size(); ++block) {
    llvm::BitVector facts = paths->entries[block];
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i) {
      atlasProofTransfer(AtlasProofKind::Tile);
      auto found = tags.find(s.ops[i]);
      if (found == tags.end())
        continue;
      for (int32_t predecessor : records[found->second].after)
        if (!facts.test(predecessor))
          return s.ops[i]->emitOpError("tile contract predecessor is not established on every emitted path: ")
                 << predecessor;
      facts.set(found->second);
    }
  }
  return success();
}
} // namespace

llvm::DenseSet<Operation *> mlir::atlas::findAtlasReusedDMAPrefills(
    func::FuncOp function, ArrayRef<VirtualDMAAssignment> dmaAssignments) {
  llvm::DenseMap<Value, const DMATransferPlacement *> placements;
  for (const auto &assignment : dmaAssignments)
    placements[assignment.transfer] = &assignment.placement;
  llvm::DenseSet<Operation *> reused;
  for (Block &block : function.getBody()) {
    // Each allocator-owned staging window has a fixed, disjoint 2 KiB span.
    // Track its tile width and the prefix most recently overwritten by DMA.
    llvm::DenseMap<uint32_t, std::pair<unsigned, unsigned>> suffixes;
    for (Operation &op : block) {
      if (!isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op, VirtualSaveOp,
               VirtualRestoreOp, VirtualSlotOp>(op) &&
          op.getName().getDialectNamespace() != "arith")
        suffixes.clear();
      if (!isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op>(op))
        continue;
      auto found = placements.find(op.getResult(0));
      auto bytes = provenI32(virtualDMATransfer(&op)->size->get());
      if (found == placements.end() || !bytes) {
        suffixes.clear();
        continue;
      }
      const auto &placement = *found->second;
      unsigned tileBytes = placement.halves * kAtlasRegisterBytes;
      if (*bytes >= tileBytes) {
        suffixes.erase(placement.stagingWord);
        continue;
      }
      auto suffix = suffixes.find(placement.stagingWord);
      if (suffix != suffixes.end() && suffix->second.first == tileBytes &&
          suffix->second.second <= *bytes)
        reused.insert(&op);
      suffixes[placement.stagingWord] = {tileBytes, *bytes};
    }
  }
  return reused;
}

AtlasTileExpansion mlir::atlas::atlasTileExpansion(StringRef sourceOp) {
  return llvm::StringSwitch<AtlasTileExpansion>(sourceOp)
      .Case(VirtualInputBF16RowOp::getOperationName(), {BF16RowCommands::Count, 2})
      .Case(VirtualInputBF16Op::getOperationName(), {6, 2})
      .Case(VirtualOutputBF16Op::getOperationName(), {6, 2})
      .Case(VirtualInputFP8Op::getOperationName(), {3, 1})
      // Atomic DMA owns its launch, its wait and its staging VLOADs or VSTOREs.
      .Case(VirtualDMALoadFP8Op::getOperationName(), {3, 1})
      .Case(VirtualDMALoadBF16Op::getOperationName(), {4, 1})
      .Case(VirtualDMALoadSlotOp::getOperationName(), {2, 1})
      .Case(VirtualDMAStoreFP8Op::getOperationName(), {3, 1})
      .Case(VirtualDMAStoreBF16Op::getOperationName(), {4, 1})
      .Case(VirtualDMAStoreBF16SliceOp::getOperationName(), {3, 1})
      .Case(VirtualSpillBF16Op::getOperationName(), {2, 0})
      .Case(VirtualReloadBF16Op::getOperationName(), {2, 0})
      .Case(VirtualSpillFP8Op::getOperationName(), {1, 0})
      .Case(VirtualReloadFP8Op::getOperationName(), {1, 0})
      .Case(VirtualPackFP8Op::getOperationName(), {2, 0})
      .Case(VirtualRawPackFP8Op::getOperationName(), {2, 0})
      .Default({0, 0});
}

AtlasTileExpansion mlir::atlas::atlasTileExpansion(Operation *op) {
  if (isa<VirtualControlOp, VirtualSlotLoadOp, VirtualSlotStoreOp>(op)) return {1, 0};
  if (auto transfer = virtualDMATransfer(op); transfer && transfer->store) {
    if (auto bytes = provenI32(transfer->size->get()))
      return {2 + (*bytes + kAtlasRegisterBytes - 1) / kAtlasRegisterBytes, 1};
  }
  if (auto transfer = virtualDMATransfer(op); transfer && !transfer->store) {
    auto expansion = atlasTileExpansion(op->getName().getStringRef());
    unsigned halves = isa<VirtualBF16Type>(transfer->tile.getType()) ? 2 : 1;
    auto constant = transfer->size->get().getDefiningOp<arith::ConstantOp>();
    if (constant && cast<IntegerAttr>(constant.getValue()).getInt() < halves * kAtlasRegisterBytes)
      expansion.commands += halves;
    return expansion;
  }
  if (isAtlasSlotAccess(op)) {
    auto slot = atlasAccessedSlot(op).getDefiningOp<VirtualSlotOp>();
    unsigned halves = slot.getWords() == 1 ? 1 : slot.getWords() / kAtlasRegisterWords;
    return {halves * (isa<VirtualSlotCopyOp>(op) ? 2u : 1u), 0};
  }
  return atlasTileExpansion(op->getName().getStringRef());
}

FailureOr<ArrayAttr> mlir::atlas::buildAtlasTileContract(
    func::FuncOp function, ArrayRef<VirtualRegisterAssignment> tensorRegisters,
    ArrayRef<VirtualDMAAssignment> dmaAssignments,
    const FixedResourcePlacement &fixed, ArrayRef<int32_t> scalarArgumentRegs,
    ArrayRef<VirtualRegisterAssignment> scalarRegisters) {
  auto sourceDMA = buildAtlasDMAContract(function, dmaAssignments);
  if (failed(sourceDMA))
    return failure();
  llvm::DenseSet<Value> knownValues = sourceValues(function);
  llvm::DenseMap<Value, unsigned> registers;
  for (const VirtualRegisterAssignment &assignment : tensorRegisters) {
    if (!assignment.value || !knownValues.contains(assignment.value) ||
        assignment.reg >= kAtlasTensorRegisters ||
        !isa<VirtualBF16Type, VirtualFP8Type>(assignment.value.getType()) ||
        (isa<VirtualBF16Type>(assignment.value.getType()) && assignment.reg % 2) ||
        !registers.try_emplace(assignment.value, assignment.reg).second)
      return function.emitOpError("tile contract requires unique valid tensor register claims");
  }
  for (const auto &assignment : scalarRegisters) {
    if (!assignment.value || !knownValues.contains(assignment.value) ||
        (!assignment.value.getType().isInteger(1) && !assignment.value.getType().isInteger(32)) ||
        !assignment.reg || assignment.reg >= 32 ||
        !registers.try_emplace(assignment.value, assignment.reg).second)
      return function.emitOpError("tile contract requires unique valid scalar register claims");
  }
  llvm::DenseMap<Value, const VirtualDMAAssignment *> transfers;
  llvm::DenseMap<uint32_t, DictionaryAttr> dmaRecords;
  for (const VirtualDMAAssignment &assignment : dmaAssignments)
    transfers[assignment.transfer] = &assignment;
  for (Attribute attr : *sourceDMA) {
    atlasProofRecord(AtlasProofKind::Tile);
    auto record = cast<DictionaryAttr>(attr);
    dmaRecords[uint32_t(record.getAs<IntegerAttr>("id").getInt())] = record;
  }
  auto boundary = AtlasBoundaryABI::read(function);
  if (failed(boundary))
    return failure();
  auto sourceBase = [&](StringRef name, uint64_t bytes) -> std::optional<uint64_t> {
    auto attr = function->getAttrOfType<IntegerAttr>(name);
    if (!attr || attr.getValue().isNegative() || attr.getValue().getActiveBits() > 32)
      return std::nullopt;
    uint64_t value = attr.getValue().getZExtValue();
    if (!atlasDMAMemorySpan(value, bytes) || value % 32)
      return std::nullopt;
    return value;
  };
  auto inputBase = sourceBase("atlas.input_dram_base",
                              boundary->inputSlots ? boundary->inputEnd() - boundary->inputBase : 1);
  auto outputBase = sourceBase("atlas.output_dram_base",
                               boundary->outputEnd() - boundary->outputBase);
  if (!inputBase || !outputBase)
    return function.emitOpError("tile contract requires aligned 32-bit boundary DRAM bases");
  SmallVector<Record> records;
  auto add = [&](StringRef kind, int32_t reg, uint64_t vmem, uint64_t dram,
                 uint32_t bytes, int32_t channel, int32_t transfer,
                 ArrayRef<int32_t> after = {}) -> FailureOr<int32_t> {
    if (vmem > std::numeric_limits<uint32_t>::max() ||
        dram > std::numeric_limits<uint32_t>::max() ||
        records.size() > uint64_t(std::numeric_limits<int32_t>::max()))
      return function.emitOpError("tile contract source transfer address or id overflows its supported range");
    Record r{int32_t(records.size()), kind, reg, uint32_t(vmem), uint32_t(dram),
             bytes, channel, transfer, {}};
    r.after.append(after.begin(), after.end());
    if (!validRecord(r))
      return function.emitOpError("tile contract source transfer has invalid geometry or placement");
    records.push_back(std::move(r));
    return int32_t(records.size() - 1);
  };
  auto addWait = [&](int32_t launch, int32_t channel, int32_t transfer) {
    return add("dma_wait", -1, 0, 0, 0, channel, transfer, {launch});
  };
  if (scalarArgumentRegs.size() != function.getNumArguments())
    return function.emitOpError("tile contract requires one scalar register claim per entry argument");
  if (function.getNumArguments()) {
    auto controlBase = sourceBase("atlas.control_dram_base", kAtlasRegisterBytes);
    if (!controlBase || function.getNumArguments() > 256)
      return function.emitOpError("tile contract requires an aligned bounded scalar mailbox");
    auto launch = add("dma_load", -1, uint64_t(fixed.mailboxWord) * 4,
                      *controlBase, kAtlasRegisterBytes, fixed.loadChannel, -1);
    if (failed(launch))
      return function.emitOpError("tile contract has invalid mailbox transfer geometry");
    auto wait = addWait(*launch, fixed.loadChannel, -1);
    if (failed(wait))
      return failure();
    if (!function->hasAttr("atlas.memory_controls"))
      for (auto [index, reg] : llvm::enumerate(scalarArgumentRegs))
        if (failed(add("mailbox_load", reg, (uint64_t(fixed.mailboxWord) + index) * 4,
                       0, 4, -1, -1, {*wait})))
          return function.emitOpError("tile contract has invalid scalar argument placement");
  }
  llvm::DenseMap<Value, SmallVector<int32_t, 2>> spillStores;
  auto reusedPrefills = findAtlasReusedDMAPrefills(function, dmaAssignments);
  for (Block &block : function.getBody()) {
    for (Operation &op : block) {
      auto tensorReg = [&](Value value) -> FailureOr<unsigned> {
        auto found = registers.find(value);
        if (found == registers.end())
          return op.emitOpError("tile contract has no tensor register placement for source value");
        return found->second;
      };
      if (isa<VirtualInputBF16Op, VirtualInputBF16RowOp, VirtualInputFP8Op, VirtualOutputBF16Op>(op)) {
        bool output = isa<VirtualOutputBF16Op>(op);
        bool bf16 = !isa<VirtualInputFP8Op>(op);
        auto reg = tensorReg(output ? Value(cast<VirtualOutputBF16Op>(op).getValue()) : op.getResult(1));
        auto indexAttr = op.getAttrOfType<IntegerAttr>("index");
        if (failed(reg) || !indexAttr || indexAttr.getValue().isNegative() ||
            indexAttr.getValue().getActiveBits() > 32)
          return failure();
        uint64_t index = indexAttr.getValue().getZExtValue();
        uint64_t window = output ? fixed.outputWindowWords : fixed.inputWindowWords;
        if (index >= window / kAtlasBF16TileWords)
          return op.emitOpError("tile contract boundary index exceeds its fixed VMEM window");
        if (isa<VirtualInputBF16RowOp>(op)) {
          uint64_t vmem = (fixed.inputWord + index * kAtlasBF16TileWords) * 4;
          constexpr unsigned bytes = kAtlasBF16RowBytes / 2;
          if (failed(add("vstore", fixed.tensorTemporary, vmem, 0, kAtlasRegisterBytes, -1, -1)))
            return failure();
          int32_t saved = -1;
          Value at = cast<VirtualInputBF16RowOp>(op).getDramByte();
          auto span = at ? provenI32AddressSpan(at, &op) : std::nullopt;
          if (at && !span) return failure();
          for (unsigned half : {1u, 0u}) {
            auto launch = add("dma_load", -1, vmem,
                              (at ? span->first : boundary->inputAddress(index)) + half * bytes,
                              bytes, fixed.loadChannel, -1);
            if (failed(launch)) return failure();
            if (at) records[*launch].dramSpan = span->last - span->first + bytes;
            auto wait = addWait(*launch, fixed.loadChannel, -1);
            if (failed(wait) || failed(add("vload", fixed.tensorTemporary, vmem,
                                           0, kAtlasRegisterBytes, -1, -1, {*wait}))) return failure();
            if (half) {
              auto store = add("vstore", *reg + 1, vmem + kAtlasRegisterBytes, 0, kAtlasRegisterBytes, -1, -1);
              if (failed(store)) return failure();
              saved = *store;
            }
          }
          if (failed(add("vload", *reg + 1, vmem + kAtlasRegisterBytes,
                         0, kAtlasRegisterBytes, -1, -1, {saved}))) return failure();
          continue;
        }
        for (unsigned half = 0; half < (bf16 ? 2u : 1u); ++half) {
          uint64_t vmem = (uint64_t(output ? fixed.outputWord : fixed.inputWord) +
                           index * kAtlasBF16TileWords + half * kAtlasRegisterWords) * 4;
          uint64_t dram = *(output ? outputBase : inputBase) + index * kAtlasBF16TileBytes + half * kAtlasRegisterBytes;
          unsigned channel = output ? fixed.storeChannel : fixed.loadChannel;
          if (output) {
            auto store = add("vstore", *reg + half, vmem, 0, kAtlasRegisterBytes, -1, -1);
            if (failed(store))
              return failure();
            auto launch = add("dma_store", -1, vmem, dram, kAtlasRegisterBytes, channel, -1, {*store});
            if (failed(launch) || failed(addWait(*launch, channel, -1)))
              return failure();
          } else {
            auto launch = add("dma_load", -1, vmem, dram, kAtlasRegisterBytes, channel, -1);
            if (failed(launch))
              return failure();
            auto wait = addWait(*launch, channel, -1);
            if (failed(wait) || failed(add("vload", *reg + half, vmem, 0, kAtlasRegisterBytes, -1, -1, {*wait})))
              return failure();
          }
        }
      } else if (isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op, VirtualDMALoadSlotOp,
                     VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp>(op)) {
        // A transfer is keyed by its operation's state result.
        Value handle = op.getResult(0);
        const auto &p = transfers.find(handle)->second->placement;
        DictionaryAttr source = dmaRecords.find(p.id)->second;
        bool store = isa<VirtualDMAStoreFP8Op, VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp>(op);
        SmallVector<int32_t, 2> after;
        if (!store && !reusedPrefills.contains(&op) &&
            uint32_t(source.getAs<IntegerAttr>("size_bytes").getInt()) < p.halves * kAtlasRegisterBytes) {
          for (unsigned half = 0; half < p.halves; ++half)
            if (failed(add("vstore", fixed.tensorTemporary + half,
                (uint64_t(p.stagingWord) + half * kAtlasRegisterWords) * 4,
                0, kAtlasRegisterBytes, -1, p.id))) return failure();
        }
        if (store) {
          auto reg = tensorReg(virtualDMATransfer(&op)->tile);
          if (failed(reg))
            return failure();
          unsigned bytes = source.getAs<IntegerAttr>("size_bytes").getInt();
          unsigned storeHalves = (bytes + kAtlasRegisterBytes - 1) / kAtlasRegisterBytes;
          unsigned firstHalf = virtualDMATransfer(&op)->tileByteOffset / kAtlasRegisterBytes;
          for (unsigned half = 0; half < storeHalves; ++half) {
            auto id = add("vstore", *reg + firstHalf + half,
                          (uint64_t(p.stagingWord) + half * kAtlasRegisterWords) * 4,
                          0, kAtlasRegisterBytes, -1, p.id);
            if (failed(id))
              return failure();
            after.push_back(*id);
          }
        }
        auto launch = add(store ? "dma_store" : "dma_load", -1,
                          uint64_t(p.stagingWord) * 4,
                          uint32_t(source.getAs<IntegerAttr>("dram_byte").getInt()),
                          uint32_t(source.getAs<IntegerAttr>("size_bytes").getInt()),
                          p.channel, p.id, after);
        if (failed(launch))
          return failure();
        if (auto span = source.getAs<IntegerAttr>("dram_span"))
          records[*launch].dramSpan = uint32_t(span.getInt());
        // insert-atlas-dma-waits issues the wait; a load's VLOADs follow it.
        auto wait = addWait(*launch, p.channel, p.id);
        if (failed(wait))
          return failure();
        if (!store && !isa<VirtualDMALoadSlotOp>(op)) {
          auto reg = tensorReg(op.getResult(1));
          if (failed(reg))
            return failure();
          for (unsigned half = 0; half < p.halves; ++half)
            if (failed(add("vload", *reg + half,
                           (uint64_t(p.stagingWord) + half * kAtlasRegisterWords) * 4,
                           0, kAtlasRegisterBytes, -1, p.id, {*wait})))
              return failure();
        }
      } else if (auto control = dyn_cast<VirtualControlOp>(op)) {
        auto reg = tensorReg(control.getValue());
        if (failed(reg) || failed(add("mailbox_load", *reg,
            (uint64_t(fixed.mailboxWord) + control.getIndex()) * 4,
            0, 4, -1, -1, {1}))) return failure();
      } else if (isa<VirtualSlotLoadOp, VirtualSlotStoreOp>(op)) {
        auto slot = atlasAccessedSlot(&op).getDefiningOp<VirtualSlotOp>();
        auto reg = tensorReg(atlasSlotValue(&op));
        StringRef kind = op.getAttrOfType<StringAttr>("kind").getValue();
        unsigned bytes = kind == "lw" || kind == "sw" ? 4 : kind == "lhu" || kind == "sh" ? 2 : 1;
        unsigned offset = op.getAttrOfType<IntegerAttr>("byte_offset").getInt();
        bool indexed = bool(atlasSlotIndex(&op));
        if (indexed) {
          auto range = provenI32UnsignedRange(atlasSlotIndex(&op), &op);
          if (!range) return failure();
          bytes *= uint64_t(range->last) + 1;
        }
        StringRef recordKind = isa<VirtualSlotStoreOp>(op)
            ? (indexed ? "slot_index_store" : "slot_store")
            : (indexed ? "slot_index_load" : "slot_load");
        if (failed(reg) || failed(add(recordKind,
              *reg, uint64_t(slot.getSlotWord()) * 4 + offset, 0, bytes, -1, -1))) return failure();
      } else if (isAtlasSlotAccess(&op)) {
        auto slot = atlasAccessedSlot(&op).getDefiningOp<VirtualSlotOp>();
        auto copy = dyn_cast<VirtualSlotCopyOp>(op);
        bool save = isa<VirtualSaveOp>(op);
        auto destination = copy ? copy.getDst().getDefiningOp<VirtualSlotOp>() : slot;
        bool scalar = slot.getWords() == 1;
        auto reg = copy ? FailureOr<unsigned>(scalar ? fixed.scalarTemporary : fixed.tensorTemporary) :
            tensorReg(atlasSlotValue(&op));
        if (failed(reg)) return failure();
        unsigned halves = scalar ? 1 : slot.getWords() / kAtlasRegisterWords;
        for (unsigned half = 0; half < halves; ++half) {
          auto access = [&](bool write, VirtualSlotOp memory) {
            return add(scalar ? (write ? "slot_store" : "slot_load") : (write ? "vstore" : "vload"),
                *reg + (!copy && !scalar ? half : 0),
                (uint64_t(memory.getSlotWord()) + half * kAtlasRegisterWords) * 4, 0,
                scalar ? 4 : kAtlasRegisterBytes, -1, -1);
          };
          if (copy && failed(access(false, slot))) return failure();
          if (failed(access(copy || save, destination))) return failure();
        }
      } else if (isAtlasSpillStore(&op) || isAtlasSpillLoad(&op)) {
        bool store = isAtlasSpillStore(&op);
        Value saved = atlasSpillSaved(&op);
        Operation *writer = saved.getDefiningOp();
        auto reg = tensorReg(atlasSpillTile(&op));
        if (failed(reg)) return failure();
        uint64_t word = writer->getAttrOfType<IntegerAttr>("slot_word").getInt();
        unsigned halves = atlasSpillWords(writer) / kAtlasRegisterWords;
        if (!store && spillStores[saved].size() != halves)
          return op.emitOpError("reload has no established spill writer");
        for (unsigned half = 0; half < halves; ++half) {
          SmallVector<int32_t, 2> after;
          if (!store) after.push_back(spillStores[saved][half]);
          auto id = add(store ? "vstore" : "vload", *reg + half,
                        (word + half * kAtlasRegisterWords) * 4, 0, kAtlasRegisterBytes, -1, -1, after);
          if (failed(id)) return failure();
          if (store) spillStores[saved].push_back(*id);
        }
      } else if (auto pack = dyn_cast<VirtualRawPackFP8Op>(op)) {
        auto reg = tensorReg(pack.getScale());
        if (failed(reg)) return failure();
        auto store = add("slot_store", *reg, uint64_t(fixed.packWord) * 4, 0, 4, -1, -1);
        if (failed(store) || failed(add("scale_load", fixed.scaleReg,
                                       uint64_t(fixed.packWord) * 4, 0, 4, -1, -1, {*store})))
          return failure();
      } else if (auto pack = dyn_cast<VirtualPackFP8Op>(op)) {
        auto reg = tensorReg(pack.getResult());
        if (failed(reg))
          return failure();
        auto store = add("vstore", *reg, uint64_t(fixed.packWord) * 4,
                         0, kAtlasRegisterBytes, -1, -1);
        if (failed(store) || failed(add("vload", *reg,
                                      uint64_t(fixed.packRelayoutWord) * 4,
                                      0, kAtlasRegisterBytes, -1, -1, {*store})))
          return failure();
      }
    }
  }
  Builder builder(function.getContext());
  SmallVector<Attribute> encoded;
  for (const Record &r : records)
    encoded.push_back(encodeRecord(builder, r));
  return builder.getArrayAttr(encoded);
}

LogicalResult mlir::atlas::verifyAtlasGeneratedTileContract(
    const AtlasVerificationContext &ctx) {
  atlasProofInvocation(AtlasProofKind::Tile);
  ModuleOp module = ctx.module;
  if (failed(requireAtlasGeneratedArtifact(module)))
    return failure();
  auto array = dyn_cast<ArrayAttr>(module->getAttr(kAtlasTileContract));
  if (!array)
    return module.emitOpError("generated resource contract requires an atlas.virtual_tile_contract array");
  SmallVector<Record> records;
  for (Attribute attr : array) {
    atlasProofRecord(AtlasProofKind::Tile);
    auto record = parseRecord(module, attr);
    if (failed(record))
      return failure();
    if (record->id != int32_t(records.size()))
      return module.emitOpError("tile contract ids must be contiguous in source expansion order");
    llvm::BitVector unique(records.size());
    for (int32_t predecessor : record->after) {
      if (predecessor < 0 || predecessor >= record->id || unique.test(predecessor))
        return module.emitOpError("tile contract predecessor ids must be unique earlier commands");
      unique.set(predecessor);
    }
    records.push_back(std::move(*record));
  }
  if (failed(checkReferences(module, records)))
    return failure();
  llvm::DenseMap<Operation *, int32_t> tags;
  llvm::BitVector seen(records.size());
  for (Operation &op : module.getBody()->getOperations()) {
    atlasProofRecord(AtlasProofKind::Tile);
    Attribute attr = op.getAttr(kAtlasTagTileCommand);
    bool required = isa<VLoadOp, VStoreOp, DMAOp, DMAWaitOp>(op);
    if (!attr) {
      if (required)
        return op.emitOpError("tile contract requires a command tag on every generated tile transfer");
      continue;
    }
    auto id = contractTag(&op, kAtlasTagTileCommand);
    if (!id || size_t(*id) >= records.size())
      return op.emitOpError("tile contract command tag requires a known nonnegative i32 id");
    int32_t value = *id;
    if (seen.test(value))
      return op.emitOpError("tile contract has duplicate command id ") << value;
    seen.set(value);
    const Record &r = records[value];
    bool matches = false;
    if (auto load = dyn_cast<VLoadOp>(op))
      matches = r.kind == "vload" && load.getDst() == uint32_t(r.reg) && load.getFormat() == "raw";
    else if (auto store = dyn_cast<VStoreOp>(op))
      matches = r.kind == "vstore" && store.getSrc() == uint32_t(r.reg) && store.getFormat() == "raw";
    else if (auto dma = dyn_cast<DMAOp>(op))
      matches = r.kind == (dma.getDirection() == "load" ? "dma_load" : "dma_store") &&
                dma.getChannel() == uint32_t(r.channel);
    else if (auto wait = dyn_cast<DMAWaitOp>(op))
      matches = r.kind == "dma_wait" && wait.getChannel() == uint32_t(r.channel);
    else if ((r.kind == "slot_index_load" || r.kind == "slot_index_store") &&
             isa<ScalarLoadOp, ScalarStoreOp>(op)) {
      // The source CFG binds the width and the full dynamic address expression.
      auto source = contractTag(&op, kAtlasTagCFGSource);
      auto cfg = module->getAttrOfType<DictionaryAttr>(kAtlasCFGContract);
      auto sources = cfg ? cfg.getAs<ArrayAttr>("operations") : ArrayAttr{};
      DictionaryAttr record;
      if (source && sources) for (Attribute a : sources) {
        atlasProofRecord(AtlasProofKind::Tile);
        auto d = dyn_cast<DictionaryAttr>(a);
        if (d && contractI32(d, "id") == source) record = d;
      }
      if (record) {
        if (auto load = dyn_cast<ScalarLoadOp>(op))
          matches = r.kind == "slot_index_load" && load.getKind() == contractString(record,"kind") && load.getDst() == uint32_t(r.reg);
        if (auto store = dyn_cast<ScalarStoreOp>(op))
          matches = r.kind == "slot_index_store" && store.getKind() == contractString(record,"kind") && store.getSrc() == uint32_t(r.reg);
      }
    } else if (auto load = dyn_cast<ScalarLoadOp>(op))
      matches = (((r.kind == "mailbox_load" || r.kind == "slot_load") && load.getKind() == (r.bytes == 4 ? "lw" : r.bytes == 2 ? "lhu" : "lbu")) ||
                 (r.kind == "scale_load" && load.getKind() == "seld")) && load.getDst() == uint32_t(r.reg);
    else if (auto store = dyn_cast<ScalarStoreOp>(op))
      matches = r.kind == "slot_store" && store.getKind() == (r.bytes == 4 ? "sw" : r.bytes == 2 ? "sh" : "sb") && store.getSrc() == uint32_t(r.reg);
    if (!matches)
      return op.emitOpError("tile contract command kind, format, register, or channel mismatch");
    if (isa<DMAOp, DMAWaitOp>(op)) {
      auto transfer = op.getAttrOfType<IntegerAttr>(kAtlasTagDMATransfer);
      if (r.transfer == -1 ? bool(transfer) : contractTag(&op, kAtlasTagDMATransfer) != r.transfer)
        return op.emitOpError("tile contract explicit transfer identity mismatch");
    }
    tags[&op] = value;
  }
  if (auto dmas = module->getAttrOfType<ArrayAttr>(kAtlasDMAContract)) {
    for (const Record &r : records) {
      atlasProofRecord(AtlasProofKind::Tile);
      if (!isDMA(r) || r.transfer < 0) continue;
      for (Attribute a : dmas) {
        atlasProofRecord(AtlasProofKind::Tile);
        auto d = dyn_cast<DictionaryAttr>(a);
        if (!d || contractI32(d,"id") != r.transfer) continue;
        auto span = contractI32(d,"dram_span");
        if ((span || r.dramSpan) && (!span || uint32_t(*span) != r.dramSpan ||
            uint32_t(contractI32(d,"dram_byte").value_or(0)) != r.dramByte ||
            uint32_t(contractI32(d,"size_bytes").value_or(0)) != r.bytes))
          return module.emitOpError("bounded tile interval differs from its DMA source");
      }
    }
  }
  if (seen.count() != records.size())
    return module.emitOpError("tile contract requires exactly one command for every source record");
  if (tags.empty())
    return success();
  assert(ctx.stream && "a tagged tile stream is decoded");
  const AtlasStream &s = *ctx.stream;
  if (failed(checkDependencies(s, records, tags)))
    return failure();
  const auto &bases = ctx.dmaUpperEntry;
  for (size_t block = 0; block < s.starts.size(); ++block) {
    RegValues regs = s.entry[block];
    auto upper = bases[block];
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i) {
      atlasProofTransfer(AtlasProofKind::Tile);
      Operation *op = s.ops[i];
      if (auto config = dyn_cast<DMAConfigOp>(op))
        upper = regs[config.getBaseReg()];
      if (auto found = tags.find(op); found != tags.end()) {
        const Record &r = records[found->second];
        if (isVector(r)) {
          auto load = dyn_cast<VLoadOp>(op);
          unsigned base = load ? load.getBase() : cast<VStoreOp>(op).getBase();
          int64_t offset = (load ? load.getOffsetAttr() : cast<VStoreOp>(op).getOffsetAttr()).getValue().getSExtValue();
          std::optional<uint64_t> address;
          if (regs[base]) {
            // The scalar address ALU wraps at RV32 width. Compare its full
            // result before the LSU masks address bits or drops low words.
            uint32_t word = uint32_t(int64_t(*regs[base]) + offset * 32);
            address = uint64_t(word) * 4;
          }
          if (failed(checkCaptured(op, "tile", "vector VMEM byte address", address, r.vmemByte)))
            return failure();
        } else if (isDMA(r)) {
          auto dma = cast<DMAOp>(op);
          std::optional<uint64_t> address;
          if (regs[dma.getReg()])
            address = uint64_t(*regs[dma.getReg()]) * 4;
          if (failed(checkCaptured(op, "tile", "DRAM upper word", upper, 0)) ||
              failed(checkCaptured(op, "tile", "DMA VMEM byte address", address, r.vmemByte)) ||
              (!r.dramSpan && failed(checkCaptured(op, "tile", "DRAM byte address", regs[dma.getDram()], r.dramByte))) ||
              failed(checkCaptured(op, "tile", "byte length", regs[dma.getSize()], r.bytes)))
            return failure();
        } else if (r.kind == "slot_index_load" || r.kind == "slot_index_store") {
          if (!module->hasAttr(kAtlasCFGContract) || !contractTag(op, kAtlasTagCFGSource))
            return op->emitOpError("indexed slot access requires its source CFG address proof");
        } else if (r.kind == "mailbox_load" || r.kind == "slot_load" || r.kind == "slot_store") {
          auto load = dyn_cast<ScalarLoadOp>(op);
          unsigned base = load ? load.getBase() : cast<ScalarStoreOp>(op).getBase();
          auto offset = load ? load.getOffsetAttr() : cast<ScalarStoreOp>(op).getOffsetAttr();
          std::optional<uint64_t> address;
          if (regs[base]) address = uint32_t(int64_t(*regs[base]) + offset.getValue().getSExtValue());
          if (failed(checkCaptured(op, "tile", "mailbox VMEM byte address", address, r.vmemByte)))
            return failure();
        }
      }
      applyScalar(s.instrs[i], regs);
    }
  }
  return success();
}
