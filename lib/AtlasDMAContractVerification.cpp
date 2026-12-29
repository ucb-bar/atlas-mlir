#include "Atlas/AtlasProofWork.h"
#include "Atlas/AtlasAddressAnalysis.h"
#include "Atlas/AtlasDMAContractVerification.h"
#include "Atlas/AtlasContractAttr.h"
#include "Atlas/AtlasGeneratedArtifact.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasStream.h"
#include "Atlas/AtlasTarget.h"
#include "Atlas/AtlasVerificationContext.h"
#include "Atlas/AtlasVirtualAllocation.h"
#include "Atlas/AtlasVirtualVerification.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include <optional>
#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas::timing;

namespace {
struct Record {
  uint32_t id, channel, stagingWord, dramByte, sizeBytes;
  uint32_t stagingReg, dramReg, sizeReg;
  StringRef direction;
  unsigned launches = 0, waits = 0;
  std::optional<uint32_t> dramValue;
  uint32_t dramSpan = 0;
};

bool validGeometry(const Record &r) {
  return r.id <= 0x7fffffff && r.channel < kAtlasDMAChannels &&
         (r.direction == "load" || r.direction == "store") &&
         validDMATileGeometry(uint64_t(r.stagingWord) * 4, r.dramByte, r.sizeBytes) &&
         r.stagingReg > 0 && r.stagingReg < 32 &&
         r.dramReg > 0 && r.dramReg < 32 &&
         r.sizeReg > 0 && r.sizeReg < 32 &&
         r.stagingReg != r.dramReg && r.stagingReg != r.sizeReg &&
         r.dramReg != r.sizeReg;
}

DictionaryAttr encodeRecord(Builder &builder, const Record &r) {
  SmallVector<NamedAttribute> fields{
      namedI32(builder, "id", r.id), namedI32(builder, "channel", r.channel),
      builder.getNamedAttr("direction", builder.getStringAttr(r.direction)),
      namedI32(builder, "staging_word", r.stagingWord), namedI32(builder, "dram_byte", r.dramByte),
      namedI32(builder, "size_bytes", r.sizeBytes), namedI32(builder, "staging_reg", r.stagingReg),
      namedI32(builder, "dram_reg", r.dramReg), namedI32(builder, "size_reg", r.sizeReg)};
  if (r.dramValue) {
    fields.push_back(namedI32(builder,"dram_value",*r.dramValue));
    fields.push_back(namedI32(builder,"dram_span",r.dramSpan));
  }
  return builder.getDictionaryAttr(fields);
}

FailureOr<Record> parseRecord(ModuleOp module, Attribute attr) {
  auto dictionary = dyn_cast<DictionaryAttr>(attr);
  bool dynamic = dictionary && (dictionary.get("dram_value") || dictionary.get("dram_span"));
  if (!dictionary || dictionary.size() != (dynamic ? 11u : 9u))
    return module.emitOpError("DMA contract record requires exactly the v1 fields");
  Record r{};
  if (failed(readI32Fields<uint32_t>(module, dictionary, "DMA", {
          {"id", &r.id}, {"channel", &r.channel}, {"staging_word", &r.stagingWord},
          {"dram_byte", &r.dramByte}, {"size_bytes", &r.sizeBytes},
          {"staging_reg", &r.stagingReg}, {"dram_reg", &r.dramReg},
          {"size_reg", &r.sizeReg}})))
    return failure();
  auto direction = dyn_cast_or_null<StringAttr>(dictionary.get("direction"));
  if (!direction)
    return module.emitOpError("DMA contract direction requires a string");
  r.direction = direction.getValue();
  if (dynamic) {
    uint32_t id;
    if (failed(readI32Fields<uint32_t>(module,dictionary,"bounded DMA",{
        {"dram_value",&id},{"dram_span",&r.dramSpan}})) || id > 0x7fffffff ||
        r.dramSpan < r.sizeBytes || uint64_t(r.dramByte)+r.dramSpan > (1ULL<<32))
      return module.emitOpError("invalid bounded DMA address fields");
    r.dramValue = id;
  }
  if (!validGeometry(r))
    return module.emitOpError("DMA contract record has invalid v1 geometry or register claims");
  return r;
}
} // namespace

FailureOr<ArrayAttr> mlir::atlas::buildAtlasDMAContract(
    func::FuncOp function, ArrayRef<VirtualDMAAssignment> assignments) {
  if (failed(verifyAtlasDMAAllocation(function, assignments)))
    return failure();
  SmallVector<Record> records;
  for (const VirtualDMAAssignment &assignment : assignments) {
    Operation *source = assignment.transfer.getDefiningOp();
    bool load = isa<VirtualDMALoadFP8Op, VirtualDMALoadBF16Op, VirtualDMALoadSlotOp>(source);
    bool bf16 = isa<VirtualDMALoadBF16Op, VirtualDMAStoreBF16Op, VirtualDMAStoreBF16SliceOp>(source);
    // Proven from source SSA only, never planned commands; additions wrap in RV32.
    auto transfer = virtualDMATransfer(source);
    Value addressValue = transfer->dram->get();
    auto address = provenI32AddressSpan(addressValue,source);
    auto size = provenI32(transfer->size->get());
    if (!address || !size)
      return source->emitOpError("DMA contract requires proven wrapping-i32 source address and size");
    const DMATransferPlacement &p = assignment.placement;
    Record r{p.id, p.channel, p.stagingWord, address->first, *size,
             p.stagingReg, p.dramReg, p.sizeReg, load ? "load" : "store"};
    bool slice = isa<VirtualDMAStoreBF16SliceOp>(source);
    if (slice && (transfer->tileByteOffset != 0 && transfer->tileByteOffset != kAtlasRegisterBytes))
      return source->emitOpError("DMA contract source offset must select a BF16 register half");
    if (!*size || *size > (bf16 && !slice ? kAtlasBF16TileBytes : kAtlasRegisterBytes) || *size % 32 || !validGeometry(r))
      return source->emitOpError("DMA contract source must describe an aligned bounded tile prefix in the supported 32-bit address range");
    if (!provenI32(addressValue)) {
      auto id = atlasCFGValueID(addressValue);
      uint64_t span = uint64_t(address->last)-address->first+*size;
      if (!id || uint64_t(address->last)+*size > (1ULL<<32) || span > UINT32_MAX)
        return source->emitOpError("bounded DMA requires an in-range source scalar identity");
      r.dramValue = *id;
      r.dramSpan = span;
    }
    records.push_back(r);
  }
  llvm::sort(records, [](const Record &a, const Record &b) { return a.id < b.id; });
  Builder builder(function.getContext());
  SmallVector<Attribute> encoded;
  for (const Record &record : records)
    encoded.push_back(encodeRecord(builder, record));
  return builder.getArrayAttr(encoded);
}

LogicalResult mlir::atlas::verifyAtlasGeneratedDMAContract(
    const AtlasVerificationContext &ctx) {
  atlasProofInvocation(AtlasProofKind::DMA);
  assert(ctx.generated && "the structural stage checks transfer tags and launch/wait pairing");
  ModuleOp module = ctx.module;
  if (failed(requireAtlasGeneratedArtifact(module)))
    return failure();
  auto array = dyn_cast<ArrayAttr>(module->getAttr(kAtlasDMAContract));
  if (!array)
    return module.emitOpError("generated resource contract requires an atlas.virtual_dma_contract array");
  llvm::DenseMap<uint32_t, Record> records;
  std::optional<uint32_t> previous;
  for (Attribute attr : array) {
    atlasProofRecord(AtlasProofKind::DMA);
    auto record = parseRecord(module, attr);
    if (failed(record))
      return failure();
    if (previous && record->id <= *previous)
      return module.emitOpError("DMA contract ids must be unique and sorted");
    previous = record->id;
    records[record->id] = *record;
  }

  llvm::DenseMap<Operation *, uint32_t> tagged;
  for (Operation &op : module.getBody()->getOperations()) {
    atlasProofRecord(AtlasProofKind::DMA);
    auto id = contractTag(&op, kAtlasTagDMATransfer);
    if (!id)
      continue;
    uint32_t value = uint32_t(*id);
    auto found = records.find(value);
    if (found == records.end())
      return op.emitOpError("DMA contract has no source record for transfer id ") << value;
    Record &r = found->second;
    if (auto dma = dyn_cast<DMAOp>(op)) {
      ++r.launches;
      if (dma.getChannel() != r.channel || dma.getDirection() != r.direction ||
          dma.getReg() != r.stagingReg || dma.getDram() != r.dramReg ||
          dma.getSize() != r.sizeReg)
        return op.emitOpError("DMA contract launch direction, channel, or helper register mismatch");
      tagged[&op] = value;
    } else {
      ++r.waits;
      if (cast<DMAWaitOp>(op).getChannel() != r.channel)
        return op.emitOpError("DMA contract wait channel mismatch");
    }
  }
  for (auto &entry : records)
    if (entry.second.launches != 1 || entry.second.waits != 1)
      return module.emitOpError("DMA contract requires exactly one tagged launch and wait for transfer id ")
             << entry.first;
  if (tagged.empty())
    return success();

  assert(ctx.stream && "a tagged DMA stream is decoded");
  const AtlasStream &s = *ctx.stream;
  const auto &bases = ctx.dmaUpperEntry;
  for (size_t block = 0; block < s.starts.size(); ++block) {
    RegValues regs = s.entry[block];
    auto base = bases[block];
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i) {
      atlasProofTransfer(AtlasProofKind::DMA);
      Operation *op = s.ops[i];
      if (auto config = dyn_cast<DMAConfigOp>(op))
        base = regs[config.getBaseReg()];
      if (auto found = tagged.find(op); found != tagged.end()) {
        const Record &r = records.find(found->second)->second;
        // Exact captured values also ensure RTL masking/alignment cannot turn
        // a different command into a silently shortened or shifted transfer.
        if (failed(checkCaptured(op, "DMA", "DRAM upper word", base, 0)) ||
            failed(checkCaptured(op, "DMA", "staging word", regs[r.stagingReg], r.stagingWord)) ||
            (!r.dramValue && failed(checkCaptured(op, "DMA", "DRAM byte address", regs[r.dramReg], r.dramByte))) ||
            failed(checkCaptured(op, "DMA", "byte length", regs[r.sizeReg], r.sizeBytes)))
          return failure();
      }
      applyScalar(s.instrs[i], regs);
    }
  }
  return success();
}

namespace {
struct Span {
  std::optional<uint64_t> start;
  std::optional<uint32_t> bytes;
  bool write;
};

struct Transfer {
  DMAOp launch;
  Span vmem, dram;
};

// AtlasCore slices wordAddr[18:3]; DMA and LSU then address 32-byte lines.
uint64_t vmemStart(uint32_t wordAddress) {
  return uint64_t((wordAddress >> 3) & 0xffff) * 32;
}

std::string describe(const Span &span) {
  return std::string(span.write ? "write" : "read") + " byte start=" +
         (span.start ? std::to_string(*span.start) : "unknown") + " bytes=" +
         (span.bytes ? std::to_string(*span.bytes) : "unknown");
}

LogicalResult compare(Operation *op, const Span &a, const Span &b,
                      StringRef space, DMAOp launch) {
  if (!a.write && !b.write)
    return success();
  bool unknown = !a.start || !b.start || !a.bytes || !b.bytes;
  // Unsigned distances avoid constructing an overflowing interval endpoint.
  if (unknown || uint64_t(*a.start - *b.start) < *b.bytes ||
      uint64_t(*b.start - *a.start) < *a.bytes) {
    auto diagnostic = op->emitOpError(
        unknown ? "cannot prove DMA memory disjointness in "
                : "DMA memory conflict in ");
    diagnostic << space << ": access {" << describe(a) << "}, pending {"
               << describe(b) << "}";
    diagnostic.attachNote(launch.getLoc())
        << "captured DMA launch on channel " << launch.getChannel();
    return failure();
  }
  return success();
}
} // namespace

LogicalResult mlir::atlas::verifyAtlasGeneratedDMAMemory(
    const AtlasVerificationContext &ctx) {
  atlasProofInvocation(AtlasProofKind::DMA);
  if (!ctx.hasDMA)
    return success();
  assert(ctx.stream && "a DMA stream is decoded");
  const AtlasStream &s = *ctx.stream;
  const auto &bases = ctx.dmaUpperEntry;
  // Transfers stay in flight across a block boundary only into and out of an
  // analyzed loop (AtlasStream::dmaMayCross), so this block's pending transfers
  // are the ones the block before it ended with.
  std::vector<Transfer> pending;
  // A DMA window in VMEM banks 3-5 aliases the program's own memory, so a
  // program using it must keep every VMEM access in banks 0-2. DMA and vector
  // accesses must be proven there. A scalar access with an unknown address is
  // a spill-slot access, which the buffer contract bounds to the fixed spill
  // frame, so that frame must end in bank 2.
  bool vmemBusWindow = false;
  auto busBase = [&](Operation *op) {
    for (StringRef name : {"atlas.input_dram_base", "atlas.output_dram_base", "atlas.control_dram_base"})
      if (auto value = op->getAttrOfType<IntegerAttr>(name))
        vmemBusWindow |= value.getInt() >= 0 && atlasVmemBusSpan(uint64_t(value.getInt()), 1);
  };
  ModuleOp module = ctx.module;
  busBase(module);
  module.walk([&](func::FuncOp function) { busBase(function); });
  Operation *highVmem = nullptr;
  auto programVmem = [&](Operation *op, const Span &span) {
    if (!highVmem && (!span.start || !span.bytes || *span.start + *span.bytes > kAtlasProgramVmemBytes))
      highVmem = op;
  };
  for (size_t block = 0; block < s.starts.size(); ++block) {
    RegValues regs = s.entry[block];
    auto base = bases[block];
    if (const AtlasLoop *loop = s.loop(block)) {
      const std::optional<AtlasVmemAccess> &touched = s.factsOf(*loop).access;
      // Its addresses change with each iteration, so what it touches over all
      // of them stands for each of its instructions; unknown, it may be
      // anywhere.
      llvm::SmallVector<Span, 2> accesses;
      if (!touched) {
        accesses = {{std::nullopt, std::nullopt, false}, {std::nullopt, std::nullopt, true}};
      } else {
        for (auto [range, write] : {std::pair{touched->reads, false}, std::pair{touched->writes, true}})
          if (!range.empty())
            accesses.push_back({range.begin, uint32_t(range.end - range.begin), write});
      }
      for (const Span &access : accesses)
        programVmem(s.ops[loop->begin], access);
      for (const Span &access : accesses)
        for (Transfer &other : pending)
          if (failed(compare(s.ops[loop->begin], access, other.vmem, "VMEM", other.launch)))
            return failure();
    }
    for (size_t i = s.starts[block]; i < s.blockEnd(block); ++i) {
      atlasProofTransfer(AtlasProofKind::DMA);
      Operation *op = s.ops[i];
      if (auto config = dyn_cast<DMAConfigOp>(op)) {
        base = regs[config.getBaseReg()];
      } else if (auto dma = dyn_cast<DMAOp>(op)) {
        bool store = dma.getDirection() == "store";
        Transfer transfer{dma, {std::nullopt, std::nullopt, !store},
                          {std::nullopt, std::nullopt, store}};
        // AtlasCore truncates size to 13 bits; DMA.scala uses floor(size/32).
        if (auto size = regs[dma.getSize()]) {
          uint32_t bytes = (*size & 0x1fff) & ~uint32_t(31);
          if (!bytes)
            return op->emitOpError("DMA memory transfer has zero complete beats");
          transfer.vmem.bytes = transfer.dram.bytes = bytes;
        }
        if (auto address = regs[dma.getReg()])
          transfer.vmem.start = vmemStart(*address);
        // TileLinkAdapter aligns requests down to 32 bytes, then narrows to
        // negotiated addressBits. Only the bounded zero-upper ABI is qualified
        // here; different unqualified upper words cannot prove disjointness.
        if (base && *base == 0 && regs[dma.getDram()])
          transfer.dram.start = uint64_t(*regs[dma.getDram()]) & ~uint64_t(31);
        if (transfer.dram.start && transfer.dram.bytes &&
            *transfer.dram.start + *transfer.dram.bytes > (uint64_t(1) << 32))
          transfer.dram.start.reset();
        if (transfer.vmem.start && transfer.vmem.bytes &&
            *transfer.vmem.start + *transfer.vmem.bytes > kAtlasVmemBytes)
          return op->emitOpError("DMA memory transfer exceeds VMEM capacity");
        if (transfer.dram.start)
          vmemBusWindow |= atlasVmemBusSpan(*transfer.dram.start, 1);
        programVmem(op, transfer.vmem);
        for (Transfer &other : pending)
          if (failed(compare(op, transfer.vmem, other.vmem, "VMEM", other.launch)) ||
              failed(compare(op, transfer.dram, other.dram, "DRAM", other.launch)))
            return failure();
        pending.push_back(transfer);
      } else if (auto wait = dyn_cast<DMAWaitOp>(op)) {
        auto found = llvm::find_if(pending, [&](Transfer &transfer) {
          return transfer.launch.getChannel() == wait.getChannel();
        });
        if (found == pending.end())
          return op->emitOpError("DMA memory wait has no captured transfer");
        pending.erase(found);
      } else if (isa<VLoadOp, VStoreOp>(op)) {
        const Instr &in = s.instrs[i];
        Span access{std::nullopt, kAtlasRegisterBytes, isa<VStoreOp>(op)};
        if (auto address = regs[in.rs1]) {
          // ScalarDecoder shifts signed imm12 by 5 WORDS, then RV32 ADD wraps.
          uint32_t word = *address +
                          uint32_t(signExtend(in.imm, 12) * 32);
          access.start = vmemStart(word);
          // LSU accepts aligned 1KiB vectors contained in one 256KiB bank.
          if (*access.start % kAtlasRegisterBytes ||
              *access.start + kAtlasRegisterBytes > kAtlasVmemBytes ||
              *access.start / kVmemBankBytes !=
                  (*access.start + kAtlasRegisterBytes - 1) / kVmemBankBytes)
            return op->emitOpError("vector DMA memory access has invalid VMEM span");
        }
        programVmem(op, access);
        for (Transfer &other : pending)
          if (failed(compare(op, access, other.vmem, "VMEM", other.launch)))
            return failure();
      }
      OpClass kind = s.instrs[i].op->opClass;
      if (kind == OpClass::ScalarLoad || kind == OpClass::ScalarStore) {
        ScalarAccess touched = scalarAccess(s.instrs[i], regs);
        if (touched.first)
          programVmem(op, {*touched.first >= 0 ? std::optional<uint64_t>(*touched.first) : std::nullopt,
                           uint32_t(touched.bytes), touched.write});
      }
      // Only scalar ALU operations yield constants. Loads, AUIPC and link
      // results conservatively become unknown; SELI leaves scalar regs alone.
      applyScalar(s.instrs[i], regs);
    }
    if (!pending.empty() && !s.dmaMayCross(block))
      return pending.front().launch.emitOpError(
          "DMA memory transfer crosses a basic-block boundary");
  }
  if (vmemBusWindow && highVmem)
    return highVmem->emitOpError("program VMEM access must be proven below ")
           << kAtlasProgramVmemBytes << " bytes when DMA uses the VMEM bank 3-5 window";
  const FixedResourcePlacement fixed = VirtualAllocationPlan().fixed();
  if (vmemBusWindow && uint64_t(fixed.spillWord) + fixed.spillWindowWords > kAtlasProgramVmemBytes / 4)
    return module.emitOpError("spill frame must end below ")
           << kAtlasProgramVmemBytes << " bytes when DMA uses the VMEM bank 3-5 window";
  return success();
}
