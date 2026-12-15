// Bind a functional tile graph to the Atlas DRAM ABI and versioned MXU state.
// The existing allocator, scheduler and ISA lowerer consume this virtual IR.
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasOps.h"
#include "AtlasTile/AtlasTile.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas_tile;

namespace {
bool isTile(Type type, bool bf16) {
  auto t = dyn_cast<RankedTensorType>(type);
  return t && t.getShape() == ArrayRef<int64_t>({kAtlasTileSide, kAtlasTileSide}) && !t.getEncoding() &&
         (bf16 ? t.getElementType().isBF16() : isa<Float8E4M3FNType>(t.getElementType()));
}

llvm::json::Object abiSlot(unsigned index, uint64_t address, bool bf16) {
  return llvm::json::Object{{"index", index}, {"address", address},
          {"bytes", bf16 ? kAtlasBF16TileBytes : kAtlasRegisterBytes},
          {"dtype", bf16 ? "bf16" : "fp8_e4m3fn"},
          {"layout", bf16 ? "bf16_column_halves" : "row_major"}};
}

LogicalResult selectedReuse(ModuleOp module, ArrayRef<Operation *> tiles,
                            llvm::DenseMap<unsigned, unsigned> &weightProducer,
                            llvm::DenseMap<unsigned, unsigned> &partialProducer) {
  auto attr = module->getAttr("merlin_iface.tile_reuse");
  if (!attr)
    return success();
  auto requests = dyn_cast<ArrayAttr>(attr);
  if (!requests)
    return module.emitError("tile reuse must be an array");
  for (Attribute request : requests) {
    auto row = dyn_cast<DictionaryAttr>(request);
    if (!row)
      return module.emitError("malformed tile reuse request");
    auto kind = row.getAs<StringAttr>("kind");
    auto producer = row.getAs<IntegerAttr>("producer");
    auto consumer = row.getAs<IntegerAttr>("consumer");
    auto mapping = row.getAs<StringAttr>("mapping");
    auto target = row.getAs<StringAttr>("unit");
    if (!kind || !mapping || !target || target.getValue() != "atlas" || !producer || !consumer ||
        !producer.getValue().isIntN(63) || !consumer.getValue().isIntN(63))
      return module.emitError("invalid Atlas residency request");
    auto from = producer.getValue().getZExtValue();
    auto to = consumer.getValue().getZExtValue();
    if (from >= to || to >= tiles.size() || from + 1 != to)
      return module.emitError("Atlas residency requires adjacent tiles");
    auto *first = tiles[from];
    auto *next = tiles[to];
    if (kind.getValue() == "retain_weight" && mapping.getValue() == "mxu0_matmul") {
      if (!isa<MXU0MatmulOp>(first) || !isa<MXU0MatmulOp>(next) ||
          first->getOperand(1) != next->getOperand(1) || !weightProducer.try_emplace(to, from).second)
        return module.emitError("MXU0 residency requires adjacent products with the same weight");
    } else if (kind.getValue() == "retain_rounded_partial" && mapping.getValue() == "mxu1_matmul") {
      if (!isa<MXU1MatmulOp>(first) || !isa<MXU1MatmulOp>(next) || next->getNumOperands() != 3 ||
          next->getOperand(2) != first->getResult(0) || !first->getResult(0).hasOneUse() ||
          !partialProducer.try_emplace(to, from).second)
        return module.emitError("MXU1 residency requires a single-use BF16 partial");
    } else {
      return module.emitError("unsupported Atlas residency kind or mapping");
    }
  }
  return success();
}

struct TileToVirtual : PassWrapper<TileToVirtual, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileToVirtual)
  TileToVirtual() = default;
  TileToVirtual(const TileToVirtual &other) : PassWrapper(other) {}
  Option<std::string> abiReport{*this, "abi-report", llvm::cl::desc("Write the entry's DRAM ABI JSON")};
  Option<uint64_t> windowBase{*this, "window-base", llvm::cl::init(AtlasBoundaryABI::kTileInputBase),
                              llvm::cl::desc("Start of the selected device window")};
  Option<std::string> readout{*this, "authored-readout",
                              llvm::cl::desc("Packed contraction boundary and terminal arithmetic")};
  Option<unsigned> loadSides{*this, "load-sides", llvm::cl::init(0),
                             llvm::cl::desc("Resident side slots initialized by this image (bit mask)")};
  Option<unsigned> tileCount{*this, "tile-count", llvm::cl::init(1),
                             llvm::cl::desc("Consecutive packed tiles streamed by one counted loop")};
  StringRef getArgument() const final { return "lower-atlas-tile-to-virtual"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AtlasDialect, arith::ArithDialect, cf::ControlFlowDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !isa<func::FuncOp>(module.getBody()->front())) {
      module.emitError("one functional tile entry required per program image");
      return signalPassFailure();
    }
    auto source = cast<func::FuncOp>(module.getBody()->front());
    if (!llvm::hasSingleElement(source.getBody()) ||
        !isa<func::ReturnOp>(source.front().getTerminator()) ||
        source.getNumResults() == 0) {
      source.emitError("expected a single tile block with returned BF16 results");
      return signalPassFailure();
    }
    SmallVector<Operation *> tiles;
    for (Operation &operation : source.front().without_terminator()) {
      if (!isa<MXU0MatmulOp, MXU1MatmulOp>(operation)) {
        operation.emitError("unexpected operation in physical tile graph");
        return signalPassFailure();
      }
      tiles.push_back(&operation);
    }
    llvm::DenseMap<unsigned, unsigned> weightProducer, partialProducer;
    if (failed(selectedReuse(module, tiles, weightProducer, partialProducer)))
      return signalPassFailure();
    llvm::DenseSet<unsigned> retainedPartials;
    for (const auto &entry : partialProducer)
      retainedPartials.insert(entry.second);
    auto ret = cast<func::ReturnOp>(source.front().getTerminator());
    const bool packed = !readout.empty();
    const bool scoreScale = readout == "qk_scale";
    if (loadSides >= (1u << kAtlasContractionSideSlots) || (!packed && loadSides) || !tileCount ||
        (!packed && tileCount != 1) ||
        (packed &&
        ((scoreScale && source.getNumResults() != 1) ||
         !llvm::all_of(ret.getOperands(), [](Value v) { return isa_and_nonnull<MXU0MatmulOp, MXU1MatmulOp>(v.getDefiningOp()); }) ||
         (readout != "partial" && readout != "scale" && readout != "bias" && !scoreScale)))) {
      source.emitError("invalid authored contraction readout");
      return signalPassFailure();
    }
    const unsigned sideCount = readout == "bias" ? 2 : (readout == "scale" || scoreScale);
    AtlasBoundaryABI abi;
    abi.inputBase = windowBase;
    abi.inputSlots = source.getNumArguments();
    abi.outputSlots = source.getNumResults() * tileCount;
    SmallVector<uint64_t> addresses;
    uint64_t cursor = abi.inputBase;
    llvm::json::Array inputs, outputs, sideLoads;
    for (unsigned tile = 0; tile < tileCount; ++tile)
      for (auto arg : source.getArguments()) {
        if (!isTile(arg.getType(), false) && !isTile(arg.getType(), true)) {
          source.emitError("invalid physical tile argument");
          return signalPassFailure();
        }
        const bool wide = isTile(arg.getType(), true);
        if (!tile)
          addresses.push_back(cursor);
        inputs.push_back(abiSlot(inputs.size(), cursor, wide));
        cursor += packed && !wide ? kAtlasRegisterBytes : kAtlasBF16TileBytes;
      }
    const uint64_t inputStride = (cursor - abi.inputBase) / tileCount;
    SmallVector<uint64_t, kAtlasContractionSideSlots> sideAddresses(kAtlasContractionSideSlots);
    for (unsigned index = 0; index < kAtlasContractionSideSlots; ++index) {
      if (!(loadSides & (1u << index)))
        continue;
      sideAddresses[index] = cursor;
      sideLoads.push_back(llvm::json::Object{{"slot", index}, {"address", cursor}});
      inputs.push_back(llvm::json::Object{
          {"index", inputs.size()}, {"address", cursor}, {"bytes", kAtlasContractionSideBytes},
          {"dtype", "bf16"}, {"layout", "channels"}});
      cursor += kAtlasContractionSideBytes;
    }
    abi.outputBase = cursor;
    if (abi.inputBase >= (uint64_t(1) << 32) ||
        abi.inputBase % kAtlasBF16TileBytes ||
        (packed ? !atlasDMAMemorySpan(abi.inputBase, abi.outputEnd() - abi.inputBase)
                : failed(abi.verifySpans(source, false)))) {
      source.emitError("tile entry requires an aligned, backed device window");
      return signalPassFailure();
    }
    for (auto type : source.getResultTypes())
      if (!isTile(type, true)) {
        source.emitError("expected BF16 result tiles");
        return signalPassFailure();
      }
    for (unsigned i = 0; i < abi.outputSlots; ++i)
      outputs.push_back(abiSlot(i, abi.outputAddress(i), true));
    std::string name = source.getName().str();
    Location loc = source.getLoc();
    OpBuilder b(source);
    auto token = VirtualStateType::get(b.getContext());
    auto fp8 = VirtualFP8Type::get(b.getContext());
    auto bf16 = VirtualBF16Type::get(b.getContext());
    auto lowered = func::FuncOp::create(b, loc, name, b.getFunctionType({}, {token}));
    lowered->setAttr("atlas.input_dram_base", b.getI64IntegerAttr(abi.inputBase));
    lowered->setAttr("atlas.output_dram_base", b.getI64IntegerAttr(abi.outputBase));
    if (packed) {
      // Independent output tiles of one image occupy consecutive BF16 frames,
      // repeated for each streamed tile.
      lowered->setAttr("atlas.output_dram_bytes",
                       b.getI64IntegerAttr(int64_t(tileCount) * source.getNumResults() * kAtlasBF16TileBytes));
      lowered->setAttr("atlas.contraction_side_frame", b.getUnitAttr());
    }
    if (!module->hasAttr("atlas.explicit_partial_residency"))
      lowered->setAttr("atlas.retain_bf16_accumulators", b.getUnitAttr());
    if (llvm::any_of(tiles, [](Operation *op) { return isa<MXU0MatmulOp>(op); }))
      lowered->setAttr("atlas.explicit_weight_residency", b.getUnitAttr());
    b.setInsertionPointToStart(lowered.addEntryBlock());
    Value state = VirtualStartOp::create(b, loc, token).getNext();
    auto slot = [&](StringRef kind, unsigned words, int32_t word, StringRef purpose, bool pinned) {
      return VirtualSlotOp::create(b, loc, VirtualSpillType::get(b.getContext()), kind,
                                  words, word, purpose, pinned).getSlot();
    };
    SmallVector<Value, kAtlasContractionSideSlots> sideSlots;
    for (unsigned index = 0; packed && index < kAtlasContractionSideSlots; ++index)
      sideSlots.push_back(slot("bf16", kAtlasBF16TileWords,
          kAtlasContractionSideWord + index * kAtlasBF16TileWords,
          loadSides & (1u << index) ? "contraction_side_init" : "contraction_side", true));
    Value scoreScratch = scoreScale ? slot("bf16", kAtlasBF16TileWords, -1, "scratch", false) : Value();
    llvm::DenseMap<Value, Value> results;
    SmallVector<Value> weights, partials;
    auto constant = [&](uint64_t value) {
      return arith::ConstantIntOp::create(b, loc, int64_t(value), 32).getResult();
    };
    if (loadSides) {
      Value channels = slot("fp8", kAtlasRegisterWords, -1, "scratch", false);
      Value rows = slot("bf16", kAtlasBF16TileWords, -1, "scratch", false);
      Value initialized = VirtualVPUSplatOp::create(b, loc, bf16, 0).getDst();
      constexpr unsigned rowBytes = kAtlasContractionSideBytes / 2;
      constexpr unsigned rowWords = rowBytes / 4;
      constexpr unsigned rowsPerIteration = 4;
      static_assert(kAtlasTileSide % rowsPerIteration == 0);
      for (auto [index, address] : llvm::enumerate(sideAddresses)) {
        if (!address)
          continue;
        auto load = VirtualDMALoadFP8Op::create(b, loc, token, fp8, state,
            constant(address), constant(kAtlasContractionSideBytes));
        state = VirtualSaveOp::create(b, loc, token, load.getNext(), channels, load.getValue()).getNext();
        state = VirtualSaveOp::create(b, loc, token, state, rows, initialized).getNext();
        for (unsigned half = 0; half < kAtlasBF16TileBytes / kAtlasRegisterBytes; ++half) {
          SmallVector<Value, rowWords> words;
          for (unsigned byte = 0; byte < rowBytes; byte += 4) {
            auto word = VirtualSlotLoadOp::create(b, loc, token, b.getI32Type(), state, channels,
                "lw", half * rowBytes + byte, Value());
            state = word.getNext();
            words.push_back(word.getValue());
          }
          auto appendBlock = [&]() {
            auto *block = new Block();
            lowered.getBody().push_back(block);
            block->addArgument(token, loc);
            return block;
          };
          Block *header = appendBlock(), *body = appendBlock(), *exit = appendBlock();
          Value row = header->addArgument(b.getI32Type(), loc);
          Value rowIndex = header->addArgument(b.getI32Type(), loc);
          auto zero = constant(0), one = constant(1);
          auto count = constant(kAtlasTileSide / rowsPerIteration);
          auto stride = constant(rowWords * rowsPerIteration);
          cf::BranchOp::create(b, loc, header, ValueRange{state, zero, zero});
          b.setInsertionPointToStart(header);
          auto more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, row, count);
          cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)},
                                  exit, ValueRange{header->getArgument(0)});
          b.setInsertionPointToStart(body);
          state = body->getArgument(0);
          for (unsigned r = 0; r < rowsPerIteration; ++r)
            for (auto [i, word] : llvm::enumerate(words))
              state = VirtualSlotStoreOp::create(b, loc, token, state, rows, word, "sw",
                  half * kAtlasRegisterBytes + r * rowBytes + i * 4, rowIndex).getNext();
          Value next = arith::AddIOp::create(b, loc, row, one);
          Value nextIndex = arith::AddIOp::create(b, loc, rowIndex, stride);
          cf::BranchOp::create(b, loc, header, ValueRange{state, next, nextIndex});
          b.setInsertionPointToStart(exit);
          state = exit->getArgument(0);
        }
        auto read = VirtualRestoreOp::create(b, loc, token, bf16, state, rows);
        state = VirtualSaveOp::create(b, loc, token, read.getNext(), sideSlots[index], read.getValue()).getNext();
      }
    }
    Value inputPointer, outputPointer;
    Block *tileExit = nullptr;
    if (tileCount > 1) {
      auto *header = new Block(), *body = new Block();
      tileExit = new Block();
      for (auto *block : {header, body}) {
        lowered.getBody().push_back(block);
        block->addArgument(token, loc);
      }
      tileExit->addArgument(token, loc);
      Value index = header->addArgument(b.getI32Type(), loc);
      inputPointer = header->addArgument(b.getI32Type(), loc);
      outputPointer = header->addArgument(b.getI32Type(), loc);
      cf::BranchOp::create(b, loc, header,
                           ValueRange{state, constant(0), constant(abi.inputBase), constant(abi.outputBase)});
      b.setInsertionPointToStart(header);
      auto more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, index, constant(tileCount));
      cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)},
                              tileExit, ValueRange{header->getArgument(0)});
      b.setInsertionPointToStart(body);
      state = body->getArgument(0);
    }
    auto streamed = [&](Value pointer, uint64_t address, uint64_t base) -> Value {
      if (!pointer)
        return constant(address);
      if (address == base)
        return pointer;
      return arith::AddIOp::create(b, loc, pointer, constant(address - base));
    };
    auto loadBF16 = [&](unsigned index) {
      auto load = VirtualDMALoadBF16Op::create(b, loc, token, bf16, state,
                                              streamed(inputPointer, addresses[index], abi.inputBase),
                                              constant(kAtlasBF16TileBytes));
      state = load.getNext();
      return load.getValue();
    };
    // A packed FP8 operand shared by consecutive independent output tiles
    // (one weight panel) is transferred once and reused by each product.
    llvm::DenseMap<unsigned, Value> packedFP8;
    // Load arguments at their actual uses. Repeated read-only weight requests
    // carry the same ABI index for the native immutable-weight reuse pass.
    auto valueOf = [&](Value v) -> Value {
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        unsigned i = arg.getArgNumber();
        if (packed) {
          if (isTile(v.getType(), true))
            return loadBF16(i);
          if (Value loaded = packedFP8.lookup(i))
            return loaded;
          auto load = VirtualDMALoadFP8Op::create(b, loc, token, fp8, state,
                                                streamed(inputPointer, addresses[i], abi.inputBase),
                                                constant(kAtlasRegisterBytes));
          state = load.getNext();
          packedFP8[i] = load.getValue();
          return load.getValue();
        }
        if (isTile(v.getType(), true)) {
          auto load = VirtualInputBF16Op::create(b, loc, token, bf16, state, i);
          state = load.getNext();
          return load.getValue();
        }
        auto load = VirtualInputFP8Op::create(b, loc, token, fp8, state, i);
        state = load.getNext();
        return load.getValue();
      }
      return results.lookup(v);
    };
    for (auto [index, tile] : llvm::enumerate(tiles)) {
      unsigned unit = isa<MXU0MatmulOp>(tile) ? 0 : 1;
      auto wType = VirtualMXUWeightType::get(b.getContext(), unit);
      auto aType = VirtualMXUAccType::get(b.getContext(), unit);
      loc = tile->getLoc();
      Value activation = valueOf(tile->getOperand(0));
      Value weight;
      if (auto previous = weightProducer.find(index); previous != weightProducer.end()) {
        weight = weights[previous->second];
      } else {
        Value sourceWeight = valueOf(tile->getOperand(1));
        auto load = VirtualMXULoadWeightOp::create(b, loc, token, wType, state, sourceWeight, unit);
        state = load.getNext();
        weight = load.getWeight();
      }
      weights.push_back(weight);
      Value acc;
      if (tile->getNumOperands() == 3) {
        if (auto retained = partialProducer.find(index); retained != partialProducer.end()) {
          acc = partials[retained->second];
        } else {
          auto previous = valueOf(tile->getOperand(2));
          auto seed = VirtualMXULoadAccBF16Op::create(b, loc, token, aType, state, previous, unit);
          state = seed.getNext();
          acc = seed.getAcc();
        }
        auto step = VirtualMXUAccumulateOp::create(b, loc, token, aType, state,
                                                   activation, weight, acc);
        state = step.getNext();
        acc = step.getNextAcc();
      } else {
        auto reset = VirtualMXUResetOp::create(b, loc, token, aType, state, activation, weight);
        state = reset.getNext();
        acc = reset.getAcc();
      }
      partials.push_back(acc);
      if (!retainedPartials.contains(index)) {
        auto read = VirtualMXUReadoutBF16Op::create(b, loc, token, bf16, state, acc);
        state = read.getNext();
        results[tile->getResult(0)] = read.getValue();
      }
    }
    auto side = [&](unsigned index) -> Value {
      auto load = VirtualRestoreOp::create(b, loc, token, bf16, state, sideSlots[index]);
      state = load.getNext();
      return load.getValue();
    };
    for (auto [i, operand] : llvm::enumerate(ret.getOperands())) {
      auto value = valueOf(operand);
      if (sideCount) {
        auto scale = side(0);
        value = VirtualVPUBinaryOp::create(b, loc, bf16, value, scale, b.getStringAttr("mul")).getDst();
      }
      if (sideCount == 2) {
        auto bias = side(1);
        value = VirtualVPUBinaryOp::create(b, loc, bf16, value, bias, b.getStringAttr("add")).getDst();
      }
      if (scoreScale) {
        // A finite widened BF16 word with exponent >= 4 scales exactly by
        // 2^-3. Send inadmissible words through the existing readout refusal.
        state = VirtualSaveOp::create(b, loc, token, state, scoreScratch, value).getNext();
        auto *header = new Block(), *body = new Block(), *exit = new Block();
        for (auto *block : {header, body, exit}) {
          lowered.getBody().push_back(block);
          block->addArgument(token, loc);
        }
        Value index = header->addArgument(b.getI32Type(), loc);
        auto zero = constant(0), one = constant(1), size = constant(kAtlasBF16TileWords);
        auto signMask = constant(0x8000), magnitudeMask = constant(0x7fff);
        auto minimum = constant(0x0200), range = constant(0x7f80 - 0x0200);
        auto delta = constant(0x0180), rejected = constant(0x7fc0);
        cf::BranchOp::create(b, loc, header, ValueRange{state, zero});
        b.setInsertionPointToStart(header);
        auto more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, index, size);
        cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)},
                                exit, ValueRange{header->getArgument(0)});
        b.setInsertionPointToStart(body);
        state = body->getArgument(0);
        auto pair = VirtualSlotLoadOp::create(b, loc, token, b.getI32Type(), state, scoreScratch, "lw", 0, index);
        auto andBits = [&](Value a, Value d) -> Value { return arith::AndIOp::create(b, loc, a, d); };
        auto orBits = [&](Value a, Value d) -> Value { return arith::OrIOp::create(b, loc, a, d); };
        auto sub = [&](Value a, Value d) -> Value { return arith::SubIOp::create(b, loc, a, d); };
        auto mask = [&](arith::CmpIPredicate kind, Value a, Value d) -> Value {
          Value bit = arith::CmpIOp::create(b, loc, kind, a, d);
          return sub(zero, arith::ExtUIOp::create(b, loc, b.getI32Type(), bit));
        };
        auto scaleWord = [&](Value word) -> Value {
          Value magnitude = andBits(word, magnitudeMask);
          Value normal = mask(arith::CmpIPredicate::ult, sub(magnitude, minimum), range);
          Value signedZero = mask(arith::CmpIPredicate::eq, magnitude, zero);
          Value exceptional = arith::XOrIOp::create(b, loc, orBits(normal, signedZero), constant(0xffffffff));
          return orBits(andBits(word, signMask),
                        orBits(andBits(sub(magnitude, delta), normal), andBits(rejected, exceptional)));
        };
        Value shift = constant(16);
        Value low = scaleWord(pair.getValue());
        Value high = scaleWord(arith::ShRUIOp::create(b, loc, pair.getValue(), shift));
        Value scaled = orBits(low, arith::ShLIOp::create(b, loc, high, shift));
        state = VirtualSlotStoreOp::create(b, loc, token, pair.getNext(), scoreScratch, scaled, "sw", 0, index).getNext();
        Value next = arith::AddIOp::create(b, loc, index, one);
        cf::BranchOp::create(b, loc, header, ValueRange{state, next});
        b.setInsertionPointToStart(exit);
        auto restored = VirtualRestoreOp::create(b, loc, token, bf16, exit->getArgument(0), scoreScratch);
        state = restored.getNext();
        value = restored.getValue();
      }
      if (packed)
        state = VirtualDMAStoreBF16Op::create(b, loc, token, state, value,
                                              streamed(outputPointer, abi.outputAddress(i), abi.outputBase),
                                              constant(kAtlasBF16TileBytes)).getNext();
      else
        state = VirtualOutputBF16Op::create(b, loc, token, state, value, i).getNext();
    }
    if (tileExit) {
      Block *header = inputPointer.getParentBlock();
      Value index = header->getArgument(1);
      cf::BranchOp::create(b, loc, header, ValueRange{
          state, arith::AddIOp::create(b, loc, index, constant(1)),
          arith::AddIOp::create(b, loc, inputPointer, constant(inputStride)),
          arith::AddIOp::create(b, loc, outputPointer, constant(source.getNumResults() * kAtlasBF16TileBytes))});
      lowered.getBody().push_back(tileExit);
      b.setInsertionPointToStart(tileExit);
      state = tileExit->getArgument(0);
    }
    func::ReturnOp::create(b, loc, ValueRange(state));
    source.erase();
    if (!abiReport.empty()) {
      std::error_code ec;
      llvm::raw_fd_ostream file(abiReport, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        module.emitError("cannot create ABI report: ") << ec.message();
        return signalPassFailure();
      }
      llvm::json::Object record{{"schema", "atlas.oot.tile-abi.v1"}, {"entry", name},
                                {"inputs", std::move(inputs)}, {"outputs", std::move(outputs)}};
      if (packed)
        record["resident_vmem"] = llvm::json::Object{
            {"address", kAtlasVmemBusBase + 4 * kAtlasContractionSideWord},
            {"bytes", kAtlasContractionSideSlots * kAtlasBF16TileBytes},
            {"reads", sideCount}, {"loads", std::move(sideLoads)}};
      file << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(record)));
    }
  }
};
}
void mlir::atlas_tile::registerTileToVirtualPass() {
  PassRegistration<TileToVirtual>();
}
