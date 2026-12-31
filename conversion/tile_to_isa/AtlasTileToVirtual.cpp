// Bind a functional tile graph to the Atlas DRAM ABI and versioned MXU state.
// The existing allocator, scheduler and ISA lowerer consume this virtual IR.
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasVirtualAllocation.h"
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
// From this many steps on, a round loads its streamed tiles together into slots, where they can be loaded line by line.
// The loop that does it takes about 45 words and then 2 for each tile, against 7 to 9 for a tile of its own.
constexpr unsigned kSlotLoadSteps = 12;

bool isTile(Type type, bool bf16) {
  auto t = dyn_cast<RankedTensorType>(type);
  return t && t.getShape() == ArrayRef<int64_t>({kAtlasTileSide, kAtlasTileSide}) && !t.getEncoding() &&
         (bf16 ? t.getElementType().isBF16() : isa<Float8E4M3FNType>(t.getElementType()));
}

bool isRow(Type type) {
  auto t = dyn_cast<RankedTensorType>(type);
  return t && t.getShape() == ArrayRef<int64_t>({kAtlasTileSide}) &&
         t.getElementType().isBF16() && !t.getEncoding();
}

// Whether the program gives this port dense rows, which only packs can read. PACK converts a tile register by register,
// so from dense rows it writes the rows of an MXU operand, and from column halves its codes need a relayout.
bool holdsDenseRows(Value port) {
  return isa<BlockArgument>(port) && !port.use_empty() && llvm::all_of(port.getUsers(), [](Operation *user) {
    return isa<PackFP8Op>(user) && user->hasAttr("dense_rows");
  });
}

Value packed(OpBuilder &b, PackFP8Op pack, Value tile) {
  Type fp8 = VirtualFP8Type::get(b.getContext());
  if (holdsDenseRows(pack.getInput()))
    return VirtualStaticRawPackFP8Op::create(b, pack.getLoc(), fp8, tile, pack.getScaleCodeAttr()).getResult();
  return VirtualPackFP8Op::create(b, pack.getLoc(), fp8, tile, pack.getScaleCodeAttr()).getResult();
}

llvm::json::Object abiSlot(unsigned index, uint64_t address, Type type, bool dense = false) {
  if (isRow(type))
    return llvm::json::Object{{"index", index}, {"address", address},
            {"bytes", kAtlasBF16RowBytes}, {"dtype", "bf16"}, {"layout", "bf16_row"}};
  bool bf16 = isTile(type, true);
  return llvm::json::Object{{"index", index}, {"address", address},
          {"bytes", bf16 ? kAtlasBF16TileBytes : kAtlasRegisterBytes},
          {"dtype", bf16 ? "bf16" : "fp8_e4m3fn"},
          {"layout", bf16 && !dense ? "bf16_column_halves" : "row_major"}};
}

LogicalResult selectedReuse(ModuleOp module, ArrayRef<Operation *> tiles,
                            llvm::DenseMap<unsigned, unsigned> &weightProducer,
                            llvm::DenseMap<unsigned, unsigned> &partialProducer) {
  auto attr = module->getAttr("atlas.tile_reuse");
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

// One MXU1 chain: its operand tiles in ascending K, then the VPU lanes that read its product or each other.
struct Chain {
  SmallVector<Value> activations, weights;
  Value product, result;  // the last partial, and the one value that leaves the image or that another chain takes
  Value taken;            // the result of the chain that hands over to this one, which runs one round before it
  bool hands = false;
  SmallVector<Operation *> tail;
  unsigned row = 0, column = 0;
};

// The DRAM port behind a product operand: the tile itself, or the BF16 tile that an in-image pack reads.
Value portOf(Value tile) {
  auto pack = tile.getDefiningOp<PackFP8Op>();
  return pack ? pack.getInput() : tile;
}

// Whether two chains end alike: the same lanes on the same literals, equal ports, and the same places of the tail.
bool sameTail(const Chain &a, const Chain &b, llvm::function_ref<bool(Value, Value)> samePort) {
  auto place = [](const Chain &chain, Value v) {
    if (v == chain.product || v == chain.taken)
      return chain.tail.size() + (v == chain.taken);
    return size_t(llvm::find(chain.tail, v.getDefiningOp()) - chain.tail.begin());
  };
  auto same = [&](Value v, Value w) {
    auto one = v.getDefiningOp<SplatOp>(), other = w.getDefiningOp<SplatOp>();
    if (isa<BlockArgument>(v) && isa<BlockArgument>(w))
      return samePort(v, w);
    if (one || other || isa<BlockArgument>(v) || isa<BlockArgument>(w))
      return one && other && one.getBits() == other.getBits();
    return place(a, v) == place(b, w);
  };
  return a.hands == b.hands && same(a.result, b.result) && llvm::equal(a.tail, b.tail, [&](Operation *x, Operation *y) {
    return x->getName() == y->getName() && x->getAttrDictionary() == y->getAttrDictionary() &&
           llvm::equal(x->getOperands(), y->getOperands(), same);
  });
}

// Lower one VPU lane, in straight code and in the tail of a loop, or return null for any other tile. Equal literals
// share one load, as scale factors do.
Value emitLane(OpBuilder &b, Operation *tile, llvm::function_ref<Value(Value)> valueOf,
               llvm::DenseMap<Attribute, Value> &factors) {
  Location loc = tile->getLoc();
  Type bf16 = VirtualBF16Type::get(b.getContext());
  auto literal = [&](IntegerAttr bits) {
    Value &factor = factors[bits];
    if (!factor)
      factor = VirtualVPUSplatOp::create(b, loc, bf16, bits).getDst();
    return factor;
  };
  auto binary = [&](Value lhs, Value rhs, StringRef kind) -> Value {
    return VirtualVPUBinaryOp::create(b, loc, bf16, lhs, rhs, kind).getDst();
  };
  if (auto splat = dyn_cast<SplatOp>(tile))
    return literal(splat.getBitsAttr());
  if (auto relu = dyn_cast<ReluOp>(tile))
    return VirtualVPUUnaryOp::create(b, loc, bf16, valueOf(relu.getInput()), "relu").getDst();
  if (auto unary = dyn_cast<UnaryOp>(tile))
    return VirtualVPUUnaryOp::create(b, loc, bf16, valueOf(unary.getInput()), unary.getKind()).getDst();
  if (auto op = dyn_cast<BinaryOp>(tile)) {
    Value lhs = valueOf(op.getLhs());
    return binary(lhs, op.getLhs() == op.getRhs() ? lhs : valueOf(op.getRhs()), op.getKind());
  }
  if (auto bias = dyn_cast<BiasOp>(tile)) {
    Value input = valueOf(bias.getInput());
    return binary(input, valueOf(bias.getBias()), "add");
  }
  return {};
}

// Recover a product rectangle: every chain multiplies one row of activation tiles with one column of weight
// tiles, all chains have the same K, and each row meets each column once. Behind its products a chain has lanes, which
// read its values, literals, and ports, and it may end with a pack. One lane may multiply by the result of an earlier
// chain, which then leaves nothing else. `chainOf` maps each value to its chain.
bool productRectangle(ArrayRef<Operation *> tiles, func::ReturnOp ret, SmallVectorImpl<Chain> &chains,
                      llvm::DenseMap<Value, unsigned> &chainOf, unsigned &rows, unsigned &columns) {
  for (Operation *tile : tiles) {
    if (auto pack = dyn_cast<PackFP8Op>(tile); pack && isa<BlockArgument>(pack.getInput())) {
      if (!pack.getInput().hasOneUse())
        return false;
      continue;
    }
    if (isa<SplatOp>(tile))
      continue;
    std::optional<unsigned> index;
    if (isa<MXU1MatmulOp>(tile)) {
      Value activation = tile->getOperand(0), weight = tile->getOperand(1);
      if (!isa<BlockArgument>(portOf(activation)) || !isa<BlockArgument>(weight))
        return false;
      if (tile->getNumOperands() == 2) {
        index = chains.size();
        chains.emplace_back();
      } else {
        // A further product continues the chain whose partial it alone reads.
        Value partial = tile->getOperand(2);
        auto chain = chainOf.find(partial);
        if (chain == chainOf.end() || partial != chains[chain->second].product || !partial.hasOneUse())
          return false;
        index = chain->second;
      }
      Chain &chain = chains[*index];
      chain.activations.push_back(activation);
      chain.weights.push_back(weight);
      chain.product = tile->getResult(0);
    } else if (isa<BiasOp, ReluOp, BinaryOp, UnaryOp, PackFP8Op>(tile)) {
      for (Value v : tile->getOperands()) {
        if (v.getDefiningOp<SplatOp>() || isa<BlockArgument>(v))
          continue;
        auto chain = chainOf.find(v);
        if (chain == chainOf.end())
          return false;
        index = std::max(index.value_or(0), chain->second);
      }
      if (!index)
        return false;
      for (Value v : tile->getOperands()) {
        auto chain = chainOf.find(v);
        if (chain == chainOf.end() || chain->second == *index)
          continue;
        Chain &gate = chains[chain->second], &taker = chains[*index];
        auto product = dyn_cast<BinaryOp>(tile);
        if (!product || product.getKind() != "mul" || !v.hasOneUse() || gate.hands || gate.taken || taker.hands ||
            taker.taken)
          return false;
        gate.hands = true;
        gate.result = taker.taken = v;
      }
      chains[*index].tail.push_back(tile);
    } else {
      return false;
    }
    chainOf[tile->getResult(0)] = *index;
  }
  for (Value v : ret.getOperands()) {
    auto chain = chainOf.find(v);
    if (chain == chainOf.end() || chains[chain->second].result)
      return false;
    chains[chain->second].result = v;
  }
  // Rows and columns are named by their first tile. No tile may serve two places. The lines of two chains of which one
  // hands over to the other follow each other.
  SmallVector<Chain *> order;
  for (Chain &chain : chains) {
    if (!chain.result)
      return false;
    if (chain.taken)
      order.push_back(&chains[chainOf.lookup(chain.taken)]);
    if (!chain.hands)
      order.push_back(&chain);
  }
  llvm::DenseMap<Value, unsigned> rowOf, columnOf;
  llvm::DenseSet<Value> placed;
  llvm::DenseSet<std::pair<unsigned, unsigned>> met;
  SmallVector<ArrayRef<Value>> rowTiles, columnTiles;
  for (Chain *next : order) {
    Chain &chain = *next;
    auto place = [&](ArrayRef<Value> operands, llvm::DenseMap<Value, unsigned> &known,
                     SmallVectorImpl<ArrayRef<Value>> &lines, unsigned &line) {
      auto [it, added] = known.try_emplace(operands.front(), lines.size());
      line = it->second;
      if (!added)
        return operands == lines[line];
      lines.push_back(operands);
      return llvm::all_of(operands, [&](Value tile) { return placed.insert(tile).second; });
    };
    if (chain.activations.size() != chains.front().activations.size() ||
        !place(chain.activations, rowOf, rowTiles, chain.row) ||
        !place(chain.weights, columnOf, columnTiles, chain.column) ||
        !met.insert({chain.row, chain.column}).second)
      return false;
  }
  rows = rowTiles.size();
  columns = columnTiles.size();
  return !chains.empty() && chains.size() == size_t(rows) * columns;
}

struct TileToVirtual : PassWrapper<TileToVirtual, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileToVirtual)
  TileToVirtual() = default;
  TileToVirtual(const TileToVirtual &other) : PassWrapper(other) {}
  Option<std::string> abiReport{*this, "abi-report", llvm::cl::desc("Write the entry's DRAM ABI JSON")};
  Option<bool> shareInputs{*this, "share-inputs", llvm::cl::init(false),
                           llvm::cl::desc("Load each image input once, at its first use")};
  Option<bool> slotLoads{*this, "slot-loads", llvm::cl::init(false),
                         llvm::cl::desc("Let a round of a loop load its streamed tiles into slots first, for a caller "
                                        "that joins these loads")};
  Option<uint64_t> windowBase{*this, "window-base", llvm::cl::init(AtlasBoundaryABI::kTileInputBase),
                              llvm::cl::desc("Start of the selected device window")};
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
      source.emitError("expected a single tile block with returned results");
      return signalPassFailure();
    }
    SmallVector<Operation *> tiles, contractions;
    for (Operation &operation : source.front().without_terminator()) {
      if (!isa<MXU0MatmulOp, MXU1MatmulOp, ReluOp, PackFP8Op, BiasOp,
               SplatOp, BinaryOp, UnaryOp, ReduceOp, TransposeOp>(operation)) {
        operation.emitError("unexpected operation in physical tile graph");
        return signalPassFailure();
      }
      tiles.push_back(&operation);
      if (isa<MXU0MatmulOp, MXU1MatmulOp>(operation))
        contractions.push_back(&operation);
    }
    llvm::DenseMap<unsigned, unsigned> weightProducer, partialProducer;
    if (failed(selectedReuse(module, contractions, weightProducer, partialProducer)))
      return signalPassFailure();
    llvm::DenseSet<unsigned> retainedPartials;
    for (const auto &entry : partialProducer)
      retainedPartials.insert(entry.second);
    auto ret = cast<func::ReturnOp>(source.front().getTerminator());
    // A product rectangle with more ports than the indexed windows hold is lowered as a loop where its layout
    // allows one. With one held line no tile is used again across lines, and straight code overlaps what the rounds
    // of a loop run one after another, so such a loop is only for ports that straight code cannot place in one frame.
    // A rectangle with a bias row past the indexed slots, or in those that the PACK scratch takes, is a loop too,
    // since a loop puts its bias rows first. Every other image is straight code.
    VirtualAllocationPlan plan;
    uint64_t slotWords = kAtlasBF16TileBytes / (kAtlasRegisterBytes / kAtlasRegisterWords);
    size_t inputSlots = plan.fixed().inputWindowWords / slotWords, rowSlots = inputSlots;
    if (llvm::any_of(tiles, [](Operation *op) { return isa<PackFP8Op>(op); }))
      rowSlots = (plan.fixed().packWord - plan.fixed().inputWord) / slotWords;
    bool beyond = source.getNumArguments() > inputSlots ||
                  source.getNumResults() > plan.fixed().outputWindowWords / slotWords;
    auto above = source.getArguments().drop_front(std::min<size_t>(rowSlots, source.getNumArguments()));
    bool rowAbove = llvm::any_of(above, [](Value v) { return isRow(v.getType()); });
    uint64_t last = windowBase + uint64_t(source.getNumArguments() + source.getNumResults()) * kAtlasBF16TileBytes +
                    kAtlasFrameGuardBytes - 1;
    bool placed = last / kAtlasFrameBytes == windowBase / kAtlasFrameBytes;
    if (beyond || rowAbove) {
      SmallVector<Chain> chains;
      llvm::DenseMap<Value, unsigned> chainOf;
      unsigned rows = 0, columns = 0;
      LoopLayout at;
      if (productRectangle(tiles, ret, chains, chainOf, rows, columns) &&
          (rowAbove || !placed || std::min(rows, columns) > 1) && layoutLoop(source, chains, rows, columns, at)) {
        if (failed(lowerLoop(module, source, chains, chainOf, at)))
          signalPassFailure();
        return;
      }
    }
    AtlasBoundaryABI abi;
    abi.inputBase = windowBase;
    abi.inputSlots = source.getNumArguments();
    abi.outputBase = abi.inputEnd();
    abi.outputSlots = source.getNumResults();
    if (abi.inputBase >= (uint64_t(1) << 32) ||
        abi.inputBase % kAtlasBF16TileBytes || failed(abi.verifySpans(source, false))) {
      source.emitError("tile entry requires an aligned, backed device window");
      return signalPassFailure();
    }
    llvm::json::Array inputs, outputs;
    for (auto [i, arg] : llvm::enumerate(source.getArguments())) {
      if (!isTile(arg.getType(), false) && !isTile(arg.getType(), true) && !isRow(arg.getType())) {
        source.emitError("invalid physical tile argument");
        return signalPassFailure();
      }
      inputs.push_back(abiSlot(i, abi.inputAddress(i), arg.getType(), holdsDenseRows(arg)));
    }
    for (auto [i, type] : llvm::enumerate(source.getResultTypes())) {
      if (!isTile(type, true) && !isTile(type, false)) {
        source.emitError("expected BF16 or FP8 result tiles");
        return signalPassFailure();
      }
      outputs.push_back(abiSlot(i, abi.outputAddress(i), type));
    }
    std::string name = source.getName().str();
    Location loc = source.getLoc();
    OpBuilder b(source);
    auto token = VirtualStateType::get(b.getContext());
    auto fp8 = VirtualFP8Type::get(b.getContext());
    auto bf16 = VirtualBF16Type::get(b.getContext());
    auto lowered = func::FuncOp::create(b, loc, name, b.getFunctionType({}, {token}));
    lowered->setAttr("atlas.input_dram_base", b.getI64IntegerAttr(abi.inputBase));
    lowered->setAttr("atlas.output_dram_base", b.getI64IntegerAttr(abi.outputBase));
    if (!module->hasAttr("atlas.explicit_partial_residency"))
      lowered->setAttr("atlas.retain_bf16_accumulators", b.getUnitAttr());
    if (llvm::any_of(tiles, [](Operation *op) { return isa<MXU0MatmulOp>(op); }))
      lowered->setAttr("atlas.explicit_weight_residency", b.getUnitAttr());
    b.setInsertionPointToStart(lowered.addEntryBlock());
    Value state = VirtualStartOp::create(b, loc, token).getNext();
    llvm::DenseMap<Value, Value> results;
    llvm::DenseMap<Attribute, Value> factors;
    SmallVector<Value> weights, partials;
    // Placed images bind one immutable input per port. Other callers can
    // leave repeated weight loads to the allocation-aware reuse pass.
    auto loadValue = [&](Value v) -> Value {
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        unsigned i = arg.getArgNumber();
        if (isRow(v.getType())) {
          auto load = VirtualInputBF16RowOp::create(b, loc, token, bf16, state, i, Value());
          state = load.getNext();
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
    auto valueOf = [&](Value v) -> Value {
      if (!shareInputs || !isa<BlockArgument>(v))
        return loadValue(v);
      auto [it, inserted] = results.try_emplace(v);
      if (inserted)
        it->second = loadValue(v);
      return it->second;
    };
    for (auto *tile : tiles) {
      loc = tile->getLoc();
      if (Value lane = emitLane(b, tile, valueOf, factors)) {
        results[tile->getResult(0)] = lane;
        continue;
      }
      if (auto pack = dyn_cast<PackFP8Op>(tile)) {
        results[pack.getResult()] = packed(b, pack, valueOf(pack.getInput()));
        continue;
      }
      if (auto transpose = dyn_cast<TransposeOp>(tile)) {
        results[transpose.getResult()] = VirtualXLUTransposeOp::create(
            b, loc, fp8, valueOf(transpose.getInput())).getDst();
        continue;
      }
      if (auto reduce = dyn_cast<ReduceOp>(tile)) {
        results[reduce.getResult()] = VirtualVPUReduceOp::create(
            b, loc, bf16, valueOf(reduce.getInput()), reduce.getKind()).getDst();
        continue;
      }
      unsigned index = weights.size();
      unsigned unit = isa<MXU0MatmulOp>(tile) ? 0 : 1;
      auto wType = VirtualMXUWeightType::get(b.getContext(), unit);
      auto aType = VirtualMXUAccType::get(b.getContext(), unit);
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
    for (auto [i, operand] : llvm::enumerate(ret.getOperands())) {
      auto value = valueOf(operand);
      if (isTile(operand.getType(), true)) {
        state = VirtualOutputBF16Op::create(b, loc, token, state, value, i).getNext();
      } else {
        auto address = arith::ConstantIntOp::create(b, loc, int64_t(abi.outputAddress(i)), 32);
        auto bytes = arith::ConstantIntOp::create(b, loc, kAtlasRegisterBytes, 32);
        state = VirtualDMAStoreFP8Op::create(b, loc, token, state, value, address, bytes).getNext();
      }
    }
    func::ReturnOp::create(b, loc, ValueRange(state));
    source.erase();
    if (failed(report(module, name, std::move(inputs), std::move(outputs))))
      signalPassFailure();
  }

  LogicalResult report(ModuleOp module, StringRef name, llvm::json::Array inputs, llvm::json::Array outputs,
                       std::optional<llvm::json::Object> loop = std::nullopt) {
    if (abiReport.empty())
      return success();
    std::error_code ec;
    llvm::raw_fd_ostream file(abiReport, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return module.emitError("cannot create ABI report: ") << ec.message();
    llvm::json::Object record{{"schema", "atlas.oot.tile-abi.v1"}, {"entry", name},
                              {"inputs", std::move(inputs)}, {"outputs", std::move(outputs)}};
    if (loop)
      record["loop"] = std::move(*loop);
    file << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(record)));
    return success();
  }

  // Where a product rectangle lies in the frame, and what each round of its loop reads.
  struct LoopLayout {
    unsigned steps = 0, held = 0, streamed = 0;
    bool slotLoads = false;  // a round loads its streamed tiles into slots first
    bool holdRows = false, fixed = true;  // the epilogue is fixed when the tails do not change along the stream
    bool hands = false;                   // a round can leave a tile of each held line to the next one
    SmallVector<Value> heldTiles, streamedTiles;
    SmallVector<const Chain *> grid;  // the chain of held line h and streamed line s, at h * streamed + s
    uint64_t heldBytes = 0, streamedBytes = 0, heldBase = 0, streamedBase = 0, biasBase = 0, outputBase = 0;
    llvm::DenseMap<Value, unsigned> rowSlot, tileSlot;  // a tail reads a row in an indexed slot, or a whole tile
    SmallVector<uint64_t> address;                      // of each port, by argument
    uint64_t of(Value port) const { return address[cast<BlockArgument>(port).getArgNumber()]; }
  };

  // The builder of a looped image, with the state token that its operations thread.
  struct LoopCode {
    OpBuilder b;
    Location loc;
    Type token, fp8, bf16;
    Value state, biasAt;
    uint64_t biasBase = 0;               // the place in the frame that biasAt stands for
    llvm::DenseMap<Value, Value> rowAt;  // the address of a row that does not come from its indexed slot
    SmallVector<Value> handed;           // the slot of each held line for what a round leaves to the next one
    Value constant(uint64_t value) { return arith::ConstantIntOp::create(b, loc, int64_t(value), 32); }
    Value offset(Value base, uint64_t bytes) {
      return bytes ? Value(arith::AddIOp::create(b, loc, base, constant(bytes))) : base;
    }
    // Load one operand tile from its port, through its pack when the pack is in the image.
    Value loadTile(Value tile, Value at) {
      if (auto pack = tile.getDefiningOp<PackFP8Op>()) {
        auto load =
            VirtualDMALoadBF16Op::create(b, pack.getLoc(), token, bf16, state, at, constant(kAtlasBF16TileBytes));
        state = load.getNext();
        return packed(b, pack, load.getValue());
      }
      auto load = VirtualDMALoadFP8Op::create(b, loc, token, fp8, state, at, constant(kAtlasRegisterBytes));
      state = load.getNext();
      return load.getValue();
    }
  };

  // Lay out a looped image, or return false: the smaller operand is held, and the ranges follow each other in the
  // frame as bias rows, held tiles, streamed tiles, bias tiles, and results. Each operand is all packed or all plain,
  // each port is one operand, and the bias rows fit the indexed input window.
  bool layoutLoop(func::FuncOp source, ArrayRef<Chain> chains, unsigned rows, unsigned columns,
                           LoopLayout &at) {
    at.steps = chains.front().activations.size();
    at.holdRows = rows <= columns;
    at.held = at.holdRows ? rows : columns;
    at.streamed = at.holdRows ? columns : rows;
    at.heldTiles.resize(at.held * at.steps);
    at.streamedTiles.resize(at.streamed * at.steps);
    at.grid.resize(at.held * at.streamed);
    for (const Chain &chain : chains) {
      unsigned h = at.holdRows ? chain.row : chain.column, s = at.holdRows ? chain.column : chain.row;
      at.grid[h * at.streamed + s] = &chain;
      for (unsigned k = 0; k < at.steps; ++k) {
        at.heldTiles[h * at.steps + k] = (at.holdRows ? chain.activations : chain.weights)[k];
        at.streamedTiles[s * at.steps + k] = (at.holdRows ? chain.weights : chain.activations)[k];
      }
    }
    for (auto [i, chain] : llvm::enumerate(at.grid)) {
      at.hands |= chain->hands;
      if (chain->taken && (i % at.streamed == 0 || at.grid[i - 1]->result != chain->taken))
        return false;
    }
    // One stride for each range: a packed range reads BF16 tiles, a plain one FP8 tiles.
    auto stride = [&](ArrayRef<Value> tiles, uint64_t &bytes) {
      bytes = portOf(tiles.front()) == tiles.front() ? kAtlasRegisterBytes : kAtlasBF16TileBytes;
      return llvm::all_of(tiles, [&](Value tile) { return (portOf(tile) == tile) == (bytes == kAtlasRegisterBytes); });
    };
    if (!stride(at.heldTiles, at.heldBytes) || !stride(at.streamedTiles, at.streamedBytes))
      return false;
    // They need a slot each, beside the held tiles and the room for spills that the planner leaves (_held in
    // image_graph.py). A loop without that room loads each tile where it uses it.
    at.slotLoads = slotLoads && at.streamedBytes == kAtlasRegisterBytes && at.steps >= kSlotLoadSteps &&
                   (at.held * (at.steps + 5 + 2 * at.hands) + at.steps) * uint64_t(kAtlasRegisterWords) <=
                       atlasLoopSpillFrameWords(windowBase);
    // Every round runs the packs of the first one, so its packs take the same scales and layouts.
    for (auto [i, tile] : llvm::enumerate(at.streamedTiles))
      if (Operation *pack = tile.getDefiningOp();
          pack && pack->getAttrDictionary() != at.streamedTiles[i % at.steps].getDefiningOp()->getAttrDictionary())
        return false;
    for (unsigned h = 0; h < at.held; ++h)
      for (unsigned s = 1; s < at.streamed; ++s)
        at.fixed &= sameTail(*at.grid[h * at.streamed], *at.grid[h * at.streamed + s], std::equal_to<Value>());
    at.address.assign(source.getNumArguments(), 0);
    for (const Chain &chain : chains)
      for (Operation *op : chain.tail)
        for (Value port : op->getOperands())
          if (isa<BlockArgument>(port)) {
            if (!isRow(port.getType()))
              at.tileSlot.try_emplace(port, at.tileSlot.size());
            else if (at.rowSlot.try_emplace(port, at.rowSlot.size()).second)
              at.address[cast<BlockArgument>(port).getArgNumber()] =
                  windowBase + (at.rowSlot.size() - 1) * kAtlasBF16TileBytes;
          }
    at.heldBase = windowBase + at.rowSlot.size() * kAtlasBF16TileBytes;
    at.streamedBase = llvm::alignTo(at.heldBase + at.heldTiles.size() * at.heldBytes, at.streamedBytes);
    // The linker moves an address that a LUI alone states only by multiples of 4 KiB, so the bias tiles start at one.
    at.biasBase = llvm::alignTo(at.streamedBase + at.streamedTiles.size() * at.streamedBytes,
                                at.tileSlot.empty() ? kAtlasBF16TileBytes : 4096);
    at.outputBase = at.biasBase + at.tileSlot.size() * uint64_t(kAtlasBF16TileBytes);
    for (auto [tile, slot] : at.tileSlot)
      at.address[cast<BlockArgument>(tile).getArgNumber()] = at.biasBase + slot * uint64_t(kAtlasBF16TileBytes);
    for (auto [i, tile] : llvm::enumerate(at.heldTiles))
      at.address[cast<BlockArgument>(portOf(tile)).getArgNumber()] = at.heldBase + i * at.heldBytes;
    for (auto [i, tile] : llvm::enumerate(at.streamedTiles))
      at.address[cast<BlockArgument>(portOf(tile)).getArgNumber()] = at.streamedBase + i * at.streamedBytes;
    bool packed = !source.getOps<PackFP8Op>().empty();
    VirtualAllocationPlan plan;
    uint64_t rowWindow = (packed ? plan.fixed().packWord - plan.fixed().inputWord : plan.fixed().inputWindowWords) *
                         uint64_t(kAtlasRegisterBytes / kAtlasRegisterWords) / kAtlasBF16TileBytes;
    return !llvm::is_contained(at.address, 0) && at.rowSlot.size() <= rowWindow &&
           windowBase % kAtlasBF16TileBytes == 0 &&
           at.outputBase + chains.size() * kAtlasBF16TileBytes + kAtlasFrameGuardBytes <= (uint64_t(1) << 32);
  }

  // One round: each K step loads its streamed tile once and advances the partial of every held line.
  SmallVector<Value> emitRound(LoopCode &c, const LoopLayout &at, ArrayRef<Value> slots, ArrayRef<Value> streamedSlots,
                               Value streamedAt) {
    auto wType = VirtualMXUWeightType::get(c.b.getContext(), 1);
    auto aType = VirtualMXUAccType::get(c.b.getContext(), 1);
    SmallVector<Value> partials(at.held);
    auto restored = [&](Value slot) -> Value {
      auto restore = VirtualRestoreOp::create(c.b, c.loc, c.token, c.fp8, c.state, slot);
      c.state = restore.getNext();
      return restore.getValue();
    };
    for (auto [k, slot] : llvm::enumerate(streamedSlots))
      c.state = VirtualDMALoadSlotOp::create(c.b, c.loc, c.token, c.state, c.offset(streamedAt, k * at.streamedBytes),
                                             c.constant(kAtlasRegisterBytes), slot).getNext();
    for (unsigned k = 0; k < at.steps; ++k) {
      Value tile = at.slotLoads ? restored(streamedSlots[k])
                                : c.loadTile(at.streamedTiles[k], c.offset(streamedAt, k * at.streamedBytes));
      for (unsigned h = 0; h < at.held; ++h) {
        Value held = restored(slots[h * at.steps + k]);
        Value activation = at.holdRows ? held : tile, weight = at.holdRows ? tile : held;
        auto load = VirtualMXULoadWeightOp::create(c.b, c.loc, c.token, wType, c.state, weight, 1);
        c.state = load.getNext();
        Value acc;
        if (k) {
          auto seed = VirtualMXULoadAccBF16Op::create(c.b, c.loc, c.token, aType, c.state, partials[h], 1);
          auto step = VirtualMXUAccumulateOp::create(c.b, c.loc, c.token, aType, seed.getNext(), activation,
                                                     load.getWeight(), seed.getAcc());
          c.state = step.getNext();
          acc = step.getNextAcc();
        } else {
          auto reset = VirtualMXUResetOp::create(c.b, c.loc, c.token, aType, c.state, activation, load.getWeight());
          c.state = reset.getNext();
          acc = reset.getAcc();
        }
        auto read = VirtualMXUReadoutBF16Op::create(c.b, c.loc, c.token, c.bf16, c.state, acc);
        c.state = read.getNext();
        partials[h] = read.getValue();
      }
    }
    return partials;
  }

  // An ending that serves each round whose tails differ from those of `round` only in the ports they read: the rows,
  // since the linker moves each row alone, and the bias tile with the lowest address. Its block takes what differs.
  struct Ending {
    unsigned round;
    SmallVector<Value> ports;
    llvm::SetVector<unsigned> passed = {};  // the places in `ports` whose addresses the rounds pass
    Block *block = nullptr;
  };

  Ending endingOf(const LoopLayout &at, unsigned round) {
    llvm::SetVector<Value> ports;
    Value tile;
    for (unsigned h = 0; h < at.held; ++h)
      for (Operation *op : at.grid[h * at.streamed + round]->tail)
        for (Value port : llvm::make_filter_range(op->getOperands(), llvm::IsaPred<BlockArgument>)) {
          if (isRow(port.getType()))
            ports.insert(port);
          else if (!tile || at.of(port) < at.of(tile))
            tile = port;
        }
    if (tile)
      ports.insert(tile);
    return {round, ports.takeVector()};
  }

  // The addresses with which an ending serves a round, or nothing if it does not. The bias tiles of a round keep their
  // distances, and no two of its rows are one.
  std::optional<SmallVector<uint64_t>> servedAt(const LoopLayout &at, const Ending &ending, unsigned round) {
    llvm::DenseMap<Value, Value> rows, back;
    std::optional<uint64_t> shift;
    auto samePort = [&](Value v, Value w) {
      if (isRow(v.getType()) || isRow(w.getType()))
        return isRow(v.getType()) && isRow(w.getType()) && rows.try_emplace(v, w).first->second == w &&
               back.try_emplace(w, v).first->second == v;
      shift = shift.value_or(at.of(w) - at.of(v));
      return *shift == at.of(w) - at.of(v);
    };
    for (unsigned h = 0; h < at.held; ++h)
      if (!sameTail(*at.grid[h * at.streamed + ending.round], *at.grid[h * at.streamed + round], samePort))
        return std::nullopt;
    return llvm::map_to_vector(ending.ports, [&](Value port) {
      return isRow(port.getType()) ? at.of(rows.lookup(port)) : at.of(port) + *shift;
    });
  }

  // A row that a tail reads comes from its indexed slot or its address, and a tile from its port.
  Value loadPort(LoopCode &c, const LoopLayout &at, Value port, Location loc) {
    if (isRow(port.getType())) {
      auto load = VirtualInputBF16RowOp::create(c.b, loc, c.token, c.bf16, c.state, at.rowSlot.lookup(port),
                                                c.rowAt.lookup(port));
      c.state = load.getNext();
      return load.getValue();
    }
    Value from = c.offset(c.biasAt, at.of(port) - c.biasBase);
    auto load = VirtualDMALoadBF16Op::create(c.b, loc, c.token, c.bf16, c.state, from, c.constant(kAtlasBF16TileBytes));
    c.state = load.getNext();
    return load.getValue();
  }

  // The tail of one chain. Equal literals and ports are loaded once, in `factors` and `ports`.
  Value emitTail(LoopCode &c, const LoopLayout &at, const Chain &chain, Value product,
                 llvm::DenseMap<Attribute, Value> &factors, llvm::DenseMap<Value, Value> &ports) {
    llvm::DenseMap<Value, Value> values{{chain.product, product}};
    if (chain.taken) {
      auto restore = VirtualRestoreOp::create(c.b, c.loc, c.token, c.bf16, c.state,
                                              c.handed[at.holdRows ? chain.row : chain.column]);
      c.state = restore.getNext();
      values[chain.taken] = restore.getValue();
    }
    for (Operation *op : chain.tail) {
      auto valueOf = [&](Value v) -> Value {
        if (auto splat = v.getDefiningOp<SplatOp>())
          return emitLane(c.b, splat, nullptr, factors);
        if (!isa<BlockArgument>(v))
          return values.lookup(v);
        Value &port = ports[v];
        if (!port)
          port = loadPort(c, at, v, op->getLoc());
        return port;
      };
      auto pack = dyn_cast<PackFP8Op>(op);
      Value value = pack ? packed(c.b, pack, valueOf(pack.getInput())) : emitLane(c.b, op, valueOf, factors);
      values[op->getResult(0)] = value;
    }
    return values.lookup(chain.result);
  }

  // Lower a product rectangle as one loop. The smaller operand is held in VMEM slots and the other one is
  // streamed, one tile at a time, along the loop. Each streamed tile meets every held line before the next one
  // loads, so each port is loaded once. Every chain keeps its own BF16 partial, read out and seeded again at
  // each K step in ascending order, as its placed tiles are. Ports take contiguous addresses: bias rows in
  // indexed slots, then the held tiles, the streamed tiles, the bias tiles, and the results round by round.
  // A round that hands its values to the next one leaves its result slots empty.
  LogicalResult lowerLoop(ModuleOp module, func::FuncOp source, ArrayRef<Chain> chains,
                          const llvm::DenseMap<Value, unsigned> &chainOf, const LoopLayout &at) {
    auto ret = cast<func::ReturnOp>(source.front().getTerminator());
    uint64_t outputBytes = chains.size() * kAtlasBF16TileBytes;
    llvm::json::Array inputs, outputs;
    for (auto [i, arg] : llvm::enumerate(source.getArguments()))
      inputs.push_back(abiSlot(i, at.address[i], arg.getType(), holdsDenseRows(arg)));
    for (auto [i, operand] : llvm::enumerate(ret.getOperands())) {
      const Chain &chain = chains[chainOf.lookup(operand)];
      unsigned h = at.holdRows ? chain.row : chain.column, s = at.holdRows ? chain.column : chain.row;
      outputs.push_back(abiSlot(i, at.outputBase + (uint64_t(s) * at.held + h) * kAtlasBF16TileBytes,
                                operand.getType()));
    }

    std::string name = source.getName().str();
    Location loc = source.getLoc();
    OpBuilder builder(source);
    LoopCode c{builder, loc, VirtualStateType::get(builder.getContext()), VirtualFP8Type::get(builder.getContext()),
               VirtualBF16Type::get(builder.getContext())};
    OpBuilder &b = c.b;
    Type token = c.token, i32 = b.getI32Type();
    auto lowered = func::FuncOp::create(b, loc, name, b.getFunctionType({}, {token}));
    lowered->setAttr("atlas.input_dram_base", b.getI64IntegerAttr(windowBase));
    lowered->setAttr("atlas.output_dram_base", b.getI64IntegerAttr(at.outputBase));
    lowered->setAttr("atlas.output_dram_bytes", b.getI64IntegerAttr(outputBytes));
    lowered->setAttr(kAtlasProductLoop, b.getUnitAttr());
    auto block = [&](ArrayRef<Type> types) {
      Block *added = lowered.addBlock();
      for (Type type : types)
        added->addArgument(type, loc);
      return added;
    };
    Block *entry = lowered.addEntryBlock();
    Block *header = block({token, i32, i32, i32}), *body = block({token});
    SmallVector<Block *> cases;  // the block that picks the ending of each round, and the test after each but the last
    for (unsigned s = 0; !at.fixed && s + 1 < at.streamed; ++s)
      cases.append({block({token}), block({token})});
    // Rounds that end alike share an ending, since the words of one for each round are most of a long image.
    SmallVector<Ending> endings;
    SmallVector<std::pair<unsigned, SmallVector<uint64_t>>> served;  // for each round, its ending and the addresses
    for (unsigned s = 0; !at.fixed && s < at.streamed; ++s) {
      std::optional<SmallVector<uint64_t>> addresses;
      unsigned e = 0;
      while (e < endings.size() && !(addresses = servedAt(at, endings[e], s)))
        ++e;
      if (e == endings.size()) {
        endings.push_back(endingOf(at, s));
        endings[e].block = block({token});
        addresses = servedAt(at, endings[e], s);
      }
      served.push_back({e, *addresses});
      for (auto [i, port] : llvm::enumerate(endings[e].ports))
        if (served[s].second[i] != at.of(port) && endings[e].passed.insert(i))
          endings[e].block->addArgument(i32, loc);
    }
    Block *next = block({token}), *done = block({token});

    // Entry: the held tiles go to their VMEM slots, and what every round reads is loaded once.
    b.setInsertionPointToStart(entry);
    c.state = VirtualStartOp::create(b, loc, token).getNext();
    auto slotsFor = [&](size_t count, StringRef kind = "fp8", unsigned words = kAtlasRegisterWords) {
      SmallVector<Value> slots;
      for (size_t i = 0; i < count; ++i)
        slots.push_back(VirtualSlotOp::create(b, loc, VirtualSpillType::get(b.getContext()), kind, words,
                                              uint32_t(-1), "scratch").getSlot());
      return slots;
    };
    // Allocation keeps the order of a round's slots, so they follow each other in VMEM as its tiles do in DRAM. If they
    // did not, load-atlas-lines would leave the loads as they are.
    SmallVector<Value> streamedSlots = slotsFor(at.slotLoads ? at.steps : 0), slots = slotsFor(at.heldTiles.size());
    // Each held tile has its own constant, so it can move as a port of its own. The other ranges have one base each.
    Value biasAt = c.biasAt = at.tileSlot.empty() ? Value() : c.constant(c.biasBase = at.biasBase);
    for (auto [i, tile] : llvm::enumerate(at.heldTiles)) {
      Value held = c.loadTile(tile, c.constant(at.heldBase + i * at.heldBytes));
      c.state = VirtualSaveOp::create(b, loc, token, c.state, slots[i], held).getNext();
    }
    // A slot is read only where every path has written it, so the entry writes those that the rounds hand over in.
    c.handed = slotsFor(at.hands ? at.held : 0, "bf16", kAtlasBF16TileWords);
    for (Value slot : c.handed) {
      Value zero = VirtualVPUSplatOp::create(b, loc, c.bf16, b.getI32IntegerAttr(0)).getDst();
      c.state = VirtualSaveOp::create(b, loc, token, c.state, slot, zero).getNext();
    }
    llvm::DenseMap<Value, Value> fixedPorts;
    if (at.fixed)
      for (unsigned h = 0; h < at.held; ++h)
        for (Operation *op : at.grid[h * at.streamed]->tail)
          for (Value port : op->getOperands())
            if (isa<BlockArgument>(port) && !fixedPorts.count(port))
              fixedPorts[port] = loadPort(c, at, port, op->getLoc());
    cf::BranchOp::create(b, loc, header,
                         ValueRange{c.state, c.constant(0), c.constant(at.streamedBase), c.constant(at.outputBase)});

    Value round = header->getArgument(1), streamedAt = header->getArgument(2), resultAt = header->getArgument(3);
    b.setInsertionPointToStart(header);
    Value more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, round, c.constant(at.streamed));
    cf::CondBranchOp::create(b, loc, more, body, ValueRange{header->getArgument(0)}, done,
                             ValueRange{header->getArgument(0)});

    b.setInsertionPointToStart(body);
    c.state = body->getArgument(0);
    SmallVector<Value> partials = emitRound(c, at, slots, streamedSlots, streamedAt);
    // Finish and store every held line of one streamed line, then go on to the next round.
    auto store = [&](unsigned s) {
      llvm::DenseMap<Attribute, Value> factors;
      llvm::DenseMap<Value, Value> ports = fixedPorts;
      for (unsigned h = 0; h < at.held; ++h) {
        const Chain &chain = *at.grid[h * at.streamed + s];
        Value value = emitTail(c, at, chain, partials[h], factors, ports);
        if (chain.hands) {
          c.state = VirtualSaveOp::create(b, loc, token, c.state, c.handed[h], value).getNext();
          continue;
        }
        Value to = c.offset(resultAt, uint64_t(h) * kAtlasBF16TileBytes);
        c.state = value.getType() == c.fp8
                      ? VirtualDMAStoreFP8Op::create(b, loc, token, c.state, value, to, c.constant(kAtlasRegisterBytes))
                            .getNext()
                      : VirtualDMAStoreBF16Op::create(b, loc, token, c.state, value, to,
                                                      c.constant(kAtlasBF16TileBytes)).getNext();
      }
      cf::BranchOp::create(b, loc, next, ValueRange{c.state});
    };
    auto pick = [&](unsigned s) {
      SmallVector<Value> operands{c.state};
      for (unsigned i : endings[served[s].first].passed)
        operands.push_back(c.constant(served[s].second[i]));
      cf::BranchOp::create(b, loc, endings[served[s].first].block, operands);
    };
    for (unsigned s = 0; !at.fixed && s + 1 < at.streamed; ++s) {
      Value is = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, round, c.constant(s));
      cf::CondBranchOp::create(b, loc, is, cases[2 * s], ValueRange{c.state}, cases[2 * s + 1], ValueRange{c.state});
      b.setInsertionPointToStart(cases[2 * s]);
      c.state = cases[2 * s]->getArgument(0);
      pick(s);
      b.setInsertionPointToStart(cases[2 * s + 1]);
      c.state = cases[2 * s + 1]->getArgument(0);
    }
    if (at.fixed)
      store(0);
    else
      pick(at.streamed - 1);
    for (const Ending &ending : endings) {
      b.setInsertionPointToStart(ending.block);
      c.state = ending.block->getArgument(0);
      c.rowAt.clear();
      c.biasAt = biasAt, c.biasBase = at.biasBase;
      for (auto [n, i] : llvm::enumerate(ending.passed))
        if (Value port = ending.ports[i], from = ending.block->getArgument(n + 1); isRow(port.getType()))
          c.rowAt[port] = from;
        else
          c.biasAt = from, c.biasBase = at.of(port);
      store(ending.round);
    }

    b.setInsertionPointToStart(next);
    Value one = arith::AddIOp::create(b, loc, round, c.constant(1));
    cf::BranchOp::create(b, loc, header,
                         ValueRange{next->getArgument(0), one, c.offset(streamedAt, at.steps * at.streamedBytes),
                                    c.offset(resultAt, uint64_t(at.held) * kAtlasBF16TileBytes)});
    b.setInsertionPointToStart(done);
    func::ReturnOp::create(b, loc, ValueRange(done->getArgument(0)));
    source.erase();
    // The loop walks these ranges from one base each, so a linker that moves the ports moves each range as one.
    llvm::json::Object loop{{"rounds", at.streamed}, {"held_lines", at.held}, {"steps", at.steps},
                            {"streamed_base", at.streamedBase},
                            {"streamed_bytes", at.streamedTiles.size() * at.streamedBytes},
                            {"bias_base", at.biasBase}, {"bias_bytes", at.outputBase - at.biasBase},
                            {"output_base", at.outputBase}, {"output_bytes", outputBytes}};
    return report(module, name, std::move(inputs), std::move(outputs), std::move(loop));
  }
};
}
void mlir::atlas_tile::registerTileToVirtualPass() {
  PassRegistration<TileToVirtual>();
}
