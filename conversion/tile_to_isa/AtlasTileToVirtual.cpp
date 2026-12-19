// Bind a functional tile graph to the Atlas DRAM ABI and versioned MXU state.
// The existing allocator, scheduler and ISA lowerer consume this virtual IR.
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasOps.h"
#include "AtlasTile/AtlasTile.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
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
  auto attr = module->getAttr("atlas.tile_reuse");
  if (!attr)
    attr = module->getAttr("merlin_iface.tile_reuse");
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
  StringRef getArgument() const final { return "lower-atlas-tile-to-virtual"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AtlasDialect, arith::ArithDialect>();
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
      if (!isa<MXU0MatmulOp, MXU1MatmulOp, ReluOp, PackFP8Op>(operation)) {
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
      if (!isTile(arg.getType(), false) && !isTile(arg.getType(), true)) {
        source.emitError("invalid physical tile argument");
        return signalPassFailure();
      }
      inputs.push_back(abiSlot(i, abi.inputAddress(i), isTile(arg.getType(), true)));
    }
    for (auto [i, type] : llvm::enumerate(source.getResultTypes())) {
      if (!isTile(type, true) && !isTile(type, false)) {
        source.emitError("expected BF16 or FP8 result tiles");
        return signalPassFailure();
      }
      outputs.push_back(abiSlot(i, abi.outputAddress(i), isTile(type, true)));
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
    SmallVector<Value> weights, partials;
    // Load arguments at their actual uses. Repeated read-only weight requests
    // carry the same ABI index for the native immutable-weight reuse pass.
    auto valueOf = [&](Value v) -> Value {
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        unsigned i = arg.getArgNumber();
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
    for (auto *tile : tiles) {
      loc = tile->getLoc();
      if (auto relu = dyn_cast<ReluOp>(tile)) {
        auto lowered = VirtualVPUUnaryOp::create(b, loc, bf16, valueOf(relu.getInput()),
                                                  b.getStringAttr("relu"));
        results[relu.getResult()] = lowered.getDst();
        continue;
      }
      if (auto pack = dyn_cast<PackFP8Op>(tile)) {
        auto lowered = VirtualPackFP8Op::create(b, loc, fp8, valueOf(pack.getInput()),
                                                 pack.getScaleCodeAttr());
        results[pack.getResult()] = lowered.getResult();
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
    if (!abiReport.empty()) {
      std::error_code ec;
      llvm::raw_fd_ostream file(abiReport, ec, llvm::sys::fs::OF_Text);
      if (ec) {
        module.emitError("cannot create ABI report: ") << ec.message();
        return signalPassFailure();
      }
      llvm::json::Object record{{"schema", "atlas.oot.tile-abi.v1"}, {"entry", name},
                                {"inputs", std::move(inputs)}, {"outputs", std::move(outputs)}};
      file << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(record)));
    }
  }
};
}
void mlir::atlas_tile::registerTileToVirtualPass() {
  PassRegistration<TileToVirtual>();
}
