// Bind a functional tile graph to the Atlas DRAM ABI and versioned MXU state.
// The existing allocator, scheduler and ISA lowerer consume this virtual IR.
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasOps.h"
#include "AtlasTile/AtlasTile.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
using namespace mlir::atlas;
using namespace mlir::atlas_tile;

namespace {
constexpr unsigned unit = 1;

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

struct TileToVirtual : PassWrapper<TileToVirtual, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileToVirtual)
  TileToVirtual() = default;
  TileToVirtual(const TileToVirtual &other) : PassWrapper(other) {}
  Option<std::string> abiReport{*this, "abi-report", llvm::cl::desc("Write the entry's DRAM ABI JSON")};
  Option<uint64_t> windowBase{*this, "window-base", llvm::cl::init(AtlasBoundaryABI::kTileInputBase),
                              llvm::cl::desc("Start of the selected device window")};
  Option<uint32_t> outputOffset{*this, "output-offset", llvm::cl::init(0),
      llvm::cl::desc("Place outputs at this byte offset from the input base for a chained consumer")};
  Option<uint64_t> outputBase{*this, "output-base", llvm::cl::init(0),
      llvm::cl::desc("Absolute result base for private inter-image forwarding")};
  Option<bool> packFP8{*this, "pack-fp8-inputs", llvm::cl::init(false),
      llvm::cl::desc("Use one register of DRAM per leading FP8 input")};
  StringRef getArgument() const final { return "lower-atlas-tile-to-virtual"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AtlasDialect>();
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
    auto ret = cast<func::ReturnOp>(source.front().getTerminator());
    AtlasBoundaryABI abi;
    abi.inputBase = windowBase;
    abi.inputSlots = source.getNumArguments();
    if (packFP8) {
      for (auto [i, arg] : llvm::enumerate(source.getArguments())) {
        if (!isTile(arg.getType(), false)) continue;
        if (i != abi.packedFP8Inputs) {
          source.emitError("packed inputs require a leading sequence of FP8 operands");
          return signalPassFailure();
        }
        ++abi.packedFP8Inputs;
      }
      if (!abi.packedFP8Inputs) {
        source.emitError("packed inputs require at least one FP8 operand");
        return signalPassFailure();
      }
    }
    if (outputBase && outputOffset) {
      source.emitError("choose one output base or offset");
      return signalPassFailure();
    }
    abi.outputBase = outputOffset ? abi.inputBase + uint64_t(outputOffset) : abi.inputEnd();
    if (outputBase)
      abi.outputBase = outputBase;
    abi.outputSlots = source.getNumResults();
    if (abi.inputBase >= (uint64_t(1) << 32) ||
        abi.inputBase % kAtlasBF16TileBytes || abi.outputBase % 32 || failed(abi.verifySpans(source, false))) {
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
      if (!isTile(type, true)) {
        source.emitError("expected BF16 result tiles");
        return signalPassFailure();
      }
      outputs.push_back(abiSlot(i, abi.outputAddress(i), true));
    }
    std::string name = source.getName().str();
    Location loc = source.getLoc();
    OpBuilder b(source);
    auto token = VirtualStateType::get(b.getContext());
    auto fp8 = VirtualFP8Type::get(b.getContext());
    auto bf16 = VirtualBF16Type::get(b.getContext());
    auto wType = VirtualMXUWeightType::get(b.getContext(), unit);
    auto aType = VirtualMXUAccType::get(b.getContext(), unit);
    auto lowered = func::FuncOp::create(b, loc, name, b.getFunctionType({}, {token}));
    lowered->setAttr("atlas.input_dram_base", b.getI64IntegerAttr(abi.inputBase));
    lowered->setAttr("atlas.output_dram_base", b.getI64IntegerAttr(abi.outputBase));
    if (packFP8)
      lowered->setAttr("atlas.packed_fp8_inputs", b.getI64IntegerAttr(abi.packedFP8Inputs));
    lowered->setAttr("atlas.retain_bf16_accumulators", b.getUnitAttr());
    b.setInsertionPointToStart(lowered.addEntryBlock());
    Value state = VirtualStartOp::create(b, loc, token).getNext();
    llvm::DenseMap<Value, Value> results;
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
    for (auto &operation : source.front().without_terminator()) {
      auto tile = dyn_cast<MXU1MatmulOp>(operation);
      if (!tile) {
        operation.emitError("unexpected operation in physical tile graph");
        return signalPassFailure();
      }
      loc = tile.getLoc();
      Value activation = valueOf(tile.getActivation());
      Value weight = valueOf(tile.getWeight());
      auto load = VirtualMXULoadWeightOp::create(b, loc, token, wType, state, weight, unit);
      state = load.getNext();
      Value acc;
      if (auto partial = tile.getPartial()) {
        auto previous = valueOf(partial);
        auto seed = VirtualMXULoadAccBF16Op::create(b, loc, token, aType, state, previous, unit);
        auto step = VirtualMXUAccumulateOp::create(b, loc, token, aType, seed.getNext(),
                                                   activation, load.getWeight(), seed.getAcc());
        state = step.getNext();
        acc = step.getNextAcc();
      } else {
        auto reset = VirtualMXUResetOp::create(b, loc, token, aType, state,
                                               activation, load.getWeight());
        state = reset.getNext();
        acc = reset.getAcc();
      }
      auto read = VirtualMXUReadoutBF16Op::create(b, loc, token, bf16, state, acc);
      state = read.getNext();
      results[tile.getResult()] = read.getValue();
    }
    for (auto [i, operand] : llvm::enumerate(ret.getOperands())) {
      auto value = valueOf(operand);
      state = VirtualOutputBF16Op::create(b, loc, token, state, value, i).getNext();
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
