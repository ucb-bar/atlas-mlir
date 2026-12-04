#include "Atlas/AtlasVirtualBoundaryToDMA.h"
#include "Atlas/AtlasBoundaryABI.h"
#include "Atlas/AtlasImmutableWeightReuse.h"
#include "Atlas/AtlasOps.h"
#include "Atlas/AtlasVirtualVerification.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <cstdint>

using namespace mlir;
using namespace mlir::atlas;

namespace {
uint64_t slotIndex(Operation *op) {
  return op->getAttrOfType<IntegerAttr>("index").getValue().getZExtValue();
}

// One function's boundary tiles and the DRAM windows they address.
struct Boundary {
  SmallVector<Operation *> inputs, outputs;
  AtlasBoundaryABI abi;
};

// Checks the boundary ABI before conversion removes the slot indices, so it
// cannot hide an overflowing or aliased window from the machine lowerer.
FailureOr<Boundary> readBoundary(func::FuncOp function) {
  Boundary boundary;
  function.walk([&](Operation *op) {
    if (isa<VirtualInputFP8Op, VirtualInputBF16Op>(op))
      boundary.inputs.push_back(op);
    else if (isa<VirtualOutputBF16Op>(op))
      boundary.outputs.push_back(op);
  });
  if (boundary.inputs.empty() && boundary.outputs.empty())
    return boundary;
  FailureOr<AtlasBoundaryABI> abi = AtlasBoundaryABI::read(function);
  if (failed(abi) || failed(abi->verifySpans(function)))
    return failure();
  boundary.abi = *abi;
  return boundary;
}

// Replaces the boundary tile `op` with the DMA operation `DMAOp` on its state
// (and, for a store, its tile), addressing `bytes` at DRAM `address`. The state
// chain is kept; the virtual scheduler reorders it by its proven DMA alias
// dependencies.
template <typename DMAOp>
void replaceWithDMA(Operation *op, uint64_t address, int64_t bytes) {
  OpBuilder builder(op);
  auto dram = arith::ConstantIntOp::create(builder, op->getLoc(), int64_t(address), 32);
  auto size = arith::ConstantIntOp::create(builder, op->getLoc(), bytes, 32);
  SmallVector<Value> operands(op->getOperands());
  operands.append({dram, size});
  auto dma = DMAOp::create(builder, op->getLoc(), op->getResultTypes(), operands);
  op->replaceAllUsesWith(dma);
  op->erase();
}

// Each half stores 16 BF16 columns. Place its live rows immediately after
// those of the preceding half within the original output slot.
void storeCompactRows(Operation *op, uint64_t address, unsigned halfBytes) {
  OpBuilder builder(op);
  Location loc = op->getLoc();
  Value state = op->getOperand(0);
  auto size = arith::ConstantIntOp::create(builder, loc, halfBytes, 32);
  for (unsigned half = 0; half < 2; ++half) {
    auto dram = arith::ConstantIntOp::create(builder, loc, address + half * halfBytes, 32);
    state = VirtualDMAStoreBF16SliceOp::create(builder, loc, state.getType(), state,
        op->getOperand(1), dram, size, half * kAtlasRegisterBytes).getNext();
  }
  op->getResult(0).replaceAllUsesWith(state);
  op->erase();
}

struct LowerAtlasVirtualBoundaryToDMAPass
    : PassWrapper<LowerAtlasVirtualBoundaryToDMAPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerAtlasVirtualBoundaryToDMAPass)
  LowerAtlasVirtualBoundaryToDMAPass() = default;
  LowerAtlasVirtualBoundaryToDMAPass(const LowerAtlasVirtualBoundaryToDMAPass &other)
      : PassWrapper(other) {}
  Option<unsigned> prefixSlots{*this, "fp8-prefix-slots", llvm::cl::init(0),
      llvm::cl::desc("Number of leading FP8 inputs whose ABI supplies a zero-padded prefix")};
  Option<unsigned> prefixBytes{*this, "fp8-prefix-bytes", llvm::cl::init(0),
      llvm::cl::desc("Live bytes in each such input; slot addresses retain the full ABI stride")};
  Option<bool> packPrefix{*this, "pack-fp8-prefix", llvm::cl::init(false),
      llvm::cl::desc("Place leading short FP8 inputs consecutively from the input base")};
  Option<bool> compactResults{*this, "compact-bf16-rows", llvm::cl::init(false),
      llvm::cl::desc("Pack the live rows of both result halves and trim the final seed half")};
  StringRef getArgument() const final { return "lower-atlas-virtual-boundary-to-dma"; }
  StringRef getDescription() const final {
    return "Expose boundary input and output transfers as schedulable virtual DMA";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(verifyAtlasVirtualModule(module)))
      return signalPassFailure();
    for (auto function : module.getOps<func::FuncOp>()) {
      if (failed(reuseAtlasImmutableWeights(function)))
        return signalPassFailure();
      FailureOr<Boundary> boundary = readBoundary(function);
      if (failed(boundary))
        return signalPassFailure();
      if ((prefixSlots == 0) != (prefixBytes == 0) ||
          prefixSlots > boundary->abi.inputSlots || prefixBytes > kAtlasRegisterBytes ||
          prefixBytes % 32 != 0 ||
          (packPrefix && (!prefixSlots || prefixSlots > boundary->abi.packedFP8Inputs ||
                          prefixBytes >= kAtlasRegisterBytes)) ||
          (compactResults && (prefixBytes == 0 || prefixBytes >= kAtlasRegisterBytes))) {
        function.emitError("invalid FP8 boundary prefix");
        return signalPassFailure();
      }
      for (Operation *input : boundary->inputs) {
        uint64_t address = boundary->abi.inputAddress(slotIndex(input));
        bool shortInput = slotIndex(input) < prefixSlots;
        if (shortInput && !isa<VirtualInputFP8Op>(input)) {
          input->emitError("a zero-padded FP8 prefix requires an FP8 input");
          return signalPassFailure();
        }
        // A shorter stride only moves these inputs inside their reserved prefix.
        // Weight and seed addresses keep their published alignment and ordering.
        if (packPrefix && shortInput)
          address = boundary->abi.inputBase + slotIndex(input) * uint64_t(prefixBytes);
        if (isa<VirtualInputFP8Op>(input))
          replaceWithDMA<VirtualDMALoadFP8Op>(input, address,
              shortInput ? unsigned(prefixBytes) : kAtlasRegisterBytes);
        else
          replaceWithDMA<VirtualDMALoadBF16Op>(input, address,
              compactResults ? kAtlasRegisterBytes + unsigned(prefixBytes) : kAtlasBF16TileBytes);
      }
      for (Operation *output : boundary->outputs) {
        uint64_t address = boundary->abi.outputAddress(slotIndex(output));
        if (compactResults)
          storeCompactRows(output, address, prefixBytes);
        else
          replaceWithDMA<VirtualDMAStoreBF16Op>(output, address, kAtlasBF16TileBytes);
      }
      // All packed ports are now explicit addresses in verified DMA operations.
      function->removeAttr("atlas.packed_fp8_inputs");
    }
    if (failed(verifyAtlasVirtualModule(module)))
      signalPassFailure();
  }
};
} // namespace

void mlir::atlas::registerLowerAtlasVirtualBoundaryToDMAPass() {
  PassRegistration<LowerAtlasVirtualBoundaryToDMAPass>();
}

std::unique_ptr<Pass> mlir::atlas::createLowerAtlasVirtualBoundaryToDMAPass() {
  return std::make_unique<LowerAtlasVirtualBoundaryToDMAPass>();
}
