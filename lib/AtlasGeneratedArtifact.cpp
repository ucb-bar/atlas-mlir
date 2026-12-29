#include "Atlas/AtlasGeneratedArtifact.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::atlas;

namespace {
constexpr llvm::StringRef kTags[] = {
    kAtlasTagDMATransfer, kAtlasTagMXUCommand, kAtlasTagTileCommand,
    kAtlasTagCFGBlock, kAtlasTagCFGEdge, kAtlasTagCFGBranch,
    kAtlasTagCFGSource, kAtlasTagCFGOperation, kAtlasTagCFGHelper,
    kAtlasTagScalarResult, kAtlasTagTensorResult, kAtlasTagScalarArgument};
constexpr llvm::StringRef kContracts[] = {kAtlasDMAContract, kAtlasMXUContract,
                                          kAtlasTileContract, kAtlasCFGContract,
                                          kAtlasSourceMemoryContract, kAtlasBufferContract};
constexpr llvm::StringRef kPreserved[] = {
    kAtlasGeneratedMarker, kAtlasDMAContract, kAtlasMXUContract,
    kAtlasTileContract, kAtlasCFGContract, kAtlasSourceMemoryContract, kAtlasBufferContract,
    kAtlasTimingState, kAtlasTimingProvider, kAtlasProgramSizeLimit,
    "atlas.dram_contract", "atlas.timing_assumptions"};
} // namespace

ArrayRef<StringRef> mlir::atlas::atlasPreservedModuleAttrs() { return kPreserved; }

FailureOr<unsigned> mlir::atlas::atlasProgramWordLimit(Operation *op) {
  Attribute raw = op->getAttr(kAtlasProgramSizeLimit);
  if (!raw) return kAtlasGeneratedWordLimit;
  auto bytes = dyn_cast<IntegerAttr>(raw);
  if (!bytes || !bytes.getType().isSignlessInteger(64) || bytes.getInt() <= 0 ||
      bytes.getInt() % 4 || uint64_t(bytes.getInt()) > kAtlasIMEMCapacityBytes)
    return op->emitOpError("program size limit must be an aligned positive i64 within selected IMEM capacity");
  return unsigned(bytes.getInt() / 4);
}

FailureOr<AtlasArtifactKind> mlir::atlas::classifyAtlasGeneratedArtifact(ModuleOp module) {
  Attribute marker = module->getAttr(kAtlasGeneratedMarker);
  if (!marker) {
    bool metadata = llvm::any_of(kContracts, [&](StringRef name) { return module->hasAttr(name); }) ||
                    llvm::any_of(module.getBody()->getOperations(), [](Operation &op) {
                      return llvm::any_of(kTags, [&](StringRef tag) { return op.hasAttr(tag); });
                    });
    if (!metadata)
      return AtlasArtifactKind::HandWritten;
    return module.emitOpError("generated resource metadata requires an Atlas virtual-to-machine artifact marked ")
        << kAtlasGeneratedMarker << " = \"" << kAtlasGeneratedVersion << '"';
  }
  auto version = dyn_cast<StringAttr>(marker);
  if (!version || version.getValue() != kAtlasGeneratedVersion)
    return module.emitOpError("unsupported Atlas virtual-to-machine artifact marker; only ")
        << kAtlasGeneratedMarker << " = \"" << kAtlasGeneratedVersion << "\" is supported";
  for (StringRef name : kContracts)
    if (!module->hasAttr(name))
      return module.emitOpError() << kAtlasGeneratedVersion << " artifact requires " << name;
  if (!module->hasAttr(kAtlasTimingState))
    return module.emitOpError() << kAtlasGeneratedVersion << " artifact requires an explicit " << kAtlasTimingState;
  return AtlasArtifactKind::Generated;
}

LogicalResult mlir::atlas::requireAtlasGeneratedArtifact(ModuleOp module) {
  auto kind = classifyAtlasGeneratedArtifact(module);
  if (failed(kind))
    return failure();
  if (*kind != AtlasArtifactKind::Generated)
    return module.emitOpError("expected an Atlas virtual-to-machine artifact");
  return success();
}

void mlir::atlas::dropAtlasGeneratedContracts(ModuleOp module) {
  module->removeAttr(kAtlasGeneratedMarker);
  for (StringRef name : kContracts)
    module->removeAttr(name);
  for (Operation &op : module.getBody()->getOperations()) {
    for (StringRef tag : kTags)
      op.removeAttr(tag);
    op.removeAttr(kAtlasTagDMASlotLoad);
  }
}
