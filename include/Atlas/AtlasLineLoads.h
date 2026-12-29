#ifndef ATLAS_LINE_LOADS_H
#define ATLAS_LINE_LOADS_H

#include "Atlas/AtlasStream.h"
#include "mlir/Pass/Pass.h"
#include <tuple>

namespace mlir::atlas {

// Loads a run of tiles that kAtlasTagDMASlotLoad marks by half DRAM lines, all left halves first, with one loop for each
// half. Every generated contract describes whole tiles, so the module leaves without them, as a plain timed stream. A run
// of another form keeps its tags and its contracts.
void registerLoadAtlasLinesPass();

namespace line_loads {
using Base = SmallVector<int, 2>;                    // the sum of the values that some registers have before the run
using Piece = std::tuple<Base, uint32_t, uint32_t>; // DRAM base, DRAM byte, VMEM byte of half a line
struct Run {
  std::vector<Piece> pieces;
  std::array<std::pair<Base, uint32_t>, 32> regs; // and a number
  StringRef error;
};

// Runs the instructions from `start` to `end` on symbolic registers. Every load has `size` bytes.
Run follow(const AtlasStream &stream, size_t start, size_t end, uint32_t size);

// Compares the loop at `start` with the run that it replaced and checks it as a timed stream. The registers of `live` are
// read behind it, and `targets` are those of the branches around it. Returns a reason if work before the run is still under
// way at the head of the loop, else nothing. Any other refusal shows a fault of the loop and is an error.
using Targets = llvm::DenseMap<Operation *, Operation *>;
FailureOr<std::string> check(ModuleOp module, const Run &was, const Targets &targets, size_t start, size_t size, uint32_t live);
} // namespace line_loads
} // namespace mlir::atlas

#endif
