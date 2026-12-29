#ifndef ATLAS_TILE_H
#define ATLAS_TILE_H
#include "Atlas/AtlasTarget.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "AtlasTile/AtlasTileOpsDialect.h.inc"
#define GET_OP_CLASSES
#include "AtlasTile/AtlasTileOps.h.inc"

namespace mlir::atlas_tile {
void registerMerlinInputToTilePass();
void registerTileToVirtualPass();
}
#endif
