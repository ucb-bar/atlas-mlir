#ifndef ATLAS_OPS
#define ATLAS_OPS

include "Atlas/AtlasTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class Atlas_MachineOp<string mnemonic> :
    Atlas_Op<mnemonic, [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]>;

// A small pre-allocation instruction stage.  SSA values express virtual tensor
// def/use; these operations are not encodable until physical placement and
// machine-state materialization have been checked.
def Atlas_VirtualStartOp : Atlas_Op<"virtual_start"> {
  let summary = "Start one pre-allocation Atlas region";
  let results = (outs Atlas_VirtualStateType:$next);
}

def Atlas_VirtualInputBF16Op :
    Atlas_Op<"virtual_input_bf16",
             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Read one externally declared BF16 tile into a virtual value";
  let arguments = (ins Atlas_VirtualStateType:$state, I32Attr:$index);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualBF16Type:$value);
  let hasVerifier = 1;
}

def Atlas_VirtualInputBF16RowOp :
    Atlas_Op<"virtual_input_bf16_row",
             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Read one external BF16 row, at dram_byte or in boundary slot index, and broadcast it across a tile";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       ConfinedAttr<I32Attr, [IntMinValue<0>]>:$index,
                       Optional<I32>:$dram_byte);
  let hasVerifier = 1;
  let results = (outs Atlas_VirtualStateType:$next, Atlas_VirtualBF16Type:$value);
}

def Atlas_VirtualInputFP8Op :
    Atlas_Op<"virtual_input_fp8",
             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Read one externally declared FP8 tile into a virtual value";
  let arguments = (ins Atlas_VirtualStateType:$state, I32Attr:$index);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualFP8Type:$value);
  let hasVerifier = 1;
}

class Atlas_VirtualDMAOp<string mnemonic> :
    Atlas_Op<mnemonic, [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let hasVerifier = 1;
}

// Virtual DMA is atomic: a load returns its tile and a store is complete when
// it returns. insert-atlas-dma-waits places each physical DMA.WAIT after
// virtual-to-machine lowering launches the transfer.
def Atlas_VirtualDMALoadFP8Op : Atlas_VirtualDMAOp<"virtual_dma_load_fp8"> {
  let summary = "Load an FP8 tile from DRAM, before staging and channel allocation";
  let arguments = (ins Atlas_VirtualStateType:$state, I32:$dram_byte,
                       I32:$size_bytes);
  let results = (outs Atlas_VirtualStateType:$next, Atlas_VirtualFP8Type:$value);
}

def Atlas_VirtualDMALoadBF16Op : Atlas_VirtualDMAOp<"virtual_dma_load_bf16"> {
  let summary = "Load a BF16 tile from DRAM, before staging and channel allocation";
  let arguments = (ins Atlas_VirtualStateType:$state, I32:$dram_byte,
                       I32:$size_bytes);
  let results = (outs Atlas_VirtualStateType:$next, Atlas_VirtualBF16Type:$value);
}

// Loads one FP8 tile straight into its VMEM slot, for a later restore. Loads of this kind that follow each other stay
// together, with no other transfer in flight, so that load-atlas-lines can load them line by line.
def Atlas_VirtualDMALoadSlotOp : Atlas_VirtualDMAOp<"virtual_dma_load_slot"> {
  let summary = "Load an FP8 tile from DRAM into a VMEM slot";
  let arguments = (ins Atlas_VirtualStateType:$state, I32:$dram_byte,
                       I32:$size_bytes, Atlas_VirtualSpillType:$slot);
  let results = (outs Atlas_VirtualStateType:$next);
}

def Atlas_VirtualDMAStoreFP8Op : Atlas_VirtualDMAOp<"virtual_dma_store_fp8"> {
  let summary = "Store an FP8 tile to DRAM, before staging and channel allocation";
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualFP8Type:$src,
                       I32:$dram_byte, I32:$size_bytes);
  let results = (outs Atlas_VirtualStateType:$next);
}

def Atlas_VirtualDMAStoreBF16Op : Atlas_VirtualDMAOp<"virtual_dma_store_bf16"> {
  let summary = "Store a BF16 tile to DRAM, before staging and channel allocation";
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualBF16Type:$src,
                       I32:$dram_byte, I32:$size_bytes);
  let results = (outs Atlas_VirtualStateType:$next);
}

// A distinct operation makes older compilers refuse rather than silently
// treating a newly introduced source offset as an ignorable attribute.
def Atlas_VirtualDMAStoreBF16SliceOp : Atlas_VirtualDMAOp<"virtual_dma_store_bf16_slice"> {
  let summary = "Store a prefix of either BF16 register half to DRAM";
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualBF16Type:$src,
                       I32:$dram_byte, I32:$size_bytes,
                       I32Attr:$tile_byte_offset);
  let results = (outs Atlas_VirtualStateType:$next);
}

// Stores return an SSA identity so a reload names its exact reaching writer.
// slot_word uses the same four-byte VMEM word unit as VLOAD/VSTORE bases.
class Atlas_VirtualSpillStore<string mnemonic, Type tile> :
    Atlas_Op<mnemonic, [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, tile:$src,
                       I32Attr:$slot_word);
  let results = (outs Atlas_VirtualStateType:$next, Atlas_VirtualSpillType:$saved);
  let hasVerifier = 1;
}
class Atlas_VirtualSpillLoad<string mnemonic, Type tile> :
    Atlas_Op<mnemonic, [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualSpillType:$saved);
  let results = (outs Atlas_VirtualStateType:$next, tile:$value);
  let hasVerifier = 1;
}
def Atlas_VirtualSpillBF16Op : Atlas_VirtualSpillStore<"virtual_spill_bf16", Atlas_VirtualBF16Type>;
def Atlas_VirtualSpillFP8Op : Atlas_VirtualSpillStore<"virtual_spill_fp8", Atlas_VirtualFP8Type>;
def Atlas_VirtualReloadBF16Op : Atlas_VirtualSpillLoad<"virtual_reload_bf16", Atlas_VirtualBF16Type>;
def Atlas_VirtualReloadFP8Op : Atlas_VirtualSpillLoad<"virtual_reload_fp8", Atlas_VirtualFP8Type>;

// Mutable invocation-local storage. Unlike a saved value, this slot may be
// written by different CFG predecessors. State edges order all accesses.
def Atlas_VirtualSlotOp : Atlas_Op<"virtual_slot",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins StrAttr:$kind, I32Attr:$words, I32Attr:$slot_word,
                       StrAttr:$purpose, DefaultValuedAttr<BoolAttr, "false">:$pinned);
  let results = (outs Atlas_VirtualSpillType:$slot);
  let hasVerifier = 1;
}
def Atlas_SlotValue : AnyTypeOf<[I1, I32, Atlas_VirtualBF16Type, Atlas_VirtualFP8Type]>;
def Atlas_VirtualControlOp : Atlas_Op<"virtual_control",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, I32Attr:$index);
  let results = (outs Atlas_VirtualStateType:$next, AnyTypeOf<[I1, I32]>:$value);
  let hasVerifier = 1;
}
def Atlas_VirtualSaveOp : Atlas_Op<"virtual_save",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualSpillType:$slot,
                       Atlas_SlotValue:$src);
  let results = (outs Atlas_VirtualStateType:$next);
  let hasVerifier = 1;
}
def Atlas_VirtualRestoreOp : Atlas_Op<"virtual_restore",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualSpillType:$slot);
  let results = (outs Atlas_VirtualStateType:$next, Atlas_SlotValue:$value);
  let hasVerifier = 1;
}
// Exact scalar storage access within an allocator-owned slot. Offsets and
// widths are source constants. An optional runtime element index is scaled by
// the access width, then added to byte_offset. Its range must fit the slot;
// no physical register or delay is selected here.
def Atlas_VirtualSlotLoadOp : Atlas_Op<"virtual_slot_load",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualSpillType:$slot,
                       StrAttr:$kind, I32Attr:$byte_offset, Optional<I32>:$index);
  let results = (outs Atlas_VirtualStateType:$next, I32:$value);
  let hasVerifier = 1;
}
def Atlas_VirtualSlotStoreOp : Atlas_Op<"virtual_slot_store",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualSpillType:$slot,
                       I32:$src, StrAttr:$kind, I32Attr:$byte_offset, Optional<I32>:$index);
  let results = (outs Atlas_VirtualStateType:$next);
  let hasVerifier = 1;
}
def Atlas_VirtualSlotCopyOp : Atlas_Op<"virtual_slot_copy",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Atlas_VirtualStateType:$state, Atlas_VirtualSpillType:$src,
                       Atlas_VirtualSpillType:$dst);
  let results = (outs Atlas_VirtualStateType:$next);
  let hasVerifier = 1;
}

def Atlas_VirtualScaleConstantOp : Atlas_Op<"virtual_scale_constant", [Pure]> {
  let summary = "Define an immutable E8M0 scale code";
  let arguments = (ins I32Attr:$code);
  let results = (outs Atlas_VirtualScaleType:$value);
  let hasVerifier = 1;
}

// Reads and writes the fixed weight and accumulator slots of its unit.
def Atlas_VirtualMXUMatmulOp : Atlas_Op<"virtual_mxu_matmul",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Reset one selected MXU with 32 by 32 FP8 operands";
  let arguments = (ins Atlas_VirtualFP8Type:$activation,
                       Atlas_VirtualFP8Type:$weight, I32Attr:$unit);
  let results = (outs Atlas_VirtualBF16Type:$result);
  let hasVerifier = 1;
}

class Atlas_VirtualMXUOp<string mnemonic> :
    Atlas_Op<mnemonic, [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]>;

def Atlas_VirtualMXULoadWeightOp :
    Atlas_VirtualMXUOp<"virtual_mxu_load_weight"> {
  let summary = "Load FP8 weights into a virtual selected-MXU resource";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualFP8Type:$src, I32Attr:$unit);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualMXUWeightType:$weight);
  let hasVerifier = 1;
}

def Atlas_VirtualMXULoadAccFP8Op :
    Atlas_VirtualMXUOp<"virtual_mxu_load_acc_fp8"> {
  let summary = "Initialize an MXU accumulator from a logical FP8 tile";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualFP8Type:$src, I32Attr:$unit);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualMXUAccType:$acc);
  let hasVerifier = 1;
}

def Atlas_VirtualMXULoadAccBF16Op :
    Atlas_VirtualMXUOp<"virtual_mxu_load_acc_bf16"> {
  let summary = "Initialize an MXU accumulator from a logical BF16 tile";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualBF16Type:$src, I32Attr:$unit);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualMXUAccType:$acc);
  let hasVerifier = 1;
}

def Atlas_VirtualMXUResetOp : Atlas_VirtualMXUOp<"virtual_mxu_reset"> {
  let summary = "Reset an MXU accumulator with an FP8 contraction";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualFP8Type:$activation,
                       Atlas_VirtualMXUWeightType:$weight);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualMXUAccType:$acc);
  let hasVerifier = 1;
}

def Atlas_VirtualMXUAccumulateOp :
    Atlas_VirtualMXUOp<"virtual_mxu_accumulate"> {
  let summary = "Consume an accumulator version and continue its contraction";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualFP8Type:$activation,
                       Atlas_VirtualMXUWeightType:$weight,
                       Atlas_VirtualMXUAccType:$acc);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualMXUAccType:$next_acc);
  let hasVerifier = 1;
}

def Atlas_VirtualMXUReadoutBF16Op :
    Atlas_VirtualMXUOp<"virtual_mxu_readout_bf16"> {
  let summary = "Consume an accumulator version and read out a logical BF16 tile";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualMXUAccType:$acc);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualBF16Type:$value);
}

def Atlas_VirtualMXUReadoutFP8Op :
    Atlas_VirtualMXUOp<"virtual_mxu_readout_fp8"> {
  let summary = "Consume an accumulator version and read out a scaled FP8 tile";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualMXUAccType:$acc,
                       Atlas_VirtualScaleType:$scale);
  let results = (outs Atlas_VirtualStateType:$next,
                      Atlas_VirtualFP8Type:$value);
}

// Relays its tile through fixed VMEM scratch, which it reads and writes.
def Atlas_VirtualPackFP8Op : Atlas_Op<"virtual_pack_fp8",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Convert a logical BF16 tile to a logical FP8 MXU operand tile";
  let arguments = (ins Atlas_VirtualBF16Type:$src, I32Attr:$scale_code);
  let results = (outs Atlas_VirtualFP8Type:$result);
  let hasVerifier = 1;
}

def Atlas_VirtualPackRoundTripBF16Op : Atlas_Op<"virtual_pack_roundtrip_bf16", [Pure]> {
  let summary = "Quantize with VPU PACK and unpack at unit scale into a BF16 tile";
  let arguments = (ins Atlas_VirtualBF16Type:$src, I32Attr:$scale_code);
  let results = (outs Atlas_VirtualBF16Type:$result);
  let hasVerifier = 1;
}

// The external quantizer exposes PACK's raw byte order, rather than the MXU
// row relayout performed by virtual_pack_fp8. The low scalar byte is the
// E8M0 code consumed by SELD.
def Atlas_VirtualRawPackFP8Op : Atlas_Op<"virtual_raw_pack_fp8",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "PACK a BF16 tile with a runtime scale and raw byte order";
  let arguments = (ins Atlas_VirtualBF16Type:$src, I32:$scale);
  let results = (outs Atlas_VirtualFP8Type:$result);
}

// The same conversion with a scale known at compile time, which SELI loads
// without scratch memory.
def Atlas_VirtualStaticRawPackFP8Op : Atlas_Op<"virtual_static_raw_pack_fp8", [Pure]> {
  let summary = "PACK a BF16 tile with a static scale and raw byte order";
  let arguments = (ins Atlas_VirtualBF16Type:$src, I32Attr:$scale_code);
  let results = (outs Atlas_VirtualFP8Type:$result);
  let hasVerifier = 1;
}

def Atlas_VirtualVPUUnaryOp : Atlas_Op<"virtual_vpu_unary", [Pure]> {
  let summary = "BF16 VPU unary candidate with virtual register def/use";
  let arguments = (ins Atlas_VirtualBF16Type:$src, StrAttr:$kind);
  let results = (outs Atlas_VirtualBF16Type:$dst);
  let hasVerifier = 1;
}

def Atlas_VirtualVPUBinaryOp : Atlas_Op<"virtual_vpu_binary", [Pure]> {
  let summary = "BF16 VPU binary candidate with virtual register def/use";
  let arguments = (ins Atlas_VirtualBF16Type:$lhs,
                       Atlas_VirtualBF16Type:$rhs, StrAttr:$kind);
  let results = (outs Atlas_VirtualBF16Type:$dst);
  let hasVerifier = 1;
}

def Atlas_VirtualVPUReduceOp : Atlas_Op<"virtual_vpu_reduce", [Pure]> {
  let summary = "BF16 VPU row reduction: each row's result fills that row";
  let arguments = (ins Atlas_VirtualBF16Type:$src, StrAttr:$kind);
  let results = (outs Atlas_VirtualBF16Type:$dst);
  let hasVerifier = 1;
}

def Atlas_VirtualVPUSplatOp : Atlas_Op<"virtual_vpu_splat", [Pure]> {
  let summary = "BF16 tile with every element set to the same raw BF16 bits";
  let arguments = (ins I32Attr:$bits);
  let results = (outs Atlas_VirtualBF16Type:$dst);
  let hasVerifier = 1;
}

def Atlas_VirtualXLUTransposeOp : Atlas_Op<"virtual_xlu_transpose", [Pure]> {
  let summary = "FP8 tile transposed on the XLU: element (j, i) is source (i, j)";
  let arguments = (ins Atlas_VirtualFP8Type:$src);
  let results = (outs Atlas_VirtualFP8Type:$dst);
}

def Atlas_VirtualOutputBF16Op :
    Atlas_Op<"virtual_output_bf16",
             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Write a virtual BF16 tile to an external output boundary";
  let arguments = (ins Atlas_VirtualStateType:$state,
                       Atlas_VirtualBF16Type:$value, I32Attr:$index);
  let results = (outs Atlas_VirtualStateType:$next);
  let hasVerifier = 1;
}

// A state token makes operations non-reorderable, including asynchronous launches.
def Atlas_StartOp : Atlas_Op<"start"> {
  let summary = "Start one physical instruction stream";
  let results = (outs Atlas_StateType:$next);
}

def Atlas_VLoadOp : Atlas_MachineOp<"vload"> {
  let summary = "Load VMEM into a physical tensor register";
  let arguments = (ins Atlas_StateType:$state, I32Attr:$dst, I32Attr:$base,
                   I32Attr:$offset, StrAttr:$format);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_VStoreOp : Atlas_MachineOp<"vstore"> {
  let summary = "Store a physical tensor register into VMEM";
  let arguments = (ins Atlas_StateType:$state, I32Attr:$src, I32Attr:$base,
                   I32Attr:$offset, StrAttr:$format);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_DMAOp : Atlas_MachineOp<"dma"> {
  let summary = "Asynchronous DMA load or store";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$direction,
                   I32Attr:$channel, I32Attr:$reg, I32Attr:$dram,
                   I32Attr:$size);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_DMAWaitOp : Atlas_MachineOp<"dma_wait"> {
  let summary = "Wait for the selected DMA channel";
  let arguments = (ins Atlas_StateType:$state, I32Attr:$channel);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_DMAConfigOp : Atlas_MachineOp<"dma_config"> {
  let summary = "Set DMA base from a scalar register";
  let arguments = (ins Atlas_StateType:$state, I32Attr:$channel,
                   I32Attr:$base_reg);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_MXUPushOp : Atlas_MachineOp<"mxu_push"> {
  let summary = "Push tensor register into an MXU-local weight or accumulator slot";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$unit, I32Attr:$src, I32Attr:$slot);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_MXUMatmulOp : Atlas_MachineOp<"mxu_matmul"> {
  let summary = "Launch an MXU matmul, reset or accumulate";
  let arguments = (ins Atlas_StateType:$state, I32Attr:$unit,
                   I32Attr:$src, I32Attr:$weight_slot,
                   I32Attr:$acc_slot, BoolAttr:$accumulate);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_MXUPopOp : Atlas_MachineOp<"mxu_pop"> {
  let summary = "Pop an MXU-local accumulator to a tensor register";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$format,
                   I32Attr:$unit, I32Attr:$dst, I32Attr:$slot,
                   I32Attr:$scale_reg);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_VPUBinaryOp : Atlas_MachineOp<"vpu_binary"> {
  let summary = "Physical BF16 binary VPU operation";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$lhs, I32Attr:$rhs);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_VPUUnaryOp : Atlas_MachineOp<"vpu_unary"> {
  let summary = "Physical unary VPU operation";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$src);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_VPUPackOp : Atlas_MachineOp<"vpu_pack"> {
  let summary = "Physical BF16/FP8 pack or unpack with explicit E8M0 scale register";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$direction,
                   I32Attr:$dst, I32Attr:$src, I32Attr:$scale_reg);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_VPUReduceOp : Atlas_MachineOp<"vpu_reduce"> {
  let summary = "Physical row or column VPU reduction";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$src);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_VLIOp : Atlas_MachineOp<"vli"> {
  let summary = "Load immediate into tensor register, with broadcast mode";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$mode,
                   I32Attr:$dst, I32Attr:$immediate);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_XLUTransposeOp : Atlas_MachineOp<"xlu_transpose"> {
  let summary = "Physical XLU transpose";
  let arguments = (ins Atlas_StateType:$state, I32Attr:$dst, I32Attr:$src);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

// Scalar/control instruction families use the same state token so issue order
// and interactions with tensor instructions remain visible to the materializer.
def Atlas_ALURegOp : Atlas_MachineOp<"alu_reg"> {
  let summary = "Selected scalar register-register ALU instruction";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$lhs, I32Attr:$rhs);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_ALUImmOp : Atlas_MachineOp<"alu_imm"> {
  let summary = "Selected scalar register-immediate ALU instruction";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$src, I32Attr:$immediate);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_BranchOp : Atlas_MachineOp<"branch"> {
  let summary = "Conditional scalar branch; signed offset is in bytes";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$lhs, I32Attr:$rhs, I32Attr:$offset_bytes);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_JumpOp : Atlas_MachineOp<"jump"> {
  let summary = "JAL or JALR with explicit signed encoded displacement";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$base, I32Attr:$offset);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_DelayOp : Atlas_MachineOp<"delay"> {
  let summary = "Stall for the unsigned 12-bit cycle count";
  let arguments = (ins Atlas_StateType:$state, I32Attr:$cycles);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_UpperOp : Atlas_MachineOp<"upper"> {
  let summary = "LUI or AUIPC with raw 20-bit upper immediate";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$immediate);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_CSROp : Atlas_MachineOp<"csr"> {
  let summary = "CSR read-modify-write or immediate operation";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$source, I32Attr:$address);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_TrapOp : Atlas_MachineOp<"trap"> {
  let summary = "ECALL or EBREAK termination";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_FenceOp : Atlas_MachineOp<"fence"> {
  let summary = "Canonical FENCE encoding";
  let arguments = (ins Atlas_StateType:$state);
  let results = (outs Atlas_StateType:$next);
}

def Atlas_ScalarLoadOp : Atlas_MachineOp<"scalar_load"> {
  let summary = "Scalar or E8M0 scale-register load/immediate";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$dst, I32Attr:$base, I32Attr:$offset);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

def Atlas_ScalarStoreOp : Atlas_MachineOp<"scalar_store"> {
  let summary = "Scalar store to VMEM";
  let arguments = (ins Atlas_StateType:$state, StrAttr:$kind,
                   I32Attr:$src, I32Attr:$base, I32Attr:$offset);
  let results = (outs Atlas_StateType:$next);
  let hasVerifier = 1;
}

#endif
