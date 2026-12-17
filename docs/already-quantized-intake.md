# Already-quantized application intake

The already-quantized path consumes authored E4M3 code tensors and signed int32 exponent tensors. A logical value is `decode_e4m3(code) * 2**exponent`. Codes are stored as unsigned bytes in signless `i8` tensors; they are never interpreted as signed arithmetic operands, decoded into weights, recalibrated, or re-encoded. Exponents remain tensor data, including runtime per-head activation exponents. The source export owns quantization.

Use `atlascc deploy` with a saved atlas-torchao export. Atlas verifies the file inventory, registers the exporter operators, and loads the saved FX graph with its original fixture dtypes. The `atlas_fp8` adapter checks the lifted weights and binds each call to its source node before model2MLIR captures the authored program.

## Authored deployment

`atlascc deploy` uses the authored tile route for QLinear, QConv2D, QK, and PV. The program preserves ascending K32 BF16 partials. Its terminal image applies BF16 VMUL followed by optional truncating BF16 VADD. The [Merlin OOT guide](merlin-oot.md) describes the packed FP8 panel ports, BF16 continuation and readout ports, and resident scale and bias. The [numerical contract](fp8-numerical-contract.md#authored-deployment-readout) describes the exponent and result admission checks.
