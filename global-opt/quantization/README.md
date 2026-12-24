# Numerical contracts and section capture

[Capture a section](capture.py) with the loaded design, selected mapping, logical float32 A[M,K] and B[K,N], and an empty output directory. Set ATLAS_TORCHAO_ROOT to the exporter checkout prepared with `python -c 'from atlas_mlir.torchao import setup; setup()'`. The model47 route reads src/reference/ref_numerics.py and src/mxu/accum_torch.py and verifies the digest of each. A pinned checkout containing those two files is sufficient.

With Atlas and its pinned exporter on the Python path, `merlin design recipe SPEC --oot . --mapping mxu1_matmul` inspects the policy admitted by this checkout. `merlin design quant-section SPEC --oot . --mapping mxu1_matmul --inputs operands.npz --out SECTION` applies it to logical float32 matrices named `lhs` and `rhs`. Section capture and mixed-program compilation use Merlin's OOT provider to check the same policy against [schemes.json](schemes.json).

For mxu1_matmul the pinned exporter's default reference rule rounds each panel to BF16, then chooses floor(log2(max(abs(x)))) − 8, or zero for an all-zero panel. Both scale exponents are constant over K. The reference encoder produces normal cap448 E4M3 or positive zero. TorchAO and an executed model2MLIR quantizer must match every exported byte and the RTL pack oracle. The source for an entire layer can choose different exponents from a section's tensors. These section scales do not qualify a model for deployment.

The saved quantizer takes the original float panels. The signed exponents selected by atlas-torchao are fixed in this capture and recorded in tensors.npz. For independent program.pt2 replay in a fresh Python process, call atlas_mlir_native.mxu1_capture.register_tile(design) before loading the export. The next saved program takes the FP8 bytes and calls the numerical tile contract bound to the current design and mapping. Raw BF16 readouts and final host exponent restoration are stored separately. The independent model47 oracle supplies expected words and the pinned exporter’s IPT integer implementation must agree. Its default numba variant normalizes short sums, as required by npu-model b97b2f5. Execution of emitted machine instructions is reported by the experiment runner.

This native compiler accepts the model47 recipe. Merlin separately provides merlin.testgen.float_quant.capture for the legacy MXU0 raw cap240, unit-scale profile with a BF16 rounding step for every product. The two paths have different byte domains and accumulation rules.

After a specification change, `python global-opt/quantization/capture.py PATH_TO_SPEC --out global-opt/quantization/schemes.json` makes the scheme file again, with this repository's python directory and Merlin on PYTHONPATH. Without `--out` it prints the file. The compiler refuses a design whose digest the file does not list. The digest says nothing about the arithmetic, so run [test_activation_pack.py](../../tests/test_activation_pack.py), which compares the lane functions of the specification with those of the capture on every BF16 word.

See [the FP8 numerical contract](../../docs/fp8-numerical-contract.md). The section path uses the BF16 model47 contraction and scalar scale subset. Per-row calibration, attention policies and full-model accuracy require separate evidence.

## Complete reductions

`capture_full_reduction` accepts the complete logical activation and weight operands from the bound source operation. It selects one exponent for the full activation and one for the full weight. It then selects the leading 32 activation and weight rows, retains all K columns, and pads a final short instruction with positive zero. The report binds both observed parents by type, shape, SHA-256, maximum and selected exponent.

The exported product consumes consecutive (activation, weight) FP8 instruction arguments. Every continuation consumes the preceding BF16 SSA result. Host exponent restoration follows the final readout. The integer reference evaluates the entire K reduction independently. The export covers the contraction. A source bias or output cast belongs to a subsequent operation.

This route selects the upstream `reference_hw` scalar-scale recipe with the torch IPT implementation, default reference scaling and no calibration algorithm. Its Linear wrapper accepts floating-point layers of either FP32 or BF16. Its Conv2d wrapper accepts ordinary grouped-by-one, zero-padding-mode convolutions, unfolds input patches, flattens the weight and observes each complete tensor. User-selected skip lists, BF16 opt-outs, per-channel weights and per-token calibration belong to the separately authenticated model export. [Pinned Linear wrapper](https://github.com/ucb-ee290c/atlas-torchao/blob/6400f1258dadc7c14ce623320062adda42cd826f/src/reference/ref_profile.py#L238-L256) · [Pinned convolution wrapper](https://github.com/ucb-ee290c/atlas-torchao/blob/6400f1258dadc7c14ce623320062adda42cd826f/src/reference/ref_attention.py#L465-L555).

[The source-wrapper check](../../tools/check_exporter_wrapper.py) compares one complete-K section and its model readback to the pinned exporter's selected nn.Linear or nn.Conv2d wrapper. It passes the full source activation and parameter through the original upstream selection and scale/pack code. Its accumulator evaluates the measured output rows and columns, including all K terms, before the wrapper applies output casting and source bias.

```sh
python tools/check_exporter_wrapper.py --section OUTPUT_SECTION --bundle PARENT_BUNDLE \
  --exporter-root ATLAS_TORCHAO_CHECKOUT --dtype bfloat16 --out wrapper-check.json
```

Choose the source module's parameter dtype. For convolutions supply its integer stride and padding flags. The checker compares the reconstructed image patches, parameter bytes and simulator output before writing a receipt.
