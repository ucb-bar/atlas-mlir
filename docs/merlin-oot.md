# Compile a placed program on Atlas

For matrix work Merlin passes a single straight-line entry function containing
`merlin_iface.tile` operations. The Atlas compiler consumes its input, output
and intermediate SSA values. Each image selects one pinned K32 contract.
MXU0 consumes raw finite FP8 tiles and rounds the partial to BF16 after each
reduction step. Both MXU0 and model47 MXU1 accept an optional BF16 partial
for an ordered K32 continuation. The host owns input encoding and surrounding
work. On authored deployment, the terminal image applies BF16 scale with VMUL
and optional intrinsic bias with VADD. The raw tile interface supplies the
partial to its caller for surrounding arithmetic.

For a raw tile chain that spans the whole program, the compiler accepts one `merlin_iface.dispatch` with `schedule = "chain"` per image.

## Standalone rows

A third entry form is one `merlin_iface.reduction` with a typed operand and a BF16 result. The compiler checks the capture recipe in the context and converts the operation to `atlas_tile.reduction`. The registered verifier checks the mapping, numerical digest, entry dtype and width. The same staged emitter supplies the device image for standalone compilation and authored deployment. The standalone ABI describes one physical frame, its repetition count and the generated host packing phase in `row/phase.c`. Use the authored deployment for a complete application.

| Mapping | Entry | Last dimension | Arithmetic |
| --- | --- | --- | --- |
| `rms_norm` | BF16 | 1 to 2048 | Mean of squares, BF16 epsilon 0x3728, square root, reciprocal and scale |
| `softmax` | BF16 | 1 to 1024 | Maximum, subtract, floor at -128, exp, sum, reciprocal and multiply |
| `softmax_rne` | FP32 | 1 to 1024 | Round scores once to BF16, then use the same softmax |

Authored capture requires the authenticated chip BF16 policy. It binds a last-axis source call or a closed group ending in a BF16 cast before lowering mean or RMSNorm. A feature weight multiply stays separate. Real FP32 scores follow the chip profile's nearest-even conversion at both the maximum and subtraction. Raw and rounded inputs and outputs must be finite. The minimum finite BF16 score is allowed. Capture checks the authenticated fixture before offering softmax. It accepts finite score tensors, a private widening, or the checked QK scale. An additive mask must be a known finite fixture tensor and remains in the score producer. Unknown score producers, negative infinity, and FP32 minimum stay on the host. The bound packer independently checks for nonfinite values. The reduction treats every finite score as a value and has no separate fully masked row rule.

After changing an Atlas mapping, regenerate the native contract table from the selected Merlin design and rebuild the tools. The capture and compiler compare each implemented staged sequence with the same design. Keep earlier supported matrix recipes in `schemes.json` when adding the new design's recipes.

```sh
python global-opt/quantization/capture.py "$MERLIN_OOT_DESIGN" --row-contracts > dialect/tile/RowContracts.inc
python global-opt/quantization/capture.py "$MERLIN_OOT_DESIGN"
```

## Python environments

The tested stack is the one atlascc installs: Python 3.12, PyTorch 2.10.0, TorchAO 0.17.0,
and xDSL 0.75.0, with Merlin and model2MLIR at the revisions pinned by `atlas-mlir[oot]`. Point
`MERLIN`, `MODEL2MLIR`, and `ATLAS_OOT` to the source trees.

```sh
python -m pip install -e "$MERLIN[float-reference]" -e "$MODEL2MLIR[quant]"
export PYTHONPATH="$ATLAS_OOT/python${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from merlin.runtime import link_calls, link_regions; from atlas_mlir_native.mixed import compile_mixed'
```

The OOT modules run from the source checkout so they can resolve the design hooks,
native tools, and compile driver named by the manifest. The [complete workload
examples](../examples/merlin_models/README.md) list their model, exporter, and
numerical checker dependencies. The NPU model runs in its own subprocess environment.

The pinned authored deployment stack also has its own Python 3.12 environment.
Install `atlas-mlir[oot]` there with PyTorch 2.10.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.10.0+cpu' 'atlas-mlir[oot]'
python -m pip check
```

That extra pins the deployment revisions of Merlin and model2MLIR with xDSL 0.75.0. Keep the Torch 2.11 exporter
and the Python 3.14 numerical checker in their own environments. The manifest's build command uses CMake and
the native OOT tools.

The `atlas-mlir[capture]` extra and the `.github/workflows/package.yml` workflow are the separate legacy capture
API. They pin an older Merlin and model2MLIR with xDSL 0.68.0 and Torch 2.11.0, are not part of the tested
TorchAO 0.17 stack, and need their own environment.

## Build the native tools

```sh
export MLIR_DIR="$LLVM_INSTALL/lib/cmake/mlir"
export MERLIN_OOT_DESIGN="$MERLIN/examples/designs/atlas/spec"
python tools/build_oot.py
python tests/test_merlin_oot_compiler.py
```

`ATLAS_OOT_BIN_DIR` selects an already built pair of tools. They must contain the
Atlas tile dialect and the two Merlin conversion passes. Each input operation
pins the design description and a digest covering numerical semantics, bindings
and hardware. The input pass also checks the specific contract implemented by
this version of the native compiler. An unrelated change to a model workload can
change its design digest while leaving the hardware contract unchanged.

| Location | What consumes it |
| --- | --- |
| `merlin-oot.json` | Merlin discovers the target, accepted forms and mappings, compiler entry point, and lowering stages. |
| `global-opt/` | Merlin reads the placement plan and numerical admission schemes. Atlas reads the native pass list and applies it to the selected graph. |
| `dialect/tile/AtlasTileOps.td` | MLIR TableGen generates the registered pure `atlas_tile.mxu0_matmul` and `atlas_tile.mxu1_matmul` operations and verifiers. |
| `conversion/input_to_tile/` | The input pass rewrites actual dispatches to the registered operation with the same SSA operands and results. |
| `conversion/tile_to_isa/` | The first pass binds function arguments and returns to DRAM slots. It creates virtual MXU, load, seed, readout, and store operations. Authored images use packed FP8 input ports and add VMUL and optional VADD at terminal readout. Terminal images read scale and bias from private VMEM. The established Atlas pipeline allocates resources, emits instructions, inserts waits and verifies timing. |
| `dialect/isa/`, `conversion/isa_to_llvm/` | The Atlas dialect and LLVM lowering point to their canonical sources in `include/Atlas/` and `lib/`. |
| `tests/test_merlin_oot_compiler.py` | Exercises the native dialect verifier, checked manifest entry, memory map and allocation-sensitive fusions. |
| `runtime/device-image.json` | Declares the Atlas Arc adapter for Merlin's typed calls into `program.bin`. |

The adapter checks the call signature against `abi.json` and derives the register geometry and buffer widths from the selected spec and native encoder. It accepts live tensor bytes and returns logical BF16 output bytes after the device completes. The numerical checker uses the same launch and readback path and compares those bytes with an independent golden.

A single-use BF16 readout fed into a same-unit accumulator reload can retain its
accumulator. Current Merlin-bound MXU1 programs request this edge explicitly in
`merlin_iface.tile_reuse`. Both arms pass through the same allocation and machine
verification. The compile receipt checks the expected counts of physical
accumulator readouts and reloads. A separately returned intermediate keeps its
readout. An immutable FP8 weight requested twice can share a load after native
alias and resource checks. The supplied [two-step example](../examples/handoff/merlin_tile/continuation.mlir)
exercises both opportunities in the native dialect.

```sh
build/bin/atlas-opt examples/handoff/merlin_tile/continuation.mlir \
  --lower-atlas-tile-to-virtual --reuse-atlas-immutable-weights \
  --atlas-compile-unscheduled | build/bin/atlas-emit -
```

For a Merlin-placed program, invoke the manifest's compile command with the
context emitted by Merlin. The driver publishes the output directory once the
whole compile succeeds.

```sh
python tools/compile.py interface.mlir --context context.json --out compiled
```

`compiled/input.mlir` is the program used for this compile.
`tile.mlir`, `virtual.mlir`, `optimized.mlir`, `machine.mlir` and `llvm.mlir`
show the successive stages. `program.bin` is the emitted sequence of
little-endian 32-bit device words. `abi.json` gives the address, size,
order and layout of each argument and result. FP8 arguments are row-major
A[M,K] and W[N,K]. Authored images pack each FP8 port into 1,024 bytes. An
optional BF16 seed follows the FP8 panels. Each BF16 seed or result uses 2,048
bytes and places each 16-column half in its own 1,024-byte register image.
When a scale or bias slice first becomes live, the generated callback writes
its 64-byte channel vector to a DMA input port in the declared device window.
The first image DMA-loads the vector and copies its raw words across the rows
of a private VMEM tile. Terminal images read the resident tile. Linear and
convolution reuse a channel slice across M32 tiles and a scalar scale across
the invocation. Attention reuses one scale tile across the output tiles of
each matrix, or across the invocation when both exponents are scalar.
[AtlasTarget.h](../include/Atlas/AtlasTarget.h) places the side slots at the
end of program VMEM. Authored images pin both slots against spill allocation,
including across intermediate K images. `compile.json` records the pass order,
input and
image digests, and the number of words. Before publication the driver decodes
and re-encodes every emitted word against the selected design’s `isa.py`,
checks forbidden instructions and compares the reset and continuation counts
to the input tile graph. The device record includes the ISA digest and a mode
histogram. The optional `tests/test_merlin_oot_model47.py` executes both the
retained-accumulator and published-intermediate variants on the pinned
penguin-perfmodel selected by `ATLAS_PENGUIN_ROOT` and compares
every output BF16 word and surrounding byte.

## Run the MXU0 image on the Atlas Arc core

An admitted `retain_weight` edge shares one physical weight handle across
consecutive MXU0 products with the same SSA weight. With no selected edge, the
driver loads the weight for each product. Both variants run the native allocator,
timing verifier, instruction encoder, and DMA ring check.
The compile receipt records the acknowledged candidate ID, its physical weight
slot, and the push and consumer word indices after re-decoding the emitted image.

```sh
merlin oot compile . INTERFACE --context CONTEXT --out COMPILED
python tools/check_compiled_tile.py COMPILED \
  --argument FIRST --argument SECOND --argument WEIGHT \
  --golden FIRST_BF16 --golden SECOND_BF16 --out VERIFIED
```

The checker uses `ATLAS_MODELIR_ROOT`, `ATLAS_ARC_MODEL`, and `ATLAS_ARC_STATE`
to run the emitted device image on the standalone CIRCT Arc core. It reads raw
buffers in function ABI order, packs the physical layout, and compares each
row-major BF16 word with the host golden. It saves both output layouts and a
receipt with model and image hashes, halt state, input and guard checks, and
the core's cycle and DMA beat counts.

Use `tools/measure_dispatch.py` as Merlin's `--dispatch-runner` with those same
Arc settings and `MERLIN_ATLAS_MEASURE_SPEC` set to the selected design. The
runner takes the normalized trial interface and stored PyTorch capture from
Merlin, checks that the encoded residency matches the requested edge, and
returns a pinned cycle receipt after the BF16 comparison. The timing window is
the standalone Atlas interface, including device DMA activity.

The hardware-bound conversion uses the virtual-to-machine compiler,
numerical model47 contract and raw operand ordering from Nicolás’s
[deployment branch](https://github.com/ucb-bar/atlas-mlir/pull/53).
Operand and accumulator reuse derive from the native resource and alias checks.
[Operand reuse](https://github.com/ucb-bar/atlas-mlir/pull/44)
The timed stream is checked against the integrated issue-rule table.
[Issue-rule integration](https://github.com/ucb-bar/atlas-mlir/pull/48)

## Authored host math

Authored deployments that call host math require an x86-64-v3 CPU. Merlin
builds its native and RV64 suppliers from the pinned CORE-MATH sources and
checks the required functions against committed IEEE result bits. The RV64
probe runs on the deployment's Spike simulator, selected through `SPIKE`
or `PATH`, using Spike's bare-metal exit protocol without a proxy kernel.
The deployment records the actual archive digests for subsequent link and
manifest checks.
