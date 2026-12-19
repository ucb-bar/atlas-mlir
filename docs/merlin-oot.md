# Compile a placed program on Atlas

Merlin passes a single straight-line entry function containing
`merlin_iface.tile` operations. The Atlas compiler consumes its input, output
and intermediate SSA values. Each image selects one pinned K32 contract.
MXU0 consumes raw finite FP8 tiles and rounds the partial to BF16 after each
reduction step. The model47 MXU1 contract accepts an optional BF16 partial
for an ordered K32 continuation. The host owns input encoding, signed exponent
restoration, bias and other surrounding work.

## Python environments

The mixed graph runtime uses the `refactor/incremental-migration` checkouts of Merlin
and the model2MLIR revision pinned by Merlin. The current OOT integration uses
Python 3.12, PyTorch 2.10.0, TorchAO 0.16.0, and xDSL 0.75.0. Point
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

That extra pins the deployment revisions of Merlin and model2MLIR with xDSL 0.72.0. Keep the Torch 2.11 exporter
and the Python 3.14 numerical checker in their own environments. The standalone capture API uses
`atlas-mlir[capture]` in a separate environment with xDSL 0.68.0. The manifest's build command uses CMake and
the native OOT tools.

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
| `global-opt/` | Merlin reads the shared pass order, fusion policy and numerical admission schemes. |
| `dialect/tile/AtlasTileOps.td` | MLIR TableGen generates the registered functional matrix, BF16 ReLU and fixed-scale FP8 pack operations and verifiers. |
| `conversion/input_to_tile/` | The input pass rewrites actual dispatches to the registered operation with the same SSA operands and results. |
| `conversion/tile_to_isa/` | The first pass binds function arguments and returns to DRAM slots. It creates virtual MXU, load, seed, readout and store operations. The established Atlas pipeline allocates resources, emits instructions, inserts waits and verifies timing. |
| `dialect/isa/` | The Atlas dialect defines the final machine IR. `atlas-emit` encodes it directly. |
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

The [two-layer tile example](../examples/handoff/merlin_tile/two_layer_mlp.mlir)
uses MXU0, BF16 ReLU, fixed-scale FP8 pack, and MXU1. Each operation retains
its numerical type. The native lowerer uses one image for the full tile graph
and publishes every returned BF16 tile. The example starts at the Atlas
functional dialect. The Merlin manifest entry below admits its pinned matrix
contracts, while mixed source quantization and placement require their own
contract bindings.

```sh
build/bin/atlas-opt examples/handoff/merlin_tile/two_layer_mlp.mlir \
  --lower-atlas-tile-to-virtual --atlas-compile | \
  build/bin/atlas-emit --raw-le32 - > program.bin
```

For a Merlin-placed program, invoke the manifest's compile command with the
context emitted by Merlin. The driver publishes the output directory once the
whole compile succeeds.

```sh
python tools/compile.py interface.mlir --context context.json --out compiled
```

`compiled/input.mlir` is the program used for this compile.
`tile.mlir`, `virtual.mlir`, `optimized.mlir` and `machine.mlir`
show the successive stages. `atlas-emit --raw-le32` writes `program.bin` as a sequence of
little-endian 32-bit device words. `abi.json` gives the address, size,
order and layout of each argument and result. FP8 arguments are row-major
A[M,K] and W[N,K]. BF16 tensors place each 16-column half in its own
1024-byte register image. `compile.json` records the pass order, input and
image digests, and the number of words. Before publication the driver decodes
and re-encodes every emitted word against the selected design’s `isa.py`,
checks forbidden instructions and compares the reset and continuation counts
to the input tile graph. The device record includes the ISA digest and a mode
histogram. The optional `tests/test_merlin_oot_model47.py` executes both the
retained-accumulator and published-intermediate variants in the pinned
instruction-model environment selected by `ATLAS_NPU_MODEL_ROOT` and compares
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

### Checked SCF and MemRef DMA

The static transfer entry consumes stock `--lower-affine` output. Merlin
verifies source and destination ranges, aliasing, order and tag ownership.
This backend allocates private VMEM, binds disjoint caller DDR addresses and
assigns each live tag a DMA channel. The native emitter writes `program.bin`.
The backend independently decodes the bytes, checks the launch window and
joins the decoded transfers to the ISA and CIRCT effect binding.

Run this from the Atlas compiler root with the Merlin environment installed.
Set `MERLIN_OOT_DESIGN` to the Atlas spec directory and `MERLIN_ATLAS_FACTS`
to the corresponding CIRCT facts directory.

```sh
merlin schedule dma examples/handoff/memref_dma/two_slots.mlir \
  --external-buffers-disjoint --out out/memref-dma-checked
python tools/compile_memref_dma.py out/memref-dma-checked/dma.mlir \
  --design "$MERLIN_OOT_DESIGN" --facts "$MERLIN_ATLAS_FACTS" \
  --commands "$MERLIN_OOT_DESIGN/../cca.json" \
  --bind 0=0x90000000 1=0x90002000 --out out/memref-dma-image
```

The caller retains the DDR ranges until the image completes. This entry
handles bounded, identity-layout transfers with whole Atlas DMA beats.
It also lowers wrapping i32 addition and subtraction between aligned
scalar VMEM loads and stores. The decoder checks their registers,
constant values and addresses alongside the DMA releases and waits.

`scalar_update.mlir` adds to selected lanes in each loaded panel before
copying it out. Run the same commands with that input. Add `--overlap` to
compare with a second DMA load in flight while the first panel is processed.

### Capture a connected matrix and vector image

`atlas_mlir_native.vector_capture` defines the BF16 sign-clearing ReLU and
fixed-scale E4M3 pack used by Atlas. Give its `decompositions()` to
`m2m.api.convert` when capturing these operators. Both lower to
`linalg.generic` with integer lane arithmetic. Merlin compares the operation
body and tensor layout against a declared mapping before creating a placed
call. The Atlas pass accepts mixed MXU and VPU calls in one image.

For each image, the compiler compares decoded instruction counts with the
verified calls and checks the E8M0 bytes consumed by the selected pack
instructions. Intermediate tiles used only within the image stay in virtual
registers until allocation. Returned BF16 values use the column-half ABI.
Returned FP8 values use the row-major ABI.
