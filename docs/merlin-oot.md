# Compile a placed program on Atlas

Merlin passes a `merlin.placed` entry with outlined dispatches. The Atlas compiler consumes its input, output
and intermediate SSA values. Each image selects one pinned K32 contract.
MXU0 consumes raw finite FP8 tiles and rounds the partial to BF16 after each
reduction step. The model47 MXU1 contract accepts an optional BF16 partial
for an ordered K32 continuation. The host owns input encoding, signed exponent
restoration, bias and other surrounding work.

## Python environments

Use Python 3.12 and install the compiler and test dependencies from the checkout.
The OOT extra pins Merlin `004226fe1`, model2MLIR `2f699c9e1`, xDSL 0.80.0,
PyTorch 2.10.0, and TorchAO 0.17.0. The Atlas encoder and `to_fp8_saturated`
gave identical bytes with TorchAO 0.16.0 and 0.17.0 for every BF16 bit pattern
at every E8M0 scale code. The pin follows the atlascc compiler environment.

```sh
python -m pip install 'torch==2.10.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[oot,test]'
python -m pip check
python -c 'from atlas_mlir.torchao import setup; setup()'
export ATLAS_TORCHAO_ROOT="$(python -c 'from atlas_mlir.torchao import source_root; print(source_root())')"
```

CTest replays hardware goldens from this pinned exporter checkout, so keep `ATLAS_TORCHAO_ROOT` exported.

Set `MERLIN` to the matching Merlin checkout for the Atlas design.
The exporter and the numerical checker use separate environments.
Build Penguin in a clean checkout from the Atlas compiler root.

```sh
export ATLAS_PENGUIN_ROOT="$PWD/out/package-penguin"
git clone https://github.com/ucb-ee194-tapeout/penguin-perfmodel "$ATLAS_PENGUIN_ROOT"
git -C "$ATLAS_PENGUIN_ROOT" checkout 6184baa9c659e76b5cc6c053dfd2dac0b04f77b9
python -m atlas_mlir.exactness.penguin_model "$ATLAS_PENGUIN_ROOT"
export MERLIN_PENGUIN_PERFMODEL="$ATLAS_PENGUIN_ROOT/target/release/npu-model-rs"
```

The builder checks the revision, runs Cargo with `--locked --release --features rtl-numerics`,
and probes the Atlas configuration. Keep the local `npu-model-rs.build.json`
beside the executable. The checker verifies its revision, command, and SHA-256
before use. Rebuild with the same command after changing toolchains.

Set `Python3_EXECUTABLE` to the Python 3.12 compiler environment and
`ATLAS_PENGUIN_ROOT` to the clean Penguin checkout when configuring CMake.
CTest selects its `target/release/npu-model-rs` for the compiler suites.
See the workflow for RVV Spike setup. Use
`ctest --test-dir build --no-tests=error --output-on-failure`. The compiler
suites require every test to run. `test_memref_dma` runs only if `MERLIN_ATLAS_FACTS`
selects the full CIRCT extraction from the matching Atlas build when configuring CMake.
To generate it from elaborated FIRRTL and the corresponding source tree, follow
Merlin's Atlas example.

```sh
export MERLIN_ATLAS_FACTS="$PWD/out/circt/atlas"
merlin circt extract --design "$MERLIN/examples/designs/atlas" --fir "$ATLAS_FIR" \
  --source-root "$ATLAS_SOURCE_ROOT" --out "$MERLIN_ATLAS_FACTS"
```

## Build the native tools

```sh
export MLIR_DIR="$LLVM_INSTALL/lib/cmake/mlir"
export PYTHONPATH="$MERLIN/src:$MERLIN${PYTHONPATH:+:$PYTHONPATH}"
export ATEN_CPU_CAPABILITY=default
export ATLAS_TORCHAO_ROOT=$(python -c 'from atlas_mlir.torchao import source_root; print(source_root())')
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
| `dialect/tile/AtlasTileOps.td` | MLIR TableGen generates the registered functional matrix, bias, ReLU, and fixed-scale FP8 pack operations and verifiers. |
| `conversion/input_to_tile/` | The input pass rewrites actual dispatches to the registered operation with the same SSA operands and results. |
| `conversion/tile_to_isa/` | The first pass binds function arguments and returns to DRAM slots. It creates virtual MXU, load, seed, readout and store operations. The established Atlas pipeline allocates resources, emits instructions, inserts waits and verifies timing. |
| `dialect/isa/` | The Atlas dialect defines the final machine IR. `atlas-emit` encodes it directly. |
| `tests/test_merlin_oot_compiler.py` | Exercises the native dialect verifier, checked manifest entry, memory map and allocation-sensitive fusions. |
| `runtime/device-image.json` | Declares the Atlas Arc adapter for Merlin's typed calls into `program.bin`. |

The adapter checks the call signature against `abi.json` and derives the register geometry and buffer widths from the selected spec and native encoder. It accepts live tensor bytes and returns logical BF16 output bytes after the device completes. The numerical checker uses the same launch and readback path and compares those bytes with an independent golden.

A single-use BF16 readout fed into a same-unit accumulator reload can retain its
accumulator. A placed Merlin program requests this edge explicitly in
`merlin.tile_reuse`, which the driver passes on as `atlas.tile_reuse`. Both arms pass through the same allocation and machine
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

`compiled/input.mlir` is the program used for this compile. `tile.mlir`, `virtual.mlir`, `optimized.mlir` and
`machine.mlir` show the successive stages. `atlas-emit --raw-le32` writes `program.bin` as a sequence of
little-endian 32-bit device words. For a product loop that loads its streamed tiles into VMEM slots, the pass
`load-atlas-lines` replaces the run of these loads by a loop of 32-byte loads, four DRAM lines at a time, and
compares the two. If the loop streams more than 64 MiB, the native conversion refuses the loads into slots,
the run has another form, or the image does not fit the instruction memory, the loop loads each tile where it
uses it, and `loop_fallback` in `compile.json` says why. A loop that differs from its run or from a replay of
its tiles, or that a check refuses, stops the compile. A deploy then plans smaller images only if a size limit
or a result that no run can check is the reason. The model charges each short load, so the modeled cycles of
such an image rise. If they pass the limit of 100,000,000 for an image, the compile fails and does not fall
back.

The driver then replaces the DMA commands of 1 KiB or more, also in a loop, by calls of a routine that moves
the block line by line (see [instruction memory](instruction-memory.md#capacity-and-control-flow)).
`transfer_calls` in `compile.json` gives the number of calls, the first words of the routines, and the number of
words before. `machine.mlir` and the word map of `atlas-emit --map-json` stand for the words before this step. An
image that keeps its commands has `transfer_calls_kept` with the reason, for example the instruction memory, and a
deploy prints it. A build stops if strict Penguin refuses the words before or after this step, or if the results
differ. An image whose tiles stay on the chip has neither. `abi.json` gives the address, size,
order and layout of each argument and result. For an MXU0 image, `mxu0_operands` lists the
declared operand domain with the inputs and in-image packs that MXU0 multiplies. The checkers
refuse NaN codes and out-of-range exponents in those inputs only, and the compile refuses a pack
whose codes can leave the domain. The checkers refuse an MXU0 image whose ABI has no
`mxu0_operands`, so recompile MXU0 images built before it was added. FP8 arguments are row-major
A[M,K] and W[N,K]. BF16 tensors place each 16-column half in its own
1024-byte register image. `compile.json` records the pass order, input and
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

## Authored host phases

Atlas checks the RV64 object before linking a host phase. A call outside the
admitted Newlib functions stops deployment and identifies the unsupported
symbol. Keep supplier-dependent deployments on their qualified compiler pins.

## Checked SCF and MemRef DMA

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
fixed-scale E4M3 pack used by Atlas. Give its `decompositions(design)` to
`m2m.api.convert` when capturing these operators. Both lower to
`linalg.generic` with integer lane arithmetic. Merlin compares the operation
body and tensor layout against a declared mapping before creating a placed
call. The Atlas pass accepts mixed MXU and VPU calls in one image.

For each image, the compiler compares decoded instruction counts with the
verified calls and checks the E8M0 bytes consumed by the selected pack
instructions. Intermediate tiles used only within the image stay in virtual
registers until allocation. Returned BF16 values use the column-half ABI.
Returned FP8 values use the row-major ABI.
