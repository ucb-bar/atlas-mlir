# Compile a placed program on Atlas

Merlin passes a single straight-line entry function containing
`merlin_iface.tile` operations. The Atlas compiler consumes its input, output
and intermediate SSA values. Each operation selects the model47 MXU1 contract
for one 32×32×32 tile. The optional third operand is the prior BF16 partial
for an ordered K32 continuation. The host owns input encoding, signed exponent
restoration, bias and other surrounding work.

## Python environments

The mixed graph runtime uses the `refactor/incremental-migration` checkouts of Merlin
and model2MLIR. The frontend environment used in the runtime replay had Python 3.12,
PyTorch 2.10.0, TorchAO 0.16.0, and xDSL 0.72.0. From a clean Python 3.12
environment, point `MERLIN`, `MODEL2MLIR`, and `ATLAS_OOT` to those source trees:

```sh
python -m pip install -e "$MERLIN[float-reference]" -e "$MODEL2MLIR[quant]"
export PYTHONPATH="$ATLAS_OOT/python${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from merlin.runtime import link_calls, link_regions; from atlas_mlir_native.mixed import compile_mixed'
```

The OOT modules run from the source checkout so they can resolve the design hooks,
native tools, and compile driver named by the manifest. The [complete workload
examples](../examples/merlin_models/README.md) list their model, exporter, and
numerical checker dependencies. The NPU model runs in its own subprocess environment.

Install `atlas-mlir[oot]` for the authored deployment stack in a clean
Python 3.12 environment. model2MLIR requires PyTorch 2.10:

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.10.0+cpu' 'atlas-mlir[oot]'
python -m pip check
```

The extra pins Merlin, model2MLIR, and xDSL 0.72.0. Keep the Torch 2.11 exporter
and the Python 3.14 numerical checker in their own environments. The standalone capture API uses
`atlas-mlir[capture]` in a separate environment with xDSL 0.68.0. The manifest's build command uses CMake and
the native OOT tools.

## Build the native tools

```sh
export MLIR_DIR=/path/to/llvm-install/lib/cmake/mlir
export MERLIN_OOT_DESIGN=/path/to/merlin/examples/designs/atlas/spec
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
| `dialect/tile/AtlasTileOps.td` | MLIR TableGen generates the registered pure `atlas_tile.mxu1_matmul` verifier and op. |
| `conversion/input_to_tile/` | The input pass rewrites actual dispatches to the registered operation with the same SSA operands and results. |
| `conversion/tile_to_isa/` | The first pass binds function arguments and returns to DRAM slots. It creates virtual MXU, load, seed, readout and store operations. The established Atlas pipeline allocates resources, emits instructions, inserts waits and verifies timing. |
| `dialect/isa/`, `conversion/isa_to_llvm/` | The Atlas dialect and LLVM lowering point to their canonical sources in `include/Atlas/` and `lib/`. |
| `tests/test_merlin_oot_compiler.py` | Exercises the native dialect verifier, checked manifest entry, memory map and allocation-sensitive fusions. |

A single-use BF16 readout fed into a same-unit accumulator reload can retain its
accumulator. Before committing this rewrite the native pass verifies the trial
graph and checks its allocation. A separately returned intermediate keeps its
readout. An immutable FP8 weight requested twice can share a load after native
alias and resource checks. The supplied [two-step example](../examples/handoff/merlin_tile/continuation.mlir)
exercises both opportunities.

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
