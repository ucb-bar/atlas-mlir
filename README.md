# Atlas MLIR

Atlas MLIR is an out-of-tree MLIR dialect and compiler for the Atlas NPU. It is
written by hand as a reference to compare against Merlin-generated target
dialects, and it targets one pinned RTL revision: `ucb-bar/atlas-npu`
`0079c0541111197741a231c002e3843fa6f545b2`.

It has two Atlas levels:

- **Virtual SSA**: BF16/FP8 tile values, state tokens, control flow, atomic DMA,
  and MXU handles before physical placement.
- **Machine IR**: one typed operation per Atlas instruction with its encoded
  fields. All 99 decoder modes of the RTL can be written and encoded.

From machine IR, `atlas-emit` writes the 32-bit instruction words directly, or
the program can go through LLVM (`mlir-translate`, `llc`) as one inline-assembly
block in a RISC-V object. A RISC-V CPU cannot run those words; a host loads them
into Atlas and starts it ([host launch](docs/host-launch.md)).

The repository also ships the `atlas-mlir` Python package (modules `atlas_mlir`
and `atlas_mlir_native`), which plugs Atlas into Merlin's native compiler,
and a small C runtime for the host side.

`pyproject.toml` pins the model2MLIR capture dependency.
The [design page](docs/design.md) explains how a model reaches Atlas.

To read the code, follow a deployment. `python/atlas_mlir/deploy_placed.py` drives it, through the capture in `python/atlas_mlir_native/export_capture.py`, the image plan in `python/atlas_mlir/image_graph.py`, the compiler driver `tools/compile.py` with `conversion/`, and the checks. `test/` holds the tests of the dialect, the native compiler, the host runtime, and packaging, and `tests/` those of the Merlin route from capture to deployment. CTest runs both.

## Merlin OOT compiler

Merlin finds this compiler through `merlin-oot.json`. Merlin verifies a placed tile program and calls this
repository's native compiler. The returned directory contains functional
tile SSA, virtual resources, timed instructions, `program.bin` and its DRAM
ABI. Build, replay and contract details are in the
[Merlin OOT guide](docs/merlin-oot.md).

## Deploy and run an authored export

Use the [atlascc CLI](https://github.com/ucb-bar/atlascc) with the configured
compiler environment and an authenticated export:

```sh
atlascc deploy EXPORT -o OUT
atlascc deploy EXPORT -o OUT --jtag
atlascc run OUT
atlascc run OUT --simulate
```

`OUT` must be fresh. Deploy uses the authored Merlin OOT compiler and requires
bound EXACT against an independent nonzero reference and an executed
output-changing mutation before linking and packaging. DDR is the default for
FireSim and boards with an SPI DDR loader. `--jtag` places the application in
scratchpad for Puffin over JTAG and refuses an overflow. `--simulate` runs the
packaged positive and negative in Spike. See the [deployment guide](docs/deployment.md)
for compiler prerequisites and limits.

EXACT and every staged step execute device launches in penguin-perfmodel at `PENGUIN_PIN`, built and recorded with `python -m atlas_mlir.exactness.penguin_model "$ATLAS_PENGUIN_ROOT"` in a clean checkout. The [exactness checker README](python/atlas_mlir/exactness/README.md) lists the other settings.

## Build

To compile and run a model, use the `setup.sh` of [atlascc](https://github.com/ucb-bar/atlascc). It installs
this compiler with its pinned toolchain. The steps below build this repository alone and run its tests.

Use MLIR, LLVM, and the C/C++ compiler of one installation (tested with LLVM/MLIR 23.1.2).
With an older compiler the link of `atlas-opt` can fail. In an atlascc install, `envs/build` has all three.
Set `CC` and `CXX` to its `bin/x86_64-conda-linux-gnu-cc` and `bin/x86_64-conda-linux-gnu-c++`.
The build also needs CMake and Ninja (or `-G "Unix Makefiles"` in place of `-G Ninja`).

The tests need a [penguin-perfmodel](https://github.com/ucb-ee194-tapeout/penguin-perfmodel) checkout at `PENGUIN_PIN` and Rust (`cargo`) to build it, and a Merlin checkout at the pin of `pyproject.toml`.
The one for `tools/compile_memref_dma.py` also needs the CIRCT facts of the Atlas RTL ([how to make them](docs/merlin-oot.md#python-environments)) and is left out without them.
To build only `atlas-opt` and `atlas-emit`, run just the two `cmake` commands, with `-DATLAS_ENABLE_TESTS=OFF` in the first.

```sh
python -m pip install -e '.[oot,test]' -r tools/requirements-virtual-evaluator.txt
python -c 'from atlas_mlir.torchao import setup; setup()'
export ATLAS_TORCHAO_ROOT="$(python -c 'from atlas_mlir.torchao import source_root; print(source_root())')"
export ATLAS_PENGUIN_ROOT=/path/to/penguin-perfmodel
export MERLIN_NATIVE_ROOT=/path/to/merlin
export PYTHONPATH="$MERLIN_NATIVE_ROOT/src:$MERLIN_NATIVE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MERLIN_OOT_DESIGN="$MERLIN_NATIVE_ROOT/examples/designs/atlas/spec"
export ATLAS_MERLIN_SPEC="$MERLIN_OOT_DESIGN"
python -m atlas_mlir.exactness.penguin_model "$ATLAS_PENGUIN_ROOT"
merlin design import-numerics "$MERLIN_OOT_DESIGN" "$ATLAS_PENGUIN_ROOT/rtl-math/src/tables"
cmake -S . -B build -G Ninja \
  -DMLIR_DIR=/path/to/llvm-install/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python)" \
  -DATLAS_PENGUIN_ROOT="$ATLAS_PENGUIN_ROOT"
cmake --build build --parallel 2
mkdir -p out/work
export TMPDIR="$PWD/out/work"
ctest --test-dir build --output-on-failure --no-tests=error
```

`atlas-opt`, `atlas-emit`, and CTest need the build compiler's C++ runtime.
Set `LD_LIBRARY_PATH=/path/to/compiler/lib:$LD_LIBRARY_PATH` when it differs
from the system runtime; check with `build/bin/atlas-opt --version`.

`ATLAS_PENGUIN_ROOT` must name a clean penguin-perfmodel checkout at `PENGUIN_PIN` in
[`penguin_model.py`](python/atlas_mlir/exactness/penguin_model.py). Configure checks
the checkout, the recorded release digest, and the executable's RTL numerics.
The [Merlin OOT guide](docs/merlin-oot.md) describes the compiler tests and their inputs.

The full CTest also needs `ATLAS_BAREMETAL_IDE`, `MERLIN_EXT_CHIPYARD` with RISC-V GCC, Spike, and riscv-tests, and that GCC on `PATH`, all as [package.yml](.github/workflows/package.yml) sets them up. Without them, `ctest --test-dir build -E 'atlas-(python|required)-'` runs the C++ tests alone.

CTest runs the portable tests with no hardware. Tests that run the RTL need
`ATLAS_RTL_ROOT`, `ATLAS_ARC_MODEL`, `ATLAS_ARC_STATE`, `ATLAS_MODELIR_ROOT`, and `ATLAS_LLVM_BIN`; without them they
skip. To run the Python tests against another build, set `ATLAS_OOT_BIN_DIR` to
its `bin` directory.

Hardware tests remain opt-in.

The full native C export tests also need Clang with RISC-V target support, both
on `PATH` and in `ATLAS_LLVM_BIN`. The native independence test uses
`merlin-targetgen` beside the selected Python interpreter or on `PATH`.

`test/atlas_assembler.py` encodes assembly with penguin-perfmodel's ISA table (`ATLAS_PENGUIN_ROOT`). It is the only assembler the tests use.

## Quick start

```sh
mkdir -p out/quick
build/bin/atlas-opt --lower-atlas-virtual-to-machine --insert-atlas-dma-waits \
  --insert-atlas-delays test/examples/virtual_fp8_two_layer_mlp.mlir > out/quick/mlp.atlas.mlir
build/bin/atlas-emit out/quick/mlp.atlas.mlir                  # hex words
build/bin/atlas-emit --program-json out/quick/mlp.atlas.mlir   # words with decoded fields
build/bin/atlas-opt --convert-atlas-to-llvm-calls out/quick/mlp.atlas.mlir |
  build/bin/atlas-opt --finalize-atlas-llvm-calls -              # LLVM dialect
```

The [handoff examples](examples/handoff/README.md) show the LLVM and ELF stages
for individual tiles. For an application, start with an authenticated
atlas-torchao export and [deploy it with atlascc](#deploy-and-run-an-authored-export).

## Read next

| Doc | Covers |
| --- | --- |
| [Dialect reference](docs/dialect-reference.md) | Operations, verifiers, passes, tools, adding a pass. |
| [Compiler pipeline](docs/compiler-pipeline.md) | Virtual lowering, interpreter, physical program, DMA, LLVM handoff. |
| [Register spilling](docs/register-spilling.md) | FP8/BF16 pressure recovery, VMEM slots, checks and current limits. |
| [Design](docs/design.md) | How a model reaches Atlas, who decides what, and numerics. |
| [Host launch](docs/host-launch.md) | Host runtime, memory map, mailbox, board builds. |
| [Results](docs/placed-results.md) | The models that deploy and match the Atlas reference, with launches, cycles, DMA, and chip times. |
| [Hardware status](docs/hardware-status.md) | Which instructions have run on the RTL, and known RTL/model differences. |

## Limits

The compiler admits specific static shapes, layouts and numerical contracts.
See [placement and numerics](docs/design.md) and [hardware status](docs/hardware-status.md)
for the limits of model and hardware evidence.

## Tensor applications and C integration

The [C integration guide](docs/baremetal-c-integration.md) describes the
authored host handoff and the Baremetal-IDE link. The [instruction memory
guide](docs/instruction-memory.md) covers final size checks and long branches.

The [already-quantized intake guide](docs/already-quantized-intake.md) records byte-preserving code transport and the paired BF16 readout factor domain.

## JTAG bench handoff

For a JTAG bench handoff, run both packaged file-only checks:

```sh
python3 OUT/kit/bench/run_kit.py OUT/kit --dry-run
python3 OUT/kit/bench/check_rung.py kit --bundle OUT/kit --dry-run
```

Packaging and dry checks grant no hardware authorization or silicon evidence.
`atlascc run OUT` performs a fresh preflight and one live rung on the chip.
The bench ladder below uses the packaged wrapper and operator procedure at
`OUT/kit/README.md`. See the [deployment contract](docs/deployment.md). Every step below needs the bench
owner's explicit word for that step, fresh reviewer GO, exclusive ownership, a
fresh UTC stamp, and a fresh authenticated preflight. Preserve supply settings.
Run the ladder in this order:

1. K32 positive. Then stop for a decision.
2. K32 negative.
3. K64 positive.
4. K64 negative.

Stop at the first unexpected result, including a preflight refusal or a
non-empty process check. Do not retry. Preserve all output and receipts.
Before step 1, a dry connect (OpenOCD with the kit's `bench/atlas-soc.cfg`,
`halt`, `reg pc`, and `shutdown`, no load or resume) must halt the hart and
print a PC. One known recovery is allowed, with the bench owner's word: if it
prints `unable to halt hart 0`, unplug the USB cable, power-cycle the board,
replug the USB cable, and rerun the dry connect. Continue only if it then halts
and prints a PC.

Before any hardware step, stage each selected bundle and verify its inventory:

```sh
(cd OUT/kit && sha256sum -c SHA256SUMS)
```

Before each step, run the process check as its own command. It must print only
`pgrep rc=1`; any match means stop and establish ownership:

```sh
pgrep -fa '[r]un_full|[c]hain22|[o]penocd'; echo "pgrep rc=$?"
```

The packaged runner's preflight refuses when any other live command line
contains `openocd`, including a shell that wrote the path in the same command.
Write the exports for one new-kit step into an env file, as a separate command,
in a directory whose path does not contain that word, with a fresh stamp for
every step:

```sh
cd "$BENCH"
cat > env.sh <<EOF_ENV
export NOV_OPENOCD=/path/to/approved/openocd
export BUNDLE=$BENCH/k32
export RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
EOF_ENV
```

Then, from `$BENCH`, preflight, run the process check alone, launch, and
check, each as its own command:

```sh
. ./env.sh; (cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS) \
  && python3 "$BUNDLE/bench/run_kit.py" "$BUNDLE" --dry-run \
  && python3 "$BUNDLE/bench/check_rung.py" kit --bundle "$BUNDLE" --dry-run
pgrep -fa '[r]un_full|[c]hain22|[o]penocd'; echo "pgrep rc=$?"
. ./env.sh; sh "$BUNDLE/run.sh" "$BUNDLE" "$RUN_STAMP"; echo "wrapper rc=$?"
. ./env.sh; python3 "$BUNDLE/bench/check_rung.py" kit \
  "$BUNDLE/runs/kit-$RUN_STAMP-terminal.txt" --bundle "$BUNDLE" \
  --logs "$BUNDLE/runs/kit-$RUN_STAMP" --run-stamp "$RUN_STAMP" \
  --openocd-path "$NOV_OPENOCD"; echo "checker rc=$?"
```

The runner captures directly to fresh paths; do not use `tee`, and do not run
`tail -f` or `less` on an OpenOCD log during a step. Run the checker on the same
host with the same absolute `$BUNDLE`: it compares the recorded commands
exactly. The wrapper stops a runner that outlives its own bounded waits and
records `KIT TRANSPORT_ERROR` with rc 2. A positive requires
wrapper rc 0 and checker rc 0. For a negative step, add `--elf negative/chip.elf`
to the run_kit.py preflight, `--negative` to both checker commands, and
`negative` after the stamp in the `run.sh` command. It requires wrapper rc 1
with a `KIT FAIL UART hash mismatch` line naming each changed output, checker
rc 0, completed status zero, and every output byte matching its bound changed
prediction. A timeout, transport failure, missing completion, or incomplete
capture never qualifies. Deployment failures also stop: preserve
`deploy-status.json` and logs, diagnose the failing stage, and use a fresh
output directory for a corrected deployment. Never edit reference bytes or
receipts.
