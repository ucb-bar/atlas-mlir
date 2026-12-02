# Offline Atlas board test suite

The verified SoC JTAG connection and reconnection procedure are documented in
[sophialake-jtag.md](sophialake-jtag.md), with its matching
[OpenOCD configuration](sophialake-soc-jtag.cfg). The initial seven Atlas-MLIR
images that ran on the board were [ECALL](run-ecall.openocd.tcl),
[ADDI+ECALL](run-addi-ecall.openocd.tcl),
[scalar 7+5 to DBG1](run-scalar-add-dbg1.openocd.tcl),
[scalar VMEM round trip](run-scalar-vmem.openocd.tcl), and
[on-chip VPU BF16 addition](run-vpu-add-onchip.openocd.tcl),
[MXU0 FP8 matmul](run-mxu0-onchip.openocd.tcl), and
[MXU1 FP8 matmul](run-mxu1-onchip.openocd.tcl). Each bounded run script
records its stop, clear, IMEM readback, completion and host resume checks.
The [counter qualification](COUNTER_BOARD_RESULTS_2026-11-10.md) adds internal
cycle and retired-instruction snapshots to the on-chip VPU and MXU cases.
The [file-driven GEMM32 panels](GEMM32_FILE_DRIVEN.md) include pretrained
TorchAO gate tiles with on-device BF16 activation packing and VPU scale
restoration, tested separately on MXU0 and MXU1. Their bounded runners restore
the entire touched VMEM window and reject unqualified source panels.

`prepare.py` compiles and verifies candidate images without opening USB, JTAG,
GDB or the Atlas board. It never flashes anything. Output directories must be
fresh. The index records the image SHA-256, instruction mix, IMEM size and
whether the image issues DMA. It records static dispatch counts; these are not
MXU/VPU utilization or measured cycles.

The first four cases are ECALL, ADDI+ECALL, scalar 7+5 to DBG1, and a scalar
VMEM round trip; all are free of DMA. The on-chip VPU and both on-chip MXU cases
are also free of DMA. The other cases exercise VPU, MXU0, MXU1,
a small attention tile, two-layer MLP, and 16-tile attention and MLP examples.
Merlin compiles GEMMs, a 3×3 convolution expressed
as im2col+GEMM, and a captured 32×32 attention/MLP graph. Native cases have
mandatory and optimized schedules. The three `smolvla_*_shape_fp8` cases use
the M00/M01/M02 matrix shapes from Merlin's SmolVLA capsules; the original
capsules use i8, whereas these Atlas diagnostic cases use signed E4M3. They
are shape probes, not verified SmolVLA model outputs or a full SmolVLA capture.

## Prepare

Use the matching `feat/atlas-model-compilation` revisions of Merlin and Atlas
MLIR and the build instructions in
[native-merlin-binding](../../../docs/native-merlin-binding.md). Build a Merlin
snapshot with `--io-memory-bytes 1048576`. Then, from the Atlas MLIR root:

```sh
export ATLAS_OOT_BIN_DIR=/path/to/atlas-build/bin
export PYTHONPATH=/path/to/merlin/src:$PWD/python
python examples/handoff/board_suite/prepare.py \
  --tier all --atlas-bin "$ATLAS_OOT_BIN_DIR" \
  --python /path/to/compiler-venv/bin/python \
  --snapshot /path/to/snapshot --out /path/to/fresh-suite
```

The selected configuration assumes 128 KiB IMEM and 1.5 MiB VMEM. The
`1048576` byte compiler option is a **DMA-visible external I/O window**, not
extra VMEM. Every image is checked against the IMEM limit and for an ending
ECALL; Merlin also verifies its artifacts. These checks do not establish the
connected board's actual memory map, DRAM route, cache behavior or reset path.
The four control images, on-chip VPU addition, and both on-chip MXU cases
avoid DRAM. All other cases remain gated on those platform facts.

`suite-index.json` lists checked cases, failures and mandatory/optimized static
differences. Each Merlin GEMM case has `compiled/` with the binary, execution
plan and verification receipt. `fixtures/sample-{0,1}/` contains packed E4M3
inputs and an exact BF16 reference in the device's pair-halves output layout.
The convolution fixture independently evaluates direct NHWC valid convolution
and checks it against im2col GEMM before writing the expected output. The
larger GEMM cases also have a C package and shared host runtime under `c/`.
Compile the generated case C and `runtime/atlas_host.c` once, using the
Baremetal-IDE integration described in
[baremetal-c-integration](../../../docs/baremetal-c-integration.md).

The captured attention/MLP graph is a compiler fixture from
`test/examples/captured_attention_mlp32_linalg.mlir`. Its generated `c/`
package includes a callable host bridge, constants, binary and manifest. It
is unlinked and needs the platform's MMIO, memory and cache callbacks. The
graph C requires `-DATLAS_DIAGNOSTIC_GRAPH_PRECISION=1` when compiled. The
suite does not include staged runtime samples or a validated model output for
this graph. Do not launch the raw binary without the bridge's execution plan,
constant placement and input conversion. A real captured model handoff uses
the staged-capture path in [resident_layers](../resident_layers/README.md).

## Board sequence once the SoC USB enumerates

Consult the operator before **each** board test. Start with only the ECALL
case. Confirm the SoC port's USB identity and JTAG target, then establish a
tested reset/halt procedure and verify that the hart is stopped. Before each
launch, restore a known program and data state: reset/halt the SoC, clear the
reserved IMEM and DMA buffers or load fresh guarded data, confirm the selected
image hash and memory ranges, and check the launch/status CSRs are idle.
Use a bounded completion poll. On a timeout or unexpected status, stop; do not
reuse the device context or buffers until a reset/halt and state check succeed.
Do not flash the board as part of this suite.

After the control case, run one bounded case at a time. The on-chip VPU/MXU
cases above require only qualified VMEM; other larger programs still require
proof of a DMA-visible memory route, reserved address
ranges and working cache clean/invalidate hooks (or established coherence).
Compare both samples and guard bytes after every invocation. Record image hash,
build ID, reset result, status/error CSRs, raw host-cycle samples and output
comparison. Host `rdcycle`, a device model's cycles and MXU/VPU utilization are
distinct measurements. The counter-qualified on-chip cases report measured
Atlas cycles and instructions, but no direct per-unit utilization. Profiling on
`npu_model` or AtlasCore RTL should be stored as
a separate tier with its simulator revision and input hashes before claiming
throughput or pipeline overlap.
