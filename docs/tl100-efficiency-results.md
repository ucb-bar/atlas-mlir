# Native deployment efficiency checkpoint — December 2

The new host-read optimization is implemented on `perf/tl100-efficiency`.
Nine Rust-backed microbenchmarks passed exact numerical and memory checks.
These are development results, not silicon or TL100 F2 measurements.

This is the historical `npu_model_rs` checkpoint. New Atlas device work uses
the [Penguin checkpoint](tl100-efficiency-penguin.md). Penguin exposed a DMA/LSU
bank conflict in the old unscheduled images; the compiler now includes the
missing issue reservation. Do not treat old simulator acceptance as Penguin
hazard qualification or compare differently compiled images as a paired run.

## New change: final-result host reads

The generated native callback now reads only the live rows of the final result's
used column halves. Intermediate K results still receive a full read because
the next launch uploads the complete result as its seed. Full result tiles
retain a single read. Both linear and attention callbacks select the final
segment through the same call generator.

Baseline: `authored_application.py` from Atlas `65c8d22c25accea50b544cc5eda6f07b86608149`.
Candidate: the modified callback in this branch. Both execute the same native
images, inputs, runtime, and numerical oracle. Dimensions are M×N×K.

| Shape | Host read bytes, baseline → candidate | Hardware launches | Rust device cycles |
| --- | ---: | ---: | ---: |
| 1×16×32 | 2,048 → 32 | 1 | 3,242 |
| 1×32×64 | 2,048 → 64 | 1 | 4,951 |
| 32×32×64 | 2,048 → 2,048 | 1 | 4,951 |
| 33×35×65 | 8,192 → 3,168 | 4 | 26,528 |
| 1×32×2051 | 4,096 → 2,112 | 2 | 114,069 |

Launches, device DMA bytes, device cycles, and host uploads are unchanged by this
patch. Rust does not charge the CPU's copies or memory fences. The 1×32 case saves
96.875% of host readback bytes for that final tile, but adds a second read callback
to reach the second column half. A TL100 measurement is needed to establish
whether fewer bytes outweigh that callback/fence overhead in total runtime.

## Scheduling experiment

The deployed compiler currently selects `atlas-compile-unscheduled`. The existing
`atlas-compile` pipeline also schedules virtual and machine work while retaining
allocation, timing, and DMA-ring verification. The benchmark can explicitly
select either pipeline; this change does not alter deployment's pipeline choice.

| Shape | Unscheduled device cycles | Scheduled device cycles | Reduction |
| --- | ---: | ---: | ---: |
| 1×32×64 | 4,951 | 4,681 | 5.45% |
| 33×35×65 | 26,528 | 24,732 | 6.77% |
| 1×32×2051 | 114,069 | 102,506 | 10.14% |

The scheduled cases used the same inputs, produced the same complete outputs,
and preserved memory outside the declared output ports. Launch and DMA byte
counts did not change. This is evidence to pursue broader scheduler qualification,
not permission to extrapolate a full-model speedup or change the hardware default.

## Dispatch audit: K batching is active

An explicit diagnostic control limits each image to one K32 panel. Comparing it
with the current native ABI's legal two-panel K64 image confirms an existing
optimization is selected by the new path. Both use unscheduled lowering and the
new final-read callback.

| 1×32×64 configuration | Launches | Device cycles | DMA read bytes | DMA write bytes | Host read bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| One K32 panel per launch (diagnostic control) | 2 | 8,138 | 6,144 | 4,096 | 2,112 |
| Current K64 grouping | 1 | 4,951 | 4,096 | 2,048 | 64 |

Both results matched the independent ordered-K32 oracle. Grouping keeps the
continuation in the image and removes a launch and a seed round trip. The 39.16%
device-cycle reduction is an isolated batching comparison. It is not a new gain
introduced by this patch, and should not be added to the scheduling percentage.

## What was checked

- 81 tests passed; one authenticated-export test was skipped because
  `ATLAS_AUTHORED_EXPORTS` is not available on this machine.
- Generated C transfer tests cover 60 M/N/final-segment combinations, both halves,
  full seeds, poisoned unused state, context guards, and six failure stages.
- Executed linear and two-head attention callback tests check K-segment selection,
  tail handling, scaling, and their different output types.
- The native compiler entry, contract refusal, ordered operand ABI, and DMA-ring
  refusal tests passed using tools built from this migration worktree.
- All nine Rust experiments executed actual generated host C with the host runtime
  and compiled native instruction images. Each result matched the independent
  scalar `mxu1_cap448_lane` oracle with ordered K32 rounding. Output guards and
  memory outside device output ports were checked. Baseline and candidate final
  device memories were identical.

The harness emulates synchronous MMIO completion around each Rust invocation.
It measures real callback read/write byte counts and modeled device cycles,
excluding CPU execution time, runtime launch overhead, and IMEM upload time.
The Rust backend uses RTL numerics, CPU compute, `register_rows` pack layout,
and its existing measured-curve DMA model. That model is not calibrated here as
a TL100 serial-link measurement. Simulation wall time is not a performance result.

The tests do not establish full-model accuracy, application quality, a packaged
ELF's correctness, or target utilization. Those checks remain separate.

## Reproduce

Use Python with the migration dependencies and the native tools from this branch.
This run used Python 3.14.4, Torch 2.10.0+cpu, xDSL 0.72.0, Merlin `6e9bd5c0`,
model2MLIR `a16e07f0`, and Rust `a231973e`. Exact revisions, source digests, tool
hashes, outputs, and counters are in the
[machine-readable checkpoint](measurements/tl100-efficiency-rust-dec2.json).
These source checkouts are recorded explicitly; they do not silently replace the
different dependency pins currently declared in Atlas's package metadata.

On this task's machine, from the Atlas worktree:

```sh
source out/env.sh
"$ATLAS_TL100_PYTHON" tools/profile_native_tile_reads.py \
  --simulator legacy \
  --rust-model /home/jeremymills/projects/npu_model_rs/target/release/npu-model \
  --baseline-ref 65c8d22c25accea50b544cc5eda6f07b86608149 \
  --shape 1 32 64 --out out/reproduce-decode-k64
```

For another machine, set `PYTHONPATH` to the Atlas `python` and `adapter`
directories, Merlin's `src`, and model2MLIR's source root. Supply
`--design /path/to/merlin/examples/designs/atlas/spec`,
`--native-bin /path/to/atlas/build/bin`, and
`--rust-model /path/to/npu_model_rs/target/release/npu-model` explicitly.
Keep generated temporary files under a task-owned `TMPDIR`.
To reproduce historical instruction images and cycles, also use the native
compiler from `cd2be239`; newer compiler timing rules may change the images.

Use `--pipeline atlas-compile` for the scheduling experiment and
`--panels-per-launch 1` for the diagnostic batching control. Choose a new output
directory for each run. Each directory contains native tile/virtual/machine IR,
instruction images and ABI, generated baseline/candidate C, inputs, outputs,
Rust memory bundles/state dumps, and `comparison.json`.

The complete local experiment set is under `out/profiles-v2/`; the concise tracked
checkpoint binds each raw report by SHA-256. The runtime and compiler receive no
expected output values; the independent oracle is used only after execution.

## Next actions

1. Expand the scheduler comparison to larger native tile groups and pressure cases,
   retaining exactness and bounded compilation. If robust, add an explicit,
   provenance-bound selection to the deployment flow and qualify that path.
2. Investigate combining multiple M/N tiles per launch and sharing their operands.
   The current K batching is already present; the next dispatch gain must address
   another source of launches or an actual ABI limit.
3. Obtain the current full-model export/checked kit from Nicolas or Agustin, replay
   the host-read patch through the exactness and mutation gates, and measure the
   same baseline/candidate pair on TL100 when access is available.

See the [design and ownership plan](tl100-efficiency-design.md) for legality,
measurement boundaries, deferred work, and presentation requirements.
