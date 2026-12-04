# Bounded Atlas grouping in native deployment

The December 3 PC run qualified the four-output residency and eight-output
policies on the complete original and mutated TinyLlama session. Nicolas’s
[handoff](tl100-efficiency-handoff-nicolas.md) records the paired Penguin
measurements and reproduction commands. Both options remain opt-in pending
full-system timing.

Implementation: `0f5b4051`, branch `perf/tl100-efficiency`, based on
`refactor/incremental-migration`. This checkpoint completes local group
qualification and connects the optimization to authored application publication.
Both the singleton and bounded-group baselines passed all 90 original output
checks and the input mutation using the qualified CPU profile. The
[utilization and replay extension](tl100-efficiency-utilization.md) records the
new execution checker and agreed metric definitions.
The user is arranging TL100 F2 validation separately.

## What changed

The authored application's linear/convolution and QK/PV attention callbacks now
select groups of two or four adjacent N tiles when they reduce total device DMA
traffic without increasing launches. This exposes activation reuse across output
tiles. Each image preserves ascending K32 accumulation and the existing BF16
continuation semantics.

`bounded-n-v1` limits grouped images to 24 K32 panels. It derives input and output
capacity from the selected tile ABI, includes seed reads and partial-result writes
in traffic accounting, and only groups when the physical N tile count divides
evenly. A partial last physical tile is allowed; extra dummy output tiles are
not added. Eligible plans are ordered by total DMA traffic, then launches, then
group size. Single-output compilation remains the final fallback.

The real compile path is Torch export → model2MLIR → Merlin placement → Atlas.
Grouped images select the closed `grouped-n-v1` policy, immutable operand reuse,
and verified scheduling. The new registered `atlas-compile-deployment` entry
selects the existing scheduled or source-ordered pipeline explicitly. Merlin's
compile receipt names the pipeline actually executed. All allocation, work,
program-size, timing, and DMA checks remain mandatory.

After compilation, publication checks that the expected shared FP8 loads were
retained. If a successfully compiled candidate did not achieve that reuse, it
tries a smaller eligible group. Compilation errors and exhausted work budgets
propagate. Rejected trial images are not published.

Generated callbacks upload the shared activation once per group, preserve one
seed/result per output, and read all intermediate results before a K continuation.
They retain the prior live-row reads on final segments. Memory layout reserves
every output before placing workspace. Call metadata records the selected plan.
This does not introduce device residency across launches.

`ATLAS_NATIVE_GROUPING=bounded` is the application default on this feature branch.
Use `ATLAS_NATIVE_GROUPING=off` for the singleton baseline. Merlin and model2MLIR
source code and dependency pins are unchanged.

## Qualification

- **96/96 grouped signatures passed:** groups 2 and 4, panel counts 1 through
  24, both reset and seeded entry. Each signature used the real compiler entry,
  checked reuse and the port ABI, and executed with strict Penguin hazards.
  Full device memory matched the independent ordered-K32 oracle, including
  protected bytes, padded tails, and nonzero continuation seeds. This covers
  every admitted signature, not every possible input value.
- **106 focused tests passed.** Coverage includes bounded selection, pressure
  fallback, compiler-budget failures, all output/seed ports, tails, repeated
  calls, continuation, callback errors, and the native receipt chain.
- **Four published application fixtures passed on Penguin:** linear with host
  quantization, per-channel scales and bias, plus two-head QK attention; each
  at K33 and K803. These exercise `publish_application`, generated
  `merlin_forward`, region C, placement, and device images. A second invocation
  changes inputs and checks changed exact outputs; parameter files remain
  unchanged. They are synthetic fixtures, not checkpoint accuracy replay.
- **All four generated applications compiled to RV64 objects** using
  `rv64imafdc/lp64d` and the normal floating-point flags. This is object
  compilation, not platform ELF linking or hardware execution.
- **11 baseline/candidate deployment comparisons passed** with exact logical
  outputs and memory guards. Executed launch and DMA counts equal the selected
  plans. The final comparisons bind the clean implementation commit and source,
  compiler, simulator, oracle, and input hashes.

Penguin remains pinned to `8781c5940ef08d3f6243208c319c60042227e69b`, with
`NPU_CONFIG=atlas`, `rtl-numerics`, LibTorch 2.15.0+cpu, and no interlocks.
Hazards, cycle exhaustion, and non-ecall termination fail execution. Neither
expected outputs nor a modified numerical implementation are supplied to it.

## Development measurements

These compare the actual deployment baseline (singleton, source order) against
the integrated grouping/reuse/scheduling policy. They measure the combined
change. The [earlier device checkpoint](tl100-efficiency-penguin.md) isolates
grouping, reuse, and scheduling separately.

| Synthetic M × N × K | Group | Launches | Device cycles | DMA reads (bytes) | DMA writes (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 35 × 1 | 2 | 2 → 1 | 6,484 → 5,091 | 4,096 → 3,072 | 4,096 → 4,096 |
| 1 × 63 × 33 | 2 | 2 → 1 | 9,902 → 7,344 | 8,192 → 6,144 | 4,096 → 4,096 |
| 1 × 65 × 33 | 1 | 3 → 3 | 14,853 → 14,853 | 12,288 → 12,288 | 6,144 → 6,144 |
| 1 × 100 × 65 | 4 | 4 → 1 | 26,528 → 16,888 | 24,576 → 15,360 | 8,192 → 8,192 |
| 33 × 100 × 65 | 4 | 8 → 2 | 53,056 → 33,776 | 49,152 → 30,720 | 16,384 → 16,384 |
| 1 × 100 × 769 | 4 | 4 → 2 | 174,456 → 111,381 | 204,800 → 136,192 | 8,192 → 16,384 |
| 3 × 100 × 803 | 4 | 4 → 2 | 181,180 → 115,135 | 212,992 → 141,312 | 8,192 → 16,384 |
| 3 × 63 × 803 | 2 | 2 → 2 | 90,590 → 67,504 | 106,496 → 83,968 | 4,096 → 8,192 |
| 1 × 128 × 2051 | 4 | 8 → 3 | 456,276 → 273,712 | 540,672 → 349,184 | 16,384 → 24,576 |
| 1 × 128 × 5633 | 4 | 12 → 8 | 1,222,232 → 753,686 | 1,466,368 → 963,584 | 24,576 → 65,536 |
| 1 × 2048 × 2048 | 4 | 64 → 48 | 6,987,072 → 4,319,296 | 8,388,608 → 5,505,024 | 131,072 → 393,216 |

The last shape uses a representative TinyLlama hidden dimension with synthetic
data. It has **25% fewer launches, 30.77% less total device DMA traffic, and
38.18% fewer modeled device cycles**. Writes increase because the bounded group
uses three K segments instead of one; accounting for them is necessary. The
three-N-tile case deliberately falls back unchanged.

For segmented profiles, one row has a nonzero prefix followed by zero activation
panels to check seed retention. The M3 cases additionally have a row with nonzero
continuation contributions and a zero row. M33 checks the next physical M tile.
The signature sweep uses additional independent fixed seeds.

Runs are deterministic single executions per variant. The model's default
unloaded Mess DRAM curves do not represent TL100's serial-TL bus. Device cycles
exclude host work, host launch overhead, and image uploads. These numbers are
development evidence; only the agreed silicon or TL100 F2 measurements belong
in the Apple performance table.

## Reproduce and hand off

On the prepared worktree:

```sh
source out/env.sh
"$ATLAS_TL100_PYTHON" tools/qualify_native_groups.py \
  --out out/reproduce-group-signatures
"$ATLAS_TL100_PYTHON" tools/profile_native_deployment.py \
  --shape 1 2048 2048 --seed 53 --out out/reproduce-hidden-decode
"$ATLAS_TL100_PYTHON" -m pytest -q \
  tests/test_tile_groups.py tests/test_authored_application.py \
  tests/test_authored_attention.py tests/test_merlin_oot_compiler.py \
  tests/test_grouped_publication.py tests/test_tinyllama_composition.py \
  tests/test_tinyllama_native_source.py tests/test_penguin_model.py
```

Use fresh output directories. `out/env.sh` is machine-local setup, not a portable
dependency lock; the tracked receipt records the actual inputs. See the
[Penguin setup](tl100-efficiency-penguin.md#reproduce) for the pinned runner build.

The [measurement receipt](measurements/tl100-efficiency-deployment.json) includes
the 96-signature result, compact comparison records, and validation hashes.
Raw local artifacts are in `out/group-signature-qualification`,
`out/deployment-final`, and `out/group-rv64-objects`. Input arrays, intermediate
IR, images, traces, memory, and counters remain there for inspection.

For full qualification, run baseline and candidate from
the **same** prefill/decode captures and independent checkpoint outputs. Use
`ATLAS_NATIVE_GROUPING=off` and `bounded` respectively. Follow the existing
[TinyLlama deployment procedure](../examples/merlin_models/tiny_llama/README.md)
for full exactness, input-mutation rejection, ELF validation, and kit receipts.
Do not substitute the synthetic fixtures for those gates. Then the user can run
both kits under `FireSimTetheredPenguin26TL100Config` with the agreed interval and
roofline/utilization definitions. This feature branch has not been merged into
the shared migration branch.

The presentation's [pass-order figure](figures/README.md) explains the technical
flow without making a performance claim.

## Authored instruction residency

The December 3 implementation adds `ATLAS_NATIVE_IMEM_RESIDENCY=off|auto` to
`authored_application.py`. The default is `off`. In `auto`, the compiler replays the exact generated callback order
through the existing `atlas_host_keep_images` cost rule. It selects residency
only when all launched images are PC-independent, fit IMEM, and require fewer
instruction writes than the existing one-image policy. Single-image applications,
unprofitable orders, unsupported control flow, and on-chip placement fall back.

Admission is deliberately limited to straight-line images with one terminal
ECALL and optional DBG0 writes. Atlas DELAY is admitted (its opcode is shared
with JALR, but its funct3 and register fields distinguish it). Branches, PC-relative
addressing, indirect jumps, CSR reads, and early halts retain the word-zero form.
No program words or numerical operations are rewritten.

The driver supplies a 131,072-byte host shadow plus 24 bytes per slot to the
existing runtime. Generated C static assertions verify their ABI sizes; both
arrays occupy actual BSS and remain subject to the existing measured ELF section
budget. The host shadow is distinct from actual occupied device IMEM. A smaller
shadow can be considered later; no host memory saving is claimed here.

Publication binds each start to its compiled call, image hash, and entry word.
The Penguin checker preserves observed IMEM across starts, verifies the selected
body and JAL/NOP entry, then executes those entry instructions on the unchanged
upstream simulator. Its adapter confines every issued instruction to the selected
body after the one-time entry sequence, including ECALL: jumping to another
cached image cannot pass merely because its outputs happen to match. State and
VMEM still reset per launch; only installed instruction bytes are retained.
The functional checker's schedule validator is shared without importing its
Python simulator into the Penguin environment.

The first two-head long-K fixture (`M=3, N=100, K=803`, grouped by four) passed
exact outputs and rejected changed input under both policies. Residency changed
four uploads into two loads and two reuses: 11,616 → 5,840 instruction bytes,
230,270 → 230,278 device cycles, with identical dispatch and DMA counts. The
additional two cycles per launch are included; uploads and host work still lie
outside this device cycle interval. Tests also refuse a corrupt cached body,
a wrong entry, escapes forward/backward into other valid images, and re-entry
into the launch sequence, with recovery on the next persistent-model request.

The first laptop replay stopped during mutation after 12,619 launches. On the
PC, separate compile-only and replay-existing processes completed both cases.
Each session issued 24,816 launches, observed 164,268 upload bytes, and paid
49,632 device cycles for the entry sequences. Nicolas’s handoff lists the
source pins and commands. [Full residency comparison](measurements/tl100-efficiency-residency.json)

## Optional eight-output grouping

`ATLAS_NATIVE_OUTPUT_GROUP_LIMIT=8` extends bounded selection to eight output
columns of tiles. The default remains `4`, and `ATLAS_NATIVE_GROUPING=off` still
selects singleton images. The publication records the requested limit together
with the selected per-call plans and residency setting.

Selection still ranks total DMA bytes before dispatch count. For K=2048, eight
outputs use a 14-panel initial image and 13-panel seeded continuations, bounded
by the 128-input ABI. This reduces dispatches at the same DMA cost as four
outputs. The 2048-by-5632 FFN down projection keeps four outputs because its
extra continuation traffic makes eight more expensive. M/N/K padding and K32
rounding order remain unchanged; a group never adds a dummy output tile.

All **27 legal eight-output image signatures** passed independent arithmetic,
full output/protected-memory checks, exact transfer counts, and strict Penguin
hazard checking: initial panels 1–14 and seeded panels 1–13. The
[image receipt](measurements/tl100-efficiency-eight-output-images.json) records
complete coverage for group eight; it does not claim to requalify the other
sizes or a complete model session. Reproduce it with:

```sh
"$ATLAS_TL100_PYTHON" tools/qualify_native_groups.py --groups 8 \
  --panels 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --out out/eight-output-qualification
```

Twenty-two planner/publication checks passed, including real linear and two-head
attention callbacks at M=3, N=249, K=2048/2051, exact original outputs, observable
mutations, immutable parameters, and interaction with instruction residency.
For the exploratory two-head N=256, K=2048 fixture (residency disabled), changing
four to eight outputs gave 12 → 10 dispatches, 1,079,824 → 1,075,708 device cycles,
and unchanged 1,474,560 DMA bytes. Host I/O bytes also stayed constant: uploads
fell while reads of partial results rose. That small device-cycle gain does not
price host packing, launch gaps, or asymmetric bus costs.

The PC run completed the eight-output full-model gate. Compared with four
outputs at the same residency setting, eight outputs removed 2,728 dispatches
at the same total device DMA. F2 timing is still needed to price the extra
partial-result reads and host work. [Full width comparison](measurements/tl100-efficiency-eight-output.json)

## Uniform K continuations

Set `ATLAS_NATIVE_K_SEGMENTS=uniform-continuations` to reuse a single seeded
image length within a grouped contraction. The planner first derives legal
segments from the input slots, output group and compile-work cap. If there
are at least two continuations, it moves enough K32 panels out of the reset
segment to fill the last continuation. The reset image has room for at least
as many panels as a seeded image, so the new reset segment remains nonempty.
Generated callbacks consume the selected segments in ascending K order.

For equal width and residency, the two same-revision eight-output Penguin
runs passed both TinyLlama cases. The uniform schedule saved 38,180 instruction
upload bytes and 132,352 modeled device cycles per session. The planner suite
passed 24 checks. A further 75 callback/application checks ran with the new
setting, including K=2051 tails, and 28 regression checks passed under the
default. The handoff contains the replay comparison command.
[Schedule receipt](measurements/tl100-efficiency-uniform-continuations.json)

## Short activation transfers for grouped images

A grouped linear or attention contraction with one partial M tile can transfer
just its live FP8 activation rows. At M=1, the callback packs and writes 32
bytes per K32 panel. The compiled image clears the destination register and
loads those 32 bytes. Weight slots, seed slots, and the distance between packed
slots retain their full extents. The image ABI records the live byte count and
number of zero-padded rows. Publication verifies both against the contraction
and includes the extent in the image cache key. Singleton images and contractions
spanning a full M tile use the full activation port.

`ATLAS_NATIVE_ACTIVATION_DMA` selects the transfer policy.

| Value | Group selection and transfer |
| --- | --- |
| `full` (default) | Rank candidates and transfer activations using a full panel. |
| `live-rows-fixed-groups` | Keep the full-panel candidate order, including fallbacks. Transfer the live prefix on eligible grouped images. |
| `live-rows` | Rank candidates by actual transfer bytes, then dispatch count. Transfer the live prefix on eligible grouped images. |
| `live-rows-and-results` | Also pack live BF16 result rows and trim continuation seeds, as described below. |

The one-row sweep covered all 123 legal initial and seeded signatures across
group widths 2, 4, and 8. Each test poisoned the bytes following the prefix,
checked the entire memory image against the independent K32 oracle, and
verified the exact DMA read and write counts. The published linear and
attention callback fixtures also cover M=3, N=100 and K=33/803, including
a short last K panel and a continuation. [One-row image qualification](measurements/tl100-efficiency-one-row-images.json)

To reproduce the two full-session comparisons from the qualified source on
the PC, run the following in the worktree with the pinned Penguin runner in
`out/env.sh`. Each publication uses a fresh directory. The control can serve
both comparisons when all three publications use the same compiler revision
and inputs.

```sh
source out/env.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATLAS_NATIVE_OUTPUT_GROUP_LIMIT=8 ATLAS_NATIVE_IMEM_RESIDENCY=auto
export ATLAS_NATIVE_K_SEGMENTS=uniform-continuations
(
  set -eu
  "$ATLAS_TL100_PYTHON" -c 'import sys; sys.path.insert(0,"tools"); from import_atlas_phase import cpu_profile; print(cpu_profile(require=True))'
  run_dir=$(mktemp -d "$PWD/out/activation-comparison-XXXXXXXX")
  for policy in full live-rows-fixed-groups live-rows; do
    export ATLAS_NATIVE_ACTIVATION_DMA="$policy"
    "$ATLAS_TL100_PYTHON" tools/profile_native_session.py out/source "$run_dir/$policy" --grouping bounded --compile-only
    "$ATLAS_TL100_PYTHON" tools/profile_native_session.py out/source "$run_dir/$policy" --grouping bounded --replay-existing
  done
  "$ATLAS_TL100_PYTHON" tools/compare_native_session_groups.py --compare-fixed-activation-dma \
    "$run_dir/full" "$run_dir/live-rows-fixed-groups" "$run_dir/fixed.json"
  "$ATLAS_TL100_PYTHON" tools/compare_native_session_groups.py --compare-activation-dma \
    "$run_dir/full" "$run_dir/live-rows" "$run_dir/traffic-selected.json"
)
```

To regenerate the image sweep, use a fresh output path with
`tools/qualify_native_groups.py --groups 2 4 8 --activation-rows 1 --out <path>`.

## Compact BF16 result rows

`ATLAS_NATIVE_ACTIVATION_DMA=live-rows-and-results` applies to grouped linear
and attention images whose contraction has one partial M tile. It uses the
existing short FP8 activation load. For R live rows it also stores the first
R × 32 bytes of each BF16 column half. The second store follows the first
in DRAM, so the packed output occupies R × 64 bytes inside the original slot.
For one-token decode this changes a 2,048-byte store to two 32-byte stores.
The image ABI and execution plan expose the packed output extent, which also
bounds the memory the replay checker allows each image to modify.

The callback reads each packed output in one transfer and moves the second
half to its original host offset. The local move supports overlap for more
than 16 live rows. A final tile with at most 16 live columns needs only the
first half. For a continuation it zeros the unused part of
the first half and writes a single seed prefix of 1,024 + R × 32 bytes.
The compiled BF16 load zero-fills the unused tail of the second half.
Each MXU still consumes a complete BF16 seed in ascending K32 order.

`ATLAS_NATIVE_COMPACT_GROUP_PRIORITY` defaults to `traffic`. With `dispatches`,
the compiler tries eligible compact groups in order of increasing launch
count, breaking ties by DMA bytes. Both settings retain the existing group
admission checks and singleton fallback. Full M tiles use the existing
schedule. The original `ATLAS_NATIVE_ACTIVATION_DMA` default is `full`.

To reproduce the full-session runs, use the CPU guard, pinned environment,
eight-output limit, IMEM residency and uniform K settings in the preceding
section. Use a fresh publication for each row and separate compile-only and
replay-existing processes.

| Publication | `ATLAS_NATIVE_ACTIVATION_DMA` | `ATLAS_NATIVE_COMPACT_GROUP_PRIORITY` |
| --- | --- | --- |
| `out/compact-packed-control` | `live-rows` | `traffic` |
| `out/compact-packed-traffic` | `live-rows-and-results` | `traffic` |
| `out/compact-packed-dispatch` | `live-rows-and-results` | `dispatches` |

From those completed publications, write both comparisons to fresh paths.

```sh
python tools/compare_native_session_groups.py --compare-result-dma \
  out/compact-packed-control out/compact-packed-traffic out/compact-results.json
python tools/compare_native_session_groups.py --compare-compact-priority \
  out/compact-packed-traffic out/compact-packed-dispatch out/compact-priority.json
```

All 123 legal one-row images passed the K32 oracle and whole-memory check.
The fixture exercises distinct weights and seeds in both column halves.
To repeat the sweep, run
`tools/qualify_native_groups.py --groups 2 4 8 --activation-rows 1 --compact-results --out <fresh-directory>`.
[Image qualification](measurements/tl100-efficiency-compact-result-images.json)

To isolate the host read change, compile and replay the same compact policy at
`c06071a` and `49cc504` with the same source and Penguin environment. The
comparison authenticates both sessions and checks the full original and
mutated launch logs, deployment, outputs and host byte counts before reporting
the change in read calls.

```sh
python tools/compare_native_session_reads.py out/compact-session-traffic out/compact-packed-traffic out/host-read-comparison.json
```

## Packed FP8 input slots

Set `ATLAS_NATIVE_INPUT_SLOTS=packed-fp8` to reserve one 1,024-byte register
per FP8 activation or weight in a grouped image. Each trailing BF16 seed keeps
its 2,048-byte reservation. The output window starts after those reservations.
One-row activations still transfer only 32 bytes. The compiler checks the
declared argument types, address ranges and allocated image before publication.

The bounded scheduler uses the same input-window byte budget with either
layout. For eight outputs, the packed layout admits 24 K32 panels per seeded
image under the existing compilation limit. An eight-output K=2,048 contraction
then uses three launches per group. The default remains `bf16-stride`.

Use the qualified CPU profile and pinned Penguin environment above. Record a
fresh control and candidate, running these commands for each setting with its
own publication directory.

```sh
export ATLAS_NATIVE_OUTPUT_GROUP_LIMIT=8 ATLAS_NATIVE_IMEM_RESIDENCY=auto
export ATLAS_NATIVE_K_SEGMENTS=uniform-continuations
export ATLAS_NATIVE_ACTIVATION_DMA=live-rows-and-results ATLAS_NATIVE_COMPACT_GROUP_PRIORITY=traffic
# Set ATLAS_NATIVE_INPUT_SLOTS to bf16-stride for the control and packed-fp8 for the candidate.
python tools/profile_native_session.py "$out" "$publication" --grouping bounded --compile-only
python tools/profile_native_session.py "$out" "$publication" --grouping bounded --replay-existing
```

```sh
python tools/compare_native_session_groups.py --compare-input-slots \
  out/dense-fp8-control out/dense-fp8-candidate out/packed-inputs.json
python tools/qualify_native_groups.py --packed-inputs --groups 2 4 8 --out out/packed-prefill-images
python tools/qualify_native_groups.py --packed-inputs --groups 2 4 8 --activation-rows 1 \
  --compact-results --out out/packed-decode-images
```

## Adjacent host writes

`ATLAS_NATIVE_HOST_WRITES=adjacent` lets the generated callback write
consecutive FP8 payloads in one synchronous transfer. It uploads the previous
result's BF16 seeds first, then uses that result buffer to stage FP8 panels.
Each batch ends at the first address gap or the end of the host buffer. The
original per-port device access ranges still govern the launch. Full contiguous
BF16 seeds can share a write. Compact seeds retain gaps and are written
individually. The default is `per-port`.

For a paired comparison, follow the packed-input reproduction commands with
`ATLAS_NATIVE_INPUT_SLOTS=packed-fp8` and use a fresh directory for each
host-write setting. After both original and mutation replays finish, run

```sh
python tools/compare_native_session_reads.py --compare-writes \
  out/dense-fp8-candidate out/adjacent-fp8-writes out/adjacent-host-writes.json
```

The comparison verifies the two complete launch logs byte for byte, including
image identity, input/output DRAM hashes, guard checks and device counters.
The host write callback count is measured separately from the device interval.

## Extended K continuations

Set `ATLAS_NATIVE_K_SEGMENTS=extended-continuations` with packed FP8 inputs
to admit up to 26 K32 panels when this eliminates a segment. The ordinary
24-panel plan remains eligible if the larger image cannot retain its shared
activations. The K32 reduction order is preserved. With the other settings
from the adjacent-host-write comparison, compile and replay fresh publications
for `uniform-continuations` and `extended-continuations`, then run

```sh
python tools/compare_native_session_groups.py --compare-panel-limit \
  out/extended-k-control out/extended-k-candidate out/extended-comparison.json
```

Add `--extended-continuations` to either packed FP8 image sweep command to
exercise the complete 26-panel policy at widths two, four and eight.

## Independent attention matrices

`ATLAS_NATIVE_ATTENTION_BATCHES=grouped` admits two or four independent
matrices per image when each fits a single M tile, one complete grouped N
tile span and one K segment. The batch count must divide evenly and the total
outputs must fit the configured group limit. Each matrix keeps its own FP8
activations, weights, exponent and output slice. The default is `separate`.

Use the extended K settings above for both fresh publications. Run the CPU
guard, compile-only and replay-existing for each. Compare the completed sessions
and reproduce the grouped image coverage with

```sh
python tools/compare_native_session_groups.py --compare-attention-batches \
  out/batched-heads-control out/batched-heads-candidate out/batched-comparison.json
python tools/qualify_native_groups.py --matrices 2 --groups 4 8 --packed-inputs \
  --extended-continuations --out out/two-matrix-images
python tools/qualify_native_groups.py --matrices 4 --groups 8 --packed-inputs \
  --extended-continuations --out out/four-matrix-images
```

Repeat each image sweep in another fresh directory with
`--activation-rows 1 --compact-results` for one-token decode.

## Relative address materialization

`ATLAS_NATIVE_SCALAR_LITERALS=relative` enables a signed 12-bit ADDI when a
scalar helper register already contains a nearby literal. The machine planner
invalidates its known value on register writes and control-flow boundaries.
The default remains `absolute`. With the grouped attention settings above,
compile and replay each setting into a fresh publication. Then run

```sh
python tools/compare_native_session_groups.py --compare-scalar-literals \
  out/relative-literals-control out/relative-literals-candidate out/relative-literals.json
```

Add `--relative-literals` to each packed single- and multiple-matrix
image sweep for both full rows and compact decode.

## Compact instruction residency

`ATLAS_NATIVE_IMEM_RESIDENCY=compact` simulates physical residency, sizes the
driver shadow to the occupied high-water mark, and verifies the placement with
that bound. When an image is already resident, the driver updates only the
entry jump. The adjacent NOP was established when the frame was populated.
The compiler uses the ordinary load path when residency would cost more
instruction writes. The default remains `off`.

With relative scalar literals and the grouped attention settings above, compile
and replay `auto` and `compact` in fresh directories. Compare both runs with

```sh
python tools/compare_native_session_residency.py --compare-compact \
  out/compact-imem-control out/compact-imem-candidate out/compact-imem.json
```

## Reusing 26-panel continuations

`ATLAS_NATIVE_K_SEGMENTS=uniform-26` also considers a 26-panel continuation
when the launch count ties and the contraction has at least three segments.
Shortening the initial reset segment can let several K lengths reuse a seeded
image. The smaller candidate remains available if a larger image fails the
compiler's operand reuse test. With compact residency, relative literals and
grouped attention enabled, compile and replay `extended-continuations` and
`uniform-26` into fresh directories. Then run

```sh
python tools/compare_native_session_groups.py --compare-uniform-26 \
  out/shared-k-control out/shared-k-candidate out/uniform-26.json
```

## Adjacent host reads

`ATLAS_NATIVE_HOST_READS=adjacent` reads consecutive full BF16 output ports
into the existing host result buffer. A final tile with at most 16 live
columns omits its unused half. Partial-row outputs with gaps preserve their
individual reads. The default remains `per-port`. Use identical uniform-26
settings for both publications, compile and replay each, then run

```sh
python tools/compare_native_session_reads.py --adjacent-reads \
  out/adjacent-reads-control out/adjacent-reads-candidate out/adjacent-reads.json
```

## Grouped-query decode

`ATLAS_NATIVE_ATTENTION_BATCHES=shared-kv-rows` recognizes identical adjacent
KV matrices from the source broadcast, reshape and head-wise quantization.
The selected number of heads divides each repeated group and its query rows
fit one M tile. The callback packs live query rows and indexes each head's
scale and output separately. Independent heads use the grouped attention path.

With adjacent host reads and the uniform-26 settings above, compile and replay
`grouped` and `shared-kv-rows` into fresh directories. Compare them and check
the selected eight-row image against the arithmetic oracle with

```sh
python tools/compare_native_session_groups.py --compare-shared-kv \
  out/kv-rows-control out/kv-rows-candidate out/kv-rows.json
python tools/qualify_native_groups.py --groups 2 --panels 2 --activation-rows 8 \
  --compact-results --packed-inputs --relative-literals --extended-continuations \
  --out out/stacked-query-images
```

## Shared weights across prefill heads

`ATLAS_NATIVE_ATTENTION_BATCHES=shared-kv` extends the grouped-query proof to
full-row attention. Each admitted image binds one set of RHS ports and a
separate set of activation ports for each head. The compiler counts the
immutable FP8 loads in the finished image before selecting it. An image that
reloads a shared operand falls back to the independent-head form at that width.

With the preceding settings and `ATLAS_NATIVE_HOST_READS=adjacent`, compile
the `shared-kv-rows` and `shared-kv` policies into separate fresh directories.
Replay each original and mutation in its own replay process after compilation.
Compare the publications with

```sh
python tools/compare_native_session_groups.py --compare-shared-weights \
  out/kv-weights-control out/kv-weights-candidate out/kv-weights.json
```

For the four-query prefill oracle, run
`tools/qualify_native_groups.py --matrices 4 --groups 8 --shared-weights
--packed-inputs --relative-literals --extended-continuations --out out/weights-m4`.
The two-query sweep uses `--matrices 2 --groups 4 8`. To exercise partial
tiles, repeat each in a fresh directory with `--activation-rows 17 --compact-results`.

## Decode DMA staging

Use the common-KV, uniform-26 settings with compact instruction residency,
packed FP8 input slots, adjacent host reads and writes, relative scalar
literals and live-row/result DMA. Set `ATLAS_NATIVE_DMA_STAGING` to
`single-bank`, `banked-live-rows` or `banked-live-suffix`. Single-bank
is the default. The latter two qualify explicit-DMA, single-block grouped
images with partial M. Placement uses idle VMEM banks, subject to the
allocator's register-only admission check. Suffix trimming additionally
tracks zero padding per staging window. Unknown writes and block boundaries
invalidate that information.

Use fresh output directories, the qualified CPU guard and separate
compile-only and replay-existing processes as above. Compare the completed
publications from each matched compiler revision.

```sh
python tools/compare_native_session_groups.py --compare-banked-staging out/banked-staging-control out/banked-staging-candidate out/banked-result.json
python tools/compare_native_session_groups.py --compare-prefills out/trim-prefills-resumed-control out/trim-prefills-resumed-candidate out/trimmed-result.json
```

## Consecutive live FP8 activation slots

Set `ATLAS_NATIVE_INPUT_SLOTS=packed-live-rows` alongside
`ATLAS_NATIVE_HOST_WRITES=adjacent` and the preceding banked-live-suffix
configuration. In grouped images whose activation ports have a known
partial M extent, the compiler places those prefixes consecutively in the
reserved activation region. Weight, BF16 seed and output addresses retain
their existing alignment. Full tiles continue to use register-sized FP8
slots. The driver coalesces complete payloads that fit its existing buffer.
The default input layout remains `bf16-stride`.

For a matched pair, use `packed-fp8` for the control and
`packed-live-rows` for the candidate, then compare the qualified replays.

```sh
python tools/compare_native_session_groups.py --compare-live-ports out/consecutive-activation-control out/consecutive-activation-candidate out/consecutive-activations.json
```

## Forwarding BF16 prefill results

Use the consecutive activation configuration above. Compile the control
with `ATLAS_NATIVE_CONTINUATION_IO=host` (the default) and the candidate with
`ATLAS_NATIVE_CONTINUATION_IO=forward-reset`. Use a fresh directory and
separate compile-only and replay-existing processes for each publication.
For admitted grouped full-row contractions, the compiler places the reset
result at the next image's BF16 seed addresses after verifying that its FP8
staging spans are disjoint. The driver skips the intervening host read and
write. Later continuation steps and partial-row decode use the usual driver
transfers.

```sh
python tools/compare_native_session_groups.py --compare-forwarded-seeds out/forwarded-reset-control out/forwarded-reset-candidate-v2 out/forwarded-reset-session.json
```

The paired comparator checks the observed read and write reductions against
the sizes and counts in the published contraction plans for both runs.

## Forwarding a full-row reduction chain

With bounded grouping, packed FP8 inputs and a uniform continuation width,
`ATLAS_NATIVE_CONTINUATION_IO=forward-chain` can keep each private prefill
partial in device DRAM until its next consumer. Two input frames alternate.
Each seeded program writes exactly the BF16 range that the other program
declares as seed input. Frame bases are one configured input window apart.
The compiler checks each port's byte extent and representation and verifies
that uploads for the following launch cannot overwrite the partial.
The final launch returns the completed result to the host. Short-row packed
results use the existing host conversion between result and seed layouts.

The compact IMEM planner also evaluates reserving one slot per distinct
program when the complete working set fits in both IMEM and the host shadow.
It counts body uploads and entry jumps over the actual launch order. A smaller
differentially patched table can still win when programs change few words.
The deployment record names the chosen runtime and every installed entry.

From the atlascc checkout with the qualified CPU environment active, point
`session` at the authenticated TinyLlama export and `runs` at a directory
with room for both publications. Each policy requires a fresh compile directory.

```sh
for policy in forward-reset forward-chain; do
  scripts/tl100-optimized env ATLAS_NATIVE_CONTINUATION_IO="$policy" \
    python sources/atlas-mlir/tools/profile_native_session.py "$session" "$runs/$policy" --grouping bounded --compile-only || exit 1
  scripts/tl100-optimized env ATLAS_NATIVE_CONTINUATION_IO="$policy" \
    python sources/atlas-mlir/tools/profile_native_session.py "$session" "$runs/$policy" --grouping bounded --replay-existing || exit 1
done
python sources/atlas-mlir/tools/compare_native_session_chain.py \
  "$runs/forward-reset" "$runs/forward-chain" "$runs/chain-comparison.json"
```

The comparator checks both sets of 90 hashes, the checkpoint, mutation,
immutable buffers, contraction schedules, device DMA and issued MACs.
It reconciles the predicted saved bytes and callback counts with the
observed host read and write callbacks for each input.
