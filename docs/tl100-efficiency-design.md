# TL100 deployment efficiency

The December 3 PC run qualified the four-output residency and eight-output
policies on the complete original and mutated TinyLlama session. Nicolas’s
[handoff](tl100-efficiency-handoff-nicolas.md) records the paired Penguin
measurements and reproduction commands. Both options remain opt-in pending
full-system timing.

## Objective and deliverables

Reduce the cost of the current native Atlas deployment path, preserving its
numerical contract and deployment checks. Prioritize a reproducible improvement
for the December 4 Apple review over porting every historical experiment.

Current user direction: use `ucb-ee194-tapeout/penguin-perfmodel`, focus on Atlas,
finish bounded qualification, and integrate it into deployment. This authorizes
the Atlas application callback changes needed to execute grouped images;
unrelated host optimization remains deferred. The
[Penguin checkpoint](tl100-efficiency-penguin.md) supersedes the original simulator
for development measurements. All new code in this iteration is in Atlas; the
Merlin worktree remains at its migration base.

The first deliverable is a baseline and one isolated improvement, with exact
output checks, physical launch counts, and separate traffic counters. The user
confirmed FireSim is unavailable for now: use the Rust NPU model for development
measurements, then validate total guest cycles on
`FireSimTetheredPenguin26TL100Config`. The guest chip is 500 MHz;
the serial TileLink bus is 100 MHz. FPGA wall time is a different metric.
Only silicon and the team's agreed TL100 F2 configuration supply presentation
performance numbers. Functional-model and Rust results are development evidence.

The presentation should explain the technical decision, show one comparable
before/after table, and state what was actually executed. Coordinate the workload,
measurement interval, roofline/utilization definitions, and slide allocation with
Nicolas, Agustin, and Lux before using the numbers together.

## Branches, ownership, and reproducibility

Use task-owned worktrees; leave the existing working checkouts and saved work alone.

| Repository | Work branch / input | Responsibility |
| --- | --- | --- |
| atlas-mlir | `perf/tl100-efficiency`, based on `refactor/incremental-migration` at `65c8d22c25accea50b544cc5eda6f07b86608149` | Atlas layout, transfers, tile formation, native scheduling, application callbacks, measurements |
| Merlin | `perf/tl100-efficiency`, based on `refactor/incremental-migration` at `6e9bd5c098ed0d428b12c51e10ec51087917fc32` | Shared region assembly, liveness, host workspace, and dispatch mechanisms if needed |
| model2MLIR | `refactor/incremental-migration`; Atlas pins `a16e07f0e09c14606203f07dbc38e31a9b12cec7` | Capture and qualified CPU reduction semantics; upstream source unchanged |
| atlascc | `feat/atlas-migration` | Kit packaging, execution, provenance; no planned changes |

The `oot` extra pins Merlin `6e9bd5c098ed0d428b12c51e10ec51087917fc32`,
including borrowed-buffer preservation and the shared host workspace API used
by the authored compiler. model2MLIR `a16e07f` supplies the qualified CPU
reduction order. These are the actual dependency revisions used by the local
full-session experiment, not moving branch references. The separate legacy
`capture` extra retains its existing dependency set.

Historical donor branches are references, not integration bases:
`perf/model-traffic-reduction`, `perf/model-dispatch-reduction`, and
`perf/quantized-model-efficiency`. The last saved efficiency checkpoints are
Atlas `7e8dbf34` (compiler changes through `7c44a727`) and Merlin `5e33268d`.
The unfinished Atlas output-slice experiment is `wip/quantized-output-slices`
at `eb5dac48`. Do not enable it as part of this first improvement.

## Reuse from other performance branches

The December 3 review checked the remote `perf/*` tips against the authored
linear and attention deployment path. The short-load donor used the counted
matmul provider. The new implementation binds the live extent to the grouped
image ABI. [Original change](https://github.com/ucb-bar/atlas-mlir/commit/cf6fd3f) and [stride correction](https://github.com/ucb-bar/atlas-mlir/commit/701b9bb).

| Branches and revisions | Finding for the current TinyLlama deployment |
| --- | --- |
| `quantized-model-efficiency` at `7e8dbf3` | Ported the short activation loads from `cf6fd3f`. Its follow-up `701b9bb` illustrates why transfer length and packed K stride must remain separate. |
| `dec4-live-rows` at `b543aba`, `dec4-grouped-publication` at `5d6731a`, and `dec4` / `dec4-image-residency` at `a714b7e` | Final host reads, bounded N grouping, and IMEM residency are already active options here. The grouped scheduling, timing, and immutable-operand pass sources match the aggregate branch. |
| `dec4-optimizations` at `cf7de48` | Its transfer-cost planner pairs two M tiles of a linear operation when the row count divides by 64. The measured publication has 198 calls with M=32 and 198 with M=1, so none qualify. |
| `model-compilation-followups` at `528b15a` and `tinyllama-next-optimizations` at `978a3a7` | Grouped images already load the shared activation once per K panel. The donor's weight reuse across M tiles needs at least two M tiles. Each current prefill or decode contraction has one. |
| `model-compilation-operand-reuse` at `3281348`, `model-dispatch-reduction` at `ac077e3`, and `model-traffic-reduction` at `5a79b0f` | The counted-loop providers retain operands or readouts and fuse device stages. The authored callbacks stage each physical launch independently. A port of readout retention would need explicit producer/consumer addresses and ownership across starts. |
| `attention-mlp-bottlenecks` at `95b41de` | This tip is an ancestor of `8b1ca75`. Its PACK-loop and stream scheduling changes are in the branch history. |

The register-aware scheduler in `perf/quantized-model-efficiency` was also
tested on the ten distinct relative-literal programs used by this session.
Enabling `enhanced-virtual-scheduling` emitted byte-identical code in all ten
cases, covering all 11,352 launches. Strict single-image replays reproduced
the full device memory and cycle counts.
[Per-image comparison](measurements/tl100-efficiency-enhanced-scheduler.json)

## What survived migration

Code presence, selection by the active pipeline, and a measured benefit are three
different questions. Nicolas's handover is an experiment inventory; its statement
that none of the optimizations is in the refactor is too broad at the code level.

| Earlier work | Current evidence | Action |
| --- | --- | --- |
| Resource-indexed timing dependencies | `lib/AtlasTiming.cpp` contains the indexed resource history; integrated in the migration history | Preserve; measure compiler work separately from device cycles |
| Short BF16 stores / occupied register halves | Present in `lib/AtlasVirtualToMachine.cpp` | Verify eligible native input actually requests short stores; presence alone does not reduce full-tile outputs |
| Immutable weight reuse | Selected by `global-opt/pipeline.json`; legality includes alias and allocation checks | Inspect emitted images for actual repeated operands; separate K panels are distinct arguments |
| BF16 accumulator retention | Enabled by `conversion/tile_to_isa/AtlasTileToVirtual.cpp` | Preserve ordered K32 semantics and verify retained versus published partials |
| Legacy prefix, layout, and transfer improvements | Numerous `quantized_*` providers and tests are present | Audit the current authored path rather than assuming those providers are selected |
| Token-quantizer batch refinement | Donor `b7fc180d`; not found in current activation-quantizer provider | Defer until the selected workload actually uses device token quantization |
| Output slices | Prototype operation is present in migration; prior end-to-end qualification was unfinished | Keep outside this first implementation |

The active native path is:

```text
Atlas TorchAO export -> model2MLIR typed source -> Merlin region assembly
  -> Atlas authored application
      -> native host regions
      -> model_executor._compile -> Merlin bound tiles -> tools/compile.py
          -> Atlas virtual IR -> allocation/timing -> device image
  -> exactness and input-mutation gate -> linked ELF -> atlascc/TL100 run
```

`authored_application.py` generates both linear and attention callbacks. They
partition M/N into physical tiles and K into bounded segments. Qualified N groups
share one launch per segment; singleton fallback preserves the original ABI-sized
segments. The current native quantizer is a host pack supporting
tensor and head reductions; legacy token-device batching is therefore not an
immediate launch reduction on this path.

The latest Merlin TL100 document reports 396 accelerator regions and 35,904
physical tile launches for the composed TinyLlama session. It reports exact
functional replay of 90 outputs and a successful mutation rejection, plus a
sealed kit. These are upstream documented results, not measurements reproduced
in this worktree. The referenced full-model F2 run artifacts must be obtained and
checked before claiming completion or quoting full-model performance.

## Benchmark and measurement contract

Default workload: the existing complete TinyLlama session, all 22 layers,
32-token prefill followed by one teacher-forced decode token using prefill's live
44-tensor KV cache. Preserve checkpoint/export pins, input tokens, numerical
policy, outputs, placement, and hardware image across baseline and candidate.
Use small shape fixtures to develop changes; identify them as microbenchmarks.

Save the following with each run:

- All repository commits, dirty diff hashes if any, compiler/tool hashes, export
  and input hashes, numerical policy, selected platform and PMU header identity.
- Exact kit and ELF hashes, observed AGFI/configuration, UART and raw PMU data,
  runner command, completion status, and the existing authenticated run receipt.
- All output identities and exactness/mutation receipts. Keep prefill and decode
  separate when timing boundaries permit, and report the whole session too.
- Region count and actual hardware starts separately. Static launch estimates
  must be labeled and checked against executed starts when available.
- Host I/O read/write bytes, host packing/copy work, device DMA read/write bytes,
  and image-loading bytes separately. A smaller host read is not automatically
  a smaller device DMA or serial-TL transfer count.
- Guest cycles for a fixed interval, device compute/stall counters where supported,
  compile time/work, and peak workspace/placement. Do not add counters whose
  intervals overlap. Use the team's agreed utilization definition.

Run baseline and candidate with matching setup and warm/cold policy. Aim for at
least three paired runs, alternating order when practical; retain individual
values and report median and spread. If the full-model cost only permits one
pair, label it as one pair instead of implying repeatability. A reduction in a
local counter must not hide a regression in total guest cycles.

## First implementation: read only live final-result rows (implemented)

### Problem

`_tile_source` currently reads every output port's full BF16 tile into the host
context after every launch. The epilogue of a one-row decode tile consumes only
that row. The result ABI stores the two 16-column halves in separate 1024-byte
register images, so one row needs 32 bytes from each used half, not a contiguous
64-byte prefix of the 2048-byte tile.

### Change

Pass whether a tile invocation is the final K segment from `_tile_calls` to its
generated tile function. For intermediate segments, retain the existing full
read: the next segment uploads the complete BF16 seed. For a final segment,
read the live-row prefix of each used column half into the corresponding offset
of `ctx->result`. Preserve one contiguous read when all rows and columns are
needed; avoid adding callbacks for the common full-tile case.

Derive spans from `TileABI`: rows, columns, result-register count, and register
bytes. Keep typed BF16 element width and column-half storage explicit. Do not
select behavior by model name, values, or expected outputs. Both linear and
attention use the same tile-call generator and should benefit.

For the current 32x32 ABI, illustrative final-segment host reads are:

| Live result | Baseline bytes | Candidate bytes |
| --- | ---: | ---: |
| 1x32 | 2048 | 64 |
| 1x16 | 2048 | 32 |
| 31x32 | 2048 | 1984 |
| 32x32 | 2048 | 2048 |
| Any intermediate K segment | 2048 | 2048 |

These are transfer counts for this callback, not measured latency or a whole-model
speedup. Device image, DMA store size, arithmetic, hardware starts, and host
operand uploads remain unchanged in this first implementation. The expected
benefit is fewer host memory reads/copies for narrow final results; TL100 PMU
measurements must establish whether it matters to total runtime.

### Correctness obligations

1. The port must pass the existing ordered tile-ABI checks.
2. Each read remains inside the output span and lands at its physical offset.
3. Every output element consumed by the linear or attention epilogue is refreshed.
4. Partial final reads must never supply an intermediate continuation seed.
5. No reassociation, rounding, exponent, padding, cache-state, or reference change.
6. Retain existing write/load/start/wait/read failure propagation.
7. Do not weaken exactness, mutation, stack, placement, timing, or DMA-ring gates.

Test the compiled generated C with a recording memory backend: M/N tails on both
sides of the column-half boundary, full tiles, repeated tiles with poisoned
unused storage, K continuation, both linear and attention epilogues, guard bytes,
and injected I/O/start/wait errors. Compare all live outputs and recorded byte
counts. Then replay the actual native deployment and mutation before packaging a
candidate kit. A synthetic memory backend proves transfer behavior, not NPU
arithmetic or hardware performance.

## Atlas device implementation: grouped outputs and operand reuse

### Independent outputs in one image

`tools/profile_native_groups.py` forms typed native graphs with G independent
32x32 results and P ordered K32 panels per result. Across N, activations are
shared; across M, weights are shared. The existing native tile lowering already
supports multiple returned outputs. The harness executes the resulting images
directly with Penguin and counts actual simulator invocations as device launches.
This initial harness demonstrates legal group formation. The subsequent
[deployment integration](tl100-efficiency-deployment.md) now selects bounded
two- and four-output N groups in the actual application callbacks.

Three controls isolate the decisions: separate single-output images, a grouped
image using the existing weight-only pass, and that same grouped source with
the new operand pass. All use identical logical inputs and K order. Grouping
alone need not reduce input DMA bytes; reusing a shared operand does.

Admission derives from the selected native ABI: `(G + 1) * P` input slots,
G output slots, exact port addresses/layouts, and encoded IMEM size. Compilation
retains allocation, generated-schedule, timing, and DMA-ring checks. Group size
does not bypass deterministic compiler budgets. No cross-launch residency is
introduced.

### Opt-in activation reuse

`--reuse-atlas-immutable-operands` extends the existing weight reuse mechanism
to FP8 activations consumed by typed MXU reset/accumulate or legacy matmul.
Both uses of an input in matmul are eligible, provided every use is admitted.
The selected production pipeline remains weight-only until broader validation.

Legality is deliberately narrow:

1. One verified virtual block; no CFG movement or arithmetic rewrite.
2. Boundary inputs match the same slot, or explicit constant-address loads
   match the same full 1024-byte span. These two classes remain separate.
3. A scan of every admitted DRAM writer proves the span is unwritten anywhere
   in the block. Unknown or overlapping writes prevent reuse.
4. Replace duplicate value uses and repair the state chain on a cloned function.
5. Run the actual allocator and its independent verification before accepting
   longer lifetimes. Allocation failure preserves the original function;
   work-budget exhaustion remains a compilation error.

The K1024 experiment exercises the fallback: keeping all 32 shared panels live
does not fit alongside other FP8 operands. Grouping still lowers launches, but
the pass preserves all loads and gains only 0.28% modeled device cycles. This is
evidence against choosing groups by launch count alone.

### DMA issue reservation

Penguin's strict hazard mode rejected an unscheduled image accepted by the
previous simulator: a DMA to a different address issued while an LSU stream
still occupied the same VMEM bank. `AtlasTiming.cpp` now reserves that bank at
DMA issue + 1, matching pinned Penguin's `dma::transfer` and
`scoreboard::hw_bookings`. Unknown VMEM addresses conservatively reserve all
banks. Completion ownership still requires the existing `dma.wait` rules.

Tests cover load/store DMA, same/different banks, and verified inserted delays.
The rejected K64 image now executes exactly under strict Penguin checks. This
aligns the compiler with the selected development model; it does not independently
qualify RTL timing or justify disabling hazards through simulator interlocks.

### Measurement boundary

Penguin is pinned to `8781c5940ef08d3f6243208c319c60042227e69b`, built with
`NPU_CONFIG=atlas`, `rtl-numerics`, and exact LibTorch 2.15. The Atlas adapter
delegates timing and execution unchanged, observes DMA byte counts, and exports
memory/traces. It fails on hazards, illegal termination, or cycle exhaustion.

Every image is compared against the independent ordered-K32 scalar oracle.
Checks include every returned BF16 byte and the complete input/guard memory
span. Reports bind source revisions, compiler and adapter binaries, images,
ABI, oracle, and inputs by hash. No expected outputs are passed into Penguin.
Its default measured-curve DRAM model is not the TL100 serial bus, and device
cycles omit host execution, launch overhead, and image loading.

## Implementation checkpoint and remaining work

1. **Bounded selection implemented.** Groups of two/four N tiles require lower
   combined device DMA bytes and no launch increase. Grouped images cap K32
   panels at 24, authenticate achieved reuse, and retain smaller eligible groups
   and singleton fallback. Work-budget exhaustion remains an error.
2. **Device and scheduler qualification complete for this policy.** All 96
   admitted grouped signatures passed strict Penguin execution, covering both
   group sizes, every panel count, and seeded/reset entry. Eleven deployment
   comparisons additionally cover M/N/K tails and long K continuations.
   Qualified groups select scheduling; singleton fallback retains source order.
3. **Application integration implemented and locally tested.** Published linear
   and attention fixtures execute the actual generated driver, host regions,
   and grouped device images with exact outputs and changed-input checks.
   All four fixtures compile to RV64 objects. This is not full checkpoint replay.
4. **Complete checkpoint qualification.** Singleton and grouped replays passed
   both original and mutation checks after selecting the qualified CPU profile.
   The PC comparison subsequently covered instruction residency and eight-output
   grouping on the same source. [Session results](tl100-efficiency-handoff-nicolas.md)
5. **Measure on TL100 when available.** The user handles F2. Use the team's agreed
   workload, interval, and roofline/utilization definitions before promoting
   comparable numbers into the Apple performance table.

### Earlier full-system worklist (deferred)

1. **Use the Rust development baseline now; validate on TL100 later.** The
   [December 2 checkpoint](tl100-efficiency-results.md) includes exact callback
   execution, host byte counts, device cycles, and DMA counts. Obtain the existing
   checked full-model kit, export, platform archive, and manager access when
   available. Reproduce the authenticated receipt and attribute costs by phase.
2. **Extend the measured final-read change to the real workload.** Keep it only
   if end-to-end evidence supports it; retain baseline behavior for full tiles
   and K continuations. Rust does not measure its host-cycle benefit.
3. **Reduce dispatches in the active path.** Inspect K-segment fragmentation and
   whether multiple independent M/N tiles can share a launch. Derive limits from
   ABI windows, instruction memory, register pressure, and deterministic compile
   budgets. Preserve ascending K32 order and observable intermediates. Add a
   checked fallback when a larger legal image cannot be formed.
4. **Reduce repeated operand traffic.** Audit activation reuse across N tiles and
   weight reuse across M tiles, packed immutable weights, and device-resident
   continuations. Account for aliasing, buffer lifetime, cache coherency, and
   image identity. A host packing reduction and an NPU DMA reduction need distinct
   evidence. Cross-launch residency requires explicit invalidation and ownership.
5. **Improve scheduling after attribution.** Inspect waits, operand readiness,
   DMA/compute overlap, MXU occupancy, and live-range pressure. Compare scheduled
   versus unscheduled images on exact outputs and total cycles. Keep the timing
   verifier and DMA-ring checker mandatory. Do not restore the old globally
   changed prefix-cost heuristic: it regressed a larger panel case.
6. **Revisit device quantization only when it is selected.** The earlier bounded
   batch refinement can reduce launches, but port its admission, replay, work
   limits, and fallback together. Do not silently move quantization or change its
   reduction/rounding contract to create a benchmark win.

Shared scheduling/region mechanisms belong in Merlin. Atlas-specific spans,
encodings, image limits, and issue rules belong here. There is no requirement to
produce a Merlin code change if the first useful improvement is wholly in Atlas.

## Acceptance and review checklist

- [x] Create isolated Atlas and Merlin branches from current migration refs.
- [x] Identify the native entry path and distinguish integrated versus selected work.
- [x] Document target, ownership, metric definitions, implementation, and deferred work.
- [x] Implement final-result host read reduction and execute behavior tests.
- [x] Record reproducible Rust baseline/candidate traffic evidence.
- [x] Measure existing K batching and scheduling on exact Rust microbenchmarks.
- [x] Replace the development backend with pinned Penguin and strict hazards.
- [x] Implement checked activation reuse and correct DMA issue bank timing.
- [x] Measure 11 grouped-output comparisons, including pressure fallback.
- [x] Select bounded groups in the production application dispatch path.
- [x] Qualify all 96 grouped image signatures and 11 deployment comparisons.
- [x] Execute published linear/attention fixtures and compile their RV64 objects.
- [x] Separate useful/issued work, engine activity, and device DMA under the agreed metric contract.
- [x] Implement the fixed-address Penguin session checker and qualify it on published fixtures.
- [x] Replay the current full-model exactness and mutation gates on the candidate.
- [ ] Obtain authenticated TL100 baseline/candidate runs and compare total cycles.
- [ ] Share one consistent before/after table with Nicolas and the agreed slide owner.

Local source regeneration used the verified checkpoint. Hardware
access remains an external prerequisite for TL100 measurements. No new F2
allocation or presentation performance claim is implied by local unit tests or
a successful compiler build.

## References

- Nicolas Reed, `jeremy-optimizations-handover-for-dec4.md`, supplied in Downloads
  (local copy dated December 2): historical experiment inventory and attribution.
- [Current native compiler contract](merlin-oot.md).
- [TinyLlama source, composition, and deployment commands](../examples/merlin_models/tiny_llama/README.md).
- [Merlin TL100 pipeline and upstream evidence](https://github.com/ucb-bar/merlin/blob/6e9bd5c098ed0d428b12c51e10ec51087917fc32/docs/atlas-tl100.md).
- [Historical efficiency worklist](https://github.com/ucb-bar/atlas-mlir/blob/7e8dbf34b09bb888fe103d94228d8383ffa3dcb0/docs/quantized-model-efficiency.md).
