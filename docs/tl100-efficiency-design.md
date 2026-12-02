# TL100 deployment efficiency

Status: first implementation and Rust measurements complete, 2026-12-02.
Owner: Jeremy Mills. Full-model and FireSim validation remain follow-up work.

## Objective and deliverables

Reduce the cost of the current native Atlas deployment path, preserving its
numerical contract and deployment checks. Prioritize a reproducible improvement
for the December 4 Apple review over porting every historical experiment.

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
| model2MLIR | `refactor/incremental-migration`; Atlas currently pins `0a1cf419c155740fcabe39c52daad4e74c74f16e` | Capture and source numerical semantics; no planned changes |
| atlascc | `feat/atlas-migration` | Kit packaging, execution, provenance; no planned changes |

Atlas's declared Merlin dependency is `c92c79846fded4e77c9316cdc130e7f076750004`.
The newer Merlin branch tip includes host workspace changes and additional
documentation. Record the actual
revision used by every experiment; a moving branch name is not a dependency lock.
Do not change package pins merely to match a branch name.

Historical donor branches are references, not integration bases:
`perf/model-traffic-reduction`, `perf/model-dispatch-reduction`, and
`perf/quantized-model-efficiency`. The last saved efficiency checkpoints are
Atlas `7e8dbf34` (compiler changes through `7c44a727`) and Merlin `5e33268d`.
The unfinished Atlas output-slice experiment is `wip/quantized-output-slices`
at `eb5dac48`. Do not enable it as part of this first improvement.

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
partition M/N into physical tiles and K into ABI-sized segments. Each segment
starts a device image. The current native quantizer is a host pack supporting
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

## Follow-on work, in priority order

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
- [ ] Replay the current full-model exactness and mutation gates on the candidate.
- [ ] Obtain authenticated TL100 baseline/candidate runs and compare total cycles.
- [ ] Share one consistent before/after table with Nicolas and the agreed slide owner.

Hardware access and source artifacts are external prerequisites for the remaining
items. No new F2 allocation or presentation performance claim is implied
by local unit tests or a successful compiler build.

## References

- Nicolas Reed, `jeremy-optimizations-handover-for-dec4.md`, supplied in Downloads
  (local copy dated December 2): historical experiment inventory and attribution.
- [Current native compiler contract](merlin-oot.md).
- [TinyLlama source, composition, and deployment commands](../examples/merlin_models/tiny_llama/README.md).
- [Merlin TL100 pipeline and upstream evidence](https://github.com/ucb-bar/merlin/blob/6e9bd5c098ed0d428b12c51e10ec51087917fc32/docs/atlas-tl100.md).
- [Historical efficiency worklist](https://github.com/ucb-bar/atlas-mlir/blob/7e8dbf34b09bb888fe103d94228d8383ffa3dcb0/docs/quantized-model-efficiency.md).
