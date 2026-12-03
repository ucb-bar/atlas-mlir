# Handoff for Nicolas — TinyLlama / TL100 efficiency

**Paused on December 3 at the user's request. All task replay/compile workers
were stopped after verifying their process identities; partial artifacts are
preserved.** See the [pause receipt](measurements/tl100-efficiency-dec3-pause.json).

Work resumed earlier on December 3, on `ucb-bar/atlas-mlir` branch
`perf/tl100-efficiency`. The two earlier battery stops and partial baseline runs
remain preserved. The older SmolVLA branches were used as references, not merged.
The new baseline replay uses identical compiled artifacts and a frozen checker
from `f0769fb2`; **both original and mutation passed**. Baseline/grouped paired
qualification is now complete, with an authenticated
[full-session receipt](measurements/tl100-efficiency-checkpoint.json).

Instruction residency is now implemented as an opt-in authored publication
policy, `ATLAS_NATIVE_IMEM_RESIDENCY=auto`. The full TinyLlama original matched all
90 outputs: uploads 82,611,056 → 164,268 bytes, with unchanged DMA and dispatches.
Entry overhead is 49,632 device cycles (two per launch). Its mutation check was
interrupted at the user's pause, so the default remains `off`. There is no
qualified full-session residency receipt yet.

`ATLAS_NATIVE_OUTPUT_GROUP_LIMIT=8` is also available as an opt-in; the default
remains four. All 27 legal eight-output image signatures, 22 planner/tail checks,
and 12 existing publication regression checks passed. Its full-model comparison
is the remaining gate before recommending it for deployment. Full-model
compilation was interrupted; no full-model eight-output result is claimed.

## What is complete

- Bounded N-tile grouping is integrated into the authored linear and attention
  callbacks. Earlier qualification covers the scheduler, reuse, K continuations,
  tails, and fallback; see [deployment details](tl100-efficiency-deployment.md).
- The 2.2 GB checkpoint is downloaded and SHA-256 verified. The migrated workload
  is all 22 layers, 32-token prefill, and one teacher-forced decode using the live
  64-slot cache. Both compiled originals match **all 90 independent outputs
  exactly**, including logits and full K/V caches.
- **Both policies passed the one-byte input-mutation test**, with all 90 outputs
  changed and no runtime faults. Earlier interrupted runs remain preserved as
  history; the December 3 baseline receipt supersedes their incomplete status.
- Reporting follows Agustin's pinned `UTILIZATION_METHOD.md`: useful and issued
  MAC utilization are separate from engine activity; work and cycles are summed
  before normalization. Physical TL100 roofline and end-to-end timing remain
  unqualified. The Rust simulator is Penguin commit `8781c594`.
- The runner reuses its process but creates fresh hardware state per launch.
  This speeds validation, without adding simulated hardware residency.

## Observed original-run comparison

Both rows use identical source inputs and exact reference outputs. These are
**Penguin development measurements, not silicon/F2 presentation numbers**.

| Metric | Baseline | Grouped | Change |
| --- | ---: | ---: | ---: |
| Physical dispatches | 35,904 | 24,816 | −30.88% |
| Device cycles | 3,266,193,216 | 2,021,510,656 | −38.11% |
| Device DMA bytes | 3,983,671,296 | 2,761,031,680 | −30.69% |
| Instruction-upload bytes | 40,391,824 | 82,611,056 | +104.52% |

The cycle interval excludes CPU work, packing, instruction uploads, and host
launch gaps. Thus the instruction-upload regression is not priced into the
cycle improvement. [Current receipt](measurements/tl100-efficiency-checkpoint.json)

Grouped useful MXU1 MAC utilization is 3.0134% during prefill and 0.09417% during
decode. Issued-MAC utilization is 3.0134% in both: one-token decode still executes
32 physical rows, so only 1/32 of that issued work belongs to the source. These
use the device interval only; the separate dual-MXU denominator halves them.

## Reproduction fix

Four-thread import silently missed model2MLIR's qualified CPU reduction profile.
The first native RMSNorm differed in 55 BF16 words before any NPU execution.
Single-threaded import selects the existing upstream reduction-order fixes and
removes that mismatch. The regenerated independent reference files have the
**same SHA-256 hashes** as before; no tolerance or expected-output substitution
was used. A new `--require-qualified-cpu` import option refuses unsupported
setups and records the source profile. Seven focused tests passed.

The `oot` dependency pins now match the tested checkouts:

- Merlin: `6e9bd5c098ed0d428b12c51e10ec51087917fc32`.
- model2MLIR: `a16e07f0e09c14606203f07dbc38e31a9b12cec7`.
- Source environment: Torch `2.10.0+cpu`, xDSL `0.72.0`, DEFAULT CPU kernels,
  one thread, and the qualified oneDNN AVX512 BF16 profile.

Merlin and model2MLIR source were not edited. The Atlas import check, dependency
pins, diagnostics, and receipts are on the feature branch.

## Next steps

1. **Finish full-model instruction residency qualification.** The original run
   confirms 82,611,056 → 164,268 upload bytes with five slots and 16,084 bytes
   of occupied IMEM. Mutation was interrupted after 12,619/24,816 launches;
   rerun both cases before issuing a full-session PASS. The opt-in driver publishes
   per-launch image/entry bindings and enforces them in Penguin, including entry
   overhead and rejection of escapes into other cached images. Host storage is
   131,072 shadow bytes plus 24 bytes per slot; on-chip placement falls back to
   the existing one-image policy. See the [implementation](tl100-efficiency-deployment.md#authored-instruction-residency).
2. **Complete the wider-group full-model comparison.** FFN projections contribute
   about 78% of grouped device cycles. An isolated eight-output experiment passed
   all 27 legal image signatures and linear/attention tail callbacks. It is now
   an opt-in compiler setting, with the default still four. Compare its dispatch benefit against
   extra partial-result traffic and host work before selecting it.
3. **F2 validation is still required.** Use
   `FireSimTetheredPenguin26TL100Config`, include host and upload costs, and align
   the interval/utilization definitions with Agustin and Lux. No hardware kit or
   full-system speedup is claimed by this development replay.

## Local artifacts and resume command

Worktree: `/home/jeremymills/projects/atlas-mlir-tl100-efficiency`.
Large checkpoints/captures remain local under `out/`; they were not pushed.

- Corrected source: `out/tinyllama-source-cpu-order/`.
- Grouped passing receipt: `out/tinyllama-cpu-order-grouped/session-replay.json`.
- Baseline exact original: `out/tinyllama-cpu-order-baseline/replay/original/result.json`.
- Interrupted baseline mutation: `out/tinyllama-cpu-order-baseline/replay/mutated/`.
- Repeated exact baseline original and latest interrupted mutation:
  `out/tinyllama-cpu-order-baseline-complete/replay/`.
- Passing December 3 baseline: `out/tinyllama-baseline-dec3/`, with the
  frozen checker and process identity under `out/baseline-dec3-harness/` and
  `out/tinyllama-baseline-dec3-process.json`.
- Interrupted cache-enabled replay: `out/tinyllama-grouped-imem/` and
  `out/tinyllama-imem-dec3-replay.log`. Compilation completed; the first process
  could not reserve the fixed address range after compiling, so replay restarted
  in a fresh process with the identical publication. The refused attempt is
  preserved in `replay-mmap-failed/`; it executed no device launches.
- Interrupted eight-output compilation: `out/tinyllama-wide-imem/`, with its
  log at `out/tinyllama-wide-dec3.log`. Preserve this directory and compile
  the next attempt into a fresh destination.
- CPU-order diagnostics: `out/tinyllama-cpu-order-{baseline,grouped}-hostnorm/`.
- Earlier failed four-thread runs: `out/tinyllama-{baseline,grouped}-session-runner/`.

First finish the four-output cache qualification, reusing its compiled
publication. The checker cannot resume midway through a mutation run: preserve
the partial replay, then run both inputs again in a fresh process.

```sh
source out/env.sh
export PYTHONPATH="$PWD/out/deps/atlas-torchao/src:$PYTHONPATH"
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATLAS_RUST_NPU_MODEL="$PWD/out/penguin-imem-runner/atlas-penguin-runner"
export ATLAS_NATIVE_IMEM_RESIDENCY=auto
export ATLAS_NATIVE_OUTPUT_GROUP_LIMIT=4
atlas_saved_replay="out/tinyllama-grouped-imem/replay-interrupted-$(date +%Y%m%d-%H%M%S)"
mv out/tinyllama-grouped-imem/replay "$atlas_saved_replay"
"$ATLAS_TL100_PYTHON" tools/profile_native_session.py \
  out/tinyllama-source-cpu-order out/tinyllama-grouped-imem \
  --grouping bounded --replay-existing
"$ATLAS_TL100_PYTHON" tools/compare_native_session_residency.py \
  out/tinyllama-cpu-order-grouped out/tinyllama-grouped-imem \
  docs/measurements/tl100-efficiency-residency.json
```

The comparison tool refuses incomplete sessions; its full comparison is pending
these gates. It checks every intermediate device-memory hash, each entry binding,
the instruction-count difference, DMA/MAC counts, and observed upload totals.

Then reproduce the eight-output candidate in a fresh directory. Separate
compilation and replay processes avoid the observed local fixed-address collision:

```sh
export ATLAS_NATIVE_OUTPUT_GROUP_LIMIT=8
atlas_resume_out="out/tinyllama-wide-$(date +%Y%m%d-%H%M%S)"
"$ATLAS_TL100_PYTHON" tools/profile_native_session.py \
  out/tinyllama-source-cpu-order "$atlas_resume_out" \
  --grouping bounded --compile-only
"$ATLAS_TL100_PYTHON" tools/profile_native_session.py \
  out/tinyllama-source-cpu-order "$atlas_resume_out" \
  --grouping bounded --replay-existing
"$ATLAS_TL100_PYTHON" tools/report_native_session_phases.py \
  "$atlas_resume_out"
```

The phase reporter requires successful original and mutation gates. The initial
diagnostic and [utilization notes](tl100-efficiency-utilization.md) preserve the
failure history and the measurement scope.
