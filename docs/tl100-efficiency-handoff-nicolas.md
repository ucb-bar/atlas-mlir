# Handoff for Nicolas — TinyLlama / TL100 efficiency

Work resumed on December 3 at the user's request, on `ucb-bar/atlas-mlir` branch
`perf/tl100-efficiency`. The two earlier battery stops and partial baseline runs
remain preserved. The older SmolVLA branches were used as references, not merged.
The new baseline replay uses identical compiled artifacts and a frozen checker
from `f0769fb2`; its original again passed 90/90 outputs, with mutation pending.

Instruction residency is now implemented as an opt-in authored publication
policy, `ATLAS_NATIVE_IMEM_RESIDENCY=auto`. A two-image grouped fixture passed
original and mutation checks on Penguin: upload bytes 11,616 → 5,840; device
cycles 230,270 → 230,278 across four launches. Full TinyLlama residency validation
is the next gate; the default remains `off`.

## What is complete

- Bounded N-tile grouping is integrated into the authored linear and attention
  callbacks. Earlier qualification covers the scheduler, reuse, K continuations,
  tails, and fallback; see [deployment details](tl100-efficiency-deployment.md).
- The 2.2 GB checkpoint is downloaded and SHA-256 verified. The migrated workload
  is all 22 layers, 32-token prefill, and one teacher-forced decode using the live
  64-slot cache. Both compiled originals match **all 90 independent outputs
  exactly**, including logits and full K/V caches.
- **Grouped also passed the one-byte input-mutation test**, with changed outputs
  and no runtime faults. **Baseline mutation was interrupted**; it has no passing
  full-session receipt. Do not describe the paired qualification as complete.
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
cycle improvement. [Current receipt](measurements/tl100-efficiency-handoff.json)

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

1. **Complete baseline qualification.** Rerun its original and mutation in a
   fresh destination; the checker cannot resume midway through a session.
   Grouped's complete receipt is already available. Allow about 25 minutes for
   compilation and both baseline runs on this laptop.
2. **Qualify full-model instruction residency.** The existing host cache replay predicts
   82,611,056 → 164,268 bytes for the grouped sequence with five slots and 16,084
   bytes of IMEM. This was checked against the C runtime with fake halted MMIO;
   it is **not yet a full-model NPU measurement**. The opt-in driver now publishes
   per-launch image/entry bindings and enforces them in Penguin, including entry
   overhead and rejection of escapes into other cached images. Host storage is
   131,072 shadow bytes plus 24 bytes per slot; on-chip placement falls back to
   the existing one-image policy. See the [implementation](tl100-efficiency-deployment.md#authored-instruction-residency).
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
- December 3 baseline continuation: `out/tinyllama-baseline-dec3/`, with the
  frozen checker and process identity under `out/baseline-dec3-harness/` and
  `out/tinyllama-baseline-dec3-process.json`.
- CPU-order diagnostics: `out/tinyllama-cpu-order-{baseline,grouped}-hostnorm/`.
- Earlier failed four-thread runs: `out/tinyllama-{baseline,grouped}-session-runner/`.

After reconnecting power, use a fresh output directory and preserve these files:

```sh
source out/env.sh
export PYTHONPATH="$PWD/out/deps/atlas-torchao/src:$PYTHONPATH"
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
atlas_resume_out="out/tinyllama-baseline-$(date +%Y%m%d-%H%M%S)"
"$ATLAS_TL100_PYTHON" tools/profile_native_session.py \
  out/tinyllama-source-cpu-order "$atlas_resume_out" \
  --grouping off
"$ATLAS_TL100_PYTHON" tools/report_native_session_phases.py \
  "$atlas_resume_out"
```

The phase reporter requires successful original and mutation gates. The initial
diagnostic and [utilization notes](tl100-efficiency-utilization.md) preserve the
failure history and the measurement scope.
