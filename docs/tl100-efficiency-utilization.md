# Penguin utilization and full-session replay

Implementation: `d41cfa2e`, on `perf/tl100-efficiency`. This extends the
[bounded deployment checkpoint](tl100-efficiency-deployment.md) with source-work
accounting and a development replay of the original published native driver.
The simulator source remains pinned to
`8781c5940ef08d3f6243208c319c60042227e69b`; only the Atlas runner's observation
and reporting code changed. Merlin and model2MLIR source are unchanged.

## Measurement definitions

The reporting contract follows Agustin's pinned
[UTILIZATION_METHOD.md](https://github.com/ucb-bar/merlin/blob/b31fc8e22ebec7c9cca0a1a6785873fedf1716a1/examples/atlas/whole-model/UTILIZATION_METHOD.md).
For source work W, issued work I, and measured cycles T, report useful MAC
utilization W/(1024T) per MXU, issued utilization I/(1024T), and source-work
efficiency W/I separately. Installed dual-MXU utilization uses 2048T. Sum work
and cycles before division. Source zeros count; compiler padding does not.
Busy duty and overlapping engine activity are separate observations.

Our T is the sum of Penguin reset-to-drain device intervals. It includes each
program's modeled DMA and drain, but excludes CPU numerical work, input packing,
program uploads, and host launch gaps. It is neither an end-to-end measurement
nor physical DBG1. The eight activity bins use Penguin's inclusive issue-to-done
intervals for all MXU/VPU operations; this differs from RTL `computeBusy`.
No physical observer idle-tail correction is applied.

The runner counts dynamically issued matrix instructions and DMA commands.
The aggregator validates bin totals and busy marginals, and refuses mixed
clock, DRAM, event, or incomplete-run records. Source work comes from the
published QLinear/QK/PV shapes, including batch multiplicity. Unknown source
work remains null. VPU useful utilization, logical minimum traffic, and the
physical TL100 roofline remain unqualified rather than being inferred from
busy counters or the model's default unloaded Mess curves.

## Verified development results

Both rows below use synthetic inputs with representative TinyLlama dimensions;
they are not a checkpoint inference or a silicon/F2 result. Values are baseline
singleton → bounded grouping, including the existing reuse and scheduling.

| M × N × K | Launches | Device cycles | Total DMA bytes | Useful MXU1 utilization | Issued MXU1 utilization | Source-work efficiency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 2048 × 2048 | 64 → 48 | 6,987,072 → 4,319,296 | 8,519,680 → 5,898,240 | 0.0586% → 0.0948% | 1.8759% → 3.0346% | 3.125% → 3.125% |
| 32 × 2048 × 2048 | 64 → 48 | 6,987,072 → 4,319,296 | 8,519,680 → 5,898,240 | 1.8759% → 3.0346% | 1.8759% → 3.0346% | 100% → 100% |

Each variant issues 134,217,728 MACs. The one-row source requires 4,194,304;
the 32-row source requires all 134,217,728. Grouping reduces redundant activation
traffic and launches, but does not fill the unused decode rows. Both use MXU1
only, so utilization against installed dual-MXU capacity is half the useful
MXU1 value. Model MXU1 activity is 3.9552% → 6.6085% for both shapes; it must
not be presented as either useful utilization or lane occupancy.

The enhanced observer preserved every output hash, launch count, byte count,
and cycle count from the earlier hidden-decode, M3/N100/K803 continuation,
and N65 fallback runs. The new 32-row case also passed the independent ordered
arithmetic oracle. The fallback remains unchanged. The
[compact receipt](measurements/tl100-efficiency-utilization.json) binds these
four comparisons, implementation and simulator identities, and the validation
log. Raw evidence is in `out/utilization-final` on the prepared worktree.

Validation: **121 focused tests passed**. New coverage includes weighted metric
aggregation, incompatible observations, full published-driver execution with
linked native host regions, exact output bytes, observable input mutation,
protected memory, authenticated artifacts, and development memory admission.

The subsequent image-counter extension (`cf77e444`) passed all four published
driver cases. In the two-head M3/N100/K803 fixture, grouping reduced launches
from 8 to 4 but changed image uploads from 1 to 4 and instruction upload bytes
from 2,124 to 11,616: the segmented group switches between distinct images.
The M3/N100/K33 fixture reduced launches from 8 to 2 while increasing instruction
upload bytes from 228 to 704. These costs are outside the device-cycle table.
The receipt retains both original and mutated executions. Full target timing
must include this tradeoff before claiming an end-to-end improvement.

The replay adapter subsequently gained an explicit DMA window check (`a147c34a`).
Penguin's sparse DRAM can otherwise accept an access beyond the returned memory
image, where sentinels cannot detect it. Both reads and writes must now fit the
audited image, including its guards. **25 focused tests passed**, with positive
and negative DMA boundary cases. All four published fixtures retained identical
outputs, traffic, counters, and cycles for both original and mutated inputs.
This adds admission checking; upstream Penguin timing and arithmetic remain
unchanged. The earlier runner binary is retained alongside the new replay build.

## Full TinyLlama reproduction

The pinned 2.2 GB checkpoint is downloaded and its full SHA-256 verified.
The full model2MLIR capture, quantized export, and prefill capture/import have
passed; decode capture and the independent oracle are still being regenerated.
Use the migrated
[source recipe](../examples/merlin_models/tiny_llama/README.md#replay), through
`checkpoint_oracle.py`. Required directories are `model2mlir`, `export`, `prefill`,
`decode`, and `reference`. This is all 22 layers, a 32-token prefill and one
teacher-forced decode with the live prefill cache; it is distinct from Nicolas's
older 64-token/two-step greedy test.

Inputs for the local regeneration:

- TinyLlama revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`;
  `model.safetensors` has 2,200,119,864 bytes and SHA-256
  `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`.
- Atlas TorchAO revision `6400f1258dadc7c14ce623320062adda42cd826f`, from
  `ucb-ee290c/atlas-torchao`.
- Compiler environment: Python 3.14.4, Torch 2.10.0+cpu, Transformers 5.19.0,
  xDSL 0.72.0. Required source/oracle imports and a small compiled reference
  preflight passed; that preflight is not checkpoint qualification.

After the independent source/oracle recipe succeeds, use fresh destinations:

```sh
source out/env.sh
export PYTHONPATH="$PWD/out/deps/atlas-torchao/src:$PYTHONPATH"
"$ATLAS_TL100_PYTHON" tools/profile_native_session.py \
  out/tinyllama-source out/tinyllama-baseline --grouping off
"$ATLAS_TL100_PYTHON" tools/profile_native_session.py \
  out/tinyllama-source out/tinyllama-grouped --grouping bounded
```

`--compile-only` retains a hash-bound publication; `--replay-existing` checks
that publication and its source before replay. Replay calls the unmodified
generated `merlin_deployment_run`, links its native host objects, and uses
separate device memory through the actual I/O callbacks. It checks all 90
published outputs, exact launch counts, immutable buffers, memory guards, and
rejection of a one-byte input mutation. Reference outputs never enter Penguin.
It also records the generated host's image loads, image reuses and instruction
words written, checking those counters against observed starts and MMIO writes.
Instruction upload bytes stay separate from tensor transfers and device DMA.
Successful repeated launches retain counters and hashes; the first execution
of every image and every failed launch retain full raw model artifacts.

The full weights exceed the default board layout's available DDR window.
This development path therefore uses an explicit 2 GiB simulator address budget,
bound to the Penguin commit and binary hash. Hardware handoff generation rejects
this placement. It does not create a platform identity or claim that the model
fits the physical board. Existing functional qualification, ELF linking, and
TL100 placement/kit checks remain required for the user's later F2 run.

## How the SmolVLA reference affects the next optimization

The old SmolVLA branches are reference inputs, not merge bases. Their
[resident execution contract](https://github.com/ucb-bar/merlin/blob/b31fc8e22ebec7c9cca0a1a6785873fedf1716a1/examples/atlas/whole-model/SMOLVLA_DEVICE_RESIDENCY.md)
and [connected MLP analysis](https://github.com/ucb-bar/merlin/blob/b31fc8e22ebec7c9cca0a1a6785873fedf1716a1/examples/atlas/whole-model/CONNECTED_MLP_ROOFLINE.md)
motivate the following order after baseline/candidate checkpoint replay:

| Candidate | Current path and next qualification |
| --- | --- |
| Retain several instruction images | `runtime/atlas_host.c` already provides `atlas_host_keep_images`, but the authored driver explicitly disables it. Qualify relocated images and the entry jump in the replay/handoff path, budget the host shadow and slot table, and compare observed upload bytes. This can address the measured K-segment image switching without changing tensor ownership. |
| Reuse packed activations across projections | Current grouping shares activations across N tiles within one contraction. Prove identical values, quantization scale/reduction, and lifetime before sharing across gate/up or Q/K/V. |
| Residency sessions | Current callbacks stage intermediates through host memory and restart device images. Introduce explicit ownership, invalidation, capacity, and dependency checks before retaining data across launches. |
| Counted dispatch loops | Distinguish smaller generated host code from fewer physical starts. Inspect actual loop/start counters; a counted loop alone need not reduce launches. |
| Weight prefetch | First isolate schedules on the same source, traffic, and images' numerical contract. Validate weight-slot ownership and timing with strict Penguin hazards; then compare total cycles. |

The resident connected MLP reference has a different operand/transfer contract
and measurement interval. Its utilization is not a target number for our
DMA-streamed TinyLlama callbacks. Existing resident/counting modules elsewhere
in Atlas also do not establish that this authored path selects them. Keep the
full checkpoint comparison stable before changing another execution contract.
