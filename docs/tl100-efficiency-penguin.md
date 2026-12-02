# Atlas device efficiency with Penguin — December 2

Historical device checkpoint. The subsequent
[deployment checkpoint](tl100-efficiency-deployment.md) implements bounded group
selection, qualifies all admitted signatures, and integrates application dispatch.
Results below remain the isolated microbenchmark evidence for each optimization.

On `perf/tl100-efficiency`, commit `1e6fd8d3` adds opt-in immutable activation
reuse, corrects DMA bank issue timing, and measures grouped native tile images
using Penguin. Host optimization is deferred. These are deterministic device
microbenchmarks, not full-model, silicon, or TL100 F2 performance results.

## Results

All rows below use the scheduled compiler for both baseline and candidate.
The baseline executes one image per output tile; the candidate returns all
outputs from one image and reuses shared operands when allocation permits.
Each tile has 32 rows and 32 columns. N grouping shares activations; M grouping
shares weights. DMA writes are unchanged: 2048 bytes per output tile.

| Group | Launches | DMA reads (bytes) | Device cycles | Cycle reduction |
| --- | ---: | ---: | ---: | ---: |
| 2 N tiles, K32 | 2 → 1 | 4,096 → 3,072 | 6,300 → 5,091 | 19.19% |
| 2 N tiles, K64 | 2 → 1 | 8,192 → 6,144 | 9,360 → 7,344 | 21.54% |
| 4 N tiles, K256 | 4 → 1 | 65,536 → 40,960 | 54,776 → 35,713 | 34.80% |
| 4 M tiles, K256 | 4 → 1 | 65,536 → 40,960 | 54,776 → 35,713 | 34.80% |
| 8 N tiles, K64 | 8 → 1 | 32,768 → 18,432 | 37,440 → 24,706 | 34.01% |
| 2 N or M tiles, K1024 | 2 → 1 | 131,072 → 131,072 | 99,498 → 99,215 | 0.28% |

The four-N-tile comparison separates the contributions:

| Scheduled K256 configuration | Launches | DMA reads | Device cycles |
| --- | ---: | ---: | ---: |
| Separate outputs | 4 | 65,536 | 54,776 |
| Grouped, existing weight-only reuse | 1 | 65,536 | 53,924 |
| Grouped, new activation/weight reuse | 1 | 40,960 | 35,713 |

Grouping alone saves 1.56% device cycles here. The new activation reuse pass
removes 24 repeated FP8 loads and saves another 33.77% relative to that grouped
control. The 34.80% total is measured directly; these percentages are not additive.
The M-group benefit uses the **existing** weight reuse pass and is not a new
weight optimization. It confirms that this grouping exposes useful reuse.

Scheduling is a separate choice. For N4/K256 with operand reuse, the corrected
unscheduled image takes 39,861 cycles and the scheduled image takes 35,713
(10.41% fewer). Launches and DMA byte counts match. Deployment still defaults
to its existing pipeline; this experiment does not switch it globally.

At K1024, retaining all shared inputs exceeds FP8 register capacity. The reuse
pass leaves the original loads in place, producing exact results with almost
no cycle benefit despite halving launches. This is why the next selector must
account for register pressure and traffic, rather than maximize group size.

## Correctness and simulator contract

All 11 comparisons passed across all three variants, including full-memory guard
checks and exact BF16 outputs against `mxu1_cap448_lane` in ascending K32 order.
Inputs use a fixed random seed and finite signed FP8 values. No expected values
are supplied to the simulator. This is full-tile coverage, not tail, full-model,
or application-accuracy qualification.

Penguin source is clean and pinned to
`8781c5940ef08d3f6243208c319c60042227e69b`; build selection is `NPU_CONFIG=atlas`
with `rtl-numerics`, exact LibTorch 2.15.0+cpu, and **no interlocks**. The small
Atlas library adapter exports DRAM, traces, and counters without modifying
Penguin's numerical or timing implementation. Non-ecall termination, hazards,
and cycle exhaustion fail the run. Its binary and build receipt are checked.

The model uses its default unloaded Mess DRAM curves at 0.5 GHz. These derive
from EE290 simulation measurements and do not model TL100's 100 MHz serial-TL
path. Reported cycles exclude host CPU work, host launch latency, and IMEM
uploads. Launch counts are executed simulator invocations. Runs are deterministic
single executions per variant; simulator wall time is not a performance metric.

Penguin initially rejected the prior unscheduled K64 image: DMA at cycle 785
claimed VMEM bank 0 at 786 while an LSU operation held it through 813. The
compiler had tracked address overlap but omitted the DMA's bank issue reservation.
The corrected compiler passes strict execution, including unscheduled groups.
The original failing artifact's hash and diagnostic are preserved in the receipt.

Validation: **98 compiler test methods completed with 3 reported skips**;
**8 adapter/native-entry tests and 8 C++ verification suites passed**, plus
**72 upstream Penguin tests passed** with RTL numerics. Atlas checks cover aliases, allocation fallback,
both scheduling pipelines, DMA issue bank conflicts, adapter failures, and native
contract verification. Two skipped subcases require `ATLAS_LLVM_BIN` for LLVM
object lowering; one test requires `ATLAS_ASSEMBLER_ROOT`. A broader test also exposed an existing fixture that
clobbered constants needed by a later DMA; it failed identically with the prior
timing code. The fixture now restores those constants before later use and still
rejects an unrestored clobber. No verifier was relaxed.

## Reproduce

Clone through SSH port 443 on networks blocking port 22:

```sh
GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -p 443 -o HostName=ssh.github.com' \
  git clone git@github.com:ucb-ee194-tapeout/penguin-perfmodel.git ../penguin-perfmodel
git -C ../penguin-perfmodel checkout 8781c5940ef08d3f6243208c319c60042227e69b
```

Use the migration Python/tool environment described in the original checkpoint.
On this machine, a separate Python 3.12 environment at `out/penguin-python312`
supplies cached Torch 2.15 to the Rust build; the compiler harness uses Python
3.14/Torch 2.10. These are separate dependency roles, not a version bypass.

```sh
source out/env.sh
"$ATLAS_TL100_PYTHON" tools/build_penguin_runner.py \
  --source ../penguin-perfmodel --out out/penguin-runner \
  --libtorch-python "$PWD/out/penguin-python312/bin/python"
export ATLAS_RUST_NPU_MODEL="$PWD/out/penguin-runner/atlas-penguin-runner"
"$ATLAS_TL100_PYTHON" tools/profile_native_groups.py \
  --axis n --groups 4 --panels 8 --pipeline atlas-compile \
  --out out/reproduce-penguin-n4-k256
```

`--panels` counts K32 panels. Choose a fresh output directory. Explicit
`--design`, `--native-bin`, and `--rust-model` arguments replace environment
defaults. Use `--axis m` for shared weights or `--pipeline atlas-compile-unscheduled`
for the scheduling control. The builder can download matching LibTorch if
`--libtorch-python` is omitted. Neither library versions nor hazards are bypassed.

Local raw runs are under `out/penguin-final/`: input arrays, source/virtual/machine
IR, ABI, binaries, full input/output memory, Kanata traces, counters, and reports.
The tracked [measurement receipt](measurements/tl100-efficiency-penguin-dec2.json)
contains the 11 compact reports, raw-report hashes, compiler/model/input identities,
and validation log hashes. Every final run used a clean code checkout at
`1e6fd8d3` and the same tool binaries.

## Follow-up status

Bounded subgroup selection, tail/continuation qualification, scheduled grouped
images, and application integration are implemented in `0f5b4051`. See the
[deployment checkpoint](tl100-efficiency-deployment.md) for policy limits and
evidence. Full TinyLlama replay awaits Nicolas's source/export directory. TL100
validation is still required before using performance numbers for Apple.

The [design document](tl100-efficiency-design.md) details legality and ownership.
