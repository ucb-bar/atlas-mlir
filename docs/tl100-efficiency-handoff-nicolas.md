# Handoff for Nicolas — TinyLlama / TL100 efficiency

## Host quantizer, layout and workspace ports

The atlascc performance preset eliminates 132 of 484 host quantizer calls in the full 22-layer TinyLlama prefill and decode session. Projection sites can reuse both results when the input SSA value, result types, numerical attributes and verifier anchors agree. The compiler also folds 88 private BF16 head broadcasts. Each has four distinct matrices and eight copies per matrix. It quantizes each distinct matrix once. For 44 value projections it writes the private codes in the order the consumer reads. When the selected attention program shares the RHS, only the four distinct matrices and their exponents need storage. The number of host elements encoded per session falls from 27,517,952 to 12,964,864 (52.89%). A separate RV64 Spike microbenchmark for a single 32-head pack retired 8,098,731 instructions in the dense control and 1,012,384 in the private-RHS case. It checked all 131,072 logical codes and all 32 exponents.

Merlin also folds private host operand transposes into scalar tensor reads. Both vocabulary projections can read the stored BF16 weight with reversed indices, preserving the exact accumulation order. This removes two 131,072,000-byte transpose results per session. Lifetime-aware placement then fits the 1,850 nonempty SSA slots into 3,042,304 bytes. That equals the largest total live size at a call boundary. Another 2,162,688 bytes of scratch are shared by the outlined host phases. The total workspace goes from 150,557,504 to 5,204,992 bytes.

The new controls are `ATLAS_NATIVE_QUANTIZER_REUSE=proven`, `ATLAS_NATIVE_HOST_LAYOUTS=fold-extracts` and `ATLAS_NATIVE_WORKSPACE=lifetime`. To reproduce the control with the atlascc preset, pass `env ATLAS_NATIVE_QUANTIZER_REUSE=off ATLAS_NATIVE_HOST_LAYOUTS=dense ATLAS_NATIVE_WORKSPACE=released` after `scripts/tl100-optimized`. Use a new directory for each publication and separate processes for `--compile-only` and `--replay-existing`. For the host instruction measurement, run `python tools/measure_repeated_head_pack.py --spike /path/to/spike --out /fresh/directory` with the RV64 GCC toolchain and dtc on PATH.

After both publications pass, compare `replay/original/execution/launches.jsonl` and `replay/mutated/execution/launches.jsonl` with `cmp` between the directories. Compare each case’s `outputs` array in `replay/replay.json` to check the 90 public hashes. The workspace is the `allocations` entry named `workspace` in `application/deployment.json`.

All 90 original outputs match the checkpoint. The one-byte input mutation changes all 90 outputs and every mutated hash matches the prior qualified control. Both complete Penguin device launch traces are byte-identical to that control. They report 11,176 launches, 1,655,929,396 cycles and 2,257,666,048 DMA bytes per case. These are modeled device intervals. The host instruction count is from a standalone Spike callback. [Full-session receipt and intermediate variants](measurements/tl100-efficiency-host-layout-reuse.json)

## Traffic-branch ports on the atlascc main rebase

Use `scripts/tl100-optimized` for the opt-in preset. On full TinyLlama prefill
plus one decode, forwarding across the entire eligible BF16 reduction chain
removed 2,244 additional host reads and 2,244 writes. Bytes read fell from
70,670,336 to 33,904,640 (52.02%). Bytes written fell from 2,136,532,992 to
2,099,767,296 (1.72%). The additional device window was 245,760 bytes. Both
publications used 11,176 launches, 1,655,929,396 modeled device cycles and
2,257,666,048 device DMA bytes. Host CPU and bus time are outside this interval.

The two equal-sized continuation programs fit in separate IMEM slots. Keeping
all nine programs resident reduced measured instruction uploads from 1,946,568
bytes in the first chain implementation to 88,468 bytes. The previous
`forward-reset` preset used eight programs and 70,200 upload bytes. Each of
the original and one-byte mutation cases matched all 90 corresponding output
hashes across the publications. The first chain replay attempt stopped at the
source-hash guard on the prefill archive. The retry used the original publication
and passed that guard against the same source hashes. The preserved failure
log has SHA-256 `f90e2f62b7ee00ec6f9bb9d94d7f975645ef8de880138ea4f1fab5969f3a2490`.
[Paired full-session receipt](measurements/tl100-efficiency-forward-chain.json)

Merlin traffic donor `719dbbd04` also supplies the bounded repeated-read proof.
The Atlas port accepts shared KV operands whose input omits the singleton
repeat axis. The 16-head decode-shaped fixture went from four to two launches.
The eight-head full-row fixture kept two launches and halved its device reads.
Each fixture used a grouped control and passed the original and mutated checks.
A fresh full TinyLlama compilation at `7ede446` reproduced all 907 stage
artifacts of the replayed application byte for byte. [Fixture receipts](measurements/tl100-efficiency-repeated-dense-kv.json)

## Earlier atlascc main rebase with forwarded reset results

The earlier opt-in preset forwarded only the first partial. On the PR #4 compiler base, the full 22-layer TinyLlama prefill plus one decode ran in 11,176 launches and 1,655,929,396 modeled device cycles. It transferred 2,257,666,048 device DMA bytes and uploaded 70,200 instruction bytes. The earlier qualified singleton used 35,904 launches, 3,266,193,216 modeled device cycles, 3,983,671,296 DMA bytes, and 40,391,824 instruction bytes. Its independent checkpoint snapshot hashes match the freshly computed references.

The original matched all 90 reference outputs. Changing one input byte changed all 90 outputs. All 180 original and mutated output hashes match the previous optimized tip. The measured preset combines grouped outputs, compact instruction residency, packed live rows, shared KV, banked staging and forwarded reset partials. Keep the default policy available for controls. The pre-refactor counted-region runtime, unqualified output-slice prototype and experimental device token quantizer are outside the preset. The first rebase compilation detected a changing compiler source tree; its log digest is preserved in the receipt.

These are Penguin development measurements. Host CPU and bus cycles are outside the measured interval. [Rebased measurement](measurements/tl100-efficiency-atlascc-main.json) · [Atlascc integration PR](https://github.com/ucb-bar/atlascc/pull/5)

The December 3 PC reproduction qualified **instruction residency and eight-output
grouping** on the full 22-layer TinyLlama session. Each of three independent
publications passed all 90 exact original outputs. Flipping one input byte
changed all 90 outputs under each policy, with identical mutated output hashes
across policies. The earlier laptop interruption at 12,619 launches remains in
the [pause receipt](measurements/tl100-efficiency-dec3-pause.json).

## Keep prefill intermediates in device DRAM

At `d21513f`, the generated driver left the first BF16 partial sum in
device DRAM across 1,540 prefill dispatch boundaries. The next image loaded
that sum from its declared seed addresses. Per 22-layer TinyLlama session,
host reads fell from 95,901,696 to 70,670,336 bytes and host writes from
2,161,764,352 to 2,136,532,992 bytes. Each direction also used 1,540 fewer
callbacks. Penguin reported 1,655,929,396 device cycles and 11,176 launches
for both policies. The timing interval excludes host CPU and bus time.

Both the original and mutated inputs matched all 90 corresponding hashes
across the two policies. The first saved launch of each of the eight images
in each replay also matched byte for byte over its declared input and
output payloads. An earlier candidate compile stopped at the immutable
phase-argument check. Its log digest is in the payload receipt. The fresh
candidate publication passed the same guard.
[Full-session comparison](measurements/tl100-efficiency-forwarded-reset-seeds.json) ·
[Payload checks and interrupted compile](measurements/tl100-efficiency-forwarded-reset-payloads.json) ·
[Reproduction](tl100-efficiency-deployment.md#forwarding-bf16-prefill-results)

## VMEM staging displacements in individual images

The lowerer can use a signed LSU displacement when it knows the staging
pointer. Compile a scheduled image with `vmem-offsets=true` in the
`atlas-compile-deployment` pipeline to enable it. In a standalone replay
of the first saved input for each of the eight published TinyLlama images,
total code size fell from 11,345 to 11,139 words (824 bytes). Every pair
returned identical DRAM, DMA counts, issued MACs and cycles. This measurement
covers eight original-input launches. Full-session mutation and IMEM upload
counts are open for this option.
[Image measurements](measurements/tl100-efficiency-vmem-displacements-probe.json)

## Consecutive decode activation slots

With the same 11,176 launches, packing the live activation rows at
consecutive device addresses reduced host writes from 280,764 to 167,640
per full TinyLlama session (40.29%). Each one-row FP8 K32 panel contributes
32 bytes. The generated driver uploads neighboring panels in one callback
using its existing scratch buffer. Both schedules still wrote the same
2,161,764,352 operand bytes and took 1,655,929,396 modeled device cycles.
The candidate issued 26,312 more instructions and uploaded 52 more IMEM
bytes. Host CPU and bus cycles are outside this interval.

At `e1df363`, both original and mutation runs matched all corresponding
90 hashes. Across the three staging policies, all 262 admitted image
fixtures had identical logical input and output payloads and device DMA
counts. Their protected-memory and independent arithmetic checks also
passed. The 40 unretained shared-weight forms selected the existing fallback.
[Full-session comparison](measurements/tl100-efficiency-consecutive-activations.json) ·
[Per-policy image checks](measurements/tl100-efficiency-staging-images.json)

## Decode DMA staging in independent VMEM banks

Penguin full-session comparisons at `5547edc` and `58905a1` qualified two
opt-in changes. Each policy reproduced all 90 original and 90 mutated
output hashes, and every corresponding launch had identical input and
output DRAM hashes. Both changes apply to grouped partial-row images.
Each session uses 11,176 launches and transfers 2,161,764,352 device read
bytes and 95,901,696 device write bytes. Prefill timing matched across
the three policies.

| Full 22-layer session on pinned Penguin | Single staging bank | Independent banks | Independent banks with trimmed prefills |
| --- | ---: | ---: | ---: |
| Modeled device cycles | 1,658,873,920 | 1,656,190,492 | 1,655,929,396 |
| Retired instructions | 22,145,112 | 22,865,480 | 22,641,256 |
| Instruction upload bytes | 68,940 | 70,548 | 70,148 |

Bank placement saved 2,683,428 decode cycles and cost 1,608 additional
instruction-upload bytes. Clearing only the uncovered BF16 register halves
and retaining proven zero suffixes across register-only work saved a
further 261,096 cycles and 400 upload bytes. Across the image fixtures,
262 admitted cases per policy passed independent arithmetic and guarded
whole-memory checks. Another 40 shared-weight forms took the ordinary
fallback. Source code, setup commands and the two separate full-session
comparisons are linked below. These are development measurements on
Penguin with host execution and upload time outside the interval.
[Banked staging](measurements/tl100-efficiency-banked-staging.json) ·
[Trimmed prefills](measurements/tl100-efficiency-trimmed-prefills.json) ·
[Image checks](measurements/tl100-efficiency-staging-images.json) ·
[Reproduction](tl100-efficiency-deployment.md#decode-dma-staging)

## Shared KV weights across prefill heads

The full-row prefill image now loads one set of KV weights for four query
heads with a proven common RHS. Each head keeps its separate query matrix,
scale and accumulator. All 44 prefill attention contractions used this image.
The compiler falls back to independent weights if it cannot keep the shared
operands in registers.

| Full session on pinned Penguin | Shared decode rows | Shared decode rows and prefill weights |
| --- | ---: | ---: |
| Dispatches | 11,176 | 11,176 |
| Device cycles | 1,662,051,776 | 1,658,873,920 |
| Device DMA reads (bytes) | 2,166,089,728 | 2,161,764,352 |
| Device DMA writes (bytes) | 95,901,696 | 95,901,696 |
| Host write callbacks | 281,116 | 280,764 |

All 3,177,856 saved cycles and 4,325,376 saved DMA read bytes occur in
prefill. Both clean publications at `94e2664` reproduced the 90 original
and 90 mutation hashes. Of 144 image forms, 64 retained their shared
operands and passed the arithmetic and whole-DRAM checks. The other 80
triggered the reuse fallback.
[Session comparison](measurements/tl100-efficiency-shared-attention-weights.json) ·
[Image admission and oracle](measurements/tl100-efficiency-shared-weight-images.json)

## Shared KV weights across decode rows

All 44 decode attention contractions broadcast each of four KV matrices to
eight consecutive query heads. The compiler proves the five-dimensional
broadcast, the flattening of the head axes, the head-wise quantizer and, for
PV, the transpose of the matrix dimensions. Eight single-row queries then
use one two-output image. Each query retains its own exponent and output.

| Full session on pinned Penguin | Independent grouped heads | Shared KV rows |
| --- | ---: | ---: |
| Launches | 11,352 | 11,176 |
| Device cycles | 1,665,892,096 | 1,662,051,776 |
| Device DMA reads (bytes) | 2,171,136,000 | 2,166,089,728 |
| Device DMA writes (bytes) | 95,901,696 | 95,901,696 |
| Issued MACs | 62,377,689,088 | 62,216,208,384 |
| Instruction uploads (bytes) | 70,484 | 69,336 |

This removes 176 launches, 5,046,272 read bytes and 161,480,704 padded MACs
on the same source workload. Prefill and linear schedules match the control.
Both publications at `6d45953` reproduced all 90 original and 90 mutation
hashes. The strict eight-row image oracle also passed with reset and seeded
inputs. [Session comparison](measurements/tl100-efficiency-shared-kv-rows.json) ·
[Image qualification](measurements/tl100-efficiency-stacked-query-images.json)

## Adjacent full-result reads

Full-width grouped BF16 results occupy consecutive DRAM ports. Reading the
group in one host callback reduced reads from 90,816 to 51,084 (43.75%)
per session at `621e06c`. Both runs transferred 95,901,696 result bytes
and produced byte-identical device launch logs for the original and the
mutation. The 90 output hashes in each case also matched the uniform-26
session. Host time is outside the Penguin device interval.
[Session comparison](measurements/tl100-efficiency-adjacent-host-reads.json)

## Sharing the same seeded image across K lengths

With `uniform-26`, K=2,048 uses a 12-panel reset followed by two 26-panel
continuations. K=5,632 uses the same continuation length. Both full sessions
at `d53fb14` reproduced all 90 original and 90 mutation output hashes.

| Full session on pinned Penguin | Extended continuations | Uniform 26 |
| --- | ---: | ---: |
| Distinct images | 10 | 8 |
| Host instruction shadow (bytes) | 66,312 | 45,672 |
| Instruction uploads (bytes) | 91,124 | 70,484 |
| Device cycles | 1,665,886,640 | 1,665,892,096 |
| Dispatches | 11,352 | 11,352 |

This trades 5,456 additional modeled cycles (0.00033%) for 20,640 fewer
upload bytes. Device DMA bytes and host transfer counts matched in both
cases. The preferred schedule depends on the cost of the host uploads.
[Session comparison](measurements/tl100-efficiency-uniform-26.json)

## Compact instruction residency

The generated host driver sizes its instruction shadow to the highest
occupied image word and retains the NOP at the resident entry. At
`f888056`, both full replays preserved every byte of their respective
11,352-launch logs, including device counters and intermediate memory hashes.
The 90 original and 90 mutated output hashes matched the relative-literal runs.

| Full session on pinned Penguin | Auto residency | Compact residency |
| --- | ---: | ---: |
| Host instruction shadow (bytes) | 131,072 | 66,312 |
| Instruction uploads (bytes) | 115,936 | 91,124 |
| Distinct images loaded | 10 | 10 |
| Device cycles | 1,665,886,640 | 1,665,886,640 |

The native shared objects' `driver_imem_copy` symbols confirm the two
shadow sizes. Both modes allocate another 240 bytes for resident slot records.
[Session comparison](measurements/tl100-efficiency-compact-imem.json)

## Relative scalar literals

The compiler can form a nearby DMA address or length with a single ADDI from
the last known value in the same scalar helper register. In both full replays
at `714ff48`, every launch reproduced the control's input/output DRAM hashes,
and all 90 original and 90 mutated output hashes matched the previous session.

| Full session on pinned Penguin | Absolute literals | Relative literals |
| --- | ---: | ---: |
| Executed instructions | 24,979,856 | 22,282,568 |
| Instruction uploads (bytes) | 123,896 | 115,936 |
| Prefill device cycles | 916,151,676 | 916,151,676 |
| Decode device cycles | 749,740,640 | 749,734,964 |
| Dispatches | 11,352 | 11,352 |

Across 456 full-row and one-row signatures, emitted image sizes totaled
1,897,736 and 1,711,756 bytes respectively for absolute and relative literals.
Device DMA traffic matched for each signature and both full sessions.
[Session comparison](measurements/tl100-efficiency-relative-literals.json) ·
[Image comparison](measurements/tl100-efficiency-relative-literal-images.json)

## Batched attention heads

All 88 attention contractions in this session have 32 independent matrices.
Each matrix needs two output tiles. One eight-output image can run four
matrices, with independent activations, weights and scales for each head.
This reduces each attention contraction from 32 launches to eight. The 308
linear contractions retain their schedules. The original and mutated runs
at `e394363` reproduced the previous 90 hashes in each case.

| Full TinyLlama session on pinned Penguin | Separate matrices | Four matrices per attention launch |
| --- | ---: | ---: |
| Dispatches | 13,464 | 11,352 |
| Prefill device cycles | 916,212,572 | 916,151,676 |
| Decode device cycles | 750,013,440 | 749,740,640 |
| Total device cycles | 1,666,226,012 | 1,665,892,316 |
| Device DMA reads (bytes) | 2,171,136,000 | 2,171,136,000 |
| Device DMA writes (bytes) | 95,901,696 | 95,901,696 |
| Instruction uploads (bytes) | 121,492 | 123,896 |

The compiler removes 2,112 dispatches (15.69%) with the same device bytes and
issued MACs. The modeled interval decreases by 333,696 cycles (0.02%).
Additional savings from fewer host dispatch gaps require FireSim measurement.
The 144 packed image signatures passed separate arithmetic and whole-DRAM
checks. Publication fixtures cover two and four matrices, a six-head batch,
different scales and operands per head, partial K, and full and partial M tiles.
[Session comparison](measurements/tl100-efficiency-batched-attention.json) ·
[Image qualification](measurements/tl100-efficiency-batched-attention-images.json)

## Longer K continuations for down projections

The opt-in `extended-continuations` schedule permits two extra K32 panels in
packed images when that removes a launch. All 44 K=5,632 down projections
use seven segments per output group, down from eight. All 90 original outputs
and all 90 mutation hashes matched the qualified control. Both publications
used compiler `c33e913` and adjacent host writes.

| Full TinyLlama session on pinned Penguin | 24-panel control | Extended schedule |
| --- | ---: | ---: |
| Dispatches | 13,816 | 13,464 |
| Prefill device cycles | 920,320,940 | 916,212,572 |
| Decode device cycles | 751,305,984 | 750,013,440 |
| Total device cycles | 1,671,626,924 | 1,666,226,012 |
| Device DMA reads (bytes) | 2,175,506,432 | 2,171,136,000 |
| Device DMA writes (bytes) | 98,875,392 | 95,901,696 |
| Instruction uploads (bytes) | 91,360 | 121,492 |

This removes 352 dispatches and 7,344,128 device DMA bytes. The extra reset
and seeded images increase the publication from eight images to ten and add
30,132 instruction-upload bytes. The modeled device interval saves 5,400,912
cycles (0.32%). FireSim will be needed to resolve the end-to-end tradeoff.
[Session comparison](measurements/tl100-efficiency-extended-continuations.json) ·
[Image qualification](measurements/tl100-efficiency-extended-images.json)

## Adjacent host input writes

The generated host callback now has an opt-in mode to stage consecutive FP8
tiles in its existing result buffer. With packed inputs, the full session made
**287,276 host write calls**, down from 2,209,152 (87.00%). Each replay wrote
2,175,506,432 payload bytes and used 93,632 host read calls. The original
and mutated launch logs each matched their per-port control byte for byte.
Both cases retained 13,816 dispatches and 1,671,626,924 modeled device cycles.
The `driver` symbol in the native replay library shrank from 17,448 to
16,424 bytes because the callback could drop its separate FP8 scratch tile.
FireSim remains necessary to measure elapsed host and system time.
[Paired replay](measurements/tl100-efficiency-adjacent-host-writes.json) ·
[Settings and commands](tl100-efficiency-deployment.md#adjacent-host-writes)

## Packed FP8 inputs

Packing grouped FP8 operands at their 1,024-byte width lets more K32 panels
share one image. For K=2,048 with eight outputs, the schedule goes from five
segments to three. Both prefill and decode can use eight outputs for the
K=5,632 down projections. The input-window budget and 24-panel limit are
the same for both publications.

| Full TinyLlama session on pinned Penguin | BF16-stride control | Packed FP8 |
| --- | ---: | ---: |
| Prefill dispatches | 11,044 | 6,908 |
| Decode dispatches | 12,408 | 6,908 |
| Total dispatches | 23,452 | 13,816 |
| Prefill device cycles | 1,007,904,128 | 920,320,940 |
| Decode device cycles | 760,378,256 | 751,305,984 |
| Total device cycles | 1,768,282,384 | 1,671,626,924 |
| Device DMA reads (bytes) | 2,255,706,112 | 2,175,506,432 |
| Device DMA writes (bytes) | 143,570,944 | 98,875,392 |
| Instruction uploads (bytes) | 107,044 | 91,360 |
| Host payload write calls | 2,380,224 | 2,209,152 |
| Host payload read calls | 115,456 | 93,632 |

Relative to the compact traffic-priority control, packed inputs removed
9,636 dispatches (41.09%), 96,655,460 modeled cycles (5.47%) and 124,895,232
device DMA bytes (5.21%). Both clean builds at `7df0df4` used eight-output
grouping, uniform continuations, compact BF16 results and automatic IMEM
residency. Both reproduced the 90 checkpoint outputs and all 90 changed
hashes from the one-byte mutation. The prefill and decode image sweeps each
verified 144 signatures against the independent K32 arithmetic oracle and
whole-memory guard. All figures are Penguin development evidence. FireSim
validation remains pending.
[Session comparison](measurements/tl100-efficiency-packed-inputs.json) ·
[Prefill images](measurements/tl100-efficiency-packed-inputs-prefill-images.json) ·
[Decode images](measurements/tl100-efficiency-packed-inputs-decode-images.json) ·
[Reproduction](tl100-efficiency-deployment.md#packed-fp8-input-slots)

## Compact BF16 results and continuation seeds

TinyLlama decode now packs the two live BF16 column halves into 64 bytes per
output tile. The next K segment reads a 1,056-byte seed. Two opt-in group
schedules were compared against the previous live-activation policy on pinned
Penguin. All three publications used an eight-output limit, automatic IMEM
residency and uniform K continuations.

| Full 22-layer session | Previous live activations | Compact, traffic priority | Compact, dispatch priority |
| --- | ---: | ---: | ---: |
| Dispatches | 23,452 | 23,452 | 21,736 |
| Decode device cycles | 844,902,960 | 760,378,256 | 777,842,780 |
| Total device cycles | 1,852,807,088 | 1,768,282,384 | 1,785,746,908 |
| Device DMA reads (bytes) | 2,287,132,672 | 2,255,706,112 | 2,283,888,640 |
| Device DMA writes (bytes) | 236,453,888 | 143,570,944 | 145,508,352 |
| Instruction uploads (bytes) | 106,864 | 107,044 | 85,624 |
| Host payload read calls | 130,592 | 115,456 | 145,728 |
| Host payload write calls | 2,380,224 | 2,380,224 | 2,292,224 |

Traffic priority saves 84,524,704 modeled device cycles (4.56%) and 124,309,504
DMA bytes (4.93%) per session at the prior dispatch count. Dispatch priority
selects eight outputs for 154 decode contractions. It removes 1,716 dispatches
(7.32%), saves 67,060,180 cycles (3.62%) and cuts instruction uploads by
21,240 bytes (19.88%) relative to the previous live-activation policy.
All three prefill intervals are 1,007,904,128 cycles.
[Layout comparison](measurements/tl100-efficiency-compact-results.json) ·
[Dispatch comparison](measurements/tl100-efficiency-compact-dispatch.json)

Each final publication passed the 90 exact original outputs and reproduced
the previous 90 changed hashes for the one-byte mutation. Both comparisons
used compiler `49cc504` with the qualified CPU guard. The 123 legal
one-row image signatures passed the independent arithmetic and protected-memory
checks. Linear and attention fixtures cover K=33/803, partial N and the
overlapping host copy at 31 live rows.
[Image qualification](measurements/tl100-efficiency-compact-result-images.json)

Reading the packed halves together removed another 46,816 host read callbacks
with traffic priority and 77,088 with dispatch priority relative to the first
compact implementation at `c06071a`. For each original and mutation, the
paired launch logs matched byte for byte, including device-memory hashes and
counters. The host read byte totals also matched. The full-system cost of
the host copies, calls, instruction uploads and dispatch gaps remains for
FireSim. [Traffic-priority host reads](measurements/tl100-efficiency-compact-host-reads-traffic.json) ·
[Dispatch-priority host reads](measurements/tl100-efficiency-compact-host-reads-dispatch.json) ·
[Settings and reproduction commands](tl100-efficiency-deployment.md#compact-bf16-result-rows)

## Decode activation DMA from the performance-branch review

One-token decode uses one row of a 32-row FP8 activation panel. The grouped
publisher can now transfer 32 bytes per K32 panel and zero the remaining rows
in the device register. This adapts the short-load and packed-stride work from
`perf/quantized-model-efficiency`. The other branches' applicability, including
the row-pairing guard on `perf/dec4-optimizations`, is recorded in the
[branch review](tl100-efficiency-design.md#reuse-from-other-performance-branches).

| Full 22-layer Penguin session | Full activations | Live rows, fixed groups | Live rows, traffic-selected groups |
| --- | ---: | ---: | ---: |
| Dispatches | 22,088 | 22,088 | 23,452 |
| Prefill device cycles | 1,007,904,128 | 1,007,904,128 | 1,007,904,128 |
| Decode device cycles | 1,007,904,128 | 902,529,232 | 844,902,960 |
| Total device cycles | 2,015,808,256 | 1,910,433,360 | 1,852,807,088 |
| Device DMA reads (bytes) | 2,479,882,240 | 2,329,034,752 | 2,287,132,672 |
| Device DMA writes (bytes) | 281,149,440 | 281,149,440 | 236,453,888 |
| Instruction uploads (bytes) | 73,248 | 92,404 | 106,864 |

With fixed groups, the full-session savings are **5.23% in device cycles and
5.46% in DMA bytes**, with the same dispatch count and host transfer call counts.
The traffic-selected policy chooses four outputs in place of eight for 132
decode contractions. It saves **8.09% in device cycles and 8.60% in DMA bytes**
with 1,364 more dispatches. Decode accounts for all cycle savings. The two
short-load policies publish 10 and 9 images respectively, up from 5 for full
activations. FireSim timing will be needed to price extra dispatches, instruction
uploads and host work. These are pinned Penguin development measurements.

Each candidate and its separately compiled control passed all 90 original
outputs and produced the same 90 changed output hashes under the one-byte
mutation. The comparisons use an eight-output limit, automatic instruction
residency and uniform K continuations. The traffic-selected pair was built
at `266bd34` and the fixed-group pair at `834eb04`. The default activation DMA
mode remains `full`. [Fixed-group comparison](measurements/tl100-efficiency-fixed-activation-dma.json) ·
[Traffic-selected comparison](measurements/tl100-efficiency-activation-dma.json) ·
[Reproduction commands and image qualification](tl100-efficiency-deployment.md#short-activation-transfers-for-grouped-images)

## Paired Penguin development measurements

| Original session | Four outputs, residency off | Four outputs, residency auto | Eight-output limit, residency auto |
| --- | ---: | ---: | ---: |
| Physical dispatches | 24,816 | 24,816 | 22,088 |
| Modeled device cycles | 2,021,510,656 | 2,021,560,288 | 2,015,940,608 |
| Device DMA reads (bytes) | 2,569,273,344 | 2,569,273,344 | 2,479,882,240 |
| Device DMA writes (bytes) | 191,758,336 | 191,758,336 | 281,149,440 |
| Instruction uploads (bytes) | 82,611,056 | 164,268 | 111,428 |
| Host payload reads (bytes) | 161,728,512 | 161,728,512 | 251,119,616 |

Residency cuts upload bytes by 99.80%. The paired comparison verified identical
device-memory hashes, DMA and MAC counts at every launch of both invocations.
Each cached entry costs two device cycles. Five image loads suffice for the
session. [Residency comparison](measurements/tl100-efficiency-residency.json)

With residency held at auto, 264 of 396 accelerator calls select eight outputs.
This removes 2,728 dispatches (10.99%) and 5,619,680 device cycles (0.278%).
Extra K continuations shift 89,391,104 bytes from DMA reads to writes. Total
device DMA stays at 2,761,031,680 bytes and host payload reads rise by the same
89,391,104 bytes. Both settings remain opt-in. Pricing host work, uploads and
launch gaps requires a full-system interval. FireSim and silicon validation
remain outstanding. [Width comparison](measurements/tl100-efficiency-eight-output.json)

## Follow-up on K continuation scheduling

With eight-output grouping and residency enabled, the opt-in uniform schedule
reduced instruction uploads from **111,428 to 73,248 bytes** (34.26%) and
published five images instead of seven. Modeled device cycles fell from
2,015,940,608 to 2,015,808,256. Both schedules issued 22,088 launches with
identical device DMA, issued MACs and host payload transfers. Both originals
matched all 90 outputs and the two mutations produced identical changes to all
90. [Paired schedule receipt](measurements/tl100-efficiency-uniform-continuations.json)

`ATLAS_NATIVE_K_SEGMENTS=uniform-continuations` moves the short remainder into
the reset image of a grouped reduction. For K=2048, the five launches cover
12, 13, 13, 13 and 13 K32 panels. The four seeded launches share one image. The default is `greedy`. Both publications for this comparison
compiled from `bc3693e` and used the same independent checkpoint reference.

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
- Penguin resets its device state on every launch. For resident IMEM, the
  checker preserves the installed instruction bytes and verifies the entry
  and selected body before and during execution.

## Earlier singleton and four-output comparison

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

1. **F2 validation is still required.** Use
   `FireSimTetheredPenguin26TL100Config`, include host and upload costs, and align
   the interval/utilization definitions with Agustin and Lux. No hardware kit or
   full-system speedup is claimed by this development replay.

## December 3 PC reproduction

The local worktree is `/home/jeremy/Projects/atlas-mlir-tl100-efficiency`.
The width and residency measurements used compiler revision `86368e93` on an
AMD Ryzen 9 9950X. The local weights matched the pinned checkpoint SHA-256
`6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`. Both CPU profile probes passed with the documented single-thread
settings, and both independently regenerated reference files reproduced the
SHA-256 digests in the checkpoint receipt. The local source environment used
Python 3.12 and Torch 2.10.0+cpu. Penguin used the pinned model, RTL numerics,
LibTorch 2.15.0+cpu and the same adapter and lockfile hashes as the laptop.

The source is in `out/source`. PC publications are `out/four-off`,
`out/four-auto` and `out/eight-auto`. Each had separate compile-only and
replay-existing processes. To regenerate the compact comparisons from completed
publications, source the PC’s `out/env.sh` and use fresh receipt paths.

```sh
python tools/compare_native_session_residency.py out/four-off out/four-auto out/residency-comparison.json
python tools/compare_native_session_groups.py out/four-auto out/eight-auto out/eight-output-comparison.json
python tools/compare_native_session_groups.py --compare-segments out/eight-greedy-control out/eight-uniform out/segment-comparison.json
```

## Laptop artifacts and historical pause procedure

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

At the laptop pause, the remaining task was to finish four-output cache qualification, reusing its compiled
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
  out/laptop-residency-comparison.json
```

The comparison tool refuses incomplete sessions; the PC run completed both gates. It checks every intermediate device-memory hash, each entry binding,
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
