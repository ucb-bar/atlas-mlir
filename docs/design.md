# Atlas compiler design

This page explains how a model reaches Atlas, who decides what, and which optional schedules exist. It replaces the earlier per-optimization notes.

## Flow

1. An atlas-torchao export carries FP8 codes and int32 exponents.
2. model2MLIR captures it, and Merlin's application compiler partitions the graph into host and device regions.
3. The Atlas native provider (`python/atlas_mlir_native`) admits each device region under the [FP8 numerical contract](fp8-numerical-contract.md) and lowers it to Atlas virtual SSA.
4. `atlas-opt` lowers virtual SSA to machine IR, and `atlas-emit` writes the instruction words ([compiler pipeline](compiler-pipeline.md)).
5. Merlin emits the host C that launches each image; Baremetal-IDE links the host ELF ([C integration](baremetal-c-integration.md), [host launch](host-launch.md)).
6. `atlascc deploy` runs these steps, checks the result against a reference evaluator, and writes a kit ([deployment](deployment.md)).

Exports that are already quantized keep their codes and exponents unchanged ([already-quantized intake](already-quantized-intake.md)).

The reference evaluator recomputes each output from the source graph and the saved tensors. It reads placement metadata to choose device arithmetic, and it shares the family rows in `families.py` and the layout rules in `layout_transport.py` with the compiler, so it is independent of the emitted programs but not of those rules.

## Who decides what

Merlin owns the target-neutral parts: capture, the semantic graph, partitioning, liveness, placement, residency planning, host math, and the host C.

Atlas owns the device facts: the device families and their admission rules, the FP8 contract, tile sizes and memory capacities, the lowering of each admitted region, and every instruction word.

The authored path declares the Atlas families in `python/atlas_mlir_native/families.py`, rows of plain data that the compiler, the VPU emitter, and the reference evaluator read. The older `_FAMILIES` in `compiler_interface.py` is built on `merlin.compiler.backend`, which the pinned Merlin no longer has, so it is not the live declaration. A row with a `lowered` pattern runs each admitted standalone BF16 instance as its own VPU device region. The instance is a chain of parallel linalg.generic ops over one source site, with the row's body ops and a fresh tensor.empty per stage. Each stage is the previous stage's only reader. The first stage takes distinct BF16 inputs in source order. VADD and VMUL admit static singleton-head, singleton-token, trailing-feature, and NCHW channel maps alongside identity maps. They can also bind a same-site, single-use scalar constant and splat when the saved source has an exact BF16 literal and matching BF16 tensor boundaries. That operand lives in the image and occupies no input DMA slot. The reference checks the maps and literal against the source before running the same row. A direct Atlas device producer must be listed on the row.

Authored quantization and the virtual quantizer diagnostic use `TileReduction` in `vpu_image.py` for row and column extrema, VPU carries across tiles, and one aligned scalar load of the two extrema. The tile row binds `x` and declares the tensor or head axes. The diagnostic starts with already resolved groups. Its exceptional finite-only scan reads the group's original BF16 words. `_StagedProgram` interleaves pointwise and row reductions on pre-grouped `chunk_rows` inputs. It gathers rounded partials in logical order and applies each step's BF16 pad. Staged sequences bind `x`, any named `w` and `b` tensors, and the automatic BF16 `inv_n` when declared. The independent evaluator works on the same logical groups. The native binding's row lowering, exponent-restoration scale construction, exact-float domain reductions, and seeded contraction reductions retain their own kernels.

Authored softmax, LayerNorm, and RMSNorm require the captured chip BF16 policy and a matched source computation. Their caller validates the axis or normalized suffix, selects the affine operands, resolves epsilon, and lays the inputs out as logical groups. The shared staged plan packs widths through 32 one group per tile row and gives each wider group ceil(width / 1024) consecutive tiles. Each reduction pads its own logical lanes. The second LayerNorm sum restores zero in the tail after squaring the centered input. The authored rows use the shared staged builder and logical evaluator. Capture can bind the [standalone rows](merlin-oot.md#standalone-rows) before lowering, including an RMSNorm expressed with a private last-axis mean. The feature weight multiply remains separate.

The authored layout rows bind saved `permute`, `transpose`, and `cat` operations to their imported operands, results, and axes. BF16 permutations and BF16 or FP32 concats use counted, aligned DMA runs that preserve whole elements. An aligned uint8 swap of the last two physical axes uses counted 32×32 XLU tiles. If the full XLU image exceeds the per-launch instruction budget, Atlas can prove a smaller image and dispatch it on disjoint batches of complete matrices. A live layout moves only after the image passes the memory window, instruction, and timing checks. The shared reference source check verifies the claims and evaluates the saved layout on its logical element bits.

The authored window rows bind a static BF16 NCHW unfold, its private [0, 2, 1] permutation, and its final reshape before decomposition. They also admit a private constant zero pad or a value-only unpadded max pool with explicit stride. The importer must reproduce the entire private computation, including the index expressions and captured source. Atlas offers the proved alternatives to Merlin. Merlin checks that no intermediate escapes, applies the window preference from global-opt/plan.json, and retains the original command index at each selected exit. Counted DMA reads aligned row spans. The scalar unit writes live halfwords directly into zero-filled quantizer rows. Pooling initializes to negative infinity and keeps the first equal value, including signed zero. Any visited BF16 NaN produces the CPU canonical word 0x7fc0. Output bands shrink to fit the image checks. A row wider than a BF16 tile including alignment, a kernel above 256 taps, or a refused single-row image keeps the original route.

For the other authored rows, Atlas supplies the region plan today through a priority order and a selected fusion list. That grouping is temporary. Its replacement is declared implementation families with Merlin selecting the cover.

Authored casts use the imported ATen operation with a parallel identity map, one typed `arith.truncf` or `arith.extf`, and a fresh result. The exact-float publisher bounds and checks each slice with the same native emitter used for standalone exact-float requests. Atlas uses unsigned word arithmetic for FP32-to-BF16 round-to-nearest-even and canonicalizes FP32 NaNs to C10's `0x7fc0`. BF16-to-FP32 shifts the raw word left by 16, preserving NaN payloads and signed zeros. Merlin keeps slice results in its application workspace until the full invocation succeeds.

An authenticated cast can share an authored FP32 pointwise image when its widened
result feeds only that row or the row's FP32 result feeds only the narrowing
cast. The image reads or writes dense BF16 at that boundary and uses the
standalone conversion arithmetic. The compiler commits the coverage only after
the folded image passes the DMA, timing, memory and instruction-count checks.

## Numerics

Authored FP32 addition lowers to scalar integer instructions. Capture binds both saved tensor operands
and the static broadcast maps. Placement requires the same operands and an ordinary parallel add, with
only the importer's exact BF16 promotion allowed when one operand is BF16. The image widens such a
word by shifting it left 16 bits, aligns the operands with guard, round and sticky bits, and rounds once
to nearest, ties to even. Signed zero, subnormals and finite overflow follow FP32 arithmetic. NaN
operands and opposite infinities set the device status and the caller refuses the result. The terminal
QK image retains its BF16 transport, while the separate add handles general FP32 results and projected
mask loads. Subtraction uses the same image arithmetic with the right operand sign bit inverted.
Projected FP32 multiplication retains the complete 48-bit significand product in two scalar words. It then rounds
once after normalization and, for a subnormal result, exponent adjustment. It refuses NaN operands
and zero times infinity. Binary rows preserve the source's individual rounding points.

Authored activation quantize places fixed tensor scales and BF16 dynamic head scales with `ref` arithmetic and `uint8` codes on Atlas. For a static FP32 source, each tile rounds the original FP32 words to BF16 with ties to even and canonicalizes NaNs before PACK. The chunks all use the declared tensor exponent and stitch the codes in source order.

A dynamic launch carries at most 256 heads. When a whole head exceeds the launch budget, two full-tile halves can each publish an unsigned finite BF16 absolute maximum. The authored phase relays the aligned records through the existing memory callbacks after each launch completes. The PACK image merges the two maxima for each head, writes its exact signed exponent, and uses that exponent for all of its tiles. A zero maximum also represents an all-nonfinite half. The DMA declaration includes the reduction and PACK transfers and the extra scan cost for each exceptional half.

Each image must pass the lowered functional instruction proof before device placement (1,000,000 instructions by default). The host packer handles plans that fail qualification and dynamic tensor scales.

Each admitted device route declares its arithmetic, and admission refuses inputs outside the declared domain. Authored MXU1 contractions keep the ascending K32 order and the BF16 readout after each K32 step. The final image multiplies the raw readout by the BF16 power-of-two scale and applies any intrinsic bias with truncating BF16 add. QK, PV, and bias-free linears with an FP32 result widen the scaled BF16 words to FP32. The first image that needs a scale or bias slice DMA-loads its 32 BF16 channels from the declared device window and broadcasts the words into a program VMEM slot. Terminal images for the slice's row tiles reuse the slot. The [numerical contract](fp8-numerical-contract.md#authored-deployment-readout) defines the admitted exponents and results. The [K32 domain proof](already-quantized-k32-domain.md) bounds every intermediate readout, and the [PACK scale audit](pack-scale-domain.md) covers the raw scale codes.

When an authenticated FP32 multiply by `0.125` is the sole reader of a QK result, the terminal image still rounds the intrinsic scale to BF16 first. The scalar core then subtracts three from the exponent of each finite readout word with a biased exponent of at least four. This preserves the sign and all significand bits, so widening the resulting words gives the exact FP32 product. Signed zeros pass unchanged. Any other word signals the existing readout refusal. A finite product cannot overflow because the scale is less than one.

Some authored matches admit one shape or literal set and refuse anything else: the QK fold only a multiply by `0.125`, the FP32 rotary update only a last dimension of 64 in two halves of 32 (`authored_rotary.py`), its trig multiply only the literal 1.0, and the constant integer rows only the literals in `reference_eval/constant_rows.py` (compare with 0 or 1, add 0, subtract 1). GELU with `approximate` none runs the same tanh arithmetic as `approximate` tanh, as the chip profile does, so both rows share one digest.

When a QK or PV reduction fits one image, consecutive output tiles that share a scale run in one launch. The host stages each tile's operand panels in the input window, and a counted loop in the image computes the tiles in order with the unchanged arithmetic and stores each result tile. The image gate proves the longest such run against the instruction budget, the DMA window, and IMEM. A refused run keeps one launch per tile.

A packed contraction image reads every operand panel and writes every result frame by DMA through private staging, so in DDR its boundary may extend past the 262,144-byte input window. There, consecutive output tiles of one column slice run in one image up to the largest count the image gate admits, and a reduction that the window would split into seeded segments runs whole in one image. On chip, the windows are device memory, and both bounds stay. A refused image keeps the windowed schedule.

No schedule on this page changes arithmetic. Each one changes only where operands live or how often they are loaded, and each candidate still passes the instruction-memory, allocation, DMA, timing, and publication checks that the default schedule passes. A candidate that fails a check is refused, not relaxed.

## Pipelines

`--native-pipeline mandatory` is the default and the only pipeline deploy uses. `--native-pipeline optimized` reschedules the program; only the compiler verifiers and encoding checks examine the rescheduled program, while the native semantic checks run on the mandatory lowering of the same virtual program. See [native binding](native-merlin-binding.md) for the full option list.

## Optional schedules

These are off by default. Each is a field of `CodegenOptions` in `python/atlas_mlir_native/options.py`, so each enters the compilation identity and the materialization cache key. Pass the same flags to `native-verify` as to `native-compile`.

| Option | What it changes |
| --- | --- |
| `--quantized-operand-reuse row-cache` | Keeps an FP8 activation row in VMEM across output-column tiles, up to 64 K32 tiles. |
| `--quantized-operand-reuse prefix-cache` | As `row-cache`, and for wider rows keeps the first 64 tiles and streams the rest in order. |
| `--quantized-operand-reuse wide-cache` | Keeps up to 192 K32 activation tiles (192 KiB); longer rows cache a bounded prefix. |
| `--quantized-operand-reuse paired-cache` | Processes pairs of M32 tile rows so each weight column loads once for both rows (at most 96 KiB of slots). |
| `--quantized-operand-reuse panel-cache` | Chooses a panel of 2, 4, 8, 16, or 32 tile rows by weight and partial-result traffic. |
| `--looped-operand-reuse resident-a` | Keeps up to 24 activation tiles in registers across the N loop; requires the mandatory pipeline. |
| `--staging-storage vmem` or `vmem-inputs` | Moves private BF16 intermediates, and with `vmem-inputs` repeated immutable inputs, into invocation-local VMEM. |

The selection rules use tensor shapes, layouts, and resource limits only. No model name, calibration value, or observed input enters a selection.

## Recipe

Atlas declares no recipe. Deploy uses the mandatory pipeline and places every window in Merlin's memory budget of a declared region (see [deployment.md](deployment.md)).

## Measured effect

These numbers come from Rust-model runs with RTL numerics on earlier branches. They were not rerun on this head, and none ran on silicon.

| Fixture | Baseline | With the earlier dispatch-reduction recipe and later folds |
| --- | --- | --- |
| One TinyLlama decoder layer | 226,725,080 cycles, 586 dispatches | 82,772,819 cycles, 59 dispatches |
| One SmolVLA vision block | not recorded on the same basis | 766,046,001 cycles, 147 dispatches |

Every output word of both fixtures matched the independent selected-arithmetic reference in those runs.

## Open work

One dispatch per layer is not reached. The distinct images of one layer total more than the 131,072-byte IMEM, and adjacent kernels disagree on physical layout and lifetime, so they cannot be concatenated without a shared layout contract.

The optimized pipeline and its switches follow separately, once the board spill limit is fixed.

The priority order and fusion list are replaced by declared families with Merlin selecting the cover, as stated above.

## Connected dispatch

The authored DDR path binds supported source operations to numerical tile contracts before calling Merlin's prepared-program pipeline. The Atlas design lists legal transitions. The OOT manifest advertises the chain schedule and the raw mappings. The design limits raw chains to whole programs, and the plan prefers chains. A partial raw cover keeps the existing tile route. Only the authenticated authored path enables quantizer, scaled product, and sign clamp chains within a larger program. Merlin chooses the cover and writes one `merlin_iface.dispatch` per selected chain. Inspect `compiled/mixed/interface.mlir` and the dispatch search in `compiled/mixed/program.json` for the member sites, SSA edges, and reuse requests.

For a full 32 by 32 BF16 tile, the static reference quantizer returns E4M3 codes and an i32 exponent. MXU1 uses the codes and unmodified weight bytes. The scale computation consumes the same quantizer's exponent and the stored per-channel weight exponents. A scaled Linear can exit directly after one or two 32-channel readouts. For one readout, a following ReLU can also feed another quantizer without a host round trip. When both quantizer results leave the chain, the image writes 1,024 code bytes and a 32-byte aligned block containing the signed i32 exponent with zero padding. The host reads the codes and four exponent bytes into separate outputs. Each selected chain produces one timed image. Any failed image proof stops compilation.

The scaled product requires a bias and immutable parameters. Both admission and the independent evaluator read the scale and bias limits from the design numerics. Exponent sums in [-100, 95] keep the [K32 domain](already-quantized-k32-domain.md) within the normal BF16 range for every nonzero product. Bias magnitudes below BF16 word `0x7b00` exclude ambiguity at the upper bound. The device truncates the BF16 bias sum where FX rounds to nearest even. The device ReLU sign clamp maps negative zero and negative NaNs to positive zero where FX preserves them.

Other shapes, dynamic quantizers, on-chip placement, and forwarded views keep their existing routes. An intervening host scan separates two dispatches. A raw reduction chain uses the existing native tile compiler and carries the unchanged weight or rounded partial retention requests. The standalone raw compiler rejects mixed mappings, which require the authenticated authored parameter binding.
