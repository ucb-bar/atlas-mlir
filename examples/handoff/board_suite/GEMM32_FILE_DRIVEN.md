# File-driven 32×32 FP8 GEMM panel

`gemm32_vmem_counter.mlir` is a 27-word, VMEM-resident MXU0 program. It reads
one 32×32 FP8 activation tile from VMEM `0x1000`, one 32×32 FP8 weight tile
(`W[N,K]`) from `0x1400`, and stores two 1 KiB BF16 output halves at `0x1800`
and `0x1c00`. It brackets the program body with Atlas cycle and instruction
CSR reads and publishes their modulo-2³² deltas through DBG0/DBG1. It performs
no DMA or DRAM access. **It implements unity E8M0 scale codes 127/127 only.**

The offline preparer takes a task-local `panel.npz` and `receipt.json`. It
checks the NPZ hash, each 32×32 array's dtype/shape/hash, emitted image,
absence of DMA, ECALL ending, 64 KiB conservative image cap, and the 4 KiB
VMEM window plus guards against the conservative 1 MiB board-test cap. The
preparer emits an OpenOCD
runner only if the receipt says `ready_for_board=true`, both scale codes are
127, and it names an accepted independent Atlas arithmetic oracle. The runner
saves and later verifies restoration of all 1,026 words spanning both guards
and the fixture window. It readbacks all staged operands and image words,
checks every BF16 output word and both guards, uses bounded status polling,
stops Atlas on failure, and resumes the host after VMEM restoration succeeds.
The three file-driven GEMM runner templates now keep the host halted if an
Atlas stop or VMEM restore check fails. An offline `tclsh` syntax check and
four cleanup-path stubs per template covered success, stop failure, restore
failure, and resume failure. This was a script check only; the board was not
connected for this change.

Offline synthetic rehearsal:

```sh
python examples/handoff/board_suite/make_gemm32_synthetic_fixture.py \
  --out "$TMPDIR/synth-gemm32"
python examples/handoff/board_suite/prepare_gemm32_vmem.py \
  --fixture "$TMPDIR/synth-gemm32/panel.npz" \
  --receipt "$TMPDIR/synth-gemm32/receipt.json" \
  --atlas-bin /path/to/matching/atlas-build/bin \
  --out "$TMPDIR/prepared-synth-gemm32"
```

The synthetic panel uses FP8 `0x38` (+1) in both inputs, unity scales, and
BF16 `0x4200` (32) for every result. Offline preparation passed with image
SHA-256 `27b0b7b81ab800e8a6f7aca2fc73d5332f5f1895c672ca97c9bd3dbb5c175636`.
The generated Tcl passed `tclsh info complete` parsing. This rehearsal did
not qualify its data layout on the board by itself. The subsequent board result
is recorded below.

## Synthetic board result, 2026-11-10

The generated unity-scale image ran once through Sophia Lake's SoC USB JTAG.
OpenOCD checked the RV64 host identity and halted state, saved the complete
4 KiB fixture window and two guard words, staged and read back both FP8
operands and all 27 image words, then started Atlas. The program reached ECALL
and all 512 packed BF16 output words matched `0x42004200` (32.0 in both
lanes). Both guards matched their saved values. The runner stopped Atlas,
restored and rechecked all 1,026 saved VMEM words, and resumed the host.
It printed `RUN_RESULT=PASS`.

The in-program counter bracket measured **564 cycles and 18 retired
instructions**. The 108-byte image contains explicit delay instructions, so
this is full tile latency for this program, not isolated MXU busy time or a
pipeline-utilization measure. The task-local raw log has SHA-256
`ede856959a8bfed866a30b77480509de47ed4f7fec7f599a79eb80bfe904e0c3`.
No DMA, DRAM, flash, or board reset was used. This result tests synthetic
unity-scale FP8 ones; it does not qualify the pretrained scaled panel.

The first pretrained SmolVLA gate panel from model2MLIR was checked offline:
NPZ SHA-256 `6b9454ec6d25b2e5bf86ab8b67968ea4877496b7ca11523bf499f6326cc585ab`.
Preparation correctly withheld the board runner because its E8M0 codes are
121/115, its reference is still a candidate, and target scale placement has
not been qualified. The receipt records all three refusal reasons. Do not
relabel this unity-scale image as matching that original panel.

## Pinned pretrained MXU0-domain panel

The separately captured `gate32_mxu0_domain` panel uses Atlas E8M0 codes
122/116 and verified MXU0-admitted FP8 bytes. Its fixture SHA-256 is
`e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f`.
The copied `gemm32_scaled_vmem_counter.mlir` image performs MXU0 matmul and
VPU BF16 scaling by 2^-16; its verified 124-byte image SHA-256 is
`9b78eca90eb5cce65bcde529eca3e43b0981c332c3bde478ea41cea4c7eda53d`.
The pinned [model receipt](gemm32_scaled_model_receipt.json) binds that exact
fixture, source, image, and BF16 output. Two pinned `npu_model` runs matched
all output and input bytes and guards, with 832 modeled cycles, 824 sampled
Atlas cycle-CSR delta, 22 sampled instructions, and zero DMA bytes. Its unit
busy counters measured 161 MXU0 and 131 VPU cycles in each run. These are model
measurements, not board utilization.

Prepare this exact panel using the task-local copy of its `panel.npz` and
`receipt.json`:

```sh
python examples/handoff/board_suite/prepare_gemm32_vmem.py \
  --fixture "$TMPDIR/gate32-mxu0/panel.npz" \
  --receipt "$TMPDIR/gate32-mxu0/receipt.json" \
  --atlas-bin /path/to/matching/atlas-build/bin \
  --out "$TMPDIR/prepared-gate32-mxu0" --scaled-model
```

The preparer checks the pinned model receipt's own hash and all source/image,
fixture, scale, domain, output, capacity, no-DMA, and repeated-model-run
contracts before emitting a bounded runner. The original 121/115 panel is
rejected in this mode even though its candidate output bytes happen to have
the same hash. The scaled 122/116 runner has been prepared **offline only**;
no JTAG run of it has been attempted.

When a panel becomes board-ready, copy only the generated runner to the
laptop's `atlas-jtag` directory and invoke it with the known
`sophialake-soc-jtag.cfg`. Check the `RUN_RESULT` line and the restoration and
host-resume lines. One case runs at a time; neither this preparer nor the
synthetic rehearsal opens USB or JTAG.

## Preferred runtime-quantized panel

`gemm32_runtime_pack_vmem_counter.mlir` stages the source BF16 activation
at VMEM `0x1000–0x17ff` in row-major order, the unchanged TorchAO FP8 weight
at `0x1800–0x1bff`, and computes the FP8 activation on device with VPU PACK
code 122. It runs MXU0 and VPU BF16 scaling by 2^-16, stores output halves at
`0x1c00–0x23ff`, and stores packed activation at `0x2400–0x27ff` for an
independent byte check. Its 168-byte image SHA-256 is
`9d86504a03f7f543f469467fe424db20d7390ba5b5137652710822b48ec1285c`.

The [runtime-pack model receipt](gemm32_runtime_pack_model_receipt.json) binds
the exact source, fixture, image, packed activation, BF16 output, and pinned
`npu_model` revision. Two model runs matched both outputs and the untouched
memory and guards, with 1099 model cycles, 1091 sampled Atlas cycles, 33
sampled instructions, and zero DMA bytes. Modeled busy cycles were 161 for
MXU0 and 197 for VPU. These measurements are not board results.

To prepare the guarded runner offline, copy the committed
`gate32_mxu0_domain/{panel.npz,receipt.json}` pair into a task-local directory
and run:

```sh
python examples/handoff/board_suite/prepare_gemm32_runtime_pack.py \
  --fixture "$TMPDIR/gate32-mxu0/panel.npz" \
  --receipt "$TMPDIR/gate32-mxu0/receipt.json" \
  --atlas-bin /path/to/matching/atlas-build/bin \
  --out "$TMPDIR/prepared-runtime-gate32"
```

The preparer requires the exact fixture, source, image, and model-receipt
hashes; verified FP8 domain; repeated target-model output hashes; no DMA;
the 64 KiB image cap; and the 6 KiB VMEM window plus two guards within
1 MiB. Its runner saves and restores all 1,538 words from `0x0ffc` through
`0x2800`, checks all staged BF16 and FP8 words, checks 512 BF16 output words
and 256 packed FP8 words, and resumes the host. A wrong fixture produces a
refusal receipt and no Tcl runner.

### SoC board result, 2026-11-10

The preferred runtime-pack image ran once over Sophia Lake SoC USB JTAG. The
runner authenticated the expected RV64 host, stopped Atlas, saved the full
1,538-word protected VMEM range, staged and read back all 512 source BF16
words and 256 TorchAO weight FP8 words, and read back all 42 image words.
Atlas reached ECALL. All **512 BF16 output words** and **256 VPU-packed FP8
activation words** matched the pinned model/source fixture, and both guards
matched their saved values. The in-program counter bracket read **1,091
cycles and 33 retired instructions**, identical to the model's bracket for
this image. The runner then stopped Atlas, restored and rechecked all 1,538
VMEM words, and resumed the host with `HOST_RESUME_RC=0`; final
`RUN_RESULT=PASS`.

The task-local OpenOCD log SHA-256 is
`ef6d48d69fdb17e77cf4d76eebb21c0d423dfea2a9d3f9cea85f3ac602ebd9e3`.
This is one 32×32×32 tile from a pretrained gate projection, with a captured
BF16 activation and immutable TorchAO FP8 weight. It establishes that
activation packing, MXU0, and output scaling ran together on Atlas through
VMEM. It does not establish the complete 50×2048×720 projection, a whole
SmolVLA layer, or board MXU/VPU busy-cycle fractions; those busy counters are
available only in the pinned model used here.

## Two-panel interleaved pipeline candidate

`gemm32_two_panel_interleaved.mlir` runs the same pretrained prepacked panel
twice with separate VMEM outputs. Inputs occupy `0x1000/0x1400` and
`0x2000/0x2400`; BF16 outputs occupy `0x1800–0x1fff` and
`0x2800–0x2fff`. Its 220-byte image SHA-256 is
`ec53410f2ca2dfde2e5ae0b331e88defd870077d025d31134bd046fd500875f8`.
The [model receipt](gemm32_two_panel_model_receipt.json) binds the exact
source, image, pretrained fixture, both BF16 output hashes, and the pinned
model revision. Two model runs found 1401 cycles versus 1528 for a serial
schedule of the same work, with 66 cycles of concurrent modeled MXU0/VPU
activity and zero DMA. This is model evidence for schedule overlap; board
execution would measure cycles and instructions but has no per-unit busy CSR.

Prepare its file-driven runner offline:

```sh
python examples/handoff/board_suite/prepare_gemm32_two_panel.py \
  --fixture "$TMPDIR/gate32-mxu0/panel.npz" \
  --receipt "$TMPDIR/gate32-mxu0/receipt.json" \
  --atlas-bin /path/to/matching/atlas-build/bin \
  --out "$TMPDIR/prepared-two-panel"
```

The preparer enforces exact fixture, source, image, model receipt, numerical
output, no-DMA, and capacity hashes and checks. The bounded Tcl runner saves
and verifies restoration of all 2,050 words from `0x0ffc` through `0x3000`,
checks both sets of FP8 operands, all 1,024 BF16 output words, and both guards.
The original 121/115 panel is refused.

### Interleaved board result, 2026-11-10

The pinned 220-byte interleaved image ran once over Sophia Lake SoC USB JTAG.
The runner saved the full 2,050-word protected VMEM range, staged and read
back both FP8 activation/weight panels (1,024 words), and read back all 55
image words. Atlas reached ECALL. Both BF16 outputs matched all **1,024
physical words**; both guards remained intact. The in-program bracket read
**1,393 cycles and 46 retired instructions**, identical to the interleaved
model bracket. The runner stopped Atlas, restored and rechecked all 2,050
VMEM words, resumed the host with `HOST_RESUME_RC=0`, and reported
`RUN_RESULT=PASS`. Task-local OpenOCD log SHA-256:
`5f5bb476411b5d7738ae46998719b8a6fe43e0e1d828403a9f9fed3c5b808ef1`.

This board test checks the interleaved schedule and two exact outputs. The
**66 concurrent MXU0/VPU busy cycles** and **127-cycle (8.3%) saving** over
the serial two-panel schedule come from the pinned model; the serial schedule
was not run on the board. Both panels use the same prepacked pretrained FP8
inputs to isolate scheduling. Runtime BF16 activation quantization was tested
in the separate single-panel board run above.

## Pretrained runtime-pack MXU1 panel, 2026-11-10

`gemm32_runtime_pack_mxu1_vmem_counter.mlir` changes the matrix unit in the
pretrained 122/116 gate tile to MXU1. BF16 activation packing, the immutable
TorchAO FP8 weight, VPU exponent restoration, and all intermediate values stay
on Atlas. The 168-byte image SHA-256 is
`87788057c060dcd31b9fa0ad0940e715da760502e483d127c96fd3116da6a65c`.
MXU1 has a distinct BF16 arithmetic policy, so the
[model receipt](gemm32_runtime_pack_mxu1_model_receipt.json) uses an independent
MXU1 cap448 oracle rather than the MXU0 output in the frontend fixture. Two
pinned model runs matched the 1,024 packed activation bytes, all 2,048 BF16
output bytes, untouched inputs and guards, with zero DMA. Modeled busy cycles
were 101 for MXU1 and 197 for VPU over 1,099 total cycles.

Run `prepare_gemm32_runtime_pack.py --mxu1` with the same pinned gate32
fixture, receipt and matching `atlas-bin` as the MXU0 command above. Offline
preparation binds the source, image and model receipt hashes and emits a runner
only with `board_ready=true`.

The single SoC JTAG run reached ECALL. It matched all **512 BF16 output words**
and **256 packed activation words**, both guards, and the model's in-program
bracket of **1,091 cycles / 33 instructions**. The runner stopped Atlas,
restored and rechecked all **1,538 saved VMEM words**, resumed the host with
`HOST_RESUME_RC=0`, and printed `RUN_RESULT=PASS`. Task-local OpenOCD log
SHA-256: `81c698ca6bb5bf4d26a3e6ab963c031e2543b89ee0faee81121f3323f4b338bd`.
These are separate MXU0 and MXU1 gate tile runs; neither measures both units
running concurrently or a complete gate projection.

## Pretrained vision patch partial panel, 2026-11-10

`patch32_runtime_pack_vmem_counter.mlir` is a 168-byte, VMEM-only
BF16→VPU pack→MXU0→VPU scale image for the first 32 patches, first 32
pretrained Conv2d filters, and first 32 of 768 reduction elements. Its
TorchAO FP8 codes are 120/116 and its output restoration factor is `2^-18`.
The image SHA-256 is
`4da650d2bf134ec00e160c21755a9956c416228eb5fcbd7fa0657dee25207747`.
The [model receipt](patch32_runtime_pack_model_receipt.json) matched all
packed activation and BF16 partial output bytes, inputs and guards in two
pinned runs; it recorded zero DMA and 1,099 modeled cycles each.

`prepare_gemm32_runtime_pack.py --patch` admits only the pinned
`patch32_mxu0` fixture and exact source, image, and model receipt. Its
generated bounded runner passed once over SoC JTAG. It matched all **512
BF16 output words** and **256 packed activation words**, both guards, and
the model's **1,091 sampled cycles / 33 instructions**. It restored and
rechecked all **1,538 saved VMEM words**, resumed the host with
`HOST_RESUME_RC=0`, and printed `RUN_RESULT=PASS`. Task-local OpenOCD log
SHA-256: `fe50828eb28b9a7dd92b5e9696b53015f6ad382d7a101c030ff1000f31c76404`.

The fixture's image-strip-to-patch gather happened offline. This board run
does not execute that gather, the remaining 23 K panels, accumulation, or
post-reduction bias. Those operations need device-resident qualification
before this can be called a Conv2d layer.
