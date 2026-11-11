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
VMEM window plus guards against the 1.5 MiB capacity. It emits an OpenOCD
runner only if the receipt says `ready_for_board=true`, both scale codes are
127, and it names an accepted independent Atlas arithmetic oracle. The runner
saves and later verifies restoration of all 1,026 words spanning both guards
and the fixture window. It readbacks all staged operands and image words,
checks every BF16 output word and both guards, uses bounded status polling,
stops Atlas on failure, and resumes the host.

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
not been qualified. The receipt records all three refusal reasons. After a
pinned Atlas RTL or cycle-model oracle establishes the exact output and a
matching scale-aware program is verified, create a new board-ready receipt and
program; do not relabel this unity-scale image as matching the panel.

When a panel becomes board-ready, copy only the generated runner to the
laptop's `atlas-jtag` directory and invoke it with the known
`sophialake-soc-jtag.cfg`. Check the `RUN_RESULT` line and the restoration and
host-resume lines. One case runs at a time; neither this preparer nor the
synthetic rehearsal opens USB or JTAG.
