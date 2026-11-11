# Atlas board cycle and instruction counter qualification

On 2026-11-10, Sophia Lake SoC USB JTAG ran four bounded, on-chip Atlas images
through the existing OpenOCD 0.12.0 harness. No image used DMA, DRAM, or flash.
Each run stopped Atlas, checked the RISC-V host identity, wrote and read back
the image, required ECALL status, stopped Atlas, and resumed the host. The three
tensor cases also checked all 256 output words and adjacent guards and restored
all 258 saved VMEM words before reporting `RUN_RESULT=PASS`.

| Case | Image bytes | In-program cycle delta | In-program retired-instruction delta | Output |
| --- | ---: | ---: | ---: | --- |
| Counter qualification, scalar 7+5 | 48 | 5 | 3 | DBG0/DBG1 samples; no VMEM |
| VPU BF16 1+2 | 80 | 461 | 11 | 256 packed words of BF16 3.0 |
| MXU0 FP8 ones × ones | 96 | 625 | 15 | 256 packed words of BF16 32.0 |
| MXU1 FP8 ones × ones | 96 | 625 | 15 | 256 packed words of BF16 32.0 |

The sampled interval begins at the first internal `CSR_CYCLE_COUNTER` read and
ends at the second. `CSR_INST_COUNTER` reads bracket the original body; DBG0
and DBG1 publish modulo-2³² differences after the second read. These images
are short enough to avoid counter-wrap ambiguity. The body includes explicit
delay instructions from the already qualified on-chip tests; these numbers are
not isolated MXU/VPU service times or direct unit-utilization counters.

The host-visible final instruction counter reads 9 for the 12-word scalar image
and 17 for the 20-word VPU and 24-word MXU images. This is two below each
image's non-ECALL word count. The two final DBG CSR writes took effect but did
not appear in that final counter. Therefore profiling uses the *in-program*
instruction delta for its defined body rather than assuming all words before
ECALL appear in the post-halt counter.

Reproduction:

1. Verify and emit `counter_snapshot.mlir` with `atlas-opt
   --verify-atlas-machine-stream` and `atlas-emit --allow-untimed`.
2. Run `instrument_onchip_counters.py --atlas-bin <matching build>/bin --out
   <fresh task .tmp directory>`. It verifies and emits the three no-DMA images
   and bounded OpenOCD scripts. The generated images were 80/96/96 bytes,
   well below the conservative 64 KiB admission limit.
3. Copy one script at a time to the laptop's existing `atlas-jtag` directory
   and run it with `sophialake-soc-jtag.cfg`. Check `RUN_RESULT`, the sampled
   deltas, guard checks, `VMEM_RESTORED`, and `HOST_RESUME_RC` in the output.

The task-local raw logs have SHA-256 digests, in case they are retained:

| Log | SHA-256 |
| --- | --- |
| `counter-snapshot-board-qualified.log` | `64229a9da0872a13ad00b2525fc85e0d978315fae18e763ed16ad2ce1f4740b4` |
| `vpu-counter-board.log` | `da4fe2c0c6d0b12d53ffad5c6268f04ca4e37faad8bf381297e1181173acfc70` |
| `mxu0-counter-board.log` | `eac6c44a9a6cbfe9ff8330a894412f9189a880dc7077b71b544fa96d53d53ace` |
| `mxu1-counter-board.log` | `27e1080857d88c918059d29275014de3a1e865622bc5d4c58efeb4a98afaa388` |

The modeled MXU0, MXU1, and VPU busy-cycle counters remain the separate source
for per-unit utilization. The board's CSR file has no per-unit busy counters.
