# Guarded attention32 SoC run candidate

This directory is an **offline prepared candidate**. No JTAG or board run has
been performed for it. The image is the 444-byte guarded version of the
hand-scheduled 32×32 QK → VPU softmax → E8M0-117 FP8 probability pack → MXU1
PV program. It performs no DMA and has no host numerical step between QK and
PV. The pretrained Q/K/V bytes are prepacked *contraction test inputs*; a
connected model must pack these from device-resident projection outputs or
reuse resident FP8.

The exact model image SHA-256 is
`a4770fe98832306edc05e0796860c74687cfb85001eef0777e13db10764c9037`.
The pinned model revision is `74982e7c68bd28ba6505b4df37290f198102ccce`.
`model-expected-vmem.bin` freezes all 7,176 bytes of model-visible VMEM,
including every input, BF16 output, packed probability tile, relaid tile,
and the model's two guard words. The board runner uses the snapshot's payload
and preserves the board's own guard values. The snapshot SHA-256 is
`756dd68f0d1dfa4ae084c950c826d40f1394bafe4522a7b13df7ce8504469b5a`.

| SoC address | Bytes | Content |
| --- | ---: | --- |
| `0x20000ffc` | 4 | before guard |
| `0x20001000` | 1,024 | Q, row-major FP8 |
| `0x20001400` | 1,024 | K weight, output-major FP8 |
| `0x20001800` | 1,024 | V weight, output-major FP8 |
| `0x20001c00` | 2,048 | BF16 PV output halves |
| `0x20002400` | 1,024 | VPU packed FP8 P halves |
| `0x20002800` | 1,024 | relaid FP8 P for MXU1 |
| `0x20002c00` | 4 | after guard |

The full 7,168-byte tile and both guard words are below the 1 MiB VMEM
limit. The image is below 64 KiB. Input K and V arrays in the source fixture
are conventional K×N; preparation transposes them into the Atlas weight
buffer's N×K physical layout. Q/K E8M0 codes are 121/121; the VPU packs P at
117 and V uses 121, so QK and PV output exponents are -12 and -16.

## Offline preparation

From a managed Atlas task that also contains the captured model2mlir fixture:

```sh
python examples/handoff/attention32_board/prepare_attention32.py \
  --fixture ../model2mlir/workloads/smolvla/fixtures/attention32_mxu0_domain/panel.npz \
  --fixture-receipt ../model2mlir/workloads/smolvla/fixtures/attention32_mxu0_domain/receipt.json \
  --atlas-bin /path/to/pinned/atlas-build/bin \
  --out ../.tmp/fresh-attention32-preparation
```

Preparation verifies the source fixture, exact pinned model snapshot and
receipt, tool binary hashes, selected RTL revision, emitted image, no-DMA
instruction inventory, full output and intermediate hashes, and memory
bounds. It creates `preparation.json`, `program.bin`, initial and expected
payload images, and a generated OpenOCD Tcl runner. It never opens USB or JTAG.

The generated Tcl runner saves all 1,794 VMEM words and 111 IMEM words before
writing. It stages and reads back only the 1,792 payload words; both guard
words must match the board values saved before the run. It checks the image
by readback, polls a maximum of 50 Atlas status reads, records device cycle
and instruction counters, compares all 1,792 payload words against the
**exact pinned model snapshot**, and checks both original board guards.
It then stops Atlas and restores the full VMEM and IMEM windows with readback.
On an output mismatch or
completion timeout it still stops and restores. If Atlas cannot be stopped
or restoration fails, it leaves the host halted for recovery and reports
`RUN_RESULT=FAIL`. The operator must require `RUN_RESULT=PASS`; OpenOCD's exit
code alone is insufficient.

The generated Tcl can be exercised without hardware:

```sh
tclsh examples/handoff/attention32_board/test_runner_offline.tcl \
  ../.tmp/fresh-attention32-preparation/run-attention32.openocd.tcl pass
tclsh examples/handoff/attention32_board/test_runner_offline.tcl \
  ../.tmp/fresh-attention32-preparation/run-attention32.openocd.tcl corrupt
tclsh examples/handoff/attention32_board/test_runner_offline.tcl \
  ../.tmp/fresh-attention32-preparation/run-attention32.openocd.tcl timeout
```

These scenarios check complete VMEM/IMEM restoration after success, an exact
output mismatch, and a bounded completion timeout. The model receipt reports
3,510 modeled cycles, 1,032 instruction ticks and zero DMA activity; these
are **not** board measurements.

## Operator review before later SoC JTAG use

Review the generated script and confirm the SoC port, expected host MISA,
VMEM map and idle Atlas status against the existing
`board_suite/sophialake-soc-jtag.cfg` setup. The script contains `init` and
`halt` but no reset pulse or flash command. Its write range is limited to
the shown VMEM window, 111 IMEM words, and Atlas launch/debug registers.
The board test is deferred until the operator chooses to run it.

Spike cannot execute this Atlas image: it contains custom MXU/VPU and VMEM
instructions and depends on Sophia Lake SoC MMIO. The pinned `npu_model` and
offline Tcl memory-stub tests provide the available pre-board execution
checks. The 32-key unmasked tile is a partial contraction; it is not the
pretrained model's full 64-wide, 163-key masked attention output.
