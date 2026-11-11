# Sophia Lake SoC JTAG through the laptop

The SoC USB Debug cable currently enumerates on the Windows laptop as a
`0403:6010` FT2232H (`Dual RS232-HS`). `usbipd-win` 5.3.0 is installed, bus ID
`1-6` is bound, and the device is attached to Ubuntu WSL2. OpenOCD 0.12.0 is
installed in WSL. Attaching through USB/IP makes the device unavailable to
Windows COM applications until it is detached.

The one-time Windows bind was performed with elevation. To reattach after a
replug, run in Windows PowerShell:

```powershell
usbipd list
usbipd attach --wsl --busid 1-6
```

Check the bus ID again after a replug; it may change. In WSL, confirm that
exactly the intended FTDI appears before invoking OpenOCD. The JTAG interface
needs root access to `/dev/bus/usb` in the current WSL setup.

The working config is kept in this directory and was copied once to
`/home/coppa/atlas-jtag/sophialake-soc-jtag.cfg` in laptop WSL. After editing
the config, update that copy from garden:

```sh
scp examples/handoff/board_suite/sophialake-soc-jtag.cfg \
  laptop:atlas-jtag/sophialake-soc-jtag.cfg
```

From garden, while the board remains forwarded to WSL, scan the target:

```sh
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -c "gdb_port disabled; tcl_port disabled; telnet_port disabled; init; shutdown"'
```

For an interactive debug server, run the same command without the final `-c`
argument. OpenOCD listens on port 3333 in WSL; GDB can connect from WSL.
Stop OpenOCD cleanly when finished. The config itself does not halt, reset,
load or flash the SoC.

On 2026-11-10 the scan found TAP ID `0x00000001`, one RV64 hart with
`misa=0x800000000034112d` and vector length 32 bytes. A bounded check halted
the hart, read PC `0x10038`, Atlas status register `0x00040008 = 1` and exec
control register `0x00040018 = 0`, and resumed successfully. No image was
loaded, memory written or reset requested. These values establish a working
JTAG and Atlas MMIO path, but do not establish a safe host load/reset sequence
or working DRAM. Start software tests with the ECALL image and a bounded poll;
keep initial program size below 64 KiB per the bringup notes.

The `0x0A00` FTDI initial value from the supplied `radiance.cfg` is required
on this setup. Replacing it with the shared FT-LINK default `0x0B00` made the
scan read all zeroes at both 2 MHz and 100 kHz. The source pin comments and
the shared FT-LINK signal names disagree about reset labels, so do not infer
which physical reset line this value drives from the names alone.

## One-word ECALL result

The first Atlas-MLIR board image ran successfully on 2026-11-10. The exact
[OpenOCD run script](run-ecall.openocd.tcl) checks the vector host's MISA,
halts the host, stops Atlas, clears DBG0/DBG1, accepts the initial halted
state or a retained ECALL reason from a prior run, writes the one-word ECALL image
`0x00000073` to IMEM word 0, reads it back, starts Atlas, and polls at most ten
times. It accepts only status `0x00000005` (halted by ECALL), checks that exec
control returned to zero, explicitly stops Atlas, and resumes the host. The
observed result was `RUN_RESULT=PASS` on both the first and immediate repeat
run; the repeat started from status `0x00000005` left by the first ECALL. No
VMEM, DRAM, flash, or reset signal was used. The script's software stop and
overwrite restore every state item used by this one-word test; they are not a
full SoC or VMEM reset.

From garden, update the laptop's copy and run this test as follows. Check the
`RUN_RESULT` line: OpenOCD's `shutdown` can return process status zero even
when the script prints a test failure.

```sh
scp examples/handoff/board_suite/run-ecall.openocd.tcl \
  laptop:atlas-jtag/run-ecall.openocd.tcl
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/run-ecall.openocd.tcl'
```

The same preparation sequence passed the two-word ADDI+ECALL image: IMEM
readback matched `0x00100093, 0x00000073`, one non-trap instruction retired,
and status became `0x5`. A five-word Atlas-MLIR scalar program then computed
`7+5` and wrote `12` to DBG1 before ECALL. Four non-trap instructions retired.
Both runs stopped Atlas and resumed the host; neither used VMEM or DRAM.

A separate seven-word Atlas-MLIR program stored `0x123` to VMEM byte address
zero, loaded it, wrote it to DBG1, and ECALLed. The host saw both DBG1 and
VMEM word 0 equal `0x123`; the other words in the 32-byte line were unchanged.
The [run script](run-scalar-vmem.openocd.tcl) restored the saved line and
resumed the host. A separate reversible JTAG write/read/restore of VMEM word
0 also passed. These results establish direct VMEM access without DRAM; they
do not establish the external DMA path used by the existing VPU/MXU images.

An on-chip VPU test then used `VLI.ALL` to broadcast BF16 `1.0` and `2.0`,
added the two register pairs, and stored one 1 KiB output half to VMEM. The
[bounded run script](run-vpu-add-onchip.openocd.tcl) checked all 256 output
words were packed BF16 `3.0` (`0x40404040`), verified the adjacent guard
words, restored all 258 saved VMEM words, and resumed the host. This case uses
no DMA or DRAM. It does not measure VPU utilization or pipeline overlap.

Two further on-chip tests filled MXU weight and activation registers with FP8
`1.0` bytes using `VLI.ALL 0x3838`, multiplied 32×32 tiles, and checked one
1 KiB BF16 output half. [MXU0](run-mxu0-onchip.openocd.tcl) and
[MXU1](run-mxu1-onchip.openocd.tcl) each produced `0x42004200` (two BF16
`32.0` values) in every one of 256 output words. Both scripts checked the
adjacent guards, restored all saved VMEM words, and resumed the host. These
are functional checks of each matrix unit, not utilization measurements.

The three later run scripts are also copied into laptop WSL's
`/home/coppa/atlas-jtag/` under their repository filenames. To repeat one,
use the same OpenOCD command as above and replace the final `-f` path with
`run-addi-ecall.openocd.tcl`, `run-scalar-add-dbg1.openocd.tcl`, or
`run-scalar-vmem.openocd.tcl`. Refresh the WSL copy with `scp` after editing a
script, and require `RUN_RESULT=PASS` in the output.
