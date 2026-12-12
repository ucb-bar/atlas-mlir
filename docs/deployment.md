# Deploy and run an authored export

The [atlascc CLI](https://github.com/ucb-bar/atlascc) drives the compiler and runs packaged deployments.

```sh
atlascc deploy EXPORT -o OUT
atlascc deploy EXPORT -o OUT --jtag
atlascc run OUT
atlascc run OUT --simulate
```

The default placement is DDR for FireSim and for boards with an SPI DDR loader.
`--jtag` places the application in scratchpad for a JTAG load and refuses a
scratchpad overflow. `atlascc run OUT` requires a supported board transport;
live SPI DDR runs currently refuse. Omit `-o` to use `EXPORT-deployment`.
`--simulate` runs the packaged positive and negative in Spike. Single-ELF
simulation uses the packaged inputs.

Use the refactor Merlin and model2MLIR source environment with xDSL 0.75,
Torch 2.10, and `ml-dtypes`. Set `MERLIN_OOT_DESIGN` to Merlin's
`examples/designs/atlas/spec` and `ATLAS_OOT_BIN_DIR` to the Atlas native
build's `bin` directory. The authored K32 and K64 path binds the device tile
images and uses the original authenticated archive for the independent
reference.

## Host ELF checks

The final ELF check refuses any `fence.i`, any `vfmv.f.s`, and any FP-register
write followed by an FP load to the same register, naming the address: the
chip's Shuttle core keeps ucb-bar/shuttle issues 19 and 20 and the bug PR 22
fixes. It decodes the executable section bytes with the core's 16- and 32-bit
instruction lengths, so `.word` and `.insn` encodings, and instructions that
straddle data directives, are checked too. The Shuttle decoder follows immediate
targets within executable sections. The scalar gate sweeps each executable section
linearly from its start and verifies its file-backed load placement. It refuses vector
instructions. `csrrs` with `x0` only reads. `csrrc` and `csrrci` only clear bits, and
write and set immediates cannot set VS in bits 10:9. The gate allows a register
write to `mstatus` only as the fourth instruction of the generated startup's
fixed 24-byte status sequence. All 24 bytes must match at the ELF entry. It
refuses other register writes to `mstatus`, `sstatus` and `vsstatus`, and any
`csrrw`, `csrrs` with a nonzero register source, or `csrrwi` or `csrrsi` with a
nonzero immediate on `mie`. Startup clears `mie`, enables FS for the hard-float
ABI, and clears VS after the FS write.

The loader starts the hart in M-mode at the ELF entry, and every later control
transfer, including trap entry and return, lands on an instruction boundary of
the linear decode of an executable section. Executable sections hold only
instructions, and nothing outside the ELF's own code (a debugger or another
image) changes `mstatus` or `mie`.

`deploy(..., allow_host_vector=True)` warns once about the lowest-address vector
instruction, or the lowest-address refused CSR write. Every opted-in receipt records
`host vector unchecked against Saturn errata`. Other deployment checks still apply.

Every fetched instruction, including fallthrough across a section end, must come
from the unchanged bytes of a checked executable section. On the target, only
`mie` controls maskable interrupt enables (no writable delegated aliases); initial
entry and each recovery sequence must run without traps or non-maskable interrupts.

## JTAG package validation

```sh
python OUT/kit/bench/run_kit.py OUT/kit --dry-run
python OUT/kit/bench/check_rung.py kit --bundle OUT/kit --dry-run
```

atlascc supplies the complete runner mapping for JTAG deployment; the compiler refuses JTAG packaging without it. Staged JTAG packages also require
`composed_tcl.py` for the bench transport. Both checks must pass. A dry pass provides no execution evidence or transport permission.

## Board DDR package layout

Without `--jtag`, `atlascc deploy EXPORT -o OUT` always places the application in the board's DDR as one ELF for the board loader; there is no automatic choice between the on-chip window and DDR. Every DDR fact comes from the declared SoC (`atlas_mlir_native/penguin_sophialake.json`, region `ddr`: 1 GiB at 0x80000000 on SophiaLake). The authored compiler publishes an `oot_fixed_window`, performs a sizing link, and validates the final host end against that fixed window. `AuthoredStages.measure` returns no second-build arguments. The host begins at the DDR base, which is also the ELF entry. The stack is the declaration's `host_stack` (8,192 bytes); the link refuses a generated stack bound above it. The writable window load holds the bound inputs, outputs, and scratch. The parameters end the window data in their own read-only load (section `.atlas_parameters`, named by the Atlas provider), followed by the instruction images, which the host copies to IMEM. Every ELF load lies in DDR. The program's DMA fills VMEM, including the compact BF16 channel inputs that authored contractions expand and keep across row-tile launches. A bench-staged plan keeps every tensor on the bench host, so a board deployment refuses it. Reference, objects, bind, the EXACT gate with its executed mutation, link, and packaging are the same stages as above. The package has the ELF, its negative, the expected output bytes, and `bench/soc.json`, the declaration it was placed against, and no bench runner. `atlascc run OUT --simulate` runs it on the simulated board, and `atlascc run OUT` refuses until the board's SPI loader exists. A board program ends the way the declared board host learns that it ended (`board_program` in the declaration): both known DDR hosts, the FireSim tethered image and SophiaLake's UART-TSI host, start the chip over TSI and end the run on a `tohost` write, so the image is built with `PENGUIN26_EXIT_TOHOST=ON` and has `tohost` and `fromhost`; `--jtag` images keep it off. Puffin's host is unconfirmed. A 0 exit code means only that `main` returned 0; the pass rule stays the `ATLAS STATUS`, `HASH`, and `COMPLETE` records. The image's clock comes from the board it runs on: the declaration's `carriers` list gives each board its placement (`onchip` or `ddr`) and the chip clock it supplies. `--jtag` picks the placement, which picks the carriers, and deploy takes every carrier of that placement (`albatross` at 100 MHz with `--jtag`; `firesim-tethered` and `puffin` at 500 MHz without it). A second carrier of one placement with another clock needs a carrier-named target, which is not built yet. Deploy refuses when no carrier has the placement, when one declares no clock, or when they disagree; there is no clock flag. The clock sets `SYS_CLK_FREQ`, `MTIME_FREQ`, and the UART divisor (clock / baud - 1: 867 at 100 MHz, 4339 at 500 MHz), is compiled into the published deployment, and the package names its carriers in `bench_facts`. The board budget is 12,000,000,000 chip cycles, recorded as `platform_assumptions.timeout_cycles` and as `timeout_seconds` at the carrier clock (120 s at 100 MHz, 24 s at 500 MHz). The serial-TL link clock belongs to each FPGA bitstream, not to a carrier, so no package byte depends on it.

A board deployment keeps immutable device operands resident. The authored layout records the fixed device window and resident arena, and the sizing link checks the host exclusion before the final link. Each device region that reads a resident operand must pass the provider's source replay (`checked_resident_deployment`) before the deployment is published. The arena is one read-only load (section `.atlas_resident`) after the window, and the link checks every resident entry in it against the packed asset the compiler published; the memory plan and loader manifest list it as `resident`. A parameter with any host reader keeps its host copy in the window's parameters. Residency is an optimization: a model it cannot apply to (one with persistent state inputs, no external parameters, no device operand with a resident layout, or a device region that reads a parameter through an operation with no resident layout) deploys on the board exactly as without residency, and its compiled manifest records why as `application_residency_declined`. So does a model whose resident arena does not fit the DDR after the host or leaves no staging window. Only these kinds decline. Any other failure on the resident path still refuses the deploy: inconsistent resident layouts for one parameter, a packed layout whose size differs from its allocation, a changed parameter payload, a region that does not consume its resident bindings, a failed source replay, a staging window too small for a region, and a link refusal of the resident runtime (the stack bound, a changed resident byte, or a writable arena). A resident region's image is bound to its resident addresses at run time from a read-only template, so the link check exempts it from the linked image symbols; the functional model in the EXACT check and the simulated board refuse any launched image whose bytes differ from the published program, and the core errata scan covers all host code, including each region's image bind. `--jtag` deployments never select residency.

The board kit also contains `memory-plan.json` and `loader-manifest.json`, both covered by `SHA256SUMS`, and both naming the SoC declaration by identity and SHA-256. The memory plan records the measured host exclusion, device window, linker sections, allocations, host symbols, and instruction image addresses. The loader manifest describes every PT_LOAD and the resident weight range as offsets into the same `chip.elf`, with SHA-256 hashes for chunks of at most 1 MiB and separate zero-fill tails. Weights are never duplicated in a second load image. Loading over SPI on Puffin is assumed. `atlascc run` loads from these files; they do not establish loader or board execution. Resume identity is each chunk's destination, length, and hash on one board session, so chunks shared by another ELF, such as its weights, are not loaded again; any write over a chunk's range forgets it. Every chunk must be verified at its destination and all zero-fill tails cleared before entering the ELF. The negative ELF remains a qualification artifact and is not selected by this loader manifest.

The F2 packaging scripts build the PMU payload for the TL200 FireSim image
agfi-00698ddb0f8dd80db in the deployment directory. The harness prints the ordered snapshot after STATUS
and before HASH. The F2 runner checks these records.
Simulation uses the ELF pair under simulation/ with counters disabled.

## Existing staged packages

A staged application (`mode: bench_staged`) is an ordered schedule of step packages, with the bench host holding every tensor. Each step package gets measured objects, and its sizing link must place them, its stack, and its heap inside its own host window; a step that does not fit is blocked, named in `deploy-status.json`, and the deployment's status is `PACKAGED_BLOCKED` instead of `PACKAGED`. The composed plan binds application inputs from the capture, step inputs, weights, and outputs as byte ranges of whole values, and references the application outputs with the independent source reference; every output reference must be nonzero. Before any link, the composed plan runs in simulation, each step as its generated application with every launch in the pinned functional model, and so does its declared negative, one byte change of the first application input that must fail at a referenced output. Bind chooses it with the independent reference: the first, middle, and last nonzero elements, each with bit 6 and then bit 7 of its most significant byte flipped, are evaluated in that order on the source inputs, and the first whose reference changes an application output is executed; `bundle/manifest.json` (`staged.negative`) records it and every candidate tried, and bind refuses if none changes an output (a trained model can absorb a single saturated pixel). Its receipt is `OUT/composed-check.json`. Each step is then linked with zero bytes in its input ranges (the runner writes inputs and weights before every start), and the package holds the step ELFs, values, ranges, references, negative, receipt, and runner. Simulation needs Spike, `dtc`, the pinned model, and `COMPOSED_MODEL_PYTHON`; each step runs with the checker's `penguin_runtime.py` in `python/atlas_mlir/exactness`.

`atlascc run OUT --simulate` reruns the package with each linked ELF unchanged in Spike and the simulated Atlas devices, then its negative. A `PACKAGED_BLOCKED` package simulates each blocked step as its application, and `atlascc run OUT` refuses it. Intermediate step boundaries are not referenced: only application outputs are compared. Staged packages carry simulation evidence only; no staged deployment is qualified on silicon.

On refusal or failed checking, preserve the status, receipts, and complete logs.
Stop, diagnose the reported stage, and use a fresh output for a corrected deploy.
Never edit a receipt or substitute reference bytes to obtain a pass. Clock
metadata is the declared carrier clock (100 MHz and UART divisor 867 for
`--jtag` kits), from the 115200 baud the SoC description declares for UART0; it
is not a measurement of the board clock.

Inherited Atlas priority grouping and selected fusion lists remain temporary.
Their replacement is declared implementation families with Merlin selecting the
cover. No model-specific policy or schedule is added by deployment packaging.
