# Atlas MLIR

Atlas MLIR is an out-of-tree MLIR dialect and compiler for the Atlas NPU. It is
written by hand as a reference to compare against Merlin-generated target
dialects, and it targets one pinned RTL revision: `ucb-bar/atlas-npu`
`0079c0541111197741a231c002e3843fa6f545b2`.

It has two Atlas levels:

- **Virtual SSA**: BF16/FP8 tile values, state tokens, control flow, atomic DMA,
  and MXU handles before physical placement.
- **Machine IR**: one typed operation per Atlas instruction with its encoded
  fields. All 99 decoder modes of the RTL can be written and encoded.

From machine IR, `atlas-emit` writes the 32-bit instruction words directly, or
the program can go through LLVM (`mlir-translate`, `llc`) as one inline-assembly
block in a RISC-V object. A RISC-V CPU cannot run those words; a host loads them
into Atlas and starts it ([host launch](docs/host-launch.md)).

The repository also ships the `atlas-mlir` Python package (modules `atlas_mlir`
and `atlas_mlir_native`), which implements the Merlin OOT compiler interface,
and a small C runtime for the host side.

`pyproject.toml` pins Merlin and model2MLIR in the `oot` extra.
## Deploy and run an authored export

Use the [atlascc CLI](https://github.com/ucb-bar/atlascc) with the configured
compiler environment and an authenticated export:

```sh
atlascc deploy EXPORT -o OUT
atlascc deploy EXPORT -o OUT --jtag
atlascc run OUT
atlascc run OUT --simulate
```

`OUT` must be fresh. Deploy uses the authored Merlin OOT compiler and requires
bound EXACT against an independent nonzero reference and an executed
output-changing mutation before linking and packaging. DDR is the default for
FireSim and boards with an SPI DDR loader. `--jtag` places the application in
scratchpad for Puffin over JTAG and refuses an overflow. `--simulate` runs the
packaged positive and negative in Spike. See the [deployment guide](docs/deployment.md)
for compiler prerequisites and limits.

EXACT and every staged step execute device launches in penguin-perfmodel at `PENGUIN_PIN`, built with `cargo build --release --features rtl-numerics`. Set `ATLAS_PENGUIN_ROOT` to that clean checkout. The [exactness checker README](python/atlas_mlir/exactness/README.md) lists the other settings.

For a JTAG bench handoff, run both packaged file-only checks:

```sh
python3 OUT/kit/bench/run_kit.py OUT/kit --dry-run
python3 OUT/kit/bench/check_rung.py kit --bundle OUT/kit --dry-run
```

Packaging and dry checks grant no hardware authorization or silicon evidence.
`atlascc run OUT` performs a fresh preflight and one live rung on the chip.
The bench ladder below uses the packaged wrapper and operator procedure at
`OUT/kit/README.md`. See the [deployment contract](docs/deployment.md). Every step below needs the bench
owner's explicit word for that step, fresh reviewer GO, exclusive ownership, a
fresh UTC stamp, and a fresh authenticated preflight. Preserve supply settings.
Run the ladder in this order:

1. K32 positive. Then stop for a decision.
2. K32 negative.
3. K64 positive.
4. K64 negative.

Stop at the first unexpected result, including a preflight refusal or a
non-empty process check. Do not retry. Preserve all output and receipts.
Before step 1, a dry connect (OpenOCD with the kit's `bench/atlas-soc.cfg`,
`halt`, `reg pc`, and `shutdown`, no load or resume) must halt the hart and
print a PC. One known recovery is allowed, with the bench owner's word: if it
prints `unable to halt hart 0`, unplug the USB cable, power-cycle the board,
replug the USB cable, and rerun the dry connect. Continue only if it then halts
and prints a PC.

Before any hardware step, stage each selected bundle and verify its inventory:

```sh
(cd OUT/kit && sha256sum -c SHA256SUMS)
```

Before each step, run the process check as its own command. It must print only
`pgrep rc=1`; any match means stop and establish ownership:

```sh
pgrep -fa '[r]un_full|[c]hain22|[o]penocd'; echo "pgrep rc=$?"
```

The packaged runner's preflight refuses when any other live command line
contains `openocd`, including a shell that wrote the path in the same command.
Write the exports for one new-kit step into an env file, as a separate command,
in a directory whose path does not contain that word, with a fresh stamp for
every step:

```sh
cd "$BENCH"
cat > env.sh <<EOF_ENV
export NOV_OPENOCD=/path/to/approved/openocd
export BUNDLE=$BENCH/k32
export RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
EOF_ENV
```

Then, from `$BENCH`, preflight, run the process check alone, launch, and
check, each as its own command:

```sh
. ./env.sh; (cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS) \
  && python3 "$BUNDLE/bench/run_kit.py" "$BUNDLE" --dry-run \
  && python3 "$BUNDLE/bench/check_rung.py" kit --bundle "$BUNDLE" --dry-run
pgrep -fa '[r]un_full|[c]hain22|[o]penocd'; echo "pgrep rc=$?"
. ./env.sh; sh "$BUNDLE/run.sh" "$BUNDLE" "$RUN_STAMP"; echo "wrapper rc=$?"
. ./env.sh; python3 "$BUNDLE/bench/check_rung.py" kit \
  "$BUNDLE/runs/kit-$RUN_STAMP-terminal.txt" --bundle "$BUNDLE" \
  --logs "$BUNDLE/runs/kit-$RUN_STAMP" --run-stamp "$RUN_STAMP" \
  --openocd-path "$NOV_OPENOCD"; echo "checker rc=$?"
```

The runner captures directly to fresh paths; do not use `tee`, and do not run
`tail -f` or `less` on an OpenOCD log during a step. Run the checker on the same
host with the same absolute `$BUNDLE`: it compares the recorded commands
exactly. The wrapper stops a runner that outlives its own bounded waits and
records `KIT TRANSPORT_ERROR` with rc 2. A positive requires
wrapper rc 0 and checker rc 0. For a negative step, add `--elf negative/chip.elf`
to the run_kit.py preflight, `--negative` to both checker commands, and
`negative` after the stamp in the `run.sh` command. It requires wrapper rc 1
with a `KIT FAIL UART hash mismatch` line naming each changed output, checker
rc 0, completed status zero, and every output byte matching its bound changed
prediction. A timeout, transport failure, missing completion, or incomplete
capture never qualifies. Deployment failures also stop: preserve
`deploy-status.json` and logs, diagnose the failing stage, and use a fresh
output directory for a corrected deployment. Never edit reference bytes or
receipts.
