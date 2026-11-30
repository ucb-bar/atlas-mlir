# DMA ring check

The DMA writes launch n into command-ring slot n mod 8 without checking that the slot is free (`diplomatic/memory/DMA.scala:223-228`). Formal verification of the DMA found that when the dispatch pointer wraps back onto a slot whose store was sent but not yet acknowledged, the store queue reads that store's VMEM lines a second time (a 12-cycle counterexample). Reading the RTL, the next store can then send the duplicate instead of its own data, or hang; no simulation has reproduced that part. Limiting pending commands to 7 still fails formal, because an old store can stay live while later commands were already waited on. The rule that passed is an order rule.

## Rule

Launch n may issue only after launch n - 7 is known complete. A launch is known complete after a `DMA.WAIT` on its channel while it is the only launch on that channel not yet known complete. The 7 is the target's `dma_command_slots` in `runtime/selected-host-map.json` minus one, compiled into `kAtlasDMALaunchWindow` (`include/Atlas/AtlasTarget.h`).

- Code generation: `--insert-atlas-dma-waits` completes launch n - 7 immediately before it issues launch n.
- Verification: `--verify-atlas-timing` proves the rule on every CFG path ([CFG DMA timing proof](timing-dma-cfg.md)).
- Final images: `tools/check_dma_ring.py` checks it again from the instruction words alone, and deployment refuses any image it refuses. Deployment finds it with `atlas_mlir.toolchain.tool`, so an installed wheel uses its `atlas_mlir/share/tools` copy.

## Running the check

```bash
python3 tools/check_dma_ring.py PROGRAM_OR_ELF...
```

It reads raw little-endian words (`.bin`), one hex word per line (`.hex`), or a 64-bit ELF. In an ELF it checks every symbol named `atlas_image_<sha256>` (images linked by deployment) or `atlas_program` (hand-written baremetal tests); `--symbol REGEX` selects others, and `--json` prints one record per program. It prints `PASS`, `REFUSED` with the word index and reason, or `UNREADABLE`, and exits 0 when every program passes, 1 when any is refused, and 2 when an input cannot be read.

The check decodes only the words control can reach, with the selected RTL BitPats in `docs/selected-variant-inventory.json`. It follows both directions of every branch except one that compares a register with itself, with one delay slot after each branch and JAL, and refuses a JALR because its target is unknown. Each program starts with every earlier launch complete and must end, at ECALL, EBREAK, or its last word, with every launch known complete. That makes programs the host runs one after another, such as the regions of one application, safe at their boundaries. It does not model a host that stops Atlas while a transfer is in flight.
