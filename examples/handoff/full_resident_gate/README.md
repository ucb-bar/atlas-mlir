# Full-resident gate address proof

The companion Merlin fixture at
`examples/atlas/whole-model/fixtures/gate_full_phase_p0g0_n64` is a
source-derived, compiler-generated M50×N64×K720 gate subgroup. Its virtual
function opts into `atlas.resident_vmem` and `atlas.resident_full_vmem`, then
passes the registered optimized `--atlas-compile` pipeline. Atlas-MLIR
revision `13d1cd4cad4fd94ae0f511a96503465d99d017cb` produced a
5,764-byte zero-DMA image, SHA-256
`2f78f98f70817bf064177540d625cb60b47fc02e126f5719e4d3bcd975231c29`.

The pinned model proof stages every distinct FP8 weight in the phase-0 N896
bank and initializes all M64×N2048 output storage before running the N64
subgroup. Two runs exactly match four independent MXU0 target oracles and
all VMEM bytes outside the 2 KiB private PACK scratch. No private spills or
DMA occur. Both runs take 11,416 cycles and 1,440 instructions.

`test/test_resident_vmem_boundary.py` checks mode admission, no-DMA lowering,
PACK compilation, slot aliases, the reserved prefix, the private spill tail,
the 1 MiB boundary, and the ordinary-mode refusal of out-of-frame addresses.
The full contract is described in [full-resident-vmem.md](../../../docs/full-resident-vmem.md).

The companion Merlin task also has the completed three-phase result in
`examples/atlas/whole-model/fixtures/gate_full_three_phase_compiler`.
Thirty-two source-derived N64 images cover N896/N896/N256, with the largest
image 5,772 bytes. Two complete pinned-model runs matched all M50×N2048
target outputs and all external VMEM bytes after every launch. Compute-only
total is 365,312 cycles and 46,068 instructions, yielding 201.82 valid
MACs/cycle. The immutable weight uploads total 1,507,328 bytes; upload time
was not measured. No physical board ran.

The first multi-launch receipt rehydrates VMEM between fresh model cores and
is a per-image state-transfer proof. A distinct same-Core receipt now runs all
32 images on one core per run, with halted IMEM reloads and **no VMEM
rehydration**. Only immutable prequantized weights are written at phase
changes. Two same-Core runs matched all outputs and VMEM guards after every
launch, with the same compute totals. This is the model-only evidence for
resident phase continuity.
