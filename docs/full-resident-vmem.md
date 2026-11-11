# Conservative full-VMEM resident address contract

`atlas.resident_full_vmem` is an opt-in unit attribute on a virtual function
that also has `atlas.resident_vmem`. It retains the resident no-DRAM/no-DMA
boundary and selects this 1 MiB bringup layout:

| Purpose | Byte range |
| --- | --- |
| Compiler PACK and relayout scratch | `0x00000..0x00800` |
| Reserved prefix through external minimum | `0x00800..0x01000` |
| Pinned external input and output slots | `0x01000..0xF9000` |
| Compiler private spill frame | `0xF9000..0x100000` |

The selected RTL exposes more VMEM, but this mode deliberately admits only
the conservative 1 MiB used by the Sophia Lake bringup plan. External slots
remain 1 KiB aligned (BF16 tiles use 2 KiB). Distinct pinned slots cannot
overlap. The verifier rejects an external slot in either scratch region, a
private slot outside the tail, an address beyond 1 MiB, and the mode marker
without resident VMEM. The generated buffer contract rechecks the same spans
against physical loads and stores. Ordinary virtual/DMA programs and existing
bank-2 resident programs retain their prior resource placement.

The model-only [full resident gate proof](../examples/handoff/full_resident_gate/README.md)
in Merlin's
`examples/atlas/whole-model/fixtures/gate_full_phase_p0g0_n64` executes a
compiled N64 subgroup while staging the entire distinct N896
weight bank and preserving the complete M64×N2048 output region. It is a
storage and one-subgroup correctness proof, not a compiled full N2048 gate or
a physical-board result. Its image is below Merlin's practical 64 KiB
bringup program cap.
