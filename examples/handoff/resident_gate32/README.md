# Source-derived gate32 through the resident VMEM compiler

`source-virtual.mlir` is a frozen Merlin-emitted, pretrained SmolVLA gate
tile: BF16 activation and FP8 weight inputs, device BF16→FP8 pack, MXU0
matmul, VPU BF16 scale, and BF16 output. It enters the registered 19-pass
`atlas-opt --atlas-compile` virtual pipeline with `atlas.resident_vmem`.
There are no DRAM addresses or virtual DMA operations in the source. The
compiled 164-byte image uses VLOAD/VSTORE and no DMA/DMA_WAIT, and the
generated artifact retains `atlas.resident_vmem` plus the exact external
input spans in its buffer contract.

The source uses pinned VMEM slots in 4-byte word units:

| Slot | Words | Byte range | Physical layout |
| --- | ---: | --- | --- |
| Activation input | 135168–135679 | `0x84000..0x847ff` | BF16 split 16-column halves |
| Weight input | 135680–135935 | `0x84800..0x84bff` | FP8 output-major rows |
| Output | 135936–136447 | `0x84c00..0x853ff` | BF16 split 16-column halves |

`test/profile_resident_gate32.py` compiles this source, checks the selected
RTL and no-DMA image, then runs it twice on the pinned RTL-numerics
`npu_model`. The full 1 MiB VMEM snapshot repeats byte-for-byte. The
output is byte-exact against the independently captured BF16 MXU0 target
oracle; the low 4 KiB and all memory outside the declared PACK scratch and
output remain unchanged. The receipt records the source/fixture/model/image
hashes and registered pass list. There has been no board run.

The model took 475 cycles and retired 40 instructions (C00/C01 deltas).
MXU0 was busy for 165 cycles (34.7%); VPU was busy for 264 cycles (55.6%);
DMA was idle. This is one K32 tile, not the full gate projection.

The resident slot allocator currently confines external buffers to its
245,760-byte bank-2 spill frame (`0x84000..0xbffff`) and rejects overlaps
with compiler scratch. The compiler also limits generated streams to 2,048
words (8 KiB), within the 64 KiB bringup IMEM capacity. A full gate
fixture resident at `0x1000..0xf9000` needs relocatable external/scratch
placement and a reviewed image-limit policy before it can use this mode.
