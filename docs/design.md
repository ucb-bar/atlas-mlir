# Atlas compiler design

This page explains how a model reaches Atlas and who decides what.

## Flow

`atlascc deploy` takes an atlas-torchao export, which carries FP8 codes and int32 exponents, through these steps:

1. **Capture.** [`export_capture.py`](../python/atlas_mlir_native/export_capture.py) rewrites the saved PyTorch graph into tiles for the matrix products and lanes for the supported vector work, such as sums, activations, norms, and softmax. The rewritten graph must give the bytes of the [Atlas reference](../python/atlas_mlir/exactness/README.md). model2MLIR converts it to MLIR.
2. **Placement.** Merlin matches each tile and lane against the Atlas design and places those that it admits. The operations that remain become host regions, and deploy stops if one of them cannot be compiled.
3. **Images.** [`image_graph.py`](../python/atlas_mlir/image_graph.py) cuts the placed calls into device images by the capacities of the design. It compiles each image with [`tools/compile.py`](../tools/compile.py) and cuts an image again if the compiler finds it too large.
4. **Lowering.** `tools/compile.py` writes the image in the tile dialect, and `atlas-opt` lowers it to virtual SSA. Python writes the virtual SSA itself for gathers and for the lanes that compute or apply an exponent at run time. `atlas-opt` then lowers to machine IR, and `atlas-emit` writes the instruction words ([compiler pipeline](compiler-pipeline.md)).
5. **Launches.** [`launch_link.py`](../python/atlas_mlir_native/launch_link.py) joins images into launches. On DDR, adjacent images can share one if they fit the instruction memory, the tensors that they share have fitting layouts, the linker finds room for them in device memory, and their loops together stay below the cycle limit of a launch ([deployment](deployment.md)). The host C that starts them is generated.
6. **Check.** Deploy runs this host C and the host regions natively, with the launches in penguin-perfmodel. For every stored input the output must match the reference byte for byte, and a run with one input byte changed must give another output.
7. **Link.** After the check, the program is linked with the Baremetal-IDE platform into one ELF and packaged ([host launch](host-launch.md)).

Exports that are already quantized keep their codes and exponents unchanged ([already-quantized intake](already-quantized-intake.md)). If a capture rule refuses an export, `--allow-retained` permits the older capture route for the first input.

## Who decides what

Merlin owns the target-neutral parts, which are matching and placement, the checks of the placed program, the split into host regions, their compilation to RISC-V, and the link between images. Its Atlas design declares the tiles, the lanes and their arithmetic, and the memory capacities.

This repository owns the capture rules, the cut into images and launches, the lowering of each image, every instruction word, and the buffers of the host regions.

## Numerics

Each device route declares its arithmetic, and admission refuses inputs outside the declared domain ([FP8 numerical contract](fp8-numerical-contract.md)). MXU1 contractions keep the ascending K32 order, the BF16 rounding after each K32 step, and the final exponent restoration. The [K32 domain proof](already-quantized-k32-domain.md) bounds every readout of admitted operands, and the [PACK scale audit](pack-scale-domain.md) covers the raw scale codes.

The cut into images, loops, and launches does not change the arithmetic. It changes where operands live and how often they are loaded.

The [results page](placed-results.md) lists the models that deploy, with their launches, cycles, and chip times.
