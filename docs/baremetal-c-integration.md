# Use generated C with Baremetal-IDE

Merlin compiles the tensor graph and emits host dispatch code. Atlas MLIR emits
Atlas instructions. The deliverable is a C source/header pair, device binaries,
constants, and their manifest. Baremetal-IDE supplies startup, a linker script,
platform callbacks, and the final host ELF.

## Build the compiler

Use the [Merlin](https://github.com/ucb-bar/merlin) commit that this
repository's `pyproject.toml` pins.
Follow [Merlin OOT setup](merlin-oot.md) to build the tools and compile a placed program.
The [deployment guide](deployment.md) describes the host build and kit contents.
Atlas instruction words run on the device. The host ELF loads the image and
starts execution through the platform runtime.

## Platform responsibilities

- Compile the pair as C11 using the application's ABI: **`lp64d`** for Shuttle.
  The generated code requires ordinary memory/library functions; inspect the
  resulting object for the exact unresolved symbols.
- Add the source and include directory to the existing CMake application target.
  Baremetal-IDE chooses its startup, supported `-march`, libraries and linker.
- Provide synchronous device-visible memory read/write callbacks. Their buffers
  must cover the compiled DMA addresses; linking host data elsewhere does not
  relocate addresses embedded in Atlas instructions.
- Use the selected EE290 build's actual IMEM/CSR map and DMA-reachable memory.
  The source-derived example map has no bound bitstream identity.
- Supply cache clean/invalidate hooks unless coherence is established for that
  build. A memory fence alone does not flush a cache. Reserve the device buffers
  against host code, data, stack and other allocations.

The published Baremetal-IDE CMake builds use `lp64d`; the checked upstream main
branches do not provide an Atlas/EE290 board setup. This package does not supply
an FPGA linker script or invent a cache-maintenance sequence.

See [host launch](host-launch.md) for the build inputs and board map.

## Invocation and program reuse

Calls are synchronous. One initialized `atlas_host` owns each physical device;
share it across application contexts. Identical immutable instruction arrays
reuse the resident image after an exact word comparison. Input, constant, state,
and cache operations still run as required. Different images replace each other
only while idle. Device branches are resolved within each image; there are no
cross-image calls or multi-entry IMEM linking.

A timeout leaves device work active. Keep contexts, buffers and scratch alive;
finish the launch or complete a platform reset before reuse. After reset, notify
`atlas_host_reset_completed`, then discard the failed dispatch. Before other idle IMEM writes, invalidate residency with
`atlas_host_invalidate_program`.

Model checks, standalone RTL checks, and an `lp64d` object build are separate
from an integrated FPGA run. Record the binary hash, inputs, build identity,
outputs, guards and repeated invocation results when the board is exercised.

## Execute a typed Merlin image on Penguin

Merlin's linked MLIR names `program.bin` and its checked ABI. Give the Atlas
runtime a Penguin executable built with RTL numerics, and its expected
SHA-256. The adapter uses the same input and output layout as the Arc route.
It requires ECALL completion and checks that input and guard bytes survive.

```python
from merlin.runtime.device_image import image_binder, link_image_calls

bind = image_binder(atlas_repo, design=design, penguin=penguin_executable,
                    penguin_sha256=penguin_digest)
invoke = link_image_calls(linked_mlir, design=design, bind=bind)
reports = []
outputs = invoke(input_buffers, reports.append)
```

The report identifies the simulator and image. Its interlocked cycle estimate
covers device execution. Use independent output bytes and the same device
engine when comparing compiled images.
