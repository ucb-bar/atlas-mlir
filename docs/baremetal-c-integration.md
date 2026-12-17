# Use an authored application with Baremetal-IDE

Start with a verified atlas-torchao FX export. [atlascc](deployment.md) loads
the saved program and its original tensors through model2MLIR. Merlin binds
the host phases and the Atlas compiler lowers the admitted device operations.
The output directory must be fresh.

```sh
atlascc deploy EXPORT -o OUT
```

Inspect `OUT/compiled/application/deployment.json` for inputs, outputs, image
paths and placement. The `handoff/` directory beside it contains
`capsule_combined.c`, its header, `deployment_adapter.h` and the parameters.
Keep them with their matching images. The compiler checks every image and
executes the application against an independent reference before packaging.

## Link and placement

The deploy step uses the selected Baremetal-IDE sources and RISC-V tools to
build the host ELF. For SPI, the linked host must end at or below the start
of the fixed OOT window, and the whole window must fit DDR. Use `--jtag` to
request an on-chip deployment. See [host launch](host-launch.md) for the
low-level driver and [instruction memory](instruction-memory.md) for capacity.

Use the packaged kit and its README for the target board. A successful model
check covers the executed program and the output-changing negative control.
Board setup and hardware qualification are separate steps.
