# Inspect an authored program

Run [atlascc deploy](deployment.md) into a fresh output directory. Inspect
`compiled/application/deployment.json` for the image inventory and call
schedule. An image may be launched more than once.

`check.json` records the instruction image hashes, positive and negative
runs, output hashes and the first mismatch. Read each run's `runtime_path`
relative to `exact/positive/` or `exact/negative/`. The runtime record
contains the ordered launches, per-launch instructions and cycles, and DMA
bounds. Compare counts only for identical inputs, placement and model
revision. Penguin cycles are model results. They do not measure host time
or board latency.

Use [the exactness checker](../python/atlas_mlir/exactness/README.md)
for the model pin and environment. See [host launch](host-launch.md) for
the host runtime's image reuse counters.
