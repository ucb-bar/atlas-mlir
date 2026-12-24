# Profile one resident program

Measure the final image after allocation, spilling, waits, delays and branch
layout. A sum of separate kernel sizes does not measure a resident program.
Report model cycles, host timings and FPGA measurements separately.

## Measure a compiled image

Use the [placed compiler](merlin-oot.md) and its
[mixed matrix image test](../tests/test_mixed_matrix_image.py) to run one
image through the linked host call. Record the image digest, final word count,
launch count, and device cycles. Check every output against independent
expected bytes before comparing schedules.

## Compose looped virtual regions

`--compose-atlas-program` takes an ordered list of virtual functions in the
module attribute `atlas.program_entries`. Each function must return one virtual
state and use explicit DMA with bounded output storage. Their output ranges must
form one contiguous interval; the pass cannot grant write permission to gaps
between buffers. Indexed local ports and calls are rejected. Matching target
attributes are preserved, and the smallest supplied code-size ceiling applies
to the joined program. The pass clones regions and threads state through MLIR block
arguments, leaving one return/ECALL. Run it before virtual verification,
scheduling, spilling and allocation, so those passes see the combined program.
It does not infer fusion, layouts or whether a source model is supported.

## Host clock hooks

After initialization, call `atlas_host_set_clock(host, read_clock, context)`
while idle. The callback returns a monotonic `uint64_t` counter. The platform
owner records its unit and source. For example, the host can supply its permitted
cycle counter; a native harness can use a monotonic nanosecond clock.
Passing a null callback disables timing. Setting the callback resets totals.

`host.timings` accumulates:

- `load_ticks`: IMEM loading, including MMIO callbacks and failed attempts.
- `start_ticks`: pre-launch cache operations and the launch protocol.
- `wait_ticks`: synchronous polling and output-cache synchronization, including timeouts.
- `call_ticks`: whole device calls, which are the operand copies, the three
  items above, and the result copies. The rest of a run is host work.

Image reuse does not invoke the loader. Use the load/reuse/launch counters to
distinguish cold and resident execution. Standalone `poll` calls are not timed
by `wait_ticks`. Instrument transfers and the full invocation separately.

## Full-model experiments

Layer-loop and denoising-loop unrolling need the complete body: normalization,
masks, positional encoding, conversions and state as well as contractions.
Repeated shapes do not supply those implementations. Preserve unavailable
captures and unsupported-operation diagnostics in the experiment population.
A tile run does not establish full SmolVLA or pi0.5 fit or execution.
