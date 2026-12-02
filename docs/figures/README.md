# Atlas pass-order slide

Use [atlas-pass-order.png](atlas-pass-order.png) as a full-slide image on a
16:9 Google Slide. It is 3840 × 2160 pixels. The [SVG](atlas-pass-order.svg)
and [PDF](atlas-pass-order.pdf) provide vector copies.

Suggested narration (about 20 seconds):

> We lower typed tiles into explicit device operations, expose shared inputs,
> and schedule memory transfers with compute. We then allocate the hardware
> resources, insert waits and delays, and verify the resulting instruction
> stream before emitting it.

The figure summarizes the **scheduled native path** on `perf/tl100-efficiency`.
The highlighted stages are the optimization focus, not claims that both entire
stages are new. It collapses repeated verification, spilling, and scheduling
into six conceptual stages. Verification also occurs at intermediate boundaries.
Grouped deployment uses this path; singleton fallback retains source ordering.

Source mapping:

| Figure stage | Implementation |
| --- | --- |
| Lower tiles | `tools/compile.py`: Merlin input → Atlas tile → virtual IR |
| Reuse operands | Immutable weight pass; grouped policy also selects immutable operand reuse |
| Schedule operations | `lib/AtlasPipeline.cpp`: boundary DMA lowering and virtual scheduling |
| Allocate resources | Virtual spilling, relayout, rescheduling, register allocation and machine lowering |
| Finalize timing | DMA waits, machine-stream scheduling and issue delays |
| Verify & emit | Final artifact/timing verification, LLVM handoff and `atlas-emit` |

Regenerate with Python and Matplotlib:

```sh
python tools/render_pass_order.py
```

The rendering uses Liberation Sans, a white background, and two muted accent
boxes. The source deliberately omits individual pass flags and performance
numbers so it remains readable in a short technical presentation.
