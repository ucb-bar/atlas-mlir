"""Prove aligned gathers for authored images."""
from .layout_transport import _segment, _strides


def _flatten(mapping, shape, width):
    strides = _strides(shape, width)
    return (sum(a * b for a, b in zip(mapping.offsets, strides, strict=True)),
            tuple(sum(row[j] * stride for row, stride in zip(mapping.coefficients, strides, strict=True))
                  for j in range(mapping.loop_rank)))


def aligned_gather_segment(input_shape, output_shape, mapping, width):
    """Prove a raw-byte affine gather before constructing counted transfers."""
    if (mapping.loop_rank != len(output_shape) or len(mapping.coefficients) != len(input_shape)
            or any(n <= 0 for n in (*input_shape, *output_shape)) or width not in (1, 4, 8)):
        raise ValueError("invalid dense gather map or element width")
    for size, origin, row in zip(input_shape, mapping.offsets, mapping.coefficients, strict=True):
        deltas = [step * (extent - 1) for step, extent in zip(row, output_shape, strict=True)]
        if (origin + sum(min(0, d) for d in deltas) < 0
                or origin + sum(max(0, d) for d in deltas) >= size):
            raise ValueError("gather source map leaves its tensor")
    offset, strides = _flatten(mapping, input_shape, width)
    segment = _segment(0, output_shape, strides, _strides(output_shape, width), offset, 0, width)
    if segment["mode"] != "dma" or any(step < 0 for step in segment["source_strides"]):
        raise ValueError("gather needs aligned, forward counted DMA runs")
    return segment
