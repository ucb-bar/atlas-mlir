"""Static source geometry for dense materialization of affine tensor views."""

from math import gcd, prod

from .layout_transport import _segment, _strides


VIEW_FAMILIES = {"aten.slice.Tensor", "aten.select.int", "aten.unsqueeze.default", "aten.expand_as.default"}


def view_geometry(target, shape, result, args, kwargs):
    """Normalize source literals against the declared static shapes."""
    if kwargs or any(type(n) is not int or n <= 0 for n in (*shape, *result)):
        raise ValueError("materialized affine view needs positive static shapes and positional arguments")
    rank = len(shape)

    def axis_at(dim, size):
        if type(dim) is not int or not -size <= dim < size:
            raise ValueError("invalid affine view axis")
        return dim % size

    if target == "aten.slice.Tensor" and len(args) <= 4:
        dim, start, stop, step = (*args, *(0, None, None, 1)[len(args):])
        axis = axis_at(dim, rank)
        if (type(step) is not int or step <= 0
                or any(value is not None and type(value) is not int for value in (start, stop))):
            raise ValueError("invalid materialized slice bounds")
        start, stop, step = slice(start, stop, step).indices(shape[axis])
        size = len(range(start, stop, step))
        if result == (*shape[:axis], size, *shape[axis + 1:]) and (start, size, step) != (0, shape[axis], 1):
            return axis, start, size, step
    elif target == "aten.select.int" and len(args) == 2:
        axis, index = axis_at(args[0], rank), args[1]
        if (type(index) is int and -shape[axis] <= index < shape[axis]
                and result == (*shape[:axis], *shape[axis + 1:])):
            return axis, index % shape[axis]
    elif target == "aten.unsqueeze.default" and len(args) == 1:
        axis = axis_at(args[0], rank + 1)
        if result == (*shape[:axis], 1, *shape[axis:]):
            return (axis,)
    elif target == "aten.expand_as.default" and len(args) == 1 and args[0] == result:
        if len(result) == rank:
            changed = [i for i, (before, after) in enumerate(zip(shape, result)) if before != after]
            if len(changed) == 1 and shape[changed[0]] == 1:
                return tuple(changed)
    raise ValueError("unsupported affine view or result geometry")


def _beat(size):
    return (size + 31) // 32 * 32


def view_segments(target, shape, result, geometry, width):
    """Build bounded dense DMA runs or a periodic gather of adjacent halfwords."""
    input_bytes = prod(shape) * width
    output_bytes = prod(result) * width
    if max(input_bytes, output_bytes) >= 1 << 28:
        raise ValueError("materialized affine view exceeds the address domain")
    strides = _strides(shape, width)
    axis, *params = geometry
    if target == "aten.expand_as.default":
        extents = (*result[:axis], 1, *result[axis + 1:])
        segment = _segment(0, extents, strides, _strides(result, width), 0, 0, width)
        segment.update(repeat=result[axis], repeat_stride=_strides(result, width)[axis])
    elif target == "aten.select.int":
        segment = _segment(0, result, (*strides[:axis], *strides[axis + 1:]), _strides(result, width),
                           params[0] * strides[axis], 0, width)
    else:
        start, size, step = params
        offset = start * strides[axis]
        source = (*strides[:axis], strides[axis] * step, *strides[axis + 1:])
        segment = _segment(0, result, source, _strides(result, width), offset, 0, width)
        if segment["mode"] == "scalar" and width == 2 and axis == len(shape) - 1 and step == 1:
            row_bytes, stride = size * width, shape[-1] * width
            period = 32 // gcd(gcd(row_bytes, stride), 32)
            groups, tail = divmod(prod(result[:-1]), period)
            if row_bytes + 30 > 1024 or min(prod(result[:-1]), period) * row_bytes > 16384:
                raise ValueError("materialized slice exceeds the row gather template")
            segments = []
            for rows, count, first in ((period, groups, 0), (tail, 1, groups * period)):
                if rows and count:
                    segments.append(dict(input=0, mode="strided_rows", counts=[count],
                                         source_strides=[rows * stride], output_strides=[rows * row_bytes],
                                         source_offset=first * stride + offset, output_offset=first * row_bytes,
                                         block_bytes=rows * row_bytes, rows=rows, row_bytes=row_bytes,
                                         source_row_bytes=stride, input_span_bytes=_beat(input_bytes),
                                         input_logical_bytes=input_bytes))
            return tuple(segments)
    if segment["mode"] != "dma":
        raise ValueError("materialized view requires aligned DMA or a bounded halfword row gather")
    return (dict(segment, input_span_bytes=_beat(input_bytes), input_logical_bytes=input_bytes),)
