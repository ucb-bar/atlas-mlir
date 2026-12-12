"""The generated host's callback types and the output and memory checks every penguin-perfmodel launch applies."""

from __future__ import annotations

import ctypes as ct


READ = ct.CFUNCTYPE(ct.c_uint32, ct.c_void_p, ct.c_size_t)
WRITE = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_size_t, ct.c_uint32)
MEMORY = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t)

_ACT_FRAMES = {"atlas.exact_float.v1", "atlas.activation_quantize_vector_plan.v1"}
_ROW_FRAMES = {"atlas.row_loop_execution_plan.v1", "atlas.row_loop_execution_plan.v2"}


def _validate_act_frame(plan, base, memory_bytes):
    """Check authored combined result/status or code/exponent publications."""
    def integer(key):
        value = plan.get(key)
        if type(value) is not int or value <= 0:
            raise AssertionError("invalid ACT frame integer: " + key)
        return value

    def aligned(value):
        return (value + 31) // 32 * 32

    schema = plan["schema"]
    forbidden = ("status_bytes", "exponent_addresses", "exponent_buffer_bytes")
    if schema == "atlas.exact_float.v1":
        widths = {"bf16_to_f32": (2, 4), "f32_to_bf16": (4, 2),
                  "bf16_neg": (2, 2), "f32_neg": (4, 4),
                  "bf16_add": (2, 2), "bf16_sub": (2, 2)}
        operation = plan.get("operation")
        if operation not in widths:
            raise AssertionError("unknown exact-float operation")
        width, output_width = widths[operation]
        logical = integer("logical_output_bytes")
        if logical % output_width or not 0 < logical // output_width < 1 << 27:
            raise AssertionError("invalid exact-float logical extent")
        count = logical // output_width
        lanes = min(1024, 2048 // max(width, output_width), aligned(count))
        padded = (count + lanes - 1) // lanes * lanes
        addresses = plan.get("input_addresses")
        if (not isinstance(addresses, list) or not addresses
                or len(addresses) > (2 if operation in {"bf16_add", "bf16_sub"} else 1)):
            raise AssertionError("exact float needs its complete source operands")
        sizes = [padded * width] * len(addresses)
        output = base + sum(sizes)
        result = padded * output_width
        if (integer("result_buffer_bytes") != result
                or plan.get("status_address") != output + result
                or type(plan.get("status_address")) is not int):
            raise AssertionError("exact float status differs from its combined 32-byte publication")
        output_size = result + 32
    else:
        forbidden += ("status_address",)
        width = {"bf16": 2, "f32": 4}.get(plan.get("input_dtype"))
        count = integer("count")
        group, head, row = (integer(key) for key in ("group_elements", "head_elements", "row_elements"))
        if (width is None or count >= 1 << 28 or not row <= group <= head <= count
                or count % head or head % row or group % row):
            raise AssertionError("invalid activation-quantizer geometry")
        sizes = [aligned(count) * width]
        output = base + sizes[0]
        codes = aligned(count)
        # The schema supports both per-head and repeated per-row exponents.
        # It omits the reduce spelling, so admit only their exact padded sizes.
        if plan.get("mode") == "static":
            exponent_sizes = {32}
        elif plan.get("mode") == "dynamic":
            exponent_sizes = {aligned(count // row * 4)}
            if head == count and count % group == 0:
                exponent_sizes.add(aligned(count // group * 4))
        else:
            raise AssertionError("unknown activation-quantizer mode")
        exponent_size = integer("exponent_bytes")
        if (exponent_size not in exponent_sizes or integer("input_address") != base
                or integer("input_bytes") != sizes[0] or integer("code_address") != output
                or integer("code_bytes") != codes or integer("exponent_address") != output + codes):
            raise AssertionError("activation-quantizer code/exponent frame differs")
        output_size = codes + exponent_size
    addresses = plan.get("input_addresses")
    expected = [base + sum(sizes[:index]) for index in range(len(sizes))]
    if (any(key in plan for key in forbidden) or addresses != expected
            or any(type(value) is not int for value in addresses)
            or plan.get("input_payload_bytes") != sizes
            or any(type(value) is not int for value in plan.get("input_payload_bytes", []))
            or plan.get("output_addresses") != [output]
            or any(type(value) is not int for value in plan.get("output_addresses", []))
            or integer("output_bytes") != output_size
            or integer("workspace_bytes") != output + output_size - base
            or not base <= output < output + output_size <= min(base + memory_bytes, 1 << 32)):
        raise AssertionError("ACT combined frame differs from its exact aligned publication")


def restoration_buffers(plan, base, memory_bytes):
    """Read exactly declared readonly exponent pages and mutable status bytes."""
    if plan.get("schema") in _ACT_FRAMES:
        _validate_act_frame(plan, base, memory_bytes)
        # Both families already include their complete mutable tail in output.
        return [], []
    if (plan.get("schema") != "atlas.quantized_loop_execution.v1"
            and any(key in plan for key in ("status_address", "status_bytes", "exponent_addresses", "exponent_buffer_bytes"))):
        raise AssertionError("unknown restoration buffer schema")
    readonly, mutable = [], []
    exponent_keys = ("exponent_addresses", "exponent_buffer_bytes")
    if any(key in plan for key in exponent_keys):
        addresses, sizes = (plan.get(key) for key in exponent_keys)
        if (not isinstance(addresses, list) or not isinstance(sizes, list)
                or len(addresses) != 2 or len(sizes) != 2):
            raise AssertionError("restoration requires two explicit exponent buffers")
        readonly = list(zip(addresses, sizes, strict=True))
    status_keys = ("status_address", "status_bytes")
    if any(key in plan for key in status_keys):
        address, size = (plan.get(key) for key in status_keys)
        if type(size) is not int or size != 2048:
            raise AssertionError("restoration status requires its exact 2048-byte publication")
        mutable = [(address, size)]
    for address, size in readonly + mutable:
        if (type(address) is not int or type(size) is not int or size <= 0
                or address % 32 or size % 32
                or not base <= address < address + size <= base + memory_bytes):
            raise AssertionError("restoration buffer leaves the aligned device memory window")
    all_ranges = sorted((address, address + size) for address, size in readonly + mutable)
    if any(left[1] > right[0] for left, right in zip(all_ranges, all_ranges[1:])):
        raise AssertionError("restoration buffers overlap")
    return readonly, mutable


def output_ranges(plan, base, memory_bytes):
    """Validate the exact publication's mutable DRAM windows."""
    if "output_addresses" in plan:
        size = plan.get("output_bytes")
        addresses = plan["output_addresses"]
        if type(size) is not int or size <= 0 or not isinstance(addresses, list) or not addresses:
            raise AssertionError("invalid published device output footprint")
        ranges = [(address-base, address-base+size) for address in addresses if type(address) is int]
        if len(ranges) != len(addresses):
            raise AssertionError("invalid published device output address")
    elif plan.get("schema") in _ROW_FRAMES:
        # Version 2 records the selected batching budget. It owns exactly the
        # same output and scratch windows as version 1, regardless of batching.
        if plan["schema"] == "atlas.row_loop_execution_plan.v2":
            budget = plan.get("dispatch_instruction_budget")
            if type(budget) is not int or budget <= 0:
                raise AssertionError("invalid published row-loop instruction budget")
        keys = ("output_base", "groups", "output_stride_bytes")
        if any(type(plan.get(key)) is not int for key in keys) or plan['groups'] <= 0 or plan['output_stride_bytes'] <= 0:
            raise AssertionError("invalid published row-loop footprint")
        first = plan['output_base']-base
        ranges = [(first, first+plan['groups']*plan['output_stride_bytes'])]
        if plan.get("scratch_bytes"):
            keys = ("scratch_address", "scratch_stride_bytes", "scratch_bytes")
            if any(type(plan.get(key)) is not int for key in keys) or plan['scratch_bytes'] <= 0 or plan['scratch_stride_bytes'] < 0:
                raise AssertionError("invalid published row-loop scratch footprint")
            first = plan['scratch_address']-base
            ranges.append((first, first+(plan['groups']-1)*plan['scratch_stride_bytes']+plan['scratch_bytes']))
    else:
        raise AssertionError("unknown generated device output footprint")
    readonly, status = restoration_buffers(plan, base, memory_bytes)
    validate_inputs = bool(readonly or status) or plan.get("schema") in _ACT_FRAMES
    originals = list(ranges)
    input_addresses = plan.get("input_addresses", [])
    input_sizes = plan.get("input_payload_bytes", plan.get("input_buffer_bytes", []))
    if validate_inputs and (not isinstance(input_addresses, list)
            or not isinstance(input_sizes, list) or len(input_addresses) != len(input_sizes)):
        raise AssertionError("restoration needs a complete original input footprint")
    original_inputs = list(zip(input_addresses, input_sizes))
    if validate_inputs:
        for address, size in original_inputs:
            if (type(address) is not int or type(size) is not int or size <= 0
                    or address % 32 or size % 32
                    or not base <= address < address + size <= base + memory_bytes):
                raise AssertionError("original input footprint leaves the aligned device memory window")
            first, last = address - base, address - base + size
            if any(first < end and begin < last for begin, end in originals):
                raise AssertionError("readonly original input aliases a mutable output")
    for address, size in readonly + status:
        first, last = address - base, address - base + size
        others = originals + [(a - base, a - base + n) for a, n in original_inputs]
        if any(first < end and begin < last for begin, end in others):
            raise AssertionError("restoration buffer aliases original operands or outputs")
    ranges += [(address - base, address - base + size) for address, size in status]
    for first, last in ranges:
        if not 0 <= first < last <= memory_bytes:
            raise AssertionError("published output footprint leaves device memory")
    return tuple(sorted(ranges))



def active_dram_prefix(plan, base, memory_bytes):
    """Bound the original interpreter to declared inputs, outputs, and scratch."""
    mutable = output_ranges(plan,base,memory_bytes)
    ends = [last for _,last in mutable]
    if plan.get('schema') in _ROW_FRAMES:
        keys = ('readonly_base','readonly_stride_bytes','groups')
        if any(type(plan.get(key)) is not int for key in keys) or plan['readonly_stride_bytes'] <= 0:
            raise AssertionError('compact execution needs the declared row-loop readonly frame')
        inputs = [(plan['readonly_base'],plan['groups']*plan['readonly_stride_bytes'])]
    else:
        addresses = plan.get('input_addresses')
        sizes = plan.get('input_payload_bytes')
        if sizes is None:
            sizes = plan.get('input_buffer_bytes')
        if (not isinstance(addresses,list) or not isinstance(sizes,list) or len(addresses)!=len(sizes)):
            raise AssertionError('compact execution needs every declared input payload size')
        inputs = list(zip(addresses,sizes,strict=True))
    readonly, _ = restoration_buffers(plan, base, memory_bytes)
    inputs += readonly
    for address,size in inputs:
        if type(address) is not int or type(size) is not int or size <= 0 or not base <= address < address+size <= base+memory_bytes:
            raise AssertionError('declared input footprint leaves device memory')
        ends.append(address-base+size)
    return max(ends)


def check_immutable_memory(before, after, ranges):
    if len(before) != len(after):
        raise AssertionError("functional execution changed the device memory size")
    cursor = 0
    for first, last in ranges:
        if before[cursor:first] != after[cursor:first]:
            raise AssertionError("device changed memory outside its declared outputs and scratch")
        cursor = max(cursor, last)
    if before[cursor:] != after[cursor:]:
        raise AssertionError("device changed memory outside its declared outputs and scratch")
