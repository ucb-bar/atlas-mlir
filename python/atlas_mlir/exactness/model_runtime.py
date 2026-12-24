"""The generated host's callback types and the output and memory checks every penguin-perfmodel launch applies."""

from __future__ import annotations

import ctypes as ct


READ = ct.CFUNCTYPE(ct.c_uint32, ct.c_void_p, ct.c_size_t)
WRITE = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_size_t, ct.c_uint32)
MEMORY = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t)

def output_ranges(plan, base, memory_bytes):
    """Validate the exact publication's mutable DRAM windows."""
    if plan.get("schema") != "atlas.oot.tile-abi.v1":
        raise AssertionError("unknown device plan schema")
    if "output_addresses" in plan:
        addresses = plan["output_addresses"]
        if not isinstance(addresses, list) or not addresses or any(type(a) is not int for a in addresses):
            raise AssertionError("invalid published device output address")
        if "output_payload_bytes" in plan:
            if "output_bytes" in plan:
                raise AssertionError("invalid per-port device output footprint")
            sizes = plan["output_payload_bytes"]
        else:
            sizes = [plan.get("output_bytes")] * len(addresses)
        if (not isinstance(sizes, list) or len(sizes) != len(addresses)
                or any(type(n) is not int or n <= 0 for n in sizes)):
            raise AssertionError("invalid published device output footprint")
        ranges = [(a - base, a - base + n) for a, n in zip(addresses, sizes, strict=True)]
    else:
        raise AssertionError("unknown generated device output footprint")
    if any(key in plan for key in ("status_address", "status_bytes", "exponent_addresses", "exponent_buffer_bytes")):
        raise AssertionError("unknown restoration buffer schema")
    for first, last in ranges:
        if not 0 <= first < last <= memory_bytes:
            raise AssertionError("published output footprint leaves device memory")
    return tuple(sorted(ranges))



def constant_spans(plan, first, end):
    """Return (address, end) for each run of declared inputs from FIRST to END, where only the loader writes."""
    sizes = plan.get('input_payload_bytes') or plan.get('input_buffer_bytes') or []
    rows = sorted((a, a + n) for a, n in zip(plan.get('input_addresses') or [], sizes) if a >= first)
    if any(last > end for _, last in rows):
        raise AssertionError('declared input footprint leaves device memory')
    spans = []
    for start, last in rows:
        if spans and start <= spans[-1][1]:
            spans[-1] = spans[-1][0], max(last, spans[-1][1])
        else:
            spans.append((start, last))
    return spans


def active_dram_prefix(plan, base, memory_bytes, writable=None):
    """Bound the original interpreter to declared inputs, outputs, and scratch, of which inputs can follow WRITABLE bytes."""
    mutable = output_ranges(plan,base,memory_bytes)
    ends = [last for _,last in mutable]
    addresses = plan.get('input_addresses')
    sizes = plan.get('input_payload_bytes')
    if sizes is None:
        sizes = plan.get('input_buffer_bytes')
    if (not isinstance(addresses,list) or not isinstance(sizes,list) or len(addresses)!=len(sizes)):
        raise AssertionError('compact execution needs every declared input payload size')
    inputs = [(a, n) for a, n in zip(addresses,sizes,strict=True)
              if writable is None or type(a) is not int or a < base + writable]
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
