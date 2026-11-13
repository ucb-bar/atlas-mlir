"""Atlas device address map used by device-resident application routes.

All device buffers live in the 32-bit Atlas DMA domain, in disjoint ranges:

``[DRAM_BASE, DRAM_BASE + window)``      per-launch region I/O window (64 MiB)
``[arena_base(), PARAMETER_BASE)``       activation arena: status pages and
                                         device-resident intermediate buffers
``[PARAMETER_BASE, EMBEDDING_BASE)``     immutable parameters in device encoding,
                                         written once at parameter binding
``[EMBEDDING_BASE, EMBEDDING_END)``      reserved: dense F32 prefix embedding
                                         table (compiler-agent contract)

Ranges are fixed constants so every call site can be specialized
independently; each allocator checks that it stays inside its own range.
"""

from __future__ import annotations

import json
from math import prod

PARAMETER_BASE = 0x98000000
EMBEDDING_BASE = 0xF4B00000
EMBEDDING_BYTES = 189_235_200
EMBEDDING_END = EMBEDDING_BASE + EMBEDDING_BYTES
DEVICE_LIMIT = 1 << 32
PAGE = 2048

# FireSim EE290 image (FireSimEE290SimConfig, direct AXI4 to FASED DDR3), qualified
# reach: unique target DRAM [0x8000_0000, 0x1_8000_0000), aliasing mod 4 GiB
# above it (chipyard task ee290sim-qualification, dram-reach-receipt.json). Atlas
# device buffers are further capped below 4 GiB by the 32-bit DMA ABI. Host-side
# buffers (Rocket ELF, application I/O, workspace) belong in the host ranges.
TARGET_DRAM = (0x80000000, 0x180000000)
DEVICE_RANGE = (0x80000000, DEVICE_LIMIT)
HOST_RANGES = ((0x80000000, 0x90000000), (0x100000000, 0x180000000))
TARGET_DRAM_RECEIPT = "chipyard ee290sim-qualification/dram-reach-receipt.json"

# Precision-policy value of the ``device_parameters`` key.
DEVICE_PARAMETERS = "fp8-weights-at-bind-v1"


def _aligned(n):
    return -(-n // PAGE) * PAGE


def place_device_parameters(adapter, source, plan):
    """Give every already-quantized region whose RHS and RHS exponent are bound
    application parameters a call-site arena placement for their packed device
    encoding. Regions sharing a parameter and its packing share the placement.

    The placement is recorded as region metadata ``device_parameters``; the
    counted route compiles the RHS at those addresses and its C uploads the
    packed bytes once at parameter binding. Other regions are unchanged.
    """
    from dataclasses import replace

    from merlin.compile.semantic_regions import extract_semantic_region

    from .already_quantized import prepare_source
    from .exponent_restoration import exponent_geometry
    from .quantized_loop import rhs_device_bytes

    parameters = set(getattr(adapter, "application_parameter_ids", ()))
    # Session inputs: invocation inputs the caller promises to keep unchanged
    # for a session of invocations (for example a flow preamble's frontier);
    # uploaded once per session by {app}_bind_session instead of at binding.
    session = set(getattr(adapter, "session_input_ids", ()))
    if parameters & session or any(source.node(key).effect != "input" for key in session):
        raise ValueError("session inputs must be invocation inputs, not bound parameters")
    pure = [node.id for node in source.nodes if node.effect == "pure"]
    placements, cursor, selected = {}, PARAMETER_BASE, []
    for item in plan.selected:
        metadata = dict(item.metadata)
        if metadata["kind"] == "layout_device":
            # Session-resident dense operands of a layout region (for example a
            # flow preamble frontier slice concatenated every step): one shared
            # placement per node, read in place, uploaded by bind_session.
            region = extract_semantic_region(source, tuple(pure[index] for index in item.nodes))
            operands = [node for node in region.nodes if node.effect == "input" and node.id in session]
            if not operands:
                selected.append(item)
                continue
            addresses = {}
            for node in operands:
                size = prod(node.type.shape) * _width(node.type.dtype)
                if size % 32:
                    raise ValueError("session-resident layout operands need 32-byte payloads")
                key = json.dumps(["session-dense", node.id, size])
                if key not in placements:
                    placements[key] = cursor
                    cursor += _aligned(size)
                    if cursor > EMBEDDING_BASE:
                        raise ValueError("device parameters exceed the parameter arena")
                addresses[node.id] = placements[key]
            selected.append(replace(item, metadata=tuple(sorted(
                (*item.metadata, ("device_inputs", json.dumps(addresses, sort_keys=True)))))))
            continue
        if metadata["kind"] != "already_quantized":
            selected.append(item)
            continue
        quantized = prepare_source(extract_semantic_region(source, tuple(pure[index] for index in item.nodes)))
        rhs, rhs_exponent = quantized.operand_ids[1], quantized.exponent_ids[1]
        if {rhs, rhs_exponent} <= parameters:
            binding = "parameters"
        elif {rhs, rhs_exponent} <= session:
            binding = "session"
        else:
            selected.append(item)
            continue
        tiles, pages = rhs_device_bytes(quantized)
        key = json.dumps([rhs, rhs_exponent, tiles, pages, quantized.n, quantized.k,
                          exponent_geometry(quantized)[1]], sort_keys=True)
        if key not in placements:
            placements[key] = {"rhs": cursor, "rhs_exponent": cursor + _aligned(tiles), "binding": binding}
            cursor += _aligned(tiles) + _aligned(pages)
            if cursor > EMBEDDING_BASE:
                raise ValueError("device parameters exceed the parameter arena")
        selected.append(replace(item, metadata=tuple(sorted(
            (*item.metadata, ("device_parameters", json.dumps(placements[key], sort_keys=True)))))))
    return replace(plan, selected=tuple(selected))


def _width(dtype):
    from merlin.compile.layout_c import _element_bytes

    return _element_bytes(dtype)


def region_device_inputs(alternative):
    """Return a layout region's session-resident ``{node: address}`` placement, or ``None``."""
    value = dict(alternative.metadata).get("device_inputs")
    return None if value is None else json.loads(value)


def region_device_parameters(alternative):
    """Return a region's ``{rhs, rhs_exponent}`` parameter placement, or ``None``."""
    value = dict(alternative.metadata).get("device_parameters")
    return None if value is None else json.loads(value)


def memory_map(regions):
    """Return the application's device address map; refuse overlapping placements.

    Lists the fixed ranges and every region's device parameter placement (shared
    placements once). Parameter ranges must stay inside the parameter arena and
    be pairwise disjoint unless identical (one shared upload site per range is
    enough; identical uploads write identical bytes).
    """
    from .binding import DRAM_BASE, TILE_BYTES, dram_slots
    from .device_representation import arena_base

    window_end = DRAM_BASE + dram_slots() * TILE_BYTES
    parameters = {}
    for row in regions:
        resident = row.get("description", {}).get("resident_parameters")
        if resident is None:
            continue
        for (address, size), node in zip(resident["ranges"], resident["arguments"], strict=True):
            if not (PARAMETER_BASE <= address and address + size <= EMBEDDING_BASE):
                raise ValueError("device parameter placement leaves the parameter arena")
            previous = parameters.setdefault((address, size), node)
            if previous != node:
                raise ValueError("two parameters share one device placement")
    for row in regions:
        description = row.get("description", {})
        for item in (*description.get("bind_resident_inputs", ()), *description.get("session_resident_inputs", ())):
            previous = parameters.setdefault((item["address"], item["bytes"]), item["node"])
            if previous != item["node"]:
                raise ValueError("two parameters share one device placement")
    ranges = sorted(parameters)
    for (a, n), (b, _) in zip(ranges, ranges[1:]):
        if a + n > b:
            raise ValueError("device parameter placements overlap")
    fixed = [
        {"role": "region_io_window", "address": DRAM_BASE, "bytes": window_end - DRAM_BASE},
        {"role": "activation_arena", "address": arena_base(), "bytes": PARAMETER_BASE - arena_base()},
        {"role": "parameter_arena", "address": PARAMETER_BASE, "bytes": EMBEDDING_BASE - PARAMETER_BASE},
        {"role": "reserved_prefix_embedding_table", "address": EMBEDDING_BASE, "bytes": EMBEDDING_BYTES},
    ]
    # Admission: every device range lies in the target's unique DRAM and below
    # the 32-bit DMA limit, and never in a host-side range.
    for row in fixed + [{"address": a, "bytes": n} for a, n in ranges]:
        start, end = row["address"], row["address"] + row["bytes"]
        if not (DEVICE_RANGE[0] <= start and end <= DEVICE_RANGE[1]) or any(
                start < high and low < end for low, high in HOST_RANGES):
            raise ValueError("device range leaves the admitted target DRAM or enters a host range")
    return {
        "schema": "atlas.device_memory_map.v1",
        "admission": {
            "target_dram": [TARGET_DRAM[0], TARGET_DRAM[1] - TARGET_DRAM[0]],
            "device_range": [DEVICE_RANGE[0], DEVICE_RANGE[1] - DEVICE_RANGE[0]],
            "host_ranges": [[low, high - low] for low, high in HOST_RANGES],
            "receipt": TARGET_DRAM_RECEIPT,
            "checked": "every device range inside device_range and disjoint from host_ranges",
        },
        "address_bits": 32,
        "fixed_ranges": fixed,
        "parameter_placements": [{"node": parameters[key], "address": key[0], "bytes": key[1]} for key in ranges],
        "parameter_bytes": sum(size for _, size in ranges),
        "highest_address": max([DRAM_BASE + (window_end - DRAM_BASE)] + [a + n for a, n in ranges]),
    }


def check_bind_resident_inputs(rows, parameters):
    """Check region ``bind_resident_inputs`` declarations against the bound parameters.

    Each row ``(node, address, bytes, encoding)`` must name a bound parameter
    whose complete dense payload (``encoding == "dense"``, equal byte count) is
    written to a fixed address inside the parameter arena or the reserved
    embedding range; distinct rows must not overlap, and one node has one
    placement.
    """
    if parameters is None:
        raise ValueError("bind-time device inputs need bound application parameters")
    ports = {row["node_id"]: row for row in parameters["ports"]}
    nodes = {}
    for node, address, size, encoding in rows:
        port = ports.get(node)
        if port is None or encoding != "dense" or size != port["nbytes"] or address % PAGE:
            raise ValueError(f"bind-time device input {node!r} differs from its bound parameter")
        inside = (PARAMETER_BASE <= address and address + size <= EMBEDDING_BASE) or (
            EMBEDDING_BASE <= address and address + size <= EMBEDDING_END)
        if not inside or nodes.setdefault(node, address) != address:
            raise ValueError(f"bind-time device input {node!r} placement is outside its range or not unique")
    spans = sorted((address, size) for _, address, size, _ in rows)
    for (a, n), (b, _) in zip(spans, spans[1:]):
        if a + n > b:
            raise ValueError("bind-time device inputs overlap")
