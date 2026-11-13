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

PARAMETER_BASE = 0x98000000
EMBEDDING_BASE = 0xF4B00000
EMBEDDING_BYTES = 189_235_200
EMBEDDING_END = EMBEDDING_BASE + EMBEDDING_BYTES
DEVICE_LIMIT = 1 << 32
PAGE = 2048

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
    pure = [node.id for node in source.nodes if node.effect == "pure"]
    placements, cursor, selected = {}, PARAMETER_BASE, []
    for item in plan.selected:
        metadata = dict(item.metadata)
        if metadata["kind"] != "already_quantized":
            selected.append(item)
            continue
        quantized = prepare_source(extract_semantic_region(source, tuple(pure[index] for index in item.nodes)))
        rhs, rhs_exponent = quantized.operand_ids[1], quantized.exponent_ids[1]
        if rhs not in parameters or rhs_exponent not in parameters:
            selected.append(item)
            continue
        tiles, pages = rhs_device_bytes(quantized)
        key = json.dumps([rhs, rhs_exponent, tiles, pages, quantized.n, quantized.k,
                          exponent_geometry(quantized)[1]], sort_keys=True)
        if key not in placements:
            placements[key] = {"rhs": cursor, "rhs_exponent": cursor + _aligned(tiles)}
            cursor += _aligned(tiles) + _aligned(pages)
            if cursor > EMBEDDING_BASE:
                raise ValueError("device parameters exceed the parameter arena")
        selected.append(replace(item, metadata=tuple(sorted(
            (*item.metadata, ("device_parameters", json.dumps(placements[key], sort_keys=True)))))))
    return replace(plan, selected=tuple(selected))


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
    ranges = sorted(parameters)
    for (a, n), (b, _) in zip(ranges, ranges[1:]):
        if a + n > b:
            raise ValueError("device parameter placements overlap")
    return {
        "schema": "atlas.device_memory_map.v1",
        "address_bits": 32,
        "fixed_ranges": [
            {"role": "region_io_window", "address": DRAM_BASE, "bytes": window_end - DRAM_BASE},
            {"role": "activation_arena", "address": arena_base(), "bytes": PARAMETER_BASE - arena_base()},
            {"role": "parameter_arena", "address": PARAMETER_BASE, "bytes": EMBEDDING_BASE - PARAMETER_BASE},
            {"role": "reserved_prefix_embedding_table", "address": EMBEDDING_BASE, "bytes": EMBEDDING_BYTES},
        ],
        "parameter_placements": [{"node": parameters[key], "address": key[0], "bytes": key[1]} for key in ranges],
        "parameter_bytes": sum(size for _, size in ranges),
        "highest_address": max([DRAM_BASE + (window_end - DRAM_BASE)] + [a + n for a, n in ranges]),
    }
