"""Atlas buffer representations and the application representation-propagation pass.

Vocabulary (``ValueRepresentation.layout``):

``atlas.bf16_pair_tiles`` (T)
    A logical tensor viewed row-major as ``rows x cols`` and stored as 32x32
    BF16 tiles in row-major tile order, each tile in the device pair-halves
    order: element ``(r, c)`` of a tile is at byte
    ``(c / 16) * 1024 + (r * 16 + c % 16) * 2``. The logical dtype stays the
    source dtype (``f32``) with ``encoding="bf16-codes"``: every logical value is
    exactly the widened BF16 code. Tail lanes (outside ``rows x cols``) hold
    whatever the producer wrote and are never observed.

The propagation pass (``propagate_application_buffers``) selects T for a buffer
when its producer emits T natively, every consumer reads that port as an
identity-mapped T view of the same geometry, and every consumer encode is the
identity on BF16 codes up to its admission check (``bf16_passthrough``). Other
buffers keep the dense host source representation. The Merlin representation
flow check then authenticates every edge.
"""

from __future__ import annotations

from dataclasses import replace

from merlin.xdsl_dialects.lowering.global_plan import (
    DEVICE_DRAM,
    HOST_MEMORY,
    BufferRepresentation,
    ValueRepresentation,
)

BF16_TILES = "atlas.bf16_pair_tiles"
BF16_CODES = "bf16-codes"
TILE = 32
TILE_BYTES = TILE * TILE * 2

# Application buffer policies. ``host-bf16-tiles-v1`` keeps every buffer in host
# memory but hands BF16 tile bytes between adjacent tile regions unchanged.
HOST_BF16_TILES = "host-bf16-tiles-v1"
# ``device-resident-v1`` additionally keeps those tile buffers in the device
# arena: no host transfer, admission by per-call-site device boundary images.
DEVICE_RESIDENT = "device-resident-v1"
APPLICATION_BUFFER_POLICIES = (HOST_BF16_TILES, DEVICE_RESIDENT)
ARENA_LIMIT = 1 << 32  # the DMA ABI addresses 32-bit device memory


def arena_base() -> int:
    """First device arena byte: directly above the selected region I/O window."""
    from .binding import DRAM_BASE, TILE_BYTES as WINDOW_TILE, dram_slots

    return DRAM_BASE + dram_slots() * WINDOW_TILE


def publish_status_address() -> int:
    """Write-only status page of publish boundaries (never admits; never read)."""
    return arena_base()

# Region kinds whose generated tile I/O C reads/writes T ports.
TILE_KINDS = ("pointwise", "pointwise_math")


def tile_representation(rows: int, cols: int, *, placement: str = HOST_MEMORY,
                        address: int | None = None, status: str | None = None) -> ValueRepresentation:
    if type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0:
        raise ValueError("BF16 tile view needs a positive matrix shape")
    tiles = -(-rows // TILE) * -(-cols // TILE)
    if ((placement == DEVICE_DRAM) != (address is not None) or (address is None) != (status is None)
            or placement not in (HOST_MEMORY, DEVICE_DRAM)):
        raise ValueError("a device tile buffer needs exactly one arena address")
    if address is not None and (type(address) is not int or address % TILE_BYTES
                                or not arena_base() < address <= ARENA_LIMIT - tiles * TILE_BYTES):
        raise ValueError("device tile buffer address leaves the 32-bit device arena")
    return ValueRepresentation(placement, BF16_TILES, "f32", encoding=BF16_CODES, attributes=tuple(sorted(
        (("cols", str(cols)), ("physical_bytes", str(tiles * TILE_BYTES)), ("rows", str(rows)))
        + ((("address", str(address)), ("status", status)) if address is not None else ()))))


def tile_geometry(representation: ValueRepresentation | None) -> tuple[int, int] | None:
    if representation is None or representation.layout != BF16_TILES:
        return None
    attributes = dict(representation.attributes)
    rows, cols = int(attributes["rows"]), int(attributes["cols"])
    address = int(attributes["address"]) if "address" in attributes else None
    if representation != tile_representation(rows, cols, placement=representation.placement, address=address,
                                             status=attributes.get("status")):
        raise ValueError("BF16 tile representation attributes differ from its geometry")
    return rows, cols


def tile_ports(adapter, region, kind):
    """Return ``(inputs, output)`` T geometries of a tile region, or ``None``.

    ``inputs`` maps each source input read through an identity view of the
    full iteration space to ``((rows, cols), spec)`` for every operand reading
    it; ``output`` is the result geometry. Broadcast, compacted or BF16-source
    ports are not T ports.
    """
    from merlin.semantic_compiler.model import pointwise_identity_maps

    from .pointwise import prepare_execution_plan, prepare_source

    if kind not in TILE_KINDS or len(region.outputs) != 1 or region.node(region.outputs[0]).type.dtype != "f32":
        return None
    try:
        precision = prepare_source(region, allow_math=kind == "pointwise_math", bf16_policy=adapter.bf16_pointwise,
                                   exp_policy=adapter.source_exp_policy,
                                   rne_add_policy=adapter.qualified_rne_add
                                   if region.nodes[-1].op in {"f32_add", "bf16_add"} else None)
        full, _, streaming = prepare_execution_plan(precision.request)
    except (ValueError, KeyError, AttributeError):
        return None
    if full.tile_shape != (TILE, TILE) or full.element_bytes != 2:
        return None
    identity = pointwise_identity_maps(len(full.logical_shape), 1)[0]
    inputs: dict[str, list] = {}
    sources = precision.record()["inputs"]
    for operand, (key, spec) in enumerate(zip(sources, precision.operand_specs, strict=True)):
        node = region.node(key)
        if (node.effect == "input" and node.type.dtype == "f32" and node.type.shape == full.logical_shape
                and full.input_map(operand) == identity and full.input_shape(operand) == full.shape):
            inputs.setdefault(key, []).append((full.shape, spec))
        else:
            inputs.setdefault(key, []).append((None, spec))
    if streaming is not None and adapter.application_buffers == DEVICE_RESIDENT:
        return None  # streamed regions keep host-staged ports
    return inputs, full.shape


def propagate_application_buffers(adapter, source, plan):
    """Rewrite eligible producer/consumer buffer representations to T.

    Only interior buffers change; application inputs and results stay host
    dense. Every other buffer keeps the representation the provider chose.
    """
    from merlin.compile.semantic_regions import extract_semantic_region

    from .bf16_passthrough import passthrough_proof

    pure = [node.id for node in source.nodes if node.effect == "pure"]
    kinds = {item.id: dict(item.metadata)["kind"] for item in plan.selected}
    regions = {item.id: extract_semantic_region(source, tuple(pure[index] for index in item.nodes))
               for item in plan.selected if kinds[item.id] in TILE_KINDS}
    ports = {key: tile_ports(adapter, regions[key], kind) for key, kind in kinds.items() if kind in TILE_KINDS}
    producers = {row.buffer: item.id for item in plan.selected for row in item.outputs}
    consumers: dict[str, list[str]] = {}
    for item in plan.selected:
        for row in item.inputs:
            consumers.setdefault(row.buffer, []).append(item.id)
    selected = {}
    for buffer, producer in producers.items():
        if buffer in source.outputs or ports.get(producer) is None or buffer not in consumers:
            continue
        geometry = ports[producer][1]
        if regions[producer].outputs != (buffer,):
            continue
        eligible = True
        for consumer in consumers[buffer]:
            uses = (ports.get(consumer) or ({}, None))[0].get(buffer)
            if not uses or any(shape != geometry or not passthrough_proof(spec).passes_raw_codes
                               for shape, spec in uses):
                eligible = False
                break
        if eligible:
            selected[buffer] = tile_representation(*geometry)
    if adapter.application_buffers == DEVICE_RESIDENT:
        # Arena: the publish status page, one admission status page per
        # consumer operand reading a resident buffer, then bump-allocated
        # buffers in plan order (liveness reuse is a later arena pass).
        order = [item.id for item in plan.selected]
        buffers = sorted(selected, key=lambda key: order.index(producers[key]))
        cursor, status = publish_status_address() + TILE_BYTES, {}
        for buffer in buffers:
            pages = []
            for consumer in sorted(set(consumers[buffer]), key=order.index):
                pages.append(f"{consumer}={cursor}")
                cursor += TILE_BYTES * len(ports[consumer][0][buffer])
            status[buffer] = ",".join(pages)
        for buffer in buffers:
            rows, cols = tile_geometry(selected[buffer])
            selected[buffer] = tile_representation(rows, cols, placement=DEVICE_DRAM, address=cursor,
                                                   status=status[buffer])
            cursor += int(dict(selected[buffer].attributes)["physical_bytes"])

    def rewrite(rows):
        return tuple(BufferRepresentation(row.buffer, selected[row.buffer]) if row.buffer in selected else row
                     for row in rows)

    return replace(plan, selected=tuple(replace(item, inputs=rewrite(item.inputs), outputs=rewrite(item.outputs))
                                        for item in plan.selected))


def tile_port_flags(alternative, region):
    """Region input keys and output flag that arrive/leave as T in this alternative.

    Ports correspond by position: the provider declares a region's inputs in
    source node order and its outputs in result order, which canonical
    (provenance-erased) region copies preserve while renaming node IDs.
    """
    raw_inputs, raw_output, _, _ = tile_ports_of(alternative, region)
    return raw_inputs, raw_output


def tile_ports_of(alternative, region):
    """Return ``(raw_inputs, raw_output, resident_inputs, resident_output)``.

    ``resident_inputs`` maps region input keys to ``(address, rows, cols,
    status)`` of device arena buffers, ``status`` being this consumer's first
    admission page; ``resident_output`` is ``(address, rows, cols)`` or ``None``.
    """
    leaves = [node.id for node in region.nodes if node.effect in {"input", "constant"}]
    if len(leaves) != len(alternative.inputs) or len(region.outputs) != len(alternative.outputs):
        raise ValueError("selected representations differ from the region boundary")

    def resident(row, consumer=False):
        geometry = tile_geometry(row.representation)
        if geometry is None or row.representation.placement != DEVICE_DRAM:
            return None
        attributes = dict(row.representation.attributes)
        if not consumer:
            return int(attributes["address"]), *geometry
        pages = dict(item.split("=") for item in attributes["status"].split(","))
        return int(attributes["address"]), *geometry, int(pages[alternative.id])

    raw_inputs = frozenset(key for key, row in zip(leaves, alternative.inputs, strict=True)
                           if tile_geometry(row.representation) and resident(row) is None)
    resident_inputs = {key: resident(row, consumer=True) for key, row in zip(leaves, alternative.inputs, strict=True)
                       if resident(row) is not None}
    raw_output = any(tile_geometry(row.representation) and resident(row) is None for row in alternative.outputs)
    outputs = [resident(row) for row in alternative.outputs if resident(row) is not None]
    if (raw_output or outputs) and len(region.outputs) != 1:
        raise ValueError("a T output needs a single-result tile region")
    return raw_inputs, raw_output, resident_inputs, (outputs[0] if outputs else None)
