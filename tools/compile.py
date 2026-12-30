"""Compile a checked Merlin tile SSA program into a native Atlas device image."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
from random import Random
import re
import struct
import subprocess
import sys
import tempfile
import traceback

from call_blocks import call_blocks, check_blocks
from call_runs import call_runs, check_runs
from check_compiled_tile import Refused, mxu0_operand_domain
from check_delay_floors import _registers, _SCALAR_STORES, _vmem_ranges, decode_image, require_floors
from check_dma_ring import check_binary
from merlin.compiler.frontend.ir import context as ir_context, op_name, parse, print_generic
from merlin.compiler.interface.tiles import PINS, contract_digest, recipe_members
from merlin.contracts import isa, load_design
from merlin.contracts.isa.policy import forbidden
from merlin.oot.repository import hooks, manifest
from merlin.runtime.device_image import publish_image
from transfer_calls import HALF
from xdsl.dialects.builtin import Float8E4M3FNType, IntegerAttr, NameLoc, StringAttr, UnitAttr, UnknownLoc, i32
from xdsl.ir import BlockArgument
from xdsl.printer import Printer
from xdsl.rewriter import Rewriter

ROOT = Path(__file__).resolve().parents[1]
# The RTL VFP8PACK (atlas_mlir_native.pack_lane) clamps overflow to 0x7E or 0xFE and flushes
# underflow and NaN to +0, so an in-image pack writes exponent fields 1 to 15 and no NaN code.
PACK_EXPONENT_FIELDS = (1, 15)
TILE = 1024  # The bytes of an FP8 tile.
# The native check of the DMA channels (checkAtlasDMACFG) has four states for each tile that such a loop loads in each
# round, and refuses a loop above its bound of 262,144.
LINE_LOADED_BYTES = 262144 // 4 * TILE
BINARY_KINDS = {"add": "add", "multiply": "mul", "subtract": "sub", "maximum": "max", "minimum": "min"}


sys.path.insert(0, str(ROOT / "python"))
from atlas_mlir.image_graph import CAPACITY_ERROR, TOO_LARGE, CapacityError
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native import launch_link, virtual_gather
from atlas_mlir_native.soc import MXU_FP8_POP, SOC
from atlas_mlir_native.tile_abi import TileABI


def checked_input(source: Path, context: dict):
    if context.get("schema") != hooks.CONTEXT_SCHEMA or context.get("input") != manifest.PLACED:
        raise ValueError("expected a merlin.oot.context for placed MLIR")
    selected = context.get("designs", {}).get("atlas")
    if not selected:
        raise ValueError("missing Atlas design in the compile context")
    design = load_design(Path(selected))
    text = source.read_bytes().decode("utf-8")
    module = parse(text)
    from merlin.compiler.placement import outlined

    outlined.verify(module, [design])
    dispatches = outlined.dispatches(module)
    if any(not (row.is_tile or row.is_elementwise or row.is_move) for row in dispatches):
        raise ValueError("Atlas native images require verified tile, elementwise, or move calls")
    tiles = [(row.call, row.attributes) for row in dispatches if row.is_tile]
    vectors = [row for row in dispatches if row.is_elementwise]
    gathers = [row for row in dispatches if row.is_move]
    if not (tiles or vectors or gathers):
        raise ValueError("input has no placed tile computations")
    policy = hooks.load(ROOT, manifest.load(ROOT))
    if policy.problems:
        raise ValueError(str(policy.problems))
    # An image without a recipe still computes the lane functions of its design, and only an admitted design has checked ones.
    if design.sha256 not in policy.schemes["designs"]:
        raise ValueError(f"global-opt/quantization/schemes.json does not admit design {design.sha256}. After a change of the "
                         "specification run python global-opt/quantization/capture.py SPEC --out "
                         "global-opt/quantization/schemes.json, and then tests/test_activation_pack.py")
    if context.get("knobs", {}) != policy.knob_values():
        raise ValueError("unsupported OOT knob selection")
    by_mapping = {}
    for tile, attrs in tiles:
        by_mapping.setdefault(attrs["mapping"].data, []).append((tile, attrs))
    mappings = tuple(by_mapping)
    if set(mappings) - set(policy.manifest.tile_mappings):
        raise ValueError("a native image requires admitted Atlas tile mappings in placed MLIR")
    recipe = context.get("quantization")
    if ("mxu0_matmul" in mappings or len(mappings) > 1) and not recipe:
        raise ValueError("MXU0 and mixed Atlas mappings require their admitted numerical recipes")
    if recipe:
        body = recipe.get("recipe", recipe)
        pins = PINS[1:]
        authorized = [tuple(row.get(pin) for pin in pins) for row in recipe_members(body)]
        if any(tuple(attrs[pin].data for pin in pins) not in authorized for _, attrs in tiles):
            raise ValueError("quantization recipe and tile program select different contracts")
    errors = hooks.admit_recipe(policy.schemes, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    requests = module.attributes.get(outlined.REUSE)
    residency = [{"id": row.data["id"].data, "kind": row.data["kind"].data, "producer": row.data["producer"].value.data,
                  "consumer": row.data["consumer"].value.data} for row in requests] if requests is not None else []
    if len(mappings) > 1 and residency:
        raise ValueError("mixed Atlas matrix images require materialized residency boundaries")
    if vectors and residency:
        raise ValueError("Atlas vector images require verified materialized tile-reuse boundaries")
    expected = Counter()
    vector_bindings = design.software.get("elementwise_mappings", {})
    pack_scales, binary_sites, biases = {}, {}, {}
    transposes = {row.function.sym_name.data for row in vectors if row.mapping == "transpose"}
    scales, load_sites = {}, {}
    for vector in vectors:
        instruction = vector_bindings[vector.mapping]["instruction"]["id"]
        expected[instruction] += 1
        operation = vector.elementwise()
        site = vector.function.sym_name.data
        if operation.operation in BINARY_KINDS:
            index = operation.immediate_index
            binary_sites[site] = instruction, index, operation.immediate_bits
            if index is not None:
                # Equal scale factors and binary literals share the first load of their bits.
                load_sites[site] = scales.setdefault(operation.immediate_bits, site)
        if vector.mapping == "bias" and len(vector.call.operands) == 2:
            row = vector.call.operands[1]
            if row.type.get_shape() == (32,) and row not in biases:
                biases[row] = site
                expected["VREDMAX_BF16"] += 2
        elif vector.mapping == "pack_fp8":
            pack_scales[site] = operation.scale_code
    expected["VLI_ALL"] = len(set(load_sites.values())) + len(biases)
    for mapping_id, dispatched in by_mapping.items():
        mapping = design.software["mappings"][mapping_id]
        roles = {stage["role"]: stage["instruction"] for stage in mapping["stages"]}
        expected.update({roles["first_product"]: 0, roles["next_product"]: 0})
        expected.update(roles["next_product" if len(tile.operands) == 3 else "first_product"]
                        for tile, _ in dispatched)
        if mapping_id == "mxu0_matmul":
            expected[roles["load_weights"]] = len(dispatched) - len(residency)
        if dispatched[0][1]["contract_sha256"].data == contract_digest(design, mapping_id):
            selected = {row["producer"] for row in residency if row["kind"] == "retain_rounded_partial"}
            expected[roles["load_seed"]] = sum(len(tile.operands) == 3 for tile, _ in dispatched) - len(selected)
            expected[roles["readout"]] = len(dispatched) - len(selected)
    identity = tuple(dict.fromkeys((*mappings, *(row.mapping for row in (*vectors, *gathers)))))
    gather = gathered_windows(dispatches, gathers, design) if gathers else None
    # The design names the port types whose lanes run as one generated program in an image of their own.
    separate = set(design.software["programming"]["separate_port_types"])
    generated = any(str(t.element_type) in separate for row in vectors
                    for t in (*row.function.function_type.inputs, *row.function.function_type.outputs))
    if generated:
        if len(identity) != 1:
            raise ValueError("a lane with a separate port type takes its own image")
        # An exponent image folds each tile into its chain by lane, reduces each chain once by row and once by tile, and
        # zeroes one cell. A power fills its tile from one word. A pack turns its codes with two products and a pack
        # after each, from a zero tile.
        count, chains = len(vectors), sum(len(vector.call.operands) == 1 for vector in vectors)
        expected = Counter({
            "peak_exponent": {"VSUB_BF16": 2 * count, "VRECIP_BF16": count, "VMAX_BF16": 2 * count, "VMIN_BF16": count,
                              "VREDMAX_ROW_BF16": chains, "VREDMAX_BF16": chains, "VFP8PACK": 1},
            "power_of_two": {"VREDMAX_ROW_BF16": count, "VREDMAX_BF16": count},
            "pack_scaled": {"VFP8PACK": 3 * count + 1, "VTRPOSE_XLU": 2 * count, "VMATMUL_MXU1": 2 * count},
        }[identity[0]])
        pack_scales = binary_sites = transposes = None
    operands = mxu0_operands(module, tiles, vectors, design) if "mxu0_matmul" in mappings else None
    return (text, design, policy, mappings, identity, expected, residency,
            pack_scales, binary_sites, load_sites, set(biases.values()), operands, generated, gather, transposes)


def gathered_windows(dispatches, gathers, design):
    """The gather, its input PACK scale and layout, and the image limits. A flatten takes FP8 inputs directly."""
    from merlin.compiler.interface.moves import trace

    (*packs, last), (gather, *more) = dispatches, gathers
    block = gather.call.parent
    limits = virtual_gather.limits(design)
    maps = trace(gather.block)
    if (not more and not packs and list(gather.call.operands) == list(block.args)
            and list(block.last_op.operands) == list(gather.call.results)
            and (flat := virtual_gather.flatten(gather.block, maps, limits))):
        return flat, None, True, limits
    scales = {row.elementwise().scale_code for row in packs if row.mapping == "pack_fp8"}
    if (more or last is not gather or any(row.mapping != "pack_fp8" for row in packs) or len(scales) != 1
            or [value for row in packs for value in row.call.results] != list(gather.call.operands)
            or [value for row in packs for value in row.call.operands] != list(block.args)
            or not all(value.has_one_use() for value in gather.call.operands)
            or list(block.last_op.operands) != list(gather.call.results)):
        raise ValueError("a gather image takes the PACKs of its codes, all with one exponent and each on the port of its "
                         "place, and returns its tiles")
    window = virtual_gather.window(gather.block, maps, limits)
    if window is None:
        raise ValueError("a gather image takes the windows of one image that fits its slots")
    return window, *scales, all("atlas.dense_rows" in row.function.attributes for row in packs), limits


def mxu0_operands(module, tiles, vectors, design):
    """Name the host inputs and in-image packs that each MXU0 contraction multiplies.

    A transposed tile holds the codes of its source in another order."""
    from merlin.compiler.frontend.ir import entry_function

    domain = mxu0_operand_domain(design)
    entry = entry_function(module).body.block
    packs = {row.call: row.function.sym_name.data for row in vectors if row.mapping == "pack_fp8"}
    transposes = {row.call for row in vectors if row.mapping == "transpose"}
    inputs, sources = set(), set()
    for tile, attrs in tiles:
        if attrs["mapping"].data != "mxu0_matmul":
            continue
        for value in tile.operands:
            if not isinstance(value.type.element_type, Float8E4M3FNType):
                continue
            while value.owner in transposes:
                value = value.owner.operands[0]
            if isinstance(value, BlockArgument) and value.block is entry:
                inputs.add(value.index)
            elif value.owner in packs:
                sources.add(packs[value.owner])
            else:
                raise ValueError("an MXU0 operand must be a host input or an in-image pack")
    low, high = domain["exponent_range"]
    if sources and not low <= PACK_EXPONENT_FIELDS[0] <= PACK_EXPONENT_FIELDS[1] <= high:
        raise ValueError("an in-image pack can write FP8 codes outside the declared MXU0 operand domain")
    return domain | {"inputs": sorted(inputs), "packs": sorted(sources)}


def lower_placed_tiles(text, mappings):
    from merlin.compiler.frontend.ir import entry_function
    from merlin.compiler.placement import outlined
    from merlin.compiler.schedule import program

    module = parse(text)
    dispatches = outlined.dispatches(module)
    entry = entry_function(module)
    if list(entry.body.block.ops) != [*(row.call for row in dispatches), entry.body.block.last_op]:
        raise ValueError("a device image requires one straight-line region of placed Atlas tiles")
    connected = None
    if any(row.is_elementwise for row in dispatches) and len(dispatches) > 1:
        schedule = program.build(module)
        try:
            selection = program.group(schedule, range(len(dispatches)))
        except ValueError:
            # An image can contain independent calls with their own materialized boundaries.
            pass
        else:
            connected = program.group_ports(schedule, selection) | {
                "dispatches": list(selection.indices), "schedule_sha256": schedule.sha256,
            }
    module.attributes.pop(outlined.UNITS)
    if (requests := module.attributes.pop(outlined.REUSE, None)) is not None:
        module.attributes["atlas.tile_reuse"] = requests
    if mappings:
        module.attributes["atlas.explicit_partial_residency"] = UnitAttr()
    context = ir_context()
    named_vectors = False
    for dispatch in dispatches:
        op = dispatch.call
        tile, attrs, inputs = dispatch.mapping, {}, list(op.operands)
        location = op.location
        if dispatch.is_elementwise:
            lane = dispatch.elementwise()
            location = NameLoc(StringAttr(dispatch.function.sym_name.data), UnknownLoc())
            named_vectors = True
            if lane.operation in BINARY_KINDS and not (tile == "bias" and lane.immediate_bits is None and len(inputs) == 2):
                tile = "binary"
                attrs["kind"] = StringAttr(BINARY_KINDS[lane.operation])
                if lane.immediate_bits is not None:
                    splat = context.get_op("atlas_tile.splat").create(result_types=op.result_types,
                        attributes={"bits": IntegerAttr(lane.immediate_bits, i32)}, location=location)
                    op.parent_block().insert_op_before(splat, op)
                    inputs.insert(lane.immediate_index, splat.results[0])
                elif len(inputs) == 1:
                    inputs *= 2
            elif tile == "pack_fp8":
                attrs["scale_code"] = IntegerAttr(lane.scale_code, i32)
                if "atlas.dense_rows" in dispatch.function.attributes:
                    attrs["dense_rows"] = UnitAttr()
            elif lane.operation in ("row_max_total_broadcast", "row_sum_f32_tree_broadcast"):
                attrs["kind"] = StringAttr("row_max" if lane.operation == "row_max_total_broadcast" else "row_sum")
                tile = "reduce"
            elif lane.rounding == "table":
                attrs["kind"] = StringAttr("recip" if lane.operation == "reciprocal" else lane.operation)
                tile = "unary"
        elif dispatch.is_move:
            attrs["sources_sha256"] = StringAttr(dispatch.moves().sha256)
        operation = context.get_op(f"atlas_tile.{tile}")
        Rewriter.replace_op(op, operation.create(operands=inputs, result_types=op.result_types,
                                                  attributes=attrs, location=location))
    for function in dict.fromkeys(dispatch.function for dispatch in dispatches):
        Rewriter.erase_op(function)
    if not named_vectors:
        return print_generic(module), connected
    stream = StringIO()
    Printer(stream=stream, print_generic_format=True, print_debuginfo=True).print_op(module)
    return stream.getvalue(), connected


def vector_sites(word_map, image):
    """Bind native word indices to the source symbols retained in MLIR locations."""
    entries = word_map.get("operations", [])
    if (word_map.get("schema") != "atlas.machine_word_map.v1"
            or word_map.get("word_count") != len(entries) or len(entries) * 4 != len(image)):
        raise ValueError("native word map does not cover the emitted image")
    sites = {}
    for pc, (entry, (word,)) in enumerate(zip(entries, struct.iter_unpack("<I", image), strict=True)):
        if entry["word_index"] != pc or int(entry["word_hex"], 16) != word:
            raise ValueError(f"native word map differs from emitted word {pc}")
        if entry["operation"] in ("atlas.vpu_pack", "atlas.vli", "atlas.vpu_binary", "atlas.xlu_transpose"):
            sites[pc] = entry.get("source_name")
    return sites


def check_image(design, image, products, *, mappings, residency, pack_scales=None,
                binary_sites=None, load_sites=None, biases=(), sites=None, transposes=()):
    modes = design.isa["instructions"]
    disallowed = forbidden(design)
    counts = Counter()
    if len(image) % 4:
        raise ValueError("native image has a partial instruction word")
    mxu0_weights, mxu0_products = {}, []
    scales = {}
    packed, loaded, spilled, binary_words = {}, {}, {}, {}
    turned = set()
    rows = {row["id"]: row for row in modes}
    words = [isa.decode(modes, word) for word, in struct.iter_unpack("<I", image)]
    ranges = _vmem_ranges(design, words) if binary_sites else None
    # A pack converts through a free accumulator: one BF16 push read back by an FP8 pop on that accumulator.
    pushed, conversions = set(), Counter()
    for pc, (word,) in enumerate(struct.iter_unpack("<I", image)):
        name, operands = words[pc]
        if name in disallowed:
            raise ValueError(disallowed[name].why())
        if isa.encode(modes, name, operands) != word:
            raise ValueError(f"native word {word:08x} differs from the declared encoding of {name}")
        if name == "SELI":
            scales[operands["scale_register"]] = operands["scale_bits"]
        elif name == "SELD":
            scales.pop(operands["scale_register"], None)
        elif name.startswith("CSR"):
            scales.clear()
        elif name.startswith("VMATPUSH_ABF16_MXU"):
            pushed.add((name[-1], operands["accumulator"]))
        elif name.startswith("VMATPOP_FP8_MXU"):
            if not MXU_FP8_POP:
                raise ValueError(f"word {pc}: target does not support {name}")
            if (name[-1], operands["accumulator"]) not in pushed:
                raise ValueError(f"word {pc}: FP8 readout without a converted BF16 tile")
            pushed.discard((name[-1], operands["accumulator"]))
            conversions[f"VMATPUSH_ABF16_MXU{name[-1]}"] += 1
        elif name == "VFP8PACK":
            source = (sites or {}).get(pc)
            scale = scales.get(operands["scale_register"])
            if pack_scales is not None:
                if source not in pack_scales or source in packed or scale != pack_scales[source]:
                    raise ValueError(f"word {pc}: VFP8PACK scale differs from verified source {source}")
                packed[source] = {"word": pc, "scale_code": scale}
        elif name == "VTRPOSE_XLU" and transposes is not None:
            source = (sites or {}).get(pc)
            if source not in transposes or source in turned:
                raise ValueError(f"word {pc}: VTRPOSE_XLU differs from verified source {source}")
            turned.add(source)
        if binary_sites is not None:
            source = (sites or {}).get(pc)
            if name in ("VMUL_BF16", "VADD_BF16", "VSUB_BF16", "VMAX_BF16", "VMIN_BF16"):
                if source not in binary_sites or name != binary_sites[source][0] or source in binary_words:
                    raise ValueError(f"word {pc}: {name} differs from verified source {source}")
                _, index, bits = binary_sites[source]
                binary_words[source] = {"word": pc}
                if index is not None:
                    reg = operands[("lhs", "rhs")[index]]
                    factor = loaded.get(reg)
                    if (not factor or factor[0] != (load_sites or {}).get(source, source)
                            or factor[2] != 0 or loaded.get(reg + 1) != (*factor[:2], 1)):
                        raise ValueError(f"word {pc}: {name} has no matching immediate for {source}")
                    binary_words[source].update(load_word=factor[1], immediate_bits=bits)
            # A BF16 factor can spill as two separate register transfers.
            # Keep each half only through an exact reload with no aliasing write.
            for file, reg in _registers(rows[name], operands, "write"):
                if file == "mreg":
                    loaded.pop(reg, None)
            span = ranges[pc] if ranges else None
            if name in ("VSTORE", "DMA_LOAD_ANY") or name in _SCALAR_STORES:
                for slot in list(spilled):
                    if span is None or (span[0] < slot[1] and slot[0] < span[1]):
                        del spilled[slot]
                if name == "VSTORE" and span and operands["source"] in loaded:
                    spilled[span] = loaded[operands["source"]]
            elif name == "VLOAD" and span in spilled:
                loaded[operands["destination"]] = spilled[span]
            if name == "VLI_ALL":
                expected = 0xff80 if source in biases else binary_sites.get(source, (None, None, None))[2]
                if operands["immediate"] != expected:
                    raise ValueError(f"word {pc}: VLI_ALL immediate differs from verified source {source}")
                if source not in biases:
                    for half in range(2):
                        loaded[operands["destination"] + half] = source, pc, half
        if "mxu0_matmul" in mappings:
            if name == "VMATPUSH_W_MXU0":
                mxu0_weights[operands["weight_slot"]] = pc
            elif name in ("VMATMUL_MXU0", "VMATMUL_ACC_MXU0"):
                slot = operands["weight_slot"]
                if slot not in mxu0_weights:
                    raise ValueError(f"word {pc}: MXU0 product has no established physical weight slot")
                mxu0_products.append((pc, slot, mxu0_weights[slot]))
        counts[name] += 1
    for name, required in products.items():
        if counts[name] - conversions[name] != required:
            raise ValueError(f"placed graph requires {required} occurrences of {name}, emitted "
                             f"{counts[name] - conversions[name]}")
    if pack_scales is not None and pack_scales.keys() != packed.keys():
        raise ValueError("native image is missing a verified VFP8PACK source")
    if binary_sites is not None and binary_sites.keys() != binary_words.keys():
        raise ValueError("native image is missing a verified binary source")
    acknowledged = []
    if "mxu0_matmul" in mappings:
        selected = {row["consumer"]: row for row in residency}
        previous_pushes = set()
        for index, (pc, slot, push) in enumerate(mxu0_products):
            request = selected.get(index)
            if request is None:
                if push in previous_pushes:
                    raise ValueError(f"word {pc}: physical image retains an unselected MXU0 weight")
            else:
                producer_pc, producer_slot, producer_push = mxu0_products[request["producer"]]
                if (slot, push) != (producer_slot, producer_push):
                    raise ValueError(f"word {pc}: selected residency {request['id']} lost its original physical weight")
                acknowledged.append({**request, "unit": 0, "weight_slot": slot, "push_word": push,
                                     "producer_word": producer_pc, "consumer_word": pc})
            previous_pushes.add(push)
        if len(acknowledged) != len(residency):
            raise ValueError("physical image does not acknowledge every selected MXU0 weight residency")
    else:
        acknowledged = [row for row in residency if row["kind"] == "retain_rounded_partial"]
    return dict(sorted(counts.items())), acknowledged, packed, binary_words


def chain_lengths(calls):
    """The number of exponent calls in each chain, where a second operand is the result of the call before it."""
    lengths = []
    for n, op in enumerate(calls):
        _, *seed = op.operands
        if seed and (n == 0 or seed != list(calls[n - 1].results)):
            raise ValueError("an exponent seed is the result of the call before it")
        lengths[-1:] = [lengths[-1] + 1] if seed else [*lengths[-1:], 1]
    return lengths


def replay_tiles(tile_ir, shift=0):
    """Random operands for the ports of placed tiles, and the results of the tiles on them.

    The operands are random, which helps to show exchanged ports and a changed order of the K steps.
    SHIFT moves the exponents of both factors of a product, and so twice as far those of the tiles that its lanes read.
    At 16 no product of a sum cancels another, and the sums spread over three octaves below the largest one.
    """
    import numpy as np
    from merlin.compiler.frontend.ir import entry_function
    from atlas_mlir_native.reference_eval.device import penguin

    _, numerics = penguin()
    block = entry_function(parse(tile_ir)).body.block
    random = np.random.default_rng(0)
    packs = {op.operands[0]: op.attributes["scale_code"].value.data for op in block.ops
             if op_name(op) == "atlas_tile.pack_fp8"}
    # A bias row gets the exponents of the sum that it meets, which are those of the chain's scale and above. A scale
    # is a product with a literal tile.
    scaled, literals = {}, {op.results[0]: op.attributes["bits"].value.data for op in block.ops
                            if op_name(op) == "atlas_tile.splat"}
    for op in block.ops:
        if op_name(op) == "atlas_tile.bias":
            made, port = sorted(op.operands, key=block.args.__contains__)  # the chain is either operand of the sum
            bits = [] if made in block.args else [literals[v] for v in made.owner.operands if v in literals]
            scaled[port] = bits[0] >> 7 & 0xFF if bits else 127
    values = {}
    for port in block.args:
        shape = port.type.get_shape()
        sign, fraction = random.integers(0, 2, shape), random.integers(0, 128, shape)
        top = 14
        if shift == 16 and len(shape) == 2:
            row = np.arange(shape[0])[:, None]
            sign[:], top = row & 1, 15 - (row >> 1 & 1)
            fraction = 17 * (row >> 1 & 6 | fraction & 1)
        factor = lambda: np.clip(random.integers(5, 11, shape) + shift, 0, top)
        if isinstance(port.type.element_type, Float8E4M3FNType):
            values[port] = (sign << 7 | np.minimum(factor() << 3 | fraction & 7, 0x7E)).astype(np.uint8)
        else:
            # A pack divides by its scale, so its input lands on the same FP8 exponents.
            exponent = (packs[port] - 7 + factor() if port in packs
                        else scaled.get(port, 127) + random.integers(3, 11, shape) + 2 * shift)
            values[port] = (sign << 15 | np.clip(exponent, 0, 254) << 7 | fraction).astype(np.uint16)
    for op in block.ops:
        name, operands = op_name(op), [values[v] for v in op.operands]
        if name == "atlas_tile.splat":
            result = np.full(op.results[0].type.get_shape(), literals[op.results[0]], np.uint16)
        elif name == "atlas_tile.pack_fp8":
            result = numerics.to_fp8(operands[0], packs[op.operands[0]])
        elif name == "atlas_tile.mxu1_matmul":
            result = numerics.matmul("mxu1", operands[0], operands[1].T, *operands[2:])
        elif name == "atlas_tile.binary":
            result = numerics.binary(op.attributes["kind"].data, operands[0], operands[1])
        elif name == "atlas_tile.bias":
            result = numerics.binary("add", operands[0], operands[1])
        elif name == "atlas_tile.relu":
            result = numerics.unary("relu", operands[0])
        elif name == "atlas_tile.unary":
            kind = op.attributes["kind"].data
            result = numerics.unary("rcp" if kind == "recip" else kind, operands[0])
        elif name == "func.return":
            expected = [value.tobytes() for value in operands]
            break
        else:
            raise ValueError(f"no replay of {name} in a loop")
        values[op.results[0]] = result
    return [values[port].tobytes() for port in block.args], expected


def check_loop(tile_ir, image, abi):
    """Run a looped image on random operands and compare every result with a replay of its placed tiles.

    One word of a loop serves many tiles, so the words are judged by what they compute. The path of a loop does
    not depend on its data, so one run covers every round. A lane that takes the larger or the smaller of two values can
    hide one of them, so every loop runs on usual, large, small, and the largest operands. A result that is flushed,
    clamped, nearly constant, or equal to another one can hide a fault, so each result needs a run in which it passes
    the screen below.
    """
    from check_compiled_tile import _execute_penguin, _logical_output
    from atlas_mlir_native.reference_eval.device import penguin

    model, _ = penguin()
    blank = [bytes(slot["bytes"]) for slot in abi["outputs"]]
    hidden = set(range(len(blank)))
    for run, shift in enumerate((0, 8, -8, 16, 4, -4, 12, -12, -16)):
        operands, expected = replay_tiles(tile_ir, shift)
        # This is a screen and no proof. A result passes if no other one equals it, and 32 of its codes or more are
        # neither flushed nor clamped, or 32 of its words or more differ from the most common one.
        live = [len(tile) // 2 - max(Counter(memoryview(tile).cast("H")).values()) if slot["dtype"] == "bf16"
                else sum(7 < code & 127 < 126 for code in tile) for slot, tile in zip(abi["outputs"], expected)]
        seen = {n for n, tile in enumerate(expected) if live[n] >= 32 and expected.count(tile) == 1}
        if run > 3 and not hidden & seen:
            continue
        actual, timing = _execute_penguin(model.penguin_binary(), image, abi, operands, blank, model.IMAGE_MAX_CYCLES, 600)
        for index, (slot, physical, tile) in enumerate(zip(abi["outputs"], actual, expected, strict=True)):
            if _logical_output(slot, physical) != tile:
                raise ValueError(f"result {index} of the looped image differs from a replay of its placed tiles")
        hidden -= seen
        if run > 2 and not hidden:
            return timing
    n = min(hidden)
    does = "computes" if abi["outputs"][n]["dtype"] == "bf16" else "packs"
    raise CapacityError(f"no operands show whether the looped image {does} its result {n} right "
                        f"(budget=loop-check-operand-sets, limit={run + 1}, used={run + 1})")


def check_calls(design, before, after, abi):
    """Refuse an image that strict Penguin refuses, BEFORE or AFTER its transfers became calls, or whose results or moves changed.

    A wait behind a call no longer stalls. So strict Penguin runs AFTER with a NOP for each transfer and each wait first,
    and the scheduler has allowed for every longer wait, and `call_blocks` for the link that a call writes. Then it runs
    both images on random operands. Their path and addresses do not depend on data, or `call_blocks` would have kept the
    words.
    """
    from check_compiled_tile import _execute_penguin
    from atlas_mlir_native.reference_eval.device import penguin

    if (ring := check_binary(after))["status"] != "PASS":
        raise ValueError(f"with calls, {ring['reason']}")  # A transfer that is in flight at a call.
    model, found = penguin()[0], []
    nop = isa.encode(design.isa["instructions"], "ADDI", {"rd": 0, "rs1": 0, "immediate": 0})
    bare = [nop if name in ("DMA_LOAD_ANY", "DMA_STORE_ANY", "DMA_WAIT_ANY") else word
            for (name, _), (word,) in zip(decode_image(design, after), struct.iter_unpack("<I", after), strict=True)]
    inputs, outputs = ([slot.get("logical_bytes", slot["bytes"]) for slot in abi[side]] for side in ("inputs", "outputs"))
    operands, blank = [Random(index).randbytes(size) for index, size in enumerate(inputs)], [bytes(size) for size in outputs]
    for which, image in (("with calls and without transfers", struct.pack(f"<{len(bare)}I", *bare)),
                         ("before the calls", before), ("with calls", after)):
        try:
            found.append(_execute_penguin(model.penguin_binary(), image, abi, operands, blank, model.IMAGE_MAX_CYCLES, 600,
                                          strict=True))
        except Refused as error:
            raise ValueError(f"the words {which}: {error}") from None
    _, (results, old), (called, new) = found
    if results != called:
        raise ValueError("the image with calls computes something else")
    # Random bytes are often NaN, which can hide a wrong address from the results.
    moves = [Counter((row["op"], row["addr"] + at, row["vmem"] + at) for row in timing["dma"] for at in range(0, row["bytes"], HALF))
             for timing in (old, new)]
    if moves[0] != moves[1]:
        raise ValueError("the image with calls moves other bytes")


def check_gather(design, image, abi, window, scale):
    """Run a gather on images whose codes number their places, and compare every tile with the numbers of its body.

    The path of the image does not depend on its codes, so these runs show where it takes each code from, and all take the
    same cycles. Return the timing of one.
    """
    from check_compiled_tile import _execute_penguin
    from atlas_mlir_native.reference_eval.device import penguin

    if window.column_major:
        launch_link._walk(image, abi, design, copies=True)
    model, _ = penguin()
    binary = model.penguin_binary()
    for operands, expected in virtual_gather.numbered(window, scale):
        blank = [bytes([0x5d]) * len(tile) for tile in expected]
        actual, timing = _execute_penguin(binary, image, abi, operands, blank, model.IMAGE_MAX_CYCLES, 600)
        if wrong := sum(a != b for a, b in zip(actual, expected, strict=True)):
            raise ValueError(f"{wrong} tiles of the gather image differ from the windows of its body")
    return timing


def check_rounds(loop, transfers):
    """Refuse a run in which a round did not load each of its streamed tiles into the slot of its step, piece by piece."""
    base, size = loop["streamed_base"], loop["streamed_bytes"]
    pieces = [(row["addr"] - base, row["vmem"]) for row in transfers
              if row["op"] == "load" and base <= row["addr"] < base + size and row["bytes"] == HALF]
    length = loop["steps"] * TILE
    first = min((vmem for _, vmem in pieces), default=0)
    for start in range(0, size, length):
        count = length // HALF
        got, pieces = pieces[:count], pieces[count:]
        if sorted(got) != [(start + at, first + at) for at in range(0, length, HALF)]:
            raise ValueError(f"round {start // length} of the loop loads its streamed tiles into other places")
    if pieces:
        raise ValueError(f"{len(pieces)} loads of streamed tiles follow the last round")


def dense_inputs(tile_ir):
    """The inputs of placed tiles that only packs of dense rows read."""
    from merlin.compiler.frontend.ir import entry_function

    return [arg.index for arg in entry_function(parse(tile_ir)).body.block.args
            if arg.uses and all("dense_rows" in use.operation.attributes for use in arg.uses)]


def tile_entry(text):
    """The name of the function that an image computes."""
    from merlin.compiler.frontend.ir import entry_function

    return entry_function(parse(text)).sym_name.data


def lower_live(text, base, offset):
    """Generate the exponent image, the image of their powers of two, or the live pack image."""
    from merlin.compiler.frontend.ir import entry_function
    from atlas_mlir_native import virtual_quantizer

    function = entry_function(parse(text))
    entry = function.body.block
    *calls, result = entry.ops
    args, name = list(entry.args), function.sym_name.data
    results = [v for op in calls for v in op.results]
    if calls[0].results[0].type.element_type == i32:
        # Each call reduces one tile. A seed stays on the device, and the last call of a chain returns its result.
        chains = chain_lengths(calls)
        ends = [v for v, later in zip(results, [*calls[1:], None]) if later is None or len(later.operands) == 1]
        if [op.operands[0] for op in calls] != args or ends != list(result.operands):
            raise ValueError("an exponent image requires one tile per call in order and one result per chain")
        return virtual_quantizer.peaks(name, base, chains, offset)
    if results != list(result.operands) or any(v not in args for op in calls for v in op.operands):
        raise ValueError("a live quantization image requires host operands and every result in order")
    ports = ["i32" if v.type.element_type == i32 else "bf16" for v in args]
    reads = [tuple(args.index(v) for v in op.operands) for op in calls]
    if "bf16" not in ports:
        # A call whose two exponents are one reads it once.
        return virtual_quantizer.powers(name, base, len(ports), [(row[0], row[-1]) for row in reads])
    return virtual_quantizer.packs(name, base, ports, reads)


def capacity_refusal(error):
    """Only an isolated allocation error can be answered by changing the image."""
    command = error.args if isinstance(error, subprocess.CompletedProcess) else error.cmd
    if error.returncode != 1 or not any(str(arg).partition("=")[0] == "--atlas-compile" for arg in command):
        return None
    header = re.compile(r"(?:(?:(?:.*:)?[0-9]+:[0-9]+|loc\(.*\)|<unknown>(?::0)?): )?error: (.*)")
    errors = [m[1] for line in (error.stderr or "").splitlines() if (m := header.fullmatch(line.strip()))]
    return errors[0] if len(errors) == 1 and TOO_LARGE.search(errors[0]) else None


def compile_image(source: Path, context_path: Path, out: Path, binaries: Path, fallback: str | None = None) -> None:
    """Compile one image into OUT. FALLBACK says why its loop must load each tile where it uses it, and is recorded."""
    context = json.loads(context_path.read_text())
    (text, design, policy, mappings, image_mappings, products, residency, pack_scales,
     binary_sites, load_sites, biases, operands, generated, gather, transposes) = checked_input(source, context)
    geometry = TileABI.selected(design, binaries, **({"mapping": mappings[0]} if mappings else {}))
    if any(TileABI.selected(design, binaries, mapping=mapping) != geometry for mapping in mappings[1:]):
        raise ValueError("Atlas mappings disagree on their native tile ABI")
    if context.get("atlas_placement") == "onchip":
        geometry = replace(geometry, input_base=SOC.memory_region("atlas_data").base)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"output directory must be empty: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    opt, emit = (binaries.resolve() / tool for tool in ("atlas-opt", "atlas-emit"))
    with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as tmp:
        work = Path(tmp) / "output"
        work.mkdir()
        if out.exists():
            work.chmod(out.stat().st_mode & 0o7777)
        # Parse exactly the bytes whose digest accompanies the device image.
        (work / "input.mlir").write_text(text)
        passes = []

        def lower(src, dest, names, retry=False):
            debug_info = ["--mlir-print-debuginfo"] if pack_scales or binary_sites or transposes else []
            run = subprocess.run([opt, *debug_info, *(f"--{name}" for name in names),
                                  src, "-o", dest], cwd=work, stderr=subprocess.PIPE, text=True)
            if retry and (why := capacity_refusal(run)):
                return why
            sys.stderr.write(run.stderr)
            run.check_returncode()
            passes.extend(name.partition("=")[0] for name in names)

        tile_ir, group = lower_placed_tiles(text, mappings)
        (work / "tile.mlir").write_text(tile_ir)
        passes.append("convert-merlin-input-to-atlas-tile")
        options = f"abi-report=abi.json window-base={geometry.input_base} share-inputs=true"
        options += " slot-loads=true" * (fallback is None)
        if generated or gather:
            offset = -design.software["programming"]["scaled_pack_headroom"]
            virtual, abi = (virtual_gather.program(tile_entry(tile_ir), geometry.input_base, *gather,
                                                   packed=context.get("atlas_pack_gathers", False)) if gather
                            else lower_live(tile_ir, geometry.input_base, offset))
            (work / "virtual.mlir").write_text(virtual)
            passes.append("lower-atlas-tile-to-virtual")
        else:
            lower("tile.mlir", "virtual.mlir", [f"lower-atlas-tile-to-virtual={options}"])
            abi = json.loads((work / "abi.json").read_text())
        looped = "loop" in abi  # a product rectangle or a gather, with its ports at the addresses that its loops walk
        # A loop that loads its streamed tiles into slots pays only with load-atlas-lines below. Without it, or if it
        # does not fit, the loop loads each tile where it uses it.
        # Each operation starts a line, so a name or a location with this text does not count.
        slotted = looped and fallback is None and any(
            line.partition(" = ")[2].startswith('"atlas.virtual_dma_load_slot"(')
            for line in (work / "virtual.mlir").read_text().split("\n"))

        def plain_loop(reason):
            compile_image(source, context_path, out, binaries, fallback=reason)

        if slotted and abi["loop"]["streamed_bytes"] > LINE_LOADED_BYTES:
            return plain_loop("the loop of short loads has more passes than the check of its channels can follow")
        abi["geometry"] = asdict(geometry)
        if operands is not None:
            abi["mxu0_operands"] = operands
        lower("virtual.mlir", "optimized.mlir", [p.name for p in policy.passes if p.after == "tile"])
        machine_passes = [p.name for p in policy.passes if p.after == "isa"]
        conversion = next(step.pass_name for step in policy.manifest.conversions if step.source == "tile")
        # The board erratum rules out MXU FP8 pop, including layout-only copies.
        if not MXU_FP8_POP:
            conversion += "=mxu-pack-relayout=false"
        if why := lower("optimized.mlir", "machine.mlir", [conversion, *machine_passes], retry=slotted):
            return plain_loop(f"the native conversion refuses the loop with loads into slots: {why}")
        if slotted:
            # One loop of short commands loads all streamed tiles of a round. A failure of this step is a fault in it.
            lower("machine.mlir", "lines.mlir", ["load-atlas-lines"])
            (work / "lines.mlir").replace(work / "machine.mlir")
        image = subprocess.check_output([emit, "--raw-le32", "machine.mlir"], cwd=work)
        if not image:
            raise ValueError("native emitter returned no instructions")
        sites = None
        if slotted:
            if kept := re.search(r'atlas\.line_loads_kept = "([^"]*)"', (work / "machine.mlir").read_text()):
                return plain_loop(kept[1])
            if len(image) > geometry.imem_bytes:
                return plain_loop("the words with the loop of short loads exceed the instruction memory")
            abi["loop"]["streamed_transfer_bytes"] = HALF
        if looped:
            # The static counts and sites describe straight-line words. A loop is run instead.
            products, pack_scales, binary_sites = {}, None, None
        if gather and gather[0].horizontal:
            # The transpose belongs to the gather, whose full byte map is verified by check_gather.
            products, transposes = {"VTRPOSE_XLU": gather[0].tiles[2]}, None
        if pack_scales or binary_sites or transposes:
            word_map = json.loads(subprocess.check_output([emit, "--map-json", "machine.mlir"], cwd=work))
            sites = vector_sites(word_map, image)
        counts, acknowledged, packed, binary_words = check_image(
            design, image, products, mappings=mappings, residency=residency, pack_scales=pack_scales,
            binary_sites=binary_sites, load_sites=load_sites, biases=biases, sites=sites,
            transposes=transposes,
        )
        # The size comes before the run of a loop, which would end past the memory with another text.
        if len(image) > geometry.imem_bytes:
            raise CapacityError("emitted image exceeds selected instruction memory capacity "
                                f"(budget=imem-bytes, limit={geometry.imem_bytes}, used={len(image)})")
        # A transfer of a block becomes a call of a routine with short commands. The lines of DRAM make it
        # pay, so an image whose tiles never leave the chip keeps its words. Then try to share repeated runs.
        called = places = None
        if context.get("atlas_placement") != "onchip":
            after, called, places = call_blocks(design, image)
            if len(after) > geometry.imem_bytes:
                called, places = "the words with calls exceed the instruction memory", None
            elif places is not None:
                check_blocks(design, image, alone := after)
                after, runs, moved = call_runs(design, alone, geometry.input_base)
                check_runs(design, alone, after)
                called = {name: [moved[pc] for pc in called[name]] for name in called} | {"runs": runs}
                places = [moved[pc] for pc in places]
                check_calls(design, image, after, abi)
        if places is not None:
            called, image = {**called, "calls": len(called["calls"]), "words_before": len(image) // 4}, after
            counts = dict(sorted(Counter(name for name, _ in decode_image(design, image)).items()))
            for row in (*acknowledged, *packed.values(), *binary_words.values()):
                row.update({key: places[value] for key, value in row.items() if key == "word" or key.endswith("_word")})
        if gather:
            abi["loop"]["cycles"] = check_gather(design, image, abi, *gather[:2])["cycles"]
        elif looped:
            # The model charges each short load, so a loop can pass its cycle limit only for that. It is refused here.
            timing = check_loop((work / "tile.mlir").read_text(), image, abi)
            abi["loop"]["cycles"] = timing["cycles"]
            if slotted:
                check_rounds(abi["loop"], timing["dma"])
        dma = check_binary(image)
        if dma["status"] != "PASS":
            raise ValueError(f"DMA ring order check failed at word {dma['word']}: {dma['reason']}")
        require_floors(design, image)
        identity = ({"mapping": image_mappings[0]} if len(image_mappings) == 1
                    else {"mappings": list(image_mappings)})
        publication = publish_image(work, text.encode(), context, design.name, code=image, abi=abi,
                                    metadata={**identity, "format": "raw-le32", "word_count": len(image) // 4})
        publication["device_image"]["instruction_counts"] = counts
        record = {
            "schema": "merlin.oot.compile", **publication, "passes": passes, "knobs": policy.knob_values(),
            "selected_weight_residency": [row["id"] for row in residency if row["kind"] == "retain_weight"],
            "physical_weight_residency": [row for row in acknowledged if row["kind"] == "retain_weight"],
            "physical_partial_residency": [row for row in acknowledged if row["kind"] == "retain_rounded_partial"],
            "stages": [{"level": "tile", "ir": "tile.mlir"}, {"level": "isa", "ir": "machine.mlir"}],
        }
        if fallback is not None:
            record["loop_fallback"] = fallback
        if called:
            # The machine IR stands for the words before this step.
            record["transfer_calls_kept" if places is None else "transfer_calls"] = called
        if group is not None:
            record["connected_image"] = group
        if dense := dense_inputs(tile_ir):
            record["dense_inputs"] = dense
        scales = {k: v for k, v in binary_words.items() if binary_sites[k][0] == "VMUL_BF16" and "load_word" in v}
        if scales:
            record["physical_scale_immediates"] = scales
        if packed:
            record["physical_pack_scales"] = packed
        (work / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
        work.replace(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path)
    args = parser.parse_args()
    try:
        compile_image(args.input, args.context, args.out, args.native_bin or bin_dir(ROOT))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        # Merlin keeps the last two lines containing "error", which may both quote the source.
        if isinstance(error, subprocess.CalledProcessError) and (why := capacity_refusal(error)):
            sys.exit(f"{CAPACITY_ERROR}{why}")
        if isinstance(error, CapacityError):
            sys.exit(f"{CAPACITY_ERROR}{error}")
        reason = " | ".join(line.strip() for line in str(error).splitlines() if line.strip())
        if not reason:
            last = traceback.extract_tb(error.__traceback__)[-1]
            reason = f"no text, raised in {last.name} at {last.filename}:{last.lineno}"
        sys.exit(f"Atlas compile error in {args.input}: {type(error).__name__}: {reason}")


if __name__ == "__main__":
    main()
