"""Compile a checked Merlin tile SSA program into a native Atlas device image."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from check_dma_ring import check_binary
from merlin.compiler.frontend.ir import context as ir_context, op_name, parse, print_generic
from merlin.compiler.interface import verify
from merlin.compiler.interface.tiles import PINS, REUSE, contract_digest, recipe_members
from merlin.contracts import isa, load_design
from merlin.contracts.forbidden import forbidden
from merlin.oot.repository import hooks, manifest
from merlin.runtime.device_image import publish_image
from xdsl.dialects.builtin import UnitAttr
from xdsl.rewriter import Rewriter

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "python"))
from atlas_mlir_native.soc import SOC
from atlas_mlir_native.tile_abi import TileABI


def checked_input(source: Path, context: dict):
    if context.get("schema") != hooks.CONTEXT_SCHEMA or context.get("input") not in manifest.PLACED_INPUTS:
        raise ValueError("expected a merlin.oot.context for placed MLIR")
    selected = context.get("designs", {}).get("atlas")
    if not selected:
        raise ValueError("missing Atlas design in the compile context")
    design = load_design(Path(selected))
    text = source.read_bytes().decode("utf-8")
    module = parse(text)
    module.verify()
    from merlin.compiler.placement import outlined

    placed = outlined.UNITS in module.attributes
    if placed:
        outlined.verify(module, [design])
        dispatches = outlined.dispatches(module)
        if any(getattr(row.attributes.get("kind"), "data", None) != "tile" for row in dispatches):
            raise ValueError("Atlas device images require a tile computation at every placed call")
        tiles = [(row.call, row.attributes) for row in dispatches]
    else:
        verify(module, [design])
        tiles = [(op, op.attributes) for op in module.walk() if op_name(op) == "merlin_iface.tile"]
    if not tiles:
        raise ValueError("input has no placed tile contractions")
    policy = hooks.load(ROOT, manifest.load(ROOT))
    if policy.problems:
        raise ValueError(str(policy.problems))
    if context.get("knobs", {}) != policy.knob_values():
        raise ValueError("unsupported OOT knob selection")
    by_mapping = {}
    for tile, attrs in tiles:
        by_mapping.setdefault(attrs["mapping"].data, []).append((tile, attrs))
    mappings = tuple(by_mapping)
    if set(mappings) - set(policy.manifest.tile_mappings) or len(mappings) > 1 and not placed:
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
    requests = module.attributes.get(outlined.REUSE if placed else REUSE)
    residency = [{"id": row.data["id"].data, "kind": row.data["kind"].data, "producer": row.data["producer"].value.data,
                  "consumer": row.data["consumer"].value.data} for row in requests] if requests is not None else []
    if len(mappings) > 1 and residency:
        raise ValueError("mixed Atlas matrix images require materialized residency boundaries")
    expected = Counter()
    for mapping_id, dispatched in by_mapping.items():
        mapping = design.software["mappings"][mapping_id]
        roles = {stage["role"]: stage["instruction"] for stage in mapping["stages"]}
        expected.update({roles["first_product"]: 0, roles["next_product"]: 0})
        expected.update(roles["next_product" if len(tile.operands) == 3 else "first_product"]
                        for tile, _ in dispatched)
        if mapping_id == "mxu0_matmul":
            expected[roles["load_weights"]] = len(dispatched) - len(residency)
        elif dispatched[0][1]["contract_sha256"].data == contract_digest(design, mapping_id):
            selected = {row["producer"] for row in residency if row["kind"] == "retain_rounded_partial"}
            expected[roles["load_seed"]] = sum(len(tile.operands) == 3 for tile, _ in dispatched) - len(selected)
            expected[roles["readout"]] = len(dispatched) - len(selected)
    return text, design, policy, mappings, expected, residency, placed


def lower_placed_tiles(text, mappings):
    from merlin.compiler.frontend.ir import entry_function
    from merlin.compiler.placement import outlined

    module = parse(text)
    dispatches = outlined.dispatches(module)
    entry = entry_function(module)
    if list(entry.body.block.ops) != [*(row.call for row in dispatches), entry.body.block.last_op]:
        raise ValueError("a device image requires one straight-line region of placed Atlas tiles")
    module.attributes.pop(outlined.UNITS)
    if (requests := module.attributes.pop(outlined.REUSE, None)) is not None:
        module.attributes["atlas.tile_reuse"] = requests
    if "mxu1_matmul" in mappings:
        module.attributes["atlas.explicit_partial_residency"] = UnitAttr()
    context = ir_context()
    for dispatch in dispatches:
        op = dispatch.call
        operation = context.get_op(f"atlas_tile.{dispatch.mapping}")
        Rewriter.replace_op(op, operation.create(operands=op.operands, result_types=op.result_types))
        Rewriter.erase_op(dispatch.function)
    return print_generic(module)


def check_image(design, image, products, *, mappings, residency):
    modes = design.isa["instructions"]
    disallowed = forbidden(design)
    counts = Counter()
    if len(image) % 4:
        raise ValueError("native image has a partial instruction word")
    mxu0_weights, mxu0_resets = {}, []
    for pc, (word,) in enumerate(struct.iter_unpack("<I", image)):
        name, operands = isa.decode(modes, word)
        if name in disallowed:
            raise ValueError(disallowed[name].why())
        if isa.encode(modes, name, operands) != word:
            raise ValueError(f"native word {word:08x} differs from the declared encoding of {name}")
        if "mxu0_matmul" in mappings:
            if name == "VMATPUSH_W_MXU0":
                mxu0_weights[operands["weight_slot"]] = pc
            elif name == "VMATMUL_MXU0":
                slot = operands["weight_slot"]
                if slot not in mxu0_weights:
                    raise ValueError(f"word {pc}: MXU0 product has no established physical weight slot")
                mxu0_resets.append((pc, slot, mxu0_weights[slot]))
        counts[name] += 1
    for name, required in products.items():
        if counts[name] != required:
            raise ValueError(f"placed graph requires {required} occurrences of {name}, emitted {counts[name]}")
    acknowledged = []
    if "mxu0_matmul" in mappings:
        selected = {row["consumer"]: row for row in residency}
        previous_pushes = set()
        for index, (pc, slot, push) in enumerate(mxu0_resets):
            request = selected.get(index)
            if request is None:
                if push in previous_pushes:
                    raise ValueError(f"word {pc}: physical image retains an unselected MXU0 weight")
            else:
                producer_pc, producer_slot, producer_push = mxu0_resets[request["producer"]]
                if (slot, push) != (producer_slot, producer_push):
                    raise ValueError(f"word {pc}: selected residency {request['id']} lost its original physical weight")
                acknowledged.append({**request, "unit": 0, "weight_slot": slot, "push_word": push,
                                     "producer_word": producer_pc, "consumer_word": pc})
            previous_pushes.add(push)
    else:
        acknowledged = [row for row in residency if row["kind"] == "retain_rounded_partial"]
    return dict(sorted(counts.items())), acknowledged


def compile_image(source: Path, context_path: Path, out: Path, binaries: Path) -> None:
    context = json.loads(context_path.read_text())
    text, design, policy, mappings, products, residency, placed = checked_input(source, context)
    geometry = TileABI.selected(design, binaries, mapping=mappings[0])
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

        def lower(src, dest, names, flags=()):
            subprocess.run([opt, *flags, *(f"--{name}" for name in names),
                            src, "-o", dest], cwd=work, check=True)
            passes.extend(name.partition("=")[0] for name in names)

        if placed:
            (work / "tile.mlir").write_text(lower_placed_tiles(text, mappings))
            passes.append("convert-merlin-input-to-atlas-tile")
        else:
            lower("input.mlir", "tile.mlir", ["convert-merlin-input-to-atlas-tile"],
                  ["--allow-unregistered-dialect"])
        lower("tile.mlir", "virtual.mlir",
              [f"lower-atlas-tile-to-virtual=abi-report=abi.json window-base={geometry.input_base}"])
        abi_path = work / "abi.json"
        abi = json.loads(abi_path.read_text())
        if len(abi["inputs"]) > geometry.input_slots or len(abi["outputs"]) > geometry.output_slots:
            raise ValueError("tile boundary exceeds the selected design and native allocator window")
        abi["geometry"] = asdict(geometry)
        lower("virtual.mlir", "optimized.mlir", [p.name for p in policy.passes if p.after == "tile"])
        machine_passes = [p.name for p in policy.passes if p.after == "isa"]
        conversion = next(step.pass_name for step in policy.manifest.conversions if step.source == "tile")
        lower("optimized.mlir", "machine.mlir", [conversion, *machine_passes])
        image = subprocess.check_output([emit, "--raw-le32", "machine.mlir"], cwd=work)
        if not image:
            raise ValueError("native emitter returned no instructions")
        counts, acknowledged = check_image(design, image, products, mappings=mappings, residency=residency)
        if len(image) > geometry.imem_bytes:
            raise ValueError("emitted image exceeds selected instruction memory capacity")
        dma = check_binary(image)
        if dma["status"] != "PASS":
            raise ValueError(f"DMA ring order check failed at word {dma['word']}: {dma['reason']}")
        identity = {"mapping": mappings[0]} if len(mappings) == 1 else {"mappings": list(mappings)}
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
        (work / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
        work.replace(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path, default=os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin"))
    args = parser.parse_args()
    try:
        compile_image(args.input, args.context, args.out, args.native_bin)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Atlas compile error: {error}")


if __name__ == "__main__":
    main()
