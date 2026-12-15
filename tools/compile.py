"""Compile a checked Merlin tile SSA program into a native Atlas device image."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check_delay_floors import check_image
from check_dma_ring import check_binary
from merlin.compiler.frontend.ir import op_name, parse
from merlin.compiler.interface import verify
from merlin.compiler.interface.tiles import REUSE, ROW, TILE, contract_digest, reference_recipe
from merlin.contracts import load_design
from merlin.contracts.machine import isa_digest
from merlin.oot.repository import hooks

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "python"))
from atlas_mlir_native.device_image import load_policy, virtual_to_image
from atlas_mlir_native.soc import SOC
from atlas_mlir_native.tile_abi import TileABI


def checked_input(source: Path, context: dict):
    if context.get("schema") != hooks.CONTEXT_SCHEMA or context.get("input") != "merlin_iface":
        raise ValueError("expected a merlin.oot.context for merlin_iface")
    selected = context.get("designs", {}).get("atlas")
    if not selected:
        raise ValueError("missing Atlas design in the compile context")
    design = load_design(Path(selected))
    text = source.read_bytes().decode("utf-8")
    module = parse(text)
    module.verify()
    verify(module, [design])
    tiles = [op for op in module.walk() if op_name(op) in (TILE, ROW)]
    if not tiles:
        raise ValueError("input has no placed tiles")
    policy = load_policy(ROOT)
    if hooks.refused_dispatches(policy.manifest, text):
        raise ValueError("unsupported Atlas dispatch or tile mapping")
    if context.get("knobs", {}) != policy.knob_values():
        raise ValueError("unsupported OOT knob selection")
    mappings = {tile.attributes["mapping"].data for tile in tiles}
    if len(mappings) != 1 or not mappings.issubset(policy.manifest.tile_mappings):
        raise ValueError("a native image requires a single admitted Atlas tile mapping")
    mapping_id, = mappings
    recipe = context.get("quantization")
    if mapping_id == "mxu0_matmul" and not recipe:
        raise ValueError("MXU0 requires the admitted raw finite FP8 recipe")
    if recipe:
        body = recipe.get("recipe", recipe)
        pins = ("design_sha256", "contract_sha256", "mapping")
        if any(body.get(pin) != tile.attributes[pin].data for tile in tiles for pin in pins):
            raise ValueError("quantization recipe and tile program select different contracts")
    errors = hooks.admit_recipe(policy.schemes, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    mapping = design.software["mappings"][mapping_id]
    if mapping["operation"] == "row_reduction":
        if (len(tiles) != 1 or not recipe or body != reference_recipe(design, mapping_id)
                or REUSE in module.attributes):
            raise ValueError("a standalone row requires its exact numerical recipe and no reuse")
        return text, design, policy, mapping_id, None, [], module
    roles = {stage["role"]: stage["instruction"] for stage in mapping["stages"]}
    expected = Counter({roles["first_product"]: 0, roles["next_product"]: 0})
    expected.update(roles["next_product" if len(tile.operands) == 3 else "first_product"] for tile in tiles)
    requests = module.attributes.get(REUSE)
    residency = [{"id": row.data["id"].data, "kind": row.data["kind"].data, "producer": row.data["producer"].value.data,
                  "consumer": row.data["consumer"].value.data} for row in requests] if requests is not None else []
    if mapping_id == "mxu0_matmul":
        expected[roles["load_weights"]] = len(tiles) - len(residency)
    if tiles[0].attributes["contract_sha256"].data == contract_digest(design, mapping_id):
        selected = {row["producer"] for row in residency if row["kind"] == "retain_rounded_partial"}
        expected[roles["load_seed"]] = sum(len(tile.operands) == 3 for tile in tiles) - len(selected)
        expected[roles["readout"]] = len(tiles) - len(selected)
    return text, design, policy, mapping_id, expected, residency, module


def compile_image(source: Path, context_path: Path, out: Path, binaries: Path) -> None:
    context = json.loads(context_path.read_text())
    text, design, policy, mapping, products, residency, module = checked_input(source, context)
    row = products is None
    if not row:
        geometry = TileABI.selected(design, binaries, mapping=mapping)
    readout = context.get("atlas_authored_readout")
    load_sides = context.get("atlas_load_sides", 0)
    tile_count = context.get("atlas_tile_count", 1)
    if readout not in (None, "partial", "scale", "bias", "qk_scale"):
        raise ValueError("unsupported authored contraction readout")
    if type(load_sides) is not int or not 0 <= load_sides <= 3 or (load_sides and readout is None):
        raise ValueError("unsupported authored side load mask")
    if type(tile_count) is not int or tile_count < 1 or (tile_count > 1 and readout is None):
        raise ValueError("unsupported authored tile count")
    if row and (readout is not None or load_sides or tile_count != 1):
        raise ValueError("a row has no contraction readout or side loads")
    if not row and context.get("atlas_placement") == "onchip":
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

        tile_input = "input.mlir"
        if any(op_name(op) == "merlin_iface.dispatch" for op in module.walk()):
            from merlin.compiler.frontend.ir import entry_function, print_generic
            from merlin.compiler.interface.tiles import inline_chains
            from xdsl.rewriter import Rewriter

            function = entry_function(module)
            if [op_name(op) for op in function.body.block.ops] != ["merlin_iface.dispatch", "func.return"]:
                raise ValueError("one raw tile chain is required per image")
            Rewriter.replace_op(function, inline_chains(function))
            module.verify()
            verify(module, [design])
            tile_input = "chain.mlir"
            (work / tile_input).write_text(print_generic(module))
        lower(tile_input, "tile.mlir", ["convert-merlin-input-to-atlas-tile"],
              ["--allow-unregistered-dialect"])
        abi_path = work / "abi.json"
        if row:
            from atlas_mlir_native.reduction_mapping import compile_tile

            report, abi = compile_tile(work / "tile.mlir", design, binaries, work / "row",
                                       onchip=context.get("atlas_placement") == "onchip")
            if abi["mapping"] != mapping:
                raise ValueError("native tile differs from the selected row")
            abi_path.write_text(json.dumps(abi, indent=2) + "\n")
            for name in ("program.bin", "machine.mlir", "llvm.mlir"):
                (work / "row" / name).replace(work / name)
            image = (work / "program.bin").read_bytes()
            counts, acknowledged = report["instruction_counts"], []
            passes.extend(report["passes"])
        else:
            options = f"abi-report=abi.json window-base={geometry.input_base}"
            if readout is not None:
                options += f" authored-readout={readout} load-sides={load_sides} tile-count={tile_count}"
            lower("tile.mlir", "virtual.mlir", [f"lower-atlas-tile-to-virtual={options}"])
            abi = json.loads(abi_path.read_text())
            input_bytes = (sum(port["bytes"] for port in abi["inputs"]) if readout is not None
                           else len(abi["inputs"]) * geometry.result_bytes)
            # A packed DDR image addresses each operand and result frame by DMA through
            # private staging, so only the image gate's deployment memory bounds it.
            windowed = readout is None or context.get("atlas_placement") == "onchip"
            if windowed and (input_bytes > geometry.input_slots * geometry.result_bytes
                             or len(abi["outputs"]) > geometry.output_slots):
                raise ValueError("tile boundary exceeds the selected design and native allocator window")
            if readout in ("scale", "bias", "qk_scale"):
                # Each independent output tile applies its own terminal readout; a
                # streamed image emits its per-tile body once inside the counted loop.
                results = len(abi["outputs"]) // tile_count
                products["VMUL_BF16"] = results
                products["VADD_BF16"] = results * int(readout == "bias")
            abi["geometry"] = asdict(geometry)
            abi_path.write_text(json.dumps(abi, indent=2) + "\n")
            image, words, counts, acknowledged = virtual_to_image(work, lower, emit, design, policy, products, geometry,
                                                                  check_binary, check_image, mapping=mapping,
                                                                  residency=residency)
        record = {
            "schema": "merlin.oot.compile", "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "design_sha256": design.sha256, "mapping": mapping, "passes": passes, "knobs": policy.knob_values(),
            "selected_weight_residency": [row["id"] for row in residency if row["kind"] == "retain_weight"],
            "physical_weight_residency": [row for row in acknowledged if row["kind"] == "retain_weight"],
            "physical_partial_residency": [row for row in acknowledged if row["kind"] == "retain_rounded_partial"],
            "stages": [{"level": "tile", "ir": "tile.mlir"}, {"level": "isa", "ir": "machine.mlir"},
                       {"level": "llvm", "ir": "llvm.mlir"}],
            "device_image": {"path": "program.bin", "abi": "abi.json", "word_count": len(image) // 4,
                             "sha256": hashlib.sha256(image).hexdigest(),
                             "abi_sha256": hashlib.sha256(abi_path.read_bytes()).hexdigest(),
                             "isa_sha256": isa_digest(design), "instruction_counts": counts},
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
