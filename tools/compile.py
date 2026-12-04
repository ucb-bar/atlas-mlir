"""Compile a checked Merlin tile SSA program into a native Atlas device image."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from check_dma_ring import check_binary
from merlin.compiler.frontend.ir import op_name, parse
from merlin.compiler.interface.tiles import verify_tile
from merlin.contracts import isa, load_design
from merlin.contracts.forbidden import forbidden
from merlin.contracts.machine import isa_digest
from merlin.oot.repository import hooks, manifest

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT / "python"))
from atlas_mlir_native.soc import SOC
from atlas_mlir_native.tile_abi import TileABI
from atlas_mlir_native.tile_groups import IMAGE_POLICY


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
    tiles = [op for op in module.walk() if op_name(op) == "merlin_iface.tile"]
    if not tiles:
        raise ValueError("input has no placed tile contractions")
    for tile in tiles:
        verify_tile(tile, design)
    policy = hooks.load(ROOT, manifest.load(ROOT))
    if policy.problems:
        raise ValueError(str(policy.problems))
    if context.get("knobs", {}) != policy.knob_values():
        raise ValueError("unsupported OOT knob selection")
    recipe = context.get("quantization")
    if recipe:
        body = recipe.get("recipe", recipe)
        pins = ("design_sha256", "contract_sha256", "mapping")
        if any(body.get(pin) != tile.attributes[pin].data for tile in tiles for pin in pins):
            raise ValueError("quantization recipe and tile program select different contracts")
    errors = hooks.admit_recipe(policy.schemes, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    products = Counter()
    for tile in tiles:
        mapping = design.software["mappings"][tile.attributes["mapping"].data]
        roles = {stage["role"]: stage["instruction"] for stage in mapping["stages"]}
        for role in ("first_product", "next_product"):
            products.setdefault(roles[role], 0)
        products[roles["next_product" if len(tile.operands) == 3 else "first_product"]] += 1
    return text, design, policy, products


def checked_image(design, words, products):
    modes = design.isa["instructions"]
    disallowed = forbidden(design)
    counts = Counter()
    image = bytearray()
    for encoded in words:
        word = int(encoded, 16)
        name, operands = isa.decode(modes, word)
        if name in disallowed:
            raise ValueError(disallowed[name].why())
        if isa.encode(modes, name, operands) != word:
            raise ValueError(f"native word {word:08x} differs from the declared encoding of {name}")
        counts[name] += 1
        image.extend(struct.pack("<I", word))
    for name, required in products.items():
        if counts[name] != required:
            raise ValueError(f"placed graph requires {required} occurrences of {name}, emitted {counts[name]}")
    return image, dict(sorted(counts.items()))


def compile_image(source: Path, context_path: Path, out: Path, binaries: Path) -> None:
    context = json.loads(context_path.read_text())
    image_policy = context.get("atlas_image_policy")
    if image_policy not in (None, IMAGE_POLICY):
        raise ValueError("unsupported Atlas native image policy")
    packed_inputs = context.get("atlas_packed_inputs", False)
    if type(packed_inputs) is not bool or (packed_inputs and image_policy != IMAGE_POLICY):
        raise ValueError("packed FP8 ports require the grouped explicit-DMA image policy")
    banked_staging = context.get("atlas_banked_dma_staging", False)
    if type(banked_staging) is not bool or (banked_staging and image_policy != IMAGE_POLICY):
        raise ValueError("banked DMA staging requires a grouped scheduled image")
    trim_prefills = context.get("atlas_trim_dma_prefills", False)
    if type(trim_prefills) is not bool or (trim_prefills and image_policy != IMAGE_POLICY):
        raise ValueError("partial DMA prefill trimming requires a grouped scheduled image")
    relative_literals = context.get("atlas_relative_scalar_literals", False)
    if type(relative_literals) is not bool or (relative_literals and image_policy != IMAGE_POLICY):
        raise ValueError("relative scalar literals require a grouped scheduled image")
    text, design, policy, products = checked_input(source, context)
    geometry = TileABI.selected(design, binaries)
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

        lower("input.mlir", "tile.mlir", ["convert-merlin-input-to-atlas-tile"],
              ["--allow-unregistered-dialect"])
        frame = context.get("atlas_continuation_frame")
        frame_bytes = geometry.input_slots * geometry.result_bytes
        input_base = geometry.input_base
        if frame is not None:
            if (not packed_inputs or context.get("atlas_activation_prefix") is not None
                    or context.get("atlas_reset_output_offset", 0) or context.get("atlas_placement") == "onchip"
                    or not isinstance(frame, dict) or set(frame) != {"index", "seed_offset"}
                    or type(frame["index"]) is not int or frame["index"] not in (0, 1)
                    or type(frame["seed_offset"]) is not int or not 0 < frame["seed_offset"] < frame_bytes):
                raise ValueError("invalid packed full-row continuation frame")
            input_base += frame["index"] * frame_bytes
        boundary_options = f"abi-report=abi.json window-base={input_base}"
        if frame is not None:
            other_base = geometry.input_base + (1 - frame["index"]) * frame_bytes
            boundary_options += f" output-base={other_base + frame['seed_offset']}"
        output_offset = context.get("atlas_reset_output_offset", 0)
        if (type(output_offset) is not int or output_offset < 0 or output_offset % geometry.register_bytes
                or output_offset > geometry.input_slots * geometry.result_bytes
                or output_offset and (not packed_inputs or image_policy != IMAGE_POLICY)):
            raise ValueError("invalid grouped reset output offset")
        if output_offset:
            boundary_options += f" output-offset={output_offset}"
        if packed_inputs:
            boundary_options += " pack-fp8-inputs=true"
        lower("tile.mlir", "virtual.mlir", [f"lower-atlas-tile-to-virtual={boundary_options}"])
        abi_path = work / "abi.json"
        abi = json.loads(abi_path.read_text())
        # Bound the entire input window before specializing any short transfers.
        reserved = sum(p["bytes"] if packed_inputs else geometry.result_bytes for p in abi["inputs"])
        if reserved > geometry.input_slots * geometry.result_bytes or len(abi["outputs"]) > geometry.output_slots:
            raise ValueError("tile boundary exceeds the selected design and native allocator window")
        if output_offset and (any(p["dtype"] != "fp8_e4m3fn" for p in abi["inputs"])
                              or output_offset < reserved
                              or output_offset + len(abi["outputs"]) * geometry.result_bytes > geometry.input_slots * geometry.result_bytes):
            raise ValueError("reset outputs must fit the consumer seed window beyond all producer inputs")
        if frame is not None:
            count = len(abi["outputs"])
            args = abi["inputs"]
            if (count < 2 or len(args) <= count or any(p["dtype"] != "fp8_e4m3fn" for p in args[:-count])
                    or any(p["dtype"] != "bf16" for p in args[-count:])
                    or sum(p["bytes"] for p in args[:-count]) != frame["seed_offset"]):
                raise ValueError("continuation frames require matching packed operands and trailing BF16 seeds")
        prefix = context.get("atlas_activation_prefix")
        pack_rows = context.get("atlas_pack_activation_rows", False)
        if type(pack_rows) is not bool or (pack_rows and (not packed_inputs or prefix is None)):
            raise ValueError("packed activation rows require a grouped prefix with packed FP8 inputs")
        compact_results = context.get("atlas_compact_results", False)
        if type(compact_results) is not bool or (compact_results and prefix is None):
            raise ValueError("compact result rows require a grouped activation prefix")
        if prefix is not None:
            if (image_policy != IMAGE_POLICY or not isinstance(prefix, dict) or set(prefix) != {"slots", "rows"}
                    or any(type(v) is not int for v in prefix.values())
                    or not 0 < prefix["rows"] < geometry.tile_m or not 0 < prefix["slots"] <= len(abi["inputs"])):
                raise ValueError("invalid grouped activation prefix")
            prefix_bytes = prefix["rows"] * geometry.tile_k
            for index, port in enumerate(abi["inputs"][:prefix["slots"]]):
                if port["dtype"] != "fp8_e4m3fn" or port["layout"] != "row_major" or port["bytes"] != geometry.register_bytes:
                    raise ValueError("activation prefix requires full row-major FP8 input slots")
                if pack_rows:
                    port["address"] = geometry.input_base + index * prefix_bytes
                port["bytes"] = prefix_bytes
                port["zero_padded_rows"] = geometry.tile_m - prefix["rows"]
            if compact_results:
                seed_bytes, output_bytes = geometry.compact_result_sizes(prefix["rows"])
                seeds = [port for port in abi["inputs"] if port["dtype"] == "bf16"]
                for port in [*seeds, *abi["outputs"]]:
                    if (port["dtype"], port["layout"], port["bytes"]) != ("bf16", "bf16_column_halves", geometry.result_bytes):
                        raise ValueError("compact rows require native BF16 column halves")
                for port in seeds:
                    port["bytes"] = seed_bytes
                for port in abi["outputs"]:
                    port.update(layout="bf16_compact_column_halves", bytes=output_bytes)
        abi["geometry"] = asdict(geometry)
        abi_path.write_text(json.dumps(abi, indent=2) + "\n")
        optimizations = [p.name for p in policy.passes]
        if image_policy == IMAGE_POLICY:
            optimizations.append("reuse-atlas-immutable-operands")
        lower("virtual.mlir", "optimized.mlir", optimizations)
        scheduled_input = "optimized.mlir"
        if prefix is not None:
            scheduled_input = "boundary.mlir"
            options = f"fp8-prefix-slots={prefix['slots']} fp8-prefix-bytes={prefix_bytes}"
            if pack_rows:
                options += " pack-fp8-prefix=true"
            if compact_results:
                options += " compact-bf16-rows=true"
            lower("optimized.mlir", scheduled_input, [f"lower-atlas-virtual-boundary-to-dma={options}"])
        scheduling = f"schedule={'true' if image_policy == IMAGE_POLICY else 'false'}"
        if trim_prefills:
            scheduling += " trim-dma-prefills=true"
        if banked_staging:
            scheduling += " banked-dma-staging=true"
        if relative_literals:
            scheduling += " relative-scalar-literals=true"
        lower(scheduled_input, "machine.mlir", [f"atlas-compile-deployment={scheduling}"])
        lower("machine.mlir", "llvm.mlir", ["convert-atlas-to-llvm"])
        words = subprocess.check_output([emit, "machine.mlir"], cwd=work, text=True).splitlines()
        image, counts = checked_image(design, words, products)
        if not image:
            raise ValueError("native emitter returned no instructions")
        if len(image) > geometry.imem_bytes:
            raise ValueError("emitted image exceeds selected instruction memory capacity")
        dma = check_binary(image)
        if dma["status"] != "PASS":
            raise ValueError(f"DMA ring order check failed at word {dma['word']}: {dma['reason']}")
        (work / "program.bin").write_bytes(image)
        record = {
            "schema": "merlin.oot.compile", "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "design_sha256": design.sha256, "passes": passes, "knobs": policy.knob_values(),
            "atlas_image_policy": image_policy,
            "immutable_fp8_loads": (work / "optimized.mlir").read_text().count('"atlas.virtual_input_fp8"'),
            "stages": [{"level": "tile", "ir": "tile.mlir"}, {"level": "isa", "ir": "machine.mlir"},
                       {"level": "llvm", "ir": "llvm.mlir"}],
            "device_image": {"path": "program.bin", "abi": "abi.json", "word_count": len(words),
                             "sha256": hashlib.sha256(image).hexdigest(),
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
