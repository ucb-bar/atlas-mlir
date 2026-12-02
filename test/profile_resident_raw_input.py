#!/usr/bin/env python3
"""Model-qualify a bounded indexed gather from a pinned raw resident input."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_instruction(row, inventory, isa):
    from npu_model.isa import SBType, SType, UJType, UType, VIType

    variant = next(v for v in inventory["variants"] if v["id"] == row["mode_id"])
    cls = getattr(isa, variant["model_classes"][0])
    word = row["word_u32"]
    operands = {
        "rd": (word >> 7) & 31,
        "rs1": (word >> 15) & 31,
        "rs2": (word >> 20) & 31,
        "vd": (word >> 7) & 63,
        "vs1": (word >> 13) & 63,
        "es1": (word >> 13) & 63,
        "vs2": (word >> 19) & 63,
        "ch": (word >> 12) & 7,
    }
    if issubclass(cls, SBType):
        immediate = row["fields"]["offset_bytes"]
    elif issubclass(cls, UJType):
        immediate = row["fields"]["offset"]
    elif issubclass(cls, SType):
        immediate = ((word >> 25) << 5) | ((word >> 7) & 31)
    elif issubclass(cls, VIType):
        immediate = word >> 16
    elif issubclass(cls, UType):
        immediate = word >> 12
    else:
        immediate = word >> 20
    operands["imm"] = immediate
    instruction = cls(
        **{name: operands[name] for name in inspect.signature(cls).parameters}
    )
    if instruction.to_bytecode() != word:
        raise ValueError(f"model re-encoding mismatch at word {row['word_index']}")
    return instruction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-bin", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    atlas_root = Path(__file__).resolve().parents[1]
    source = atlas_root / "examples/handoff/resident_raw_input/source-virtual.mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    pipeline = subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--atlas-compile",
         "--dump-pass-pipeline", str(source), "-o", os.devnull],
        text=True, capture_output=True, check=True,
    )
    if "Pass Manager with 19 passes" not in pipeline.stdout + pipeline.stderr:
        raise ValueError("unregistered compiler pipeline")
    with TemporaryDirectory(dir=atlas_root.parent / ".tmp") as temp:
        machine = Path(temp) / "resident-raw-machine.mlir"
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--atlas-compile",
             str(source), "-o", str(machine)], check=True,
        )
        text = machine.read_text()
        if ("atlas.resident_vmem" not in text or "external_inputs" not in text
                or "slot_index_load" not in text or "atlas.input_dram_base" in text):
            raise ValueError("compiled raw input lost resident provenance")
        subprocess.run(
            [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream",
             "--verify-atlas-timing", str(machine), "-o", os.devnull],
            check=True,
        )
        emitted = subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), str(machine)], text=True,
        )
        program = json.loads(subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)],
            text=True,
        ))
    image = b"".join(struct.pack("<I", int(line, 16)) for line in emitted.splitlines())
    operations = [row["operation"] for row in program["instructions"]]
    if len(image) >= 65536 or any("dma" in op for op in operations):
        raise ValueError("oversized or DMA program")
    inventory = json.loads(
        (atlas_root / "docs/selected-variant-inventory.json").read_text()
    )
    if program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("selected RTL mismatch")
    instructions = [
        model_instruction(row, inventory, isa)
        for row in decode_binary(inventory, image)["instructions"]
    ]
    model_revision = subprocess.check_output(
        ["git", "-C", str(args.model_root), "rev-parse", "HEAD"], text=True,
    ).strip()
    if (model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
            or subprocess.check_output([
                "git", "-C", str(args.model_root), "status", "--porcelain"
            ])
            or not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve())):
        raise ValueError("unpinned or dirty model")

    input_byte = 135168 * 4
    output_byte = 135424 * 4
    panel = bytes((i * 17 + 3) % 256 for i in range(1024))
    expected = struct.pack("<I", panel[panel[0] & 15])
    initial = bytearray(b"\xcd" * 1048576)
    initial[input_byte:input_byte + 1024] = panel
    initial[output_byte:output_byte + 4] = b"\xa5" * 4

    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True,
        init_seed=317,
    )
    samples, frozen = [], None
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        start = core.cycle_count
        csr_before = core.arch_state.read_csrf(0xC00), core.arch_state.read_csrf(0xC01)
        while not core.is_finished() and core.cycle_count - start < 10000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("resident raw gather did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        if (observed[output_byte:output_byte + 4] != expected
                or observed[:output_byte] != initial[:output_byte]
                or observed[output_byte + 4:] != initial[output_byte + 4:]):
            raise ValueError("raw gather value, input or VMEM guards differ")
        sample = {
            "cycles": core.cycle_count - start,
            "cycle_csr_delta": core.arch_state.read_csrf(0xC00) - csr_before[0],
            "instruction_csr_delta": core.arch_state.read_csrf(0xC01) - csr_before[1],
            "full_vmem_sha256": digest(observed),
            "output_sha256": digest(expected),
        }
        samples.append(sample)
        if frozen is None:
            frozen = observed
        elif observed != frozen:
            raise ValueError("full VMEM differs between pinned model runs")
    if samples[0] != samples[1]:
        raise ValueError("model counters differ")
    report = {
        "schema": "atlas.resident_raw_input_model.v1",
        "execution_tier": "registered_atlas_compile_and_pinned_npu_model",
        "board_runs": 0,
        "source_sha256": digest(source.read_bytes()),
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "model_revision": model_revision,
        "selected_rtl_revision": program["selected_rtl_revision"],
        "input_vmem_byte": input_byte,
        "input_bytes": len(panel),
        "output_vmem_byte": output_byte,
        "output_expected_hex": expected.hex(),
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "requires_dram": False,
        "registered_pass_pipeline": (pipeline.stdout + pipeline.stderr).strip(),
        "samples": samples,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"bytes": len(image), "cycles": samples[0]["cycles"],
                      "output_hex": expected.hex()}))


if __name__ == "__main__":
    main()
