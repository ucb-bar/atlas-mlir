#!/usr/bin/env python3
"""Qualify a source-derived resident-VMEM virtual gate tile after atlas-compile."""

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

import numpy as np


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
    parser.add_argument("--virtual", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--tmp-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    atlas_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    receipt = json.loads(args.fixture_receipt.read_text())
    if (
        receipt["schema"] != "smolvla.atlas_gate_panel.v1"
        or receipt["panel_mnk"] != [32, 32, 32]
        or receipt["activation_e8m0_code"] != 122
        or receipt["weight_e8m0_code"] != 116
        or digest(args.fixture_npz.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("wrong source-derived gate fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as f:
        activation_bf16 = f["source_activation_bf16_words"].copy()
        weight = f["weight_fp8"].copy()
        expected_words = f["expected_bf16_words"].copy()
    if (
        activation_bf16.shape != weight.shape
        or activation_bf16.shape != expected_words.shape
    ):
        raise ValueError("gate tile shape mismatch")
    if activation_bf16.shape != (32, 32):
        raise ValueError("expected one gate32 tile")

    virtual_text = args.virtual.read_text()
    if "atlas.resident_vmem" not in virtual_text or "virtual_dma" in virtual_text:
        raise ValueError("virtual source does not select resident VMEM only")
    pipeline_run = subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--atlas-compile",
            "--dump-pass-pipeline",
            str(args.virtual),
            "-o",
            os.devnull,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pass_pipeline = pipeline_run.stdout + pipeline_run.stderr
    if "Pass Manager with 19 passes" not in pass_pipeline:
        raise ValueError("registered compiler pipeline differs")
    import tempfile

    with tempfile.TemporaryDirectory(dir=args.tmp_dir) as temporary:
        machine = Path(temporary) / "gate32-machine.mlir"
        subprocess.run(
            [
                str(args.atlas_bin / "atlas-opt"),
                "--atlas-compile",
                str(args.virtual),
                "-o",
                str(machine),
            ],
            check=True,
        )
        machine_text = machine.read_text()
        if (
            "atlas.resident_vmem" not in machine_text
            or "atlas.input_dram_base" in machine_text
        ):
            raise ValueError(
                "compiled artifact lost resident mode or invented DRAM ABI"
            )
        subprocess.run(
            [
                str(args.atlas_bin / "atlas-opt"),
                "--verify-atlas-machine-stream",
                "--verify-atlas-timing",
                str(machine),
                "-o",
                os.devnull,
            ],
            check=True,
        )
        emitted = subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), str(machine)], text=True
        )
        program = json.loads(
            subprocess.check_output(
                [str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)],
                text=True,
            )
        )
    image = b"".join(struct.pack("<I", int(word, 16)) for word in emitted.splitlines())
    operations = [row["operation"] for row in program["instructions"]]
    if len(image) >= 65536 or any(op.startswith("atlas.dma") for op in operations):
        raise ValueError("oversized image or DMA in resident mode")
    inventory = json.loads(
        (atlas_root / "docs/selected-variant-inventory.json").read_text()
    )
    if (
        program["selected_rtl_revision"]
        != inventory["selected_sources"]["rtl_revision"]
    ):
        raise ValueError("selected RTL mismatch")
    instructions = [
        model_instruction(row, inventory, isa)
        for row in decode_binary(inventory, image)["instructions"]
    ]
    model_git = [
        "git",
        "--git-dir",
        str(args.model_git_dir),
        "--work-tree",
        str(args.model_root),
    ]
    model_revision = subprocess.check_output(
        [*model_git, "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or subprocess.check_output([*model_git, "status", "--porcelain"])
    ):
        raise ValueError("unpinned or dirty model source")
    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve()):
        raise ValueError("npu_model import differs from pinned source")

    input_byte = 135168 * 4
    weight_byte = 135680 * 4
    output_byte = 135936 * 4
    expected = (
        expected_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    )
    initial = bytearray(b"\xcd" * 1048576)
    initial[input_byte : input_byte + 2048] = (
        activation_bf16.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    )
    initial[weight_byte : weight_byte + 1024] = weight.tobytes()
    initial[output_byte : output_byte + 2048] = b"\xa5" * 2048
    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    samples = []
    frozen = None
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        busy_before = {
            type(unit).__name__: unit.busy_cycles
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        start = core.cycle_count
        csr_start = (
            core.arch_state.read_csrf(0xC00),
            core.arch_state.read_csrf(0xC01),
        )
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("compiled gate32 did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
        if observed[output_byte : output_byte + 2048] != expected:
            raise ValueError(
                "compiled gate32 differs from independent exact BF16 oracle"
            )
        if observed[input_byte:output_byte] != initial[input_byte:output_byte]:
            raise ValueError("resident inputs changed")
        if (
            observed[:0x20000] != initial[:0x20000]
            or observed[0x20800:output_byte] != initial[0x20800:output_byte]
            or observed[output_byte + 2048 :] != initial[output_byte + 2048 :]
        ):
            raise ValueError("VMEM outside declared PACK scratch and output changed")
        busy = {
            type(unit).__name__: unit.busy_cycles - busy_before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        if (
            busy["DmaExecutionUnit"]
            or not busy["MatrixExecutionUnitSystolic"]
            or not busy["VectorExecutionUnit"]
        ):
            raise ValueError("DMA used or compute unit idle")
        samples.append(
            {
                "cycles": core.cycle_count - start,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC00) - csr_start[0],
                "instruction_csr_delta": core.arch_state.read_csrf(0xC01)
                - csr_start[1],
                "unit_busy_cycles": busy,
                "full_vmem_sha256": digest(observed),
            }
        )
        if frozen is None:
            frozen = observed
        elif observed != frozen:
            raise ValueError("pinned model runs differ across full VMEM")
    if samples[0] != samples[1]:
        raise ValueError("counter samples differ")
    report = {
        "schema": "atlas.resident_gate32_virtual_compile_model.v1",
        "execution_tier": "registered_atlas_compile_and_npu_model",
        "board_runs": 0,
        "virtual_sha256": digest(args.virtual.read_bytes()),
        "registered_pass_pipeline": pass_pipeline.strip(),
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "fixture_sha256": receipt["fixture_sha256"],
        "fixture_receipt_sha256": digest(args.fixture_receipt.read_bytes()),
        "model_revision": model_revision,
        "selected_rtl_revision": program["selected_rtl_revision"],
        "timing_provider": program["timing_provider"],
        "vmem_capacity_bytes": 1048576,
        "imem_capacity_bytes": 65536,
        "compiler_word_policy_limit": 2048,
        "protected_low_vmem_bytes": 4096,
        "resident_slot_word_range": [135168, 196608],
        "resident_input_bytes": [input_byte, weight_byte],
        "resident_bf16_physical_layout": "logical32x32.reshape(32,2,16).transpose(1,0,2)",
        "resident_output_byte": output_byte,
        "output_expected_sha256": digest(expected),
        "requires_dram": False,
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "bytes": len(image),
                "cycles": samples[0]["cycles"],
                "output_sha256": digest(expected),
            }
        )
    )


if __name__ == "__main__":
    main()
