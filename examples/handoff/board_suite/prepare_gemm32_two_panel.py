#!/usr/bin/env python3
"""Prepare the pinned interleaved two-panel VMEM runner offline."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from prepare_gemm32_vmem import HERE, TASK, IMEM_LIMIT, VMEM_LIMIT, checked_array, inside_task, sha, words

SOURCE_SHA = "c3ad6413e5715fce218e6a8460edc7a937abef2c9b1ad30fcf446f58c4a6ec4d"
IMAGE_SHA = "ec53410f2ca2dfde2e5ae0b331e88defd870077d025d31134bd046fd500875f8"
MODEL_RECEIPT_SHA = "8889eb74e284c1f28cad2fb3d4664253f19724eede8cd6a35f257286f9f5ae95"
FIXTURE_SHA = "e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f"
VMEM_WINDOW_BYTES = 8192


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixture, receipt_path = inside_task(args.fixture), inside_task(args.receipt)
    out = args.out.resolve()
    if not out.is_relative_to(TASK):
        raise ValueError("output must be task-local")
    fixture_receipt = json.loads(receipt_path.read_text())
    if fixture_receipt.get("fixture_sha256") != sha(fixture.read_bytes()):
        raise ValueError("fixture NPZ hash mismatch")
    if fixture_receipt.get("panel_mnk") != [32, 32, 32]:
        raise ValueError("only 32x32x32 panels are supported")
    with np.load(fixture, allow_pickle=False) as data:
        activation = checked_array(data, fixture_receipt, "activation_fp8", np.dtype("uint8"))
        weight = checked_array(data, fixture_receipt, "weight_fp8", np.dtype("uint8"))
        expected = checked_array(data, fixture_receipt, "expected_bf16_words", np.dtype("uint16"))
    output_raw = (np.ascontiguousarray(expected[:, :16], dtype="<u2").tobytes() +
                  np.ascontiguousarray(expected[:, 16:], dtype="<u2").tobytes())
    source = HERE / "gemm32_two_panel_interleaved.mlir"
    model_path = HERE / "gemm32_two_panel_model_receipt.json"
    model = json.loads(model_path.read_text())
    subprocess.run([str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream",
                    str(source), "-o", "/dev/null"], check=True)
    emitted = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True)
    image_words = emitted.splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in image_words)
    program = json.loads(subprocess.check_output(
        [str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True))
    if len(image) > IMEM_LIMIT or VMEM_WINDOW_BYTES + 8 > VMEM_LIMIT:
        raise ValueError("program or VMEM window exceeds conservative board limit")
    if any(row["operation"] == "atlas.dma" for row in program["instructions"]):
        raise ValueError("two-panel program uses DMA")
    if program["instructions"][-1]["operation"] != "atlas.trap":
        raise ValueError("two-panel program does not end in ECALL")

    reasons = []
    if fixture_receipt.get("fixture_sha256") != FIXTURE_SHA:
        reasons.append("fixture is not the pinned pretrained MXU0 panel")
    if (fixture_receipt.get("activation_e8m0_code"), fixture_receipt.get("weight_e8m0_code")) != (122, 116):
        reasons.append("two-panel image requires activation/weight codes 122/116")
    domain = fixture_receipt.get("mxu0_fp8_domain", {})
    if fixture_receipt.get("target_domain") != "mxu0_capped" or not domain.get("all_activation_codes_admitted") or not domain.get("all_weight_codes_admitted"):
        reasons.append("fixture is outside the qualified MXU0 FP8 domain")
    if (sha(source.read_bytes()), sha(image), sha(model_path.read_bytes())) != (SOURCE_SHA, IMAGE_SHA, MODEL_RECEIPT_SHA):
        reasons.append("pinned two-panel source, image, or model receipt changed")
    case = model.get("cases", {}).get("interleaved", {})
    serial = model.get("cases", {}).get("serial", {})
    if (model.get("schema") != "merlin.gate32_two_panel_vmem_overlap_model.v1"
            or model.get("execution_tier") != "npu_model_only"
            or model.get("fixture_sha256") != sha(fixture.read_bytes())
            or model.get("expected_bf16_sha256") != sha(expected.tobytes())
            or model.get("vmem_window_bytes") != VMEM_WINDOW_BYTES
            or model.get("vmem_guard_bytes") != 8
            or model.get("requires_dram") is not False
            or model.get("same_prepacked_panel_twice") is not True
            or model.get("model_source", {}).get("revision") != "74982e7c68bd28ba6505b4df37290f198102ccce"
            or case.get("source_sha256") != sha(source.read_bytes())
            or case.get("program_sha256") != sha(image)
            or case.get("program_bytes") != len(image)):
        reasons.append("model receipt does not bind exact two-panel fixture, image, and target")
    samples = case.get("samples", [])
    if (len(samples) < 2 or
            any(sample.get("output_0_sha256") != sha(output_raw)
                or sample.get("output_1_sha256") != sha(output_raw)
                or sample.get("dma_bytes") != 0
                or sample.get("cycle_csr_delta", 0) <= 0
                or sample.get("instruction_csr_delta", 0) <= 0
                or sample.get("mxu0_vpu_concurrent_busy_cycles", 0) <= 0
                for sample in samples) or
            len({(sample.get("device_cycles"), sample.get("output_0_sha256"), sample.get("output_1_sha256")) for sample in samples}) != 1):
        reasons.append("repeated model output and overlap evidence is absent")
    serial_cycles = serial.get("samples", [{}])[0].get("device_cycles", 0)
    interleaved_cycles = samples[0].get("device_cycles", 0) if samples else 0
    if serial_cycles <= interleaved_cycles or model.get("cycle_reduction") != serial_cycles - interleaved_cycles:
        reasons.append("interleaved schedule does not match pinned serial baseline")

    out.mkdir(parents=True, exist_ok=False)
    prepared = {
        "schema": "atlas.gemm32_two_panel_preparation.v1",
        "fixture_sha256": sha(fixture.read_bytes()),
        "fixture_receipt_sha256": sha(receipt_path.read_bytes()),
        "model_receipt_sha256": sha(model_path.read_bytes()),
        "source_sha256": sha(source.read_bytes()),
        "image_sha256": sha(image),
        "image_bytes": len(image),
        "activation_fp8_sha256": sha(activation.tobytes()),
        "weight_fp8_sha256": sha(weight.tobytes()),
        "output_physical_sha256": sha(output_raw),
        "vmem_window_bytes": VMEM_WINDOW_BYTES,
        "vmem_guard_bytes": 8,
        "requires_dram": False,
        "selected_rtl_revision": program["selected_rtl_revision"],
        "board_ready": not reasons,
        "blocked_reasons": reasons,
    }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    (out / "program.bin").write_bytes(image)
    if not reasons:
        script = (HERE / "run-gemm32-two-panel.openocd.tcl.in").read_text()
        replacements = {
            "@@A_WORDS@@": " ".join(words(activation.tobytes())),
            "@@W_WORDS@@": " ".join(words(weight.tobytes())),
            "@@EXPECTED_WORDS@@": " ".join(words(output_raw)),
            "@@IMAGE_WORDS@@": " ".join(image_words),
            "@@FIXTURE_SHA256@@": prepared["fixture_sha256"],
            "@@IMAGE_SHA256@@": prepared["image_sha256"],
        }
        for token, value in replacements.items():
            if script.count(token) != 1:
                raise ValueError(f"template token count mismatch: {token}")
            script = script.replace(token, value)
        (out / "run-gemm32-two-panel.openocd.tcl").write_text(script)
    print(json.dumps(prepared, indent=2))


if __name__ == "__main__":
    main()
