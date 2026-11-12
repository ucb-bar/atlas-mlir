#!/usr/bin/env python3
"""Validate a file-driven FP8 GEMM panel and prepare a bounded VMEM-only run.

This command is offline. It emits a runnable OpenOCD script only when both the
fixture and the unity-scale program have a qualified arithmetic oracle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
IMEM_LIMIT = 64 * 1024
VMEM_LIMIT = 1024 * 1024  # conservative board-test cap without external DRAM
VMEM_WINDOW_BYTES = 4 * 1024
ORACLES = {"atlas_exact_fp8_ones_bf16_32", "pinned_atlas_rtl"}
SCALED_SOURCE_SHA = "715b3dabffba8e9e47924e7caaa16637e703f609d2eeb4ad3b5353f82ce24720"
SCALED_IMAGE_SHA = "9b78eca90eb5cce65bcde529eca3e43b0981c332c3bde478ea41cea4c7eda53d"
SCALED_RECEIPT_SHA = "8f890821ed8d140314e9ac196d7679af919ec16f48a2c86f8e99737d528e8376"
SCALED_FIXTURE_SHA = "e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def inside_task(path: Path) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(TASK):
        raise ValueError(f"fixture must be task-local: {resolved}")
    return resolved


def words(raw: bytes) -> list[str]:
    assert len(raw) % 4 == 0
    return [f"{value:08x}" for (value,) in struct.iter_unpack("<I", raw)]


def checked_array(data: np.lib.npyio.NpzFile, receipt: dict, name: str,
                  dtype: np.dtype) -> np.ndarray:
    array = data[name]
    if array.shape != (32, 32) or array.dtype != dtype:
        raise ValueError(f"{name}: expected 32x32 {dtype}, got {array.shape} {array.dtype}")
    raw = np.ascontiguousarray(array).tobytes()
    row = receipt["arrays"][name]
    if row["shape"] != [32, 32] or sha(raw) != row["sha256"]:
        raise ValueError(f"{name}: receipt hash or shape mismatch")
    return array


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True, help="task-local panel.npz")
    parser.add_argument("--receipt", type=Path, required=True, help="task-local receipt.json")
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh task-local directory")
    parser.add_argument("--scaled-model", action="store_true",
                        help="use the exact pinned MXU0→VPU 122/116 model-qualified image")
    args = parser.parse_args()
    fixture, receipt_path = inside_task(args.fixture), inside_task(args.receipt)
    out = args.out.resolve()
    if not out.is_relative_to(TASK):
        raise ValueError("output must be task-local")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("fixture_sha256") != sha(fixture.read_bytes()):
        raise ValueError("NPZ fixture hash mismatch")
    if receipt.get("panel_mnk") != [32, 32, 32]:
        raise ValueError("only one 32x32x32 panel is supported")
    with np.load(fixture, allow_pickle=False) as data:
        a = checked_array(data, receipt, "activation_fp8", np.dtype("uint8"))
        w = checked_array(data, receipt, "weight_fp8", np.dtype("uint8"))
        expected = checked_array(data, receipt, "expected_bf16_words", np.dtype("uint16"))
    output_raw = (np.ascontiguousarray(expected[:, :16], dtype="<u2").tobytes() +
                  np.ascontiguousarray(expected[:, 16:], dtype="<u2").tobytes())

    source = HERE / ("gemm32_scaled_vmem_counter.mlir" if args.scaled_model
                     else "gemm32_vmem_counter.mlir")
    subprocess.run([str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream",
                    str(source), "-o", "/dev/null"], check=True)
    emitted = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True)
    image_words = emitted.splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in image_words)
    if len(image) > IMEM_LIMIT or VMEM_WINDOW_BYTES + 8 > VMEM_LIMIT:
        raise ValueError("image or VMEM footprint exceeds conservative board limit")
    program = json.loads(subprocess.check_output(
        [str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True))
    if any(row["operation"] == "atlas.dma" for row in program["instructions"]):
        raise ValueError("board panel must not use DMA")
    if program["instructions"][-1]["operation"] != "atlas.trap":
        raise ValueError("board panel must end in ECALL")

    reasons = []
    qualification = None
    if args.scaled_model:
        qualification_path = HERE / "gemm32_scaled_model_receipt.json"
        qualification = json.loads(qualification_path.read_text())
        if sha(qualification_path.read_bytes()) != SCALED_RECEIPT_SHA:
            reasons.append("pinned model receipt changed")
        if sha(source.read_bytes()) != SCALED_SOURCE_SHA or sha(image) != SCALED_IMAGE_SHA:
            reasons.append("pinned scaled source or emitted image changed")
        if receipt.get("fixture_sha256") != SCALED_FIXTURE_SHA:
            reasons.append("fixture is not the pinned pretrained MXU0 panel")
        if (receipt.get("activation_e8m0_code"), receipt.get("weight_e8m0_code")) != (122, 116):
            reasons.append("scaled program requires activation/weight codes 122/116")
        domain = receipt.get("mxu0_fp8_domain", {})
        if receipt.get("target_domain") != "mxu0_capped" or not domain.get("all_activation_codes_admitted") or not domain.get("all_weight_codes_admitted"):
            reasons.append("full panel is outside the qualified MXU0 FP8 domain")
        if (qualification.get("schema") != "merlin.gate32_vmem_hand_scheduled_model.v1"
                or qualification.get("execution_tier") != "npu_model_only"
                or qualification.get("fixture_sha256") != receipt.get("fixture_sha256")
                or qualification.get("source_sha256") != sha(source.read_bytes())
                or qualification.get("program_sha256") != sha(image)
                or qualification.get("program_bytes") != len(image)
                or qualification.get("vmem_window_bytes") != VMEM_WINDOW_BYTES
                or qualification.get("vmem_guard_bytes") != 8
                or qualification.get("requires_dram") is not False
                or qualification.get("expected_bf16_sha256") != sha(expected.tobytes())
                or qualification.get("model_source", {}).get("revision") != "74982e7c68bd28ba6505b4df37290f198102ccce"):
            reasons.append("model qualification does not bind exact fixture, program, output, and hardware contract")
        samples = qualification.get("samples", [])
        if (len(samples) < 2 or
                any(sample.get("output_sha256") != sha(output_raw) or sample.get("dma_bytes") != 0
                    or sample.get("cycle_csr_delta", 0) <= 0 or sample.get("instruction_csr_delta", 0) <= 0
                    for sample in samples) or
                len({(sample.get("device_cycles"), sample.get("output_sha256")) for sample in samples}) != 1):
            reasons.append("repeated target-model output/counter evidence is absent or inconsistent")
    else:
        if not receipt.get("ready_for_board", False):
            reasons.append("fixture receipt is not board-qualified")
        if (receipt.get("activation_e8m0_code"), receipt.get("weight_e8m0_code")) != (127, 127):
            reasons.append("program implements unity E8M0 scales only")
        if receipt.get("oracle") not in ORACLES:
            reasons.append("independent Atlas arithmetic oracle is absent")
    out.mkdir(parents=True, exist_ok=False)
    prepared = {
        "schema": "atlas.gemm32_vmem_preparation.v1",
        "fixture_sha256": sha(fixture.read_bytes()),
        "receipt_sha256": sha(receipt_path.read_bytes()),
        "source_sha256": sha(source.read_bytes()),
        "image_sha256": sha(image),
        "image_bytes": len(image),
        "vmem_window_bytes": VMEM_WINDOW_BYTES,
        "vmem_guard_bytes": 8,
        "requires_dram": False,
        "output_sha256": sha(output_raw),
        "selected_rtl_revision": program["selected_rtl_revision"],
        "model_qualification_sha256": sha((HERE / "gemm32_scaled_model_receipt.json").read_bytes()) if args.scaled_model else None,
        "scaled_model": args.scaled_model,
        "board_ready": not reasons,
        "blocked_reasons": reasons,
    }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    (out / "program.bin").write_bytes(image)
    if not reasons:
        script = (HERE / "run-gemm32-vmem.openocd.tcl.in").read_text()
        replacements = {
            "@@A_WORDS@@": " ".join(words(a.tobytes())),
            "@@W_WORDS@@": " ".join(words(w.tobytes())),
            "@@EXPECTED_WORDS@@": " ".join(words(output_raw)),
            "@@IMAGE_WORDS@@": " ".join(image_words),
            "@@FIXTURE_SHA256@@": prepared["fixture_sha256"],
            "@@IMAGE_SHA256@@": prepared["image_sha256"],
        }
        for token, value in replacements.items():
            if script.count(token) != 1:
                raise ValueError(f"template token count mismatch: {token}")
            script = script.replace(token, value)
        (out / "run-gemm32-vmem.openocd.tcl").write_text(script)
    print(json.dumps(prepared, indent=2))


if __name__ == "__main__":
    main()
