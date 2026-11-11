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
VMEM_LIMIT = 1536 * 1024
VMEM_WINDOW_BYTES = 4 * 1024
ORACLES = {"atlas_exact_fp8_ones_bf16_32", "pinned_atlas_rtl"}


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

    source = HERE / "gemm32_vmem_counter.mlir"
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
