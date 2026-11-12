#!/usr/bin/env python3
"""Prepare a pinned, reversible SoC JTAG attention tile run without opening JTAG."""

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
SOURCE_SHA = "a919d30729a4b90d10fd60694a37094db52e866f99d63c895207b33a9b583d66"
IMAGE_SHA = "a4770fe98832306edc05e0796860c74687cfb85001eef0777e13db10764c9037"
MODEL_RECEIPT_SHA = "14b93a704a649f1ac25f73b084996b984c489385c02d39843e0408a10b0e3d7a"
SNAPSHOT_SHA = "756dd68f0d1dfa4ae084c950c826d40f1394bafe4522a7b13df7ce8504469b5a"
FIXTURE_SHA = "7e33a9bb839937c7b4b61b8c6c1bfb8e492764ccfd988e632f89a454a1a9bca0"
FIXTURE_RECEIPT_SHA = "4c8e2a236f5c5b11dcc3ea44d7f02e2ee656112d2954dbde9bc32c9df4766610"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
MODEL_TREE = "7d3a30e7ea7c83982af9f4d550a74e17b4960a62"
VMEM_BASE = 0x0FFC
VMEM_TOUCHED = 0x1C00
GUARD_BYTES = 8
VMEM_TOTAL = VMEM_TOUCHED + GUARD_BYTES
IMAGE_BYTES = 444


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def task_path(path: Path) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(TASK):
        raise ValueError(f"input must be inside managed task {TASK}: {resolved}")
    return resolved


def word_strings(data: bytes) -> list[str]:
    if len(data) % 4:
        raise ValueError("non-word-aligned data")
    return [f"{word:08x}" for word in struct.unpack(f"<{len(data) // 4}I", data)]


def fixture_array(npz, receipt: dict, name: str, panel: str) -> np.ndarray:
    value = npz[name].copy()
    if value.shape != (32, 32) or value.dtype != np.uint8:
        raise ValueError(f"wrong {name} shape or dtype")
    expected = receipt["panels"][panel]["arrays"][name]["sha256"]
    if sha(value.tobytes()) != expected:
        raise ValueError(f"{name} differs from source fixture receipt")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixture = task_path(args.fixture)
    fixture_receipt_path = task_path(args.fixture_receipt)
    out = args.out.resolve()
    if not out.is_relative_to(TASK) or out.exists():
        parser.error("output must be a fresh task-local directory")

    source = HERE / "attention32_scaled_guarded_vmem.mlir"
    model_path = HERE / "guarded-model-receipt.json"
    snapshot_path = HERE / "model-expected-vmem.bin"
    template_path = HERE / "run-attention32.openocd.tcl.in"
    model = json.loads(model_path.read_text())
    fixture_receipt = json.loads(fixture_receipt_path.read_text())
    snapshot = snapshot_path.read_bytes()
    if (sha(source.read_bytes()), sha(model_path.read_bytes()), sha(snapshot)) != (
        SOURCE_SHA,
        MODEL_RECEIPT_SHA,
        SNAPSHOT_SHA,
    ):
        raise ValueError("guarded source, model receipt, or exact snapshot changed")
    if (sha(fixture.read_bytes()), sha(fixture_receipt_path.read_bytes())) != (
        FIXTURE_SHA,
        FIXTURE_RECEIPT_SHA,
    ):
        raise ValueError("pretrained source fixture changed")
    if fixture_receipt["schema"] != "smolvla.atlas_expert_attention_panels.v1":
        raise ValueError("wrong fixture schema")
    if tuple(
        fixture_receipt["panels"][p][side]["e8m0_code"]
        for p, side in (("qk", "lhs"), ("qk", "rhs"), ("pv", "lhs"), ("pv", "rhs"))
    ) != (121, 121, 117, 121):
        raise ValueError("the guarded image requires E8M0 codes 121/121/117/121")
    with np.load(fixture, allow_pickle=False) as npz:
        q = fixture_array(npz, fixture_receipt, "qk_lhs_fp8", "qk")
        k = fixture_array(npz, fixture_receipt, "qk_rhs_fp8", "qk")
        v = fixture_array(npz, fixture_receipt, "pv_rhs_fp8", "pv")
    physical_k = np.ascontiguousarray(k.T).tobytes()
    physical_v = np.ascontiguousarray(v.T).tobytes()

    if (
        len(snapshot) != VMEM_TOTAL
        or model.get("schema") != "merlin.attention32_pretrained_vmem_model.v1"
    ):
        raise ValueError("wrong model snapshot length or receipt schema")
    if (
        model.get("execution_tier") != "npu_model_only"
        or model.get("board_runs") != 0
        or model.get("source_sha256") != SOURCE_SHA
        or model.get("program_sha256") != IMAGE_SHA
        or model.get("program_bytes") != IMAGE_BYTES
        or model.get("fixture_sha256") != FIXTURE_SHA
        or model.get("fixture_receipt_sha256") != FIXTURE_RECEIPT_SHA
        or model.get("model_revision") != MODEL_REVISION
        or model.get("model_tree") != MODEL_TREE
        or model.get("model_snapshot_sha256") != SNAPSHOT_SHA
        or model.get("model_snapshot_bytes") != VMEM_TOTAL
        or model.get("vmem_snapshot_base") != VMEM_BASE
        or model.get("vmem_touched_bytes") != VMEM_TOUCHED
        or model.get("vmem_guard_bytes") != GUARD_BYTES
        or model.get("requires_dram") is not False
        or (model.get("qk_e8m0_output_exponent"), model.get("pv_e8m0_output_exponent"))
        != (-12, -16)
        or model.get("physical_qk_rhs_sha256") != sha(physical_k)
        or model.get("physical_pv_rhs_sha256") != sha(physical_v)
    ):
        raise ValueError(
            "model receipt does not bind the exact guarded fixture and image"
        )
    samples = model.get("samples", [])
    if len(samples) != 2 or samples[0] != samples[1]:
        raise ValueError("two identical model runs are required")
    sample = samples[0]
    data = snapshot[4 : 4 + VMEM_TOUCHED]
    if (
        data[0:0x400] != q.tobytes()
        or data[0x400:0x800] != physical_k
        or data[0x800:0xC00] != physical_v
        or sha(data[0xC00:0x1400]) != sample["output_sha256"]
        or sha(data[0x1400:0x1800]) != sample["packed_probability_sha256"]
        or sha(data[0x1800:0x1C00]) != sample["relayout_probability_sha256"]
        or sample["unit_busy_cycles"]["DmaExecutionUnit"] != 0
        or any(
            sample["unit_busy_cycles"][unit] <= 0
            for unit in (
                "MatrixExecutionUnitSystolic",
                "MatrixExecutionUnitInner",
                "VectorExecutionUnit",
            )
        )
        or sample["cycle_csr_delta"] <= 0
        or sample["instruction_csr_delta"] <= 0
    ):
        raise ValueError(
            "model snapshot inputs, outputs, intermediate tiles, or counters differ"
        )
    packed = np.frombuffer(data[0x1400:0x1800], dtype=np.uint8).reshape(2, 32, 16)
    relayout = np.frombuffer(data[0x1800:0x1C00], dtype=np.uint8).reshape(32, 32)
    if not np.array_equal(np.concatenate((packed[0], packed[1]), axis=1), relayout):
        raise ValueError("frozen FP8 probability relayout differs")

    initial = bytearray(snapshot)
    initial[4 + 0xC00 : 4 + 0x1C00] = b"\xa5" * 4096
    if sha(initial) != model.get("initial_vmem_sha256"):
        raise ValueError("reconstructed initial VMEM differs from pinned model")
    subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--verify-atlas-machine-stream",
            str(source),
            "-o",
            "/dev/null",
        ],
        check=True,
    )
    emitted = subprocess.check_output(
        [str(args.atlas_bin / "atlas-emit"), str(source)], text=True
    )
    image_words = emitted.splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in image_words)
    program = json.loads(
        subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)],
            text=True,
        )
    )
    operations = [row["operation"] for row in program["instructions"]]
    if (
        sha(image) != IMAGE_SHA
        or len(image) != IMAGE_BYTES
        or sha((args.atlas_bin / "atlas-opt").read_bytes()) != model["atlas_opt_sha256"]
        or sha((args.atlas_bin / "atlas-emit").read_bytes())
        != model["atlas_emit_sha256"]
        or program["selected_rtl_revision"] != model["selected_rtl_revision"]
        or any(op.startswith("atlas.dma") for op in operations)
        or operations[-1] != "atlas.trap"
        or operations.count("atlas.mxu_matmul") != 2
        or operations.count("atlas.vpu_pack") != 1
        or len(image) > 65536
        or VMEM_BASE + VMEM_TOTAL > 1048576
    ):
        raise ValueError(
            "emitted image, selected target, memory bound, or no-DMA proof differs"
        )

    script = template_path.read_text()
    initial_payload = bytes(initial[4 : 4 + VMEM_TOUCHED])
    expected_payload = snapshot[4 : 4 + VMEM_TOUCHED]
    replacements = {
        "@@INITIAL_PAYLOAD_WORDS@@": " ".join(word_strings(initial_payload)),
        "@@EXPECTED_PAYLOAD_WORDS@@": " ".join(word_strings(expected_payload)),
        "@@IMAGE_WORDS@@": " ".join(image_words),
        "@@IMAGE_SHA256@@": IMAGE_SHA,
        "@@SNAPSHOT_SHA256@@": SNAPSHOT_SHA,
        "@@FIXTURE_SHA256@@": FIXTURE_SHA,
    }
    for token, value in replacements.items():
        if script.count(token) != 1:
            raise ValueError(f"runner template token count differs: {token}")
        script = script.replace(token, value)
    if "@@" in script:
        raise ValueError("unreplaced runner template token")

    out.mkdir(parents=True)
    prepared = {
        "schema": "atlas.attention32_guarded_preparation.v1",
        "execution_tier": "offline_preparation_only",
        "board_runs": 0,
        "board_ready_for_operator_review": True,
        "source_sha256": SOURCE_SHA,
        "image_sha256": IMAGE_SHA,
        "image_bytes": IMAGE_BYTES,
        "model_receipt_sha256": MODEL_RECEIPT_SHA,
        "model_snapshot_sha256": SNAPSHOT_SHA,
        "fixture_sha256": FIXTURE_SHA,
        "fixture_receipt_sha256": FIXTURE_RECEIPT_SHA,
        "initial_vmem_sha256": sha(initial),
        "initial_payload_sha256": sha(initial_payload),
        "expected_payload_sha256": sha(expected_payload),
        "guard_policy": "preserve_and_compare_board_originals",
        "vmem_base": VMEM_BASE,
        "vmem_touched_bytes": VMEM_TOUCHED,
        "vmem_guard_bytes": GUARD_BYTES,
        "imem_saved_words": 111,
        "vmem_saved_words": 1794,
        "vmem_staged_words": 1792,
        "requires_dram": False,
        "selected_rtl_revision": program["selected_rtl_revision"],
        "model_revision": MODEL_REVISION,
    }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    (out / "program.bin").write_bytes(image)
    (out / "initial-payload.bin").write_bytes(initial_payload)
    (out / "expected-payload.bin").write_bytes(expected_payload)
    (out / "run-attention32.openocd.tcl").write_text(script)
    print(json.dumps(prepared, indent=2))


if __name__ == "__main__":
    main()
