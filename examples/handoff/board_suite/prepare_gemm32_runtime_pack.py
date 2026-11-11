#!/usr/bin/env python3
"""Offline preparation for a pinned pretrained BF16→VPU→MXU panel."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
from prepare_gemm32_vmem import (
    HERE,
    IMEM_LIMIT,
    TASK,
    VMEM_LIMIT,
    checked_array,
    inside_task,
    sha,
    words,
)

SOURCE_SHA = "fe357eb76fa1a4fe41e4bda6d928ccfaa882c3ec83cb5fb1d147761bdab53730"
IMAGE_SHA = "9d86504a03f7f543f469467fe424db20d7390ba5b5137652710822b48ec1285c"
MODEL_RECEIPT_SHA = "5f79bd9bdd701c3970c301da214668fa1481dc89e9ef85e03921bb67661a90c5"
FIXTURE_SHA = "e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f"
VMEM_WINDOW_BYTES = 6144
MXU1_SOURCE_SHA = "2cdf366b704dcdfd52733308695a5e9063e7e8b62dc83fb72ea379d01696842b"
MXU1_IMAGE_SHA = "87788057c060dcd31b9fa0ad0940e715da760502e483d127c96fd3116da6a65c"
MXU1_MODEL_RECEIPT_SHA = (
    "16f95743af22a7fa19daa47a65abe32a917db0b06f542918e49798ae91f4432e"
)
PATCH_SOURCE_SHA = "f79bd44306e359b750d3895303f54b27dad92882ac6c6632334f118d795cc83b"
PATCH_IMAGE_SHA = "4da650d2bf134ec00e160c21755a9956c416228eb5fcbd7fa0657dee25207747"
PATCH_MODEL_RECEIPT_SHA = (
    "7f2d0fac459536271b4bc3d32e998f137147f2d663d52d54b180ce0a93534067"
)
PATCH_FIXTURE_SHA = "04e46a5bed9b024c066c3f70bedc5d26865b2d176b2cc431f0d44d5930965170"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--mxu1",
        action="store_true",
        help="select the independently qualified MXU1 arithmetic",
    )
    mode.add_argument(
        "--patch",
        action="store_true",
        help="select the pretrained patch Conv2d partial panel",
    )
    args = parser.parse_args()
    fixture, receipt_path = inside_task(args.fixture), inside_task(args.receipt)
    out = args.out.resolve()
    if not out.is_relative_to(TASK):
        raise ValueError("output must be task-local")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("fixture_sha256") != sha(fixture.read_bytes()):
        raise ValueError("fixture hash mismatch")
    if receipt.get("panel_mnk") != [32, 32, 32]:
        raise ValueError("only one 32x32x32 panel is supported")
    with np.load(fixture, allow_pickle=False) as data:
        packed = checked_array(data, receipt, "activation_fp8", np.dtype("uint8"))
        weight = checked_array(data, receipt, "weight_fp8", np.dtype("uint8"))
        expected = checked_array(
            data, receipt, "expected_bf16_words", np.dtype("uint16")
        )
        source = data["source_activation_bf16_words"]
        if source.shape != (32, 32) or source.dtype != np.dtype("uint16"):
            raise ValueError("source BF16 activation must be 32x32 uint16")
    # The source VLOAD pair expects the captured row-major BF16 payload.
    source_raw = np.ascontiguousarray(source, dtype="<u2").tobytes()
    if args.mxu1:
        from atlas_mlir_native.reference import mxu1_cap448_lane

        dot = np.array(
            [
                mxu1_cap448_lane(
                    tuple(map(int, packed[row])), tuple(map(int, weight[col]))
                )
                for row in range(32)
                for col in range(32)
            ],
            dtype="<u2",
        ).reshape(32, 32)
        exponents = (dot >> 7) & 255
        if not np.all((exponents >= 17) & (exponents <= 254)):
            raise ValueError("MXU1 result outside exact BF16 scaling domain")
        expected = (dot.astype(np.int32) - 0x800).astype("<u2")
    output_raw = (
        np.ascontiguousarray(expected[:, :16], dtype="<u2").tobytes()
        + np.ascontiguousarray(expected[:, 16:], dtype="<u2").tobytes()
    )
    if args.patch:
        program_source = HERE / "patch32_runtime_pack_vmem_counter.mlir"
        model_path = HERE / "patch32_runtime_pack_model_receipt.json"
        source_sha, image_sha = PATCH_SOURCE_SHA, PATCH_IMAGE_SHA
        model_receipt_sha = PATCH_MODEL_RECEIPT_SHA
        model_schema = "merlin.patch32_runtime_pack_vmem_model.v1"
    elif args.mxu1:
        program_source = HERE / "gemm32_runtime_pack_mxu1_vmem_counter.mlir"
        model_path = HERE / "gemm32_runtime_pack_mxu1_model_receipt.json"
        source_sha, image_sha = MXU1_SOURCE_SHA, MXU1_IMAGE_SHA
        model_receipt_sha = MXU1_MODEL_RECEIPT_SHA
        model_schema = "merlin.gate32_runtime_pack_mxu1_vmem_model.v1"
    else:
        program_source = HERE / "gemm32_runtime_pack_vmem_counter.mlir"
        model_path = HERE / "gemm32_runtime_pack_model_receipt.json"
        source_sha, image_sha = SOURCE_SHA, IMAGE_SHA
        model_receipt_sha = MODEL_RECEIPT_SHA
        model_schema = "merlin.gate32_runtime_pack_vmem_model.v1"
    model = json.loads(model_path.read_text())
    subprocess.run(
        [
            str(args.atlas_bin / "atlas-opt"),
            "--verify-atlas-machine-stream",
            str(program_source),
            "-o",
            "/dev/null",
        ],
        check=True,
    )
    emitted = subprocess.check_output(
        [str(args.atlas_bin / "atlas-emit"), str(program_source)], text=True
    )
    image_words = emitted.splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in image_words)
    program = json.loads(
        subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(program_source)],
            text=True,
        )
    )
    if len(image) > IMEM_LIMIT or VMEM_WINDOW_BYTES + 8 > VMEM_LIMIT:
        raise ValueError("image or VMEM exceeds conservative board limit")
    if any(row["operation"] == "atlas.dma" for row in program["instructions"]):
        raise ValueError("runtime-pack panel uses DMA")
    if program["instructions"][-1]["operation"] != "atlas.trap":
        raise ValueError("runtime-pack image must end in ECALL")

    reasons = []
    expected_fixture_sha = PATCH_FIXTURE_SHA if args.patch else FIXTURE_SHA
    if receipt.get("fixture_sha256") != expected_fixture_sha:
        reasons.append("fixture is not the pinned pretrained panel")
    required_codes = (120, 116) if args.patch else (122, 116)
    if (
        receipt.get("activation_e8m0_code"),
        receipt.get("weight_e8m0_code"),
    ) != required_codes:
        reasons.append(f"program requires activation/weight codes {required_codes}")
    domain = receipt.get("mxu0_fp8_domain", {})
    admitted = lambda values: bool(
        np.all(
            (values == 0)
            | ((values >= 8) & (values <= 119))
            | ((values >= 136) & (values <= 247))
        )
    )
    if (
        receipt.get("target_domain") != "mxu0_capped"
        or (args.patch and (not admitted(packed) or not admitted(weight)))
        or (
            not args.patch
            and (
                not domain.get("all_activation_codes_admitted")
                or not domain.get("all_weight_codes_admitted")
            )
        )
    ):
        reasons.append("fixture is outside the qualified MXU0 FP8 domain")
    if args.patch and (
        receipt.get("schema") != "smolvla.atlas_patch_panel.v1"
        or receipt.get("restoration_exponent") != -18
        or model.get("patch_gather_compiled") is not False
        or model.get("bias_compiled") is not False
        or model.get("reduction_k_covered") != [0, 32]
        or model.get("reduction_k_total") != 768
    ):
        reasons.append(
            "patch fixture or model is not the qualified K32 partial-convolution scope"
        )
    if (sha(program_source.read_bytes()), sha(image), sha(model_path.read_bytes())) != (
        source_sha,
        image_sha,
        model_receipt_sha,
    ):
        reasons.append("pinned program source, image, or model receipt changed")
    if (
        model.get("schema") != model_schema
        or model.get("execution_tier") != "npu_model_only"
        or model.get("fixture_sha256") != receipt.get("fixture_sha256")
        or model.get("source_sha256") != sha(program_source.read_bytes())
        or model.get("program_sha256") != sha(image)
        or model.get("program_bytes") != len(image)
        or model.get("expected_bf16_sha256") != sha(expected.tobytes())
        or model.get("matrix_unit", "MXU0") != ("MXU1" if args.mxu1 else "MXU0")
        or model.get("expected_packed_activation_sha256") != sha(packed.tobytes())
        or model.get("source_activation_bf16_sha256") != sha(source.tobytes())
        or model.get("vmem_window_bytes") != VMEM_WINDOW_BYTES
        or model.get("vmem_guard_bytes") != 8
        or model.get("requires_dram") is not False
        or model.get("model_source", {}).get("revision")
        != "74982e7c68bd28ba6505b4df37290f198102ccce"
    ):
        reasons.append(
            "model qualification does not bind exact fixture, image, outputs, and target"
        )
    samples = model.get("samples", [])
    if (
        len(samples) < 2
        or any(
            sample.get("output_sha256") != sha(output_raw)
            or sample.get("packed_activation_sha256") != sha(packed.tobytes())
            or sample.get("dma_bytes") != 0
            or sample.get("cycle_csr_delta", 0) <= 0
            or sample.get("instruction_csr_delta", 0) <= 0
            for sample in samples
        )
        or len(
            {
                (
                    sample.get("device_cycles"),
                    sample.get("output_sha256"),
                    sample.get("packed_activation_sha256"),
                )
                for sample in samples
            }
        )
        != 1
    ):
        reasons.append(
            "repeated target-model packed activation/output evidence is absent"
        )
    out.mkdir(parents=True, exist_ok=False)
    prepared = {
        "schema": "atlas.patch32_runtime_pack_preparation.v1"
        if args.patch
        else "atlas.gemm32_runtime_pack_mxu1_preparation.v1"
        if args.mxu1
        else "atlas.gemm32_runtime_pack_preparation.v1",
        "matrix_unit": "MXU1" if args.mxu1 else "MXU0",
        "fixture_sha256": sha(fixture.read_bytes()),
        "fixture_receipt_sha256": sha(receipt_path.read_bytes()),
        "model_receipt_sha256": sha(model_path.read_bytes()),
        "source_sha256": sha(program_source.read_bytes()),
        "image_sha256": sha(image),
        "image_bytes": len(image),
        "source_bf16_sha256": sha(source.tobytes()),
        "weight_fp8_sha256": sha(weight.tobytes()),
        "packed_activation_sha256": sha(packed.tobytes()),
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
        script = (HERE / "run-gemm32-runtime-pack.openocd.tcl.in").read_text()
        replacements = {
            "@@SOURCE_WORDS@@": " ".join(words(source_raw)),
            "@@W_WORDS@@": " ".join(words(weight.tobytes())),
            "@@EXPECTED_WORDS@@": " ".join(words(output_raw)),
            "@@PACKED_EXPECTED_WORDS@@": " ".join(words(packed.tobytes())),
            "@@IMAGE_WORDS@@": " ".join(image_words),
            "@@FIXTURE_SHA256@@": prepared["fixture_sha256"],
            "@@IMAGE_SHA256@@": prepared["image_sha256"],
        }
        for token, value in replacements.items():
            if script.count(token) != 1:
                raise ValueError(f"template token count mismatch: {token}")
            script = script.replace(token, value)
        (out / "run-gemm32-runtime-pack.openocd.tcl").write_text(script)
    print(json.dumps(prepared, indent=2))


if __name__ == "__main__":
    main()
