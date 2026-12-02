"""Deterministic signed E4M3 witnesses and independent integer references."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _bf16_integer(value: int) -> int:
    # All fixture sums are small integers and exactly representable in BF16.
    return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16


def _conv_inputs(variant: int) -> tuple[bytes, bytes, list[list[int]]]:
    # NHWC 1x8x8x96; weights [OC=32, KH=3, KW=3, CI=96].
    image = bytearray(8 * 8 * 96)
    weights = bytearray(32 * 3 * 3 * 96)
    for h in range(8):
        for w in range(8):
            for c in (0, 95):
                sign = -1 if variant and (h + w + c) % 2 else 1
                image[(h * 8 + w) * 96 + c] = 0xB8 if sign < 0 else 0x38
    for oc in range(32):
        for kh in range(3):
            for kw in range(3):
                for c in (0, 95):
                    sign = -1 if (oc + kh + 2 * kw + c) % 2 else 1
                    weights[((oc * 3 + kh) * 3 + kw) * 96 + c] = 0xB8 if sign < 0 else 0x38
    col = bytearray(36 * 864)
    reference = [[0] * 32 for _ in range(36)]
    for oh in range(6):
        for ow in range(6):
            row = oh * 6 + ow
            for kh in range(3):
                for kw in range(3):
                    src = ((oh + kh) * 8 + ow + kw) * 96
                    dst = row * 864 + (kh * 3 + kw) * 96
                    col[dst:dst + 96] = image[src:src + 96]
            for oc in range(32):
                total = 0
                for kh in range(3):
                    for kw in range(3):
                        for c in (0, 95):
                            lhs = image[((oh + kh) * 8 + ow + kw) * 96 + c]
                            rhs = weights[((oc * 3 + kh) * 3 + kw) * 96 + c]
                            total += (1 if lhs == 0x38 else -1) * (1 if rhs == 0x38 else -1)
                reference[row][oc] = total
    # Check the im2col transform against the direct spatial convolution.
    for row in range(36):
        for oc in range(32):
            dot = sum((1 if col[row * 864 + i] == 0x38 else -1) *
                      (1 if weights[oc * 864 + i] == 0x38 else -1)
                      for i in range(864) if col[row * 864 + i] and weights[oc * 864 + i])
            if dot != reference[row][oc]:
                raise ValueError("im2col differs from direct convolution")
    return bytes(col), bytes(weights), reference


def _gemm_inputs(m: int, k: int, n: int, variant: int) -> tuple[bytes, bytes, list[list[int]]]:
    a = bytearray(m * k)
    w = bytearray(n * k)
    active = sorted({0, k - 1})
    for row in range(m):
        for index in active:
            a[row * k + index] = 0xB8 if variant and row % 2 else 0x38
    for col in range(n):
        for index in active:
            w[col * k + index] = 0xB8 if col % 2 else 0x38
    reference = [[len(active) * (-1 if variant and row % 2 else 1) *
                  (-1 if col % 2 else 1) for col in range(n)] for row in range(m)]
    return bytes(a), bytes(w), reference


def make_fixtures(compiled: Path, output: Path, *, convolution: bool = False) -> dict:
    from atlas_mlir_native.looped_tiling import prepare_execution_plan
    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs

    request = KernelRequest.from_record(json.loads((compiled / "source-request.json").read_text()))
    _, plan, streaming = prepare_execution_plan(request)
    if streaming:
        raise ValueError("fixture needs one full-shape image")
    m, n, k = plan.extents
    execution = json.loads((compiled / "execution_plan.json").read_text())
    if execution["shape"] != [m, n] or execution.get("reduction_extent", k) != k:
        raise ValueError("execution plan differs from fixture shape")
    if convolution and (m, k, n) != (36, 864, 32):
        raise ValueError("convolution fixture shape changed")
    output.mkdir()
    records = []
    for variant in (0, 1):
        a, w, reference = (_conv_inputs(variant) if convolution else
                           _gemm_inputs(m, k, n, variant))
        packed = materialize_looped_mnk_inputs(
            plan, {request.nodes[0].id: a, request.nodes[1].id: w})
        expected = bytearray(execution["output_bytes"])
        for row in range(m):
            for col in range(n):
                tile = (row // 32) * plan.counts[1] + col // 32
                lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
                struct.pack_into("<H", expected, tile * 2048 + lane * 2,
                                 _bf16_integer(reference[row][col]))
        buffer_bytes = execution.get("input_buffer_bytes") or [execution["input_bytes"], execution["weight_bytes"]]
        if list(map(len, packed)) != buffer_bytes:
            raise ValueError("packed input size differs from execution plan")
        directory = output / f"sample-{variant}"
        directory.mkdir()
        inputs = []
        for index, payload in enumerate(packed):
            path = directory / f"input-{index}.bin"
            path.write_bytes(payload)
            inputs.append({"path": str(path.relative_to(output)),
                           "address": execution["input_addresses"][index],
                           "bytes": len(payload), "sha256": _sha(payload)})
        path = directory / "expected.bin"
        path.write_bytes(expected)
        records.append({"name": directory.name, "inputs": inputs,
                        "expected": {"path": str(path.relative_to(output)),
                                     "address": execution["output_addresses"][0],
                                     "bytes": len(expected), "sha256": _sha(expected)}})
    result = {"schema": "atlas.board_suite_fixture.v1", "shape_mkn": [m, k, n],
              "computation": "valid_nhwc_conv3x3_as_im2col_gemm" if convolution else "gemm",
              "encoding": "e4m3_finite_signed_ones_and_positive_zero",
              "output": "bf16_pair_halves", "reference": "exact_small_integer_bf16",
              "samples": records}
    (output / "fixture.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
