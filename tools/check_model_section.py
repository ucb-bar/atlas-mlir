#!/usr/bin/env python3
"""Run a compiled, ordered-K Atlas section on the pinned instruction model."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


def frame(abi, inputs, expected):
    """Pack interleaved FP8 panel pairs and an adversarial BF16 destination."""
    count = len(inputs)
    if (abi.get("schema") != "atlas.oot.tile-abi.v1" or count < 2 or count % 2
            or len(abi["inputs"]) != count or len(abi["outputs"]) != 1):
        raise ValueError("expected one FP8 argument pair per K panel and one BF16 output")
    rows = [*abi["inputs"], *abi["outputs"]]
    for index, (row, data) in enumerate(zip(rows, [*inputs, expected], strict=True)):
        dtype, layout = ("fp8_e4m3fn", "row_major") if index < count else ("bf16", "bf16_column_halves")
        size = 1024 if index < count else 2048
        if (row["index"] != (index if index < count else 0) or row["dtype"] != dtype
                or row["layout"] != layout or row["bytes"] != len(data) or len(data) != size
                or type(row["address"]) != int or row["address"] % 32 or not 0 <= row["address"] < 2**32):
            raise ValueError("tile input/output differs from its declared byte extent, order or physical layout")
    base = min(row["address"] for row in rows)
    extents = [(r["address"] - base, r["address"] - base + r["bytes"]) for r in rows]
    ordered = sorted(extents)
    if (any(a[1] > b[0] for a, b in zip(ordered, ordered[1:]))
            or ordered[-1][1] > max(1 << 16, len(rows) * 2048) or base + ordered[-1][1] + 64 > 1 << 32):
        raise ValueError("overlapping or excessive bounded tile memory window")
    initial = bytearray((17 * i + 43) % 256 for i in range(ordered[-1][1] + 64))
    for (lo, hi), data in zip(extents[:count], inputs, strict=True):
        initial[lo:hi] = data
    lo, hi = extents[count]
    initial[lo:hi] = bytes(value ^ 255 for value in expected)
    return base, initial, (lo, hi)


def check(oot, model_root, compiled, capsule, out):
    """Re-use the independent decoder and RTL-numerics simulator used by PR 53."""
    import torch

    # The checker imports only the OOT's independent decoder/runtime and BF16 layout.
    sys.path.insert(0, str(oot / "python/atlas_mlir/exactness"))
    sys.path.insert(0, str(oot / "python"))
    sys.path.insert(0, str(model_root))
    from sources import bind
    bind(oot / "python/atlas_mlir/exactness", oot, modules=("model_runtime",))
    from model_runtime import MODEL_PIN, ModelRuntime
    from atlas_mlir_native.layout import pack_bf16_pair_halves, unpack_bf16_pair_halves

    revision = subprocess.check_output(["git", "-C", str(model_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != MODEL_PIN:
        raise ValueError(f"NPU model revision {revision} differs from required {MODEL_PIN}")
    torch.set_num_threads(1)
    abi_bytes = (compiled / "abi.json").read_bytes()
    raw = (compiled / "program.bin").read_bytes()
    abi = json.loads(abi_bytes)
    with np.load(capsule / "tensors.npz", allow_pickle=False) as tensors:
        lhs, rhs, result = (tensors[key] for key in ("lhs_fp8", "rhs_fp8", "result_bf16"))
    if lhs.ndim == rhs.ndim == 2 and lhs.shape == rhs.shape:
        if lhs.shape[0] != 32 or not lhs.shape[1] or lhs.shape[1] % 32:
            raise ValueError("expected 32 operand rows and a padded multiple of 32 K lanes")
        lhs = lhs.reshape(32, -1, 32).transpose(1, 0, 2)
        rhs = rhs.reshape(32, -1, 32).transpose(1, 0, 2)
    if (lhs.ndim != 3 or lhs.shape != rhs.shape or not lhs.shape[0] or lhs.shape[1:] != (32, 32)
            or result.shape != (32, 32)
            or (lhs.dtype, rhs.dtype, result.dtype) != (np.uint8, np.uint8, np.uint16)):
        raise ValueError("expected matching FP8 operand panel pairs [T,32,32] and one BF16 result [32,32]")
    pages = [panel.tobytes() for pair in zip(lhs, rhs, strict=True) for panel in pair]
    expected = pack_bf16_pair_halves(result.astype("<u2", copy=False).tobytes())
    base, initial, (lo, hi) = frame(abi, pages, expected)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"model output must be empty: {out}")
    # A full-K program issues a pair of tile DMAs per panel. Give longer
    # streams a proportional watchdog while retaining the one-tile default.
    max_cycles = max(100_000, 4096 * len(lhs))
    runtime = ModelRuntime(oot, model_root, [raw], out, memory_bytes=len(initial),
                           memory_base=base, max_cycles=max_cycles)
    runtime.memory[:] = initial
    for index, (word,) in enumerate(struct.iter_unpack("<I", raw)):
        runtime.write(None, 0x20000 + index * 4, word)
    runtime.write(None, 0x40018, 1)
    receipt = runtime.finish()
    actual = runtime.memory
    if actual[:lo] != initial[:lo] or actual[hi:] != initial[hi:]:
        raise AssertionError("instruction model changed bytes outside the declared BF16 result")
    logical = unpack_bf16_pair_halves(bytes(actual[lo:hi]))
    np.testing.assert_array_equal(np.frombuffer(logical, dtype="<u2").reshape(32, 32), result, strict=True)
    (out / "readback.bf16le").write_bytes(logical)
    report = {"schema": "atlas.oot.model-section-check.v1", "model_revision": revision,
              "numerics": receipt["numerics"], "halted": True, "runtime_errors": receipt["errors"],
              "program_sha256": sha256(raw).hexdigest(), "abi_sha256": sha256(abi_bytes).hexdigest(),
              "tensors_sha256": sha256((capsule / "tensors.npz").read_bytes()).hexdigest(),
              "output_sha256": sha256(logical).hexdigest(), "result_words_checked": result.size,
              "k_panels": int(lhs.shape[0]), "logical_k_capacity": int(lhs.shape[0]) * 32,
              "model_cycles": receipt["total_cycles"], "watchdog_cycles": max_cycles,
              "nonzero_magnitudes": int(np.count_nonzero(result & 0x7fff)),
              "guard_and_input_bytes_checked": len(initial) - len(expected), "instructions": len(raw) // 4}
    (out / "check.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oot", type=Path, default=Path(__file__).resolve().parents[1])
    for name in ("model-root", "compiled", "capsule", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    arguments = {name: path.resolve() for name, path in vars(parser.parse_args()).items()}
    print(json.dumps(check(**arguments), indent=2))
