#!/usr/bin/env python3
"""Run groups of identical physical images on the pinned penguin-perfmodel, one launch per image and output tile.

Each launch is one penguin-perfmodel run (atlas_mlir/exactness/penguin_model.py): its input panels are preloaded into
DRAM and the result window is read back, with the model's own RTL numerics (rtl-numerics). The continuation seed of
one image is the previous image's readback. No cycle estimates are produced.
"""

from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXACT = ROOT / "python/atlas_mlir/exactness"
sys.path[:0] = [str(EXACT), str(ROOT / "python")]
from atlas_mlir_native.tile_abi import TileABI
from sources import bind

bind(EXACT, ROOT, modules=("penguin_model",))
import penguin_model
from tools.check_program_decode import decode_binary
from tools.transfer_calls import written_out


@lru_cache()
def image(path):
    path = Path(path)
    raw = (path / "program.bin").read_bytes()
    abi_bytes = (path / "abi.json").read_bytes()
    abi = json.loads(abi_bytes)
    ready = json.loads((path.parents[1] / "ready.json").read_text())
    if (
        ready["build"] != path.parent.name
        or ready["image"] != sha256(raw).hexdigest()
        or ready["abi"] != sha256(abi_bytes).hexdigest()
    ):
        raise ValueError("emitted image or ABI differs from the published compilation")
    if abi["schema"] != "atlas.oot.tile-abi.v1" or len(abi["outputs"]) != 1:
        raise ValueError("unexpected Atlas tile ABI")
    ports = abi["inputs"]
    geometry = TileABI(**abi["geometry"])
    if len(ports) > geometry.input_slots or len(raw) > geometry.imem_bytes:
        raise ValueError("physical program exceeds its bound input or instruction window")
    fp8 = ("fp8_e4m3fn", "row_major", geometry.register_bytes)
    bf16 = ("bf16", "bf16_column_halves", geometry.result_bytes)
    expected = [fp8] * (len(ports) - len(ports) % 2) + ([bf16] if len(ports) % 2 else []) + [bf16]
    if len(ports) < 2 or [(p["dtype"], p["layout"], p["bytes"]) for p in ports + abi["outputs"]] != expected:
        raise ValueError("invalid FP8 inputs, BF16 continuation seed, or physical return layout")
    inventory = json.loads((ROOT / "docs/selected-variant-inventory.json").read_text())
    rows = decode_binary(inventory, raw)["instructions"]
    products = [row for row in rows if row["mode_id"] in ("VMATMUL_MXU1", "VMATMUL_ACC_MXU1")]
    if len(products) != len(ports) // 2:
        raise ValueError("physical MXU1 instruction count differs from the per-panel ABI")
    if len(rows) * 4 != len(raw):
        raise ValueError("decoded program differs from the emitted bytes")
    # With the routine of each call written out once in its place, no jump is left and nothing stands behind the ECALL.
    flat, origin = written_out([row["word_u32"] for row in rows], once=True)
    end = flat.index(0x73)
    if wrong := [n for n, word in enumerate(flat) if n > end or word & 0x7F in (0x63, 0x6F)]:
        raise ValueError(f"word {origin[wrong[0]]}: a jump of a straight-line image, or a word that no call reaches")
    return raw, abi, ready["image"], ready["abi"]


def launch(raw, ports, values, address, result_bytes):
    """Preload the ports of a straight-line image, run it once, and return its result window and the words that it ran."""
    preload = {"dram": [], "vmem": []}
    for port, value in zip(ports, values, strict=True):
        data = np.ascontiguousarray(value, np.uint8).tobytes()
        if len(data) != port["bytes"]:
            raise ValueError("transfer bytes disagree with the requested port")
        kind, at = penguin_model.bus_target(port["address"], len(data))
        preload[kind].append((at, data))
    out_kind, out_at = penguin_model.bus_target(address, result_bytes)
    # Read the inputs back too: a launch that overwrote them wrote outside its return buffer.
    dumps = {"dram": [], "vmem": []}
    for kind, rows in preload.items():
        dumps[kind] += [(at, len(data)) for at, data in rows]
    dumps[out_kind].append((out_at, result_bytes))
    # The RTL arbitrates VMEM banks and backpressures DMA, so the model must stall on hazards as the gate does
    # (penguin_runtime.py, composed_sim.py); without --interlocked it refuses the emitted schedule.
    run = penguin_model.run_program(raw, dram=preload["dram"], vmem=preload["vmem"],
                                    dump_dram=dumps["dram"], dump_vmem=dumps["vmem"], interlocked=True)
    if not run.halted or run.halt != "ecall":
        raise ValueError(f"unexpected halt: stop={run.stop} halt={run.halt} error={run.error}")
    # Straight line: every word retires once up to the ECALL (penguin-perfmodel does not count the halting ECALL as
    # retired, and reports the PC after it, in words). Behind it stand only the routines of calls, whose words come on top.
    end = [raw[at:at + 4] for at in range(0, len(raw), 4)].index((0x73).to_bytes(4, "little"))
    called = len(raw) // 4 > end + 1
    if run.pc != end + 1 or (run.instructions <= end if called else run.instructions != end):
        raise ValueError("straight-line image changed its control flow")
    read = {"dram": list(run.dram), "vmem": list(run.vmem)}
    for kind, rows in preload.items():
        for _, data in rows:
            if read[kind].pop(0) != data:
                raise ValueError("device wrote outside its return buffers")
    return np.frombuffer(read[out_kind].pop(0), np.uint8), run.instructions + 1


def execute(request, metadata):
    root = Path(request["directory"])
    a, w = [np.load(root / f"{name}.npy", allow_pickle=False, mmap_mode="r") for name in ("lhs", "rhs")]
    if (
        a.ndim != 2
        or w.ndim != 2
        or a.dtype != np.uint8
        or w.dtype != np.uint8
        or a.shape[1] != w.shape[1]
        or min(*a.shape, *w.shape) <= 0
    ):
        raise ValueError("image service expected matching, nonempty FP8 operand matrices")
    m, k = a.shape
    n = w.shape[0]
    compiled = [image(path) for path in request["images"]]
    if not compiled or any(c[1]["geometry"] != compiled[0][1]["geometry"] for c in compiled):
        raise ValueError("all constituent programs must share a verified tile ABI")
    geom = TileABI(**compiled[0][1]["geometry"])
    tm, tn, tk = (
        (v + tile - 1) // tile for v, tile in zip((m, n, k), (geom.tile_m, geom.tile_n, geom.tile_k))
    )

    def panels(array, tiles, extent):
        padded = np.pad(array, ((0, tiles * extent - array.shape[0]), (0, tk * geom.tile_k - k)))
        return padded.reshape(tiles, extent, tk, geom.tile_k).transpose(0, 2, 1, 3)

    av, bv = panels(a, tm, geom.tile_m), panels(w, tn, geom.tile_n)
    result = np.empty((tm, tn, geom.tile_m, geom.tile_n), np.uint16)
    records = []
    for raw, abi, digest, abi_digest in compiled:
        records.append(
            {
                "program_sha256": digest,
                "abi_sha256": abi_digest,
                "words": len(raw) // 4,
                "launches": 0,
                "instructions_executed": 0,
            }
        )
    block = int(os.environ.get("ATLAS_MODEL_BATCH", "128"))
    if block < 1:
        raise ValueError("ATLAS_MODEL_BATCH must be positive")
    for start in range(0, tm * tn, block):
        ids = np.arange(start, min(tm * tn, start + block))
        row, col = ids // tn, ids % tn
        k0 = 0
        seed = None
        for (raw, abi, _, _), record in zip(compiled, records, strict=True):
            ports = abi["inputs"]
            count = len(ports) // 2
            inputs = []
            for p in range(count):
                for t, indices in ((av, row), (bv, col)):
                    inputs.append(t[indices, k0 + p].reshape(len(ids), geom.register_bytes))
            if seed is not None:
                inputs.append(seed)
            if len(inputs) != len(ports):
                raise ValueError("continuation ABI does not match actual live state")
            address = abi["outputs"][0]["address"]
            outputs = []
            for index in range(len(ids)):
                output, executed = launch(raw, ports, [value[index] for value in inputs], address, geom.result_bytes)
                outputs.append(output)
                record["instructions_executed"] += executed
            seed = np.stack(outputs)
            k0 += count
            record["launches"] += len(ids)
        if k0 != tk:
            raise ValueError("launch sequence did not cover the reduction")
        logical = (
            np.ascontiguousarray(seed)
            .view(np.uint16)
            .reshape(len(ids), geom.result_registers, geom.tile_m, geom.tile_n // geom.result_registers)
            .transpose(0, 2, 1, 3)
            .reshape(len(ids), geom.tile_m, geom.tile_n)
        )
        result[row, col] = logical
    out = result.transpose(0, 2, 1, 3).reshape(tm * geom.tile_m, tn * geom.tile_n)[:m, :n].copy()
    np.save(root / "output.npy", out)
    return {
        "mkn": [m, k, n],
        "reference_model": "penguin-perfmodel",
        "reference_model_revision": penguin_model.PENGUIN_PIN,
        "backend": "penguin-perfmodel",
        "numerics": "rtl",
        "programs": records,
        "image_directories": request["images"],
        "k32_instructions": tm * tn * tk,
        "operand_sha256": [sha256(x.tobytes()).hexdigest() for x in (a, w)],
        "output_sha256": sha256(out.tobytes()).hexdigest(),
        **metadata,
    }


if __name__ == "__main__":
    metadata = None
    for line in sys.stdin:
        try:
            if metadata is None:
                identity = penguin_model.penguin_identity()
                metadata = {
                    "reference_model_binary_sha256": identity["binary_sha256"],
                    "model_driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                }
            answer = execute(json.loads(line), metadata)
        except Exception:
            answer = {"error": traceback.format_exc()}
        print(json.dumps(answer), flush=True)
