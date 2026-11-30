#!/usr/bin/env python3
"""Run groups of identical physical images on independent npu_model functional states.

Programs share their scalar PC/address path. torch.vmap carries one set of tensor
registers and byte memory per launch. Only the qualified integer K32 primitive
uses a native parallel implementation. No cycle estimates are produced.
"""

import ctypes
from functools import lru_cache
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = Path(os.environ["NPU_MODEL_ROOT"]).resolve()
EXACT = ROOT / "python/atlas_mlir/exactness"
sys.path[:0] = [str(ORIGINAL), str(EXACT), str(ROOT / "python")]
from atlas_mlir_native.tile_abi import TileABI
from sources import bind

bind(EXACT, ROOT, modules=("model_runtime", "functional_runtime"))
from model_runtime import MODEL_PIN, authenticate_model
from functional_runtime import PhysicalFunctionalState
from npu_model.configs import isa_definition, numerics, rtl_math
from npu_model.functional import FunctionalConfig
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction
from qualified_native_dot import load_qualified_math
from qualify import original_sources


# Batched tensor type reinterpretation for physical FP8/BF16 register views.
@torch.library.register_vmap("aten::view.dtype")
def _view(info, dims, x, dtype):
    if dims[0] is None:
        return x.view(dtype), None
    return x.movedim(dims[0], 0).contiguous().view(dtype), 0


class Memory:
    """Independent 1 KiB pages for this image's DMA and raw vector transfers."""

    def __init__(self, page_bytes):
        self.page_bytes = page_bytes
        self.pages = {}
        self.writable = None

    def addresses(self, key):
        if (
            key.step is not None
            or key.start % self.page_bytes
            or key.stop % self.page_bytes
            or key.stop <= key.start
        ):
            raise ValueError(f"image uses an unsupported memory transfer {key}")
        return range(key.start, key.stop, self.page_bytes)

    def __getitem__(self, key):
        parts = [self.pages[i] for i in self.addresses(key)]
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def __setitem__(self, key, value):
        addresses = self.addresses(key)
        if value.numel() != len(addresses) * self.page_bytes or value.element_size() != 1:
            raise ValueError(f"transfer bytes disagree with the requested pages {key}")
        for i, address in enumerate(addresses):
            if self.writable is not None and address not in self.writable:
                raise ValueError(f"device wrote outside its return buffers at {address:#x}")
            self.pages[address] = value.flatten()[i * self.page_bytes : (i + 1) * self.page_bytes].clone()


def math_adapter(cache):
    qualification = Path(os.environ["ATLAS_CHECKER_QUALIFICATION"]) / "qualification.json"
    sources = {name: ORIGINAL / f"npu_model/configs/{name}.py" for name in ("numerics", "rtl_math")}
    original_sources(ORIGINAL, MODEL_PIN, sources)
    math = load_qualified_math(numerics.NUMERICS["rtl"], rtl_math.product, sources, qualification, cache)
    candidate = math._candidate
    native = candidate._library.merlin_seeded_anchor_dot
    src = EXACT / "batched_dot.c"
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        libpath = Path(tmp) / "batch.so"
        compiler = Path(shutil.which("cc")).resolve(strict=True)
        flags = ["-shared", "-O3", "-fPIC", "-fopenmp"]
        subprocess.run([str(compiler), *flags, str(src), "-o", str(libpath)], check=True)
        wrapper = {
            "compiler_sha256": sha256(compiler.read_bytes()).hexdigest(),
            "flags": flags,
            "library_sha256": sha256(libpath.read_bytes()).hexdigest(),
        }
        lib = ctypes.CDLL(str(libpath))
    run = lib.atlas_batch_dot
    run.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t, ctypes.c_int]
    run.restype = ctypes.c_int
    threads = max(1, int(os.environ.get("ATLAS_MODEL_THREADS", "8")))

    @torch.library.custom_op("atlas_model::dot", mutates_args=())
    def dot(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return math.inner_product_matmul(a, b, c)

    @dot.register_vmap
    def batched(info, dims, a, b, c):
        def batch(x, d):
            return (
                x.unsqueeze(0).expand(info.batch_size, -1, -1) if d is None else x.movedim(d, 0)
            ).contiguous()

        a, b, c = [batch(x, d) for x, d in zip((a, b, c), dims, strict=True)]
        if (
            a.shape[1:] != (32, 32)
            or b.shape != a.shape
            or c.shape != a.shape
            or a.element_size() != 1
            or b.element_size() != 1
            or c.dtype != torch.bfloat16
            or any(x.device.type != "cpu" for x in (a, b, c))
        ):
            raise ValueError("the functional model requested a non-K32 native dot")
        out = torch.empty_like(c)
        if run(
            native,
            candidate._table_pointer,
            a.data_ptr(),
            b.data_ptr(),
            c.data_ptr(),
            out.data_ptr(),
            info.batch_size,
            threads,
        ):
            raise RuntimeError("batched model47 kernel failed")
        return out, 0

    class Proxy:
        inner_product_matmul = staticmethod(dot)

    return Proxy(), {
        "qualification_sha256": sha256(qualification.read_bytes()).hexdigest(),
        "batched_adapter_sha256": sha256(src.read_bytes()).hexdigest(),
        "batched_adapter_build": wrapper,
        "dot_build": candidate.build_identity,
        "model_driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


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
    instructions = tuple(model_instruction(row, inventory, isa_definition) for row in rows)
    if b"".join(int(op.to_bytecode()).to_bytes(4, "little") for op in instructions) != raw:
        raise ValueError("decoded model program differs from the emitted bytes")
    return instructions, abi, ready["image"], ready["abi"]


def execute(request, math, metadata):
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
    for ins, abi, digest, abi_digest in compiled:
        records.append(
            {
                "program_sha256": digest,
                "abi_sha256": abi_digest,
                "words": len(ins),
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
        for (ins, abi, _, _), record in zip(compiled, records, strict=True):
            ports = abi["inputs"]
            count = len(ports) // 2
            inputs = []
            for p in range(count):
                for t, indices in ((av, row), (bv, col)):
                    inputs.append(
                        torch.from_numpy(t[indices, k0 + p].copy()).reshape(len(ids), geom.register_bytes)
                    )
            if seed is not None:
                inputs.append(seed)
            if len(inputs) != len(ports):
                raise ValueError("continuation ABI does not match actual live state")
            address = abi["outputs"][0]["address"]

            def launch(*values):
                state = PhysicalFunctionalState(FunctionalConfig(numerics="rtl"))
                state.vmem = Memory(geom.register_bytes)
                state.dram = Memory(geom.register_bytes)
                state.math = math
                for port, value in zip(ports, values, strict=True):
                    base = port["address"]
                    state.dram[base : base + port["bytes"]] = value
                state.dram.writable = set(range(address, address + geom.result_bytes, geom.register_bytes))
                for pc, op in enumerate(ins):
                    state.execute_pc, state.npc, state.redirect_requested = pc, pc + 1, False
                    op.exec(state)
                    if state.redirect_requested or state.halted != (pc == len(ins) - 1):
                        raise ValueError("straight-line image changed its control flow")
                if state.halt_reason != "ecall":
                    raise ValueError(f"unexpected halt {state.halt_reason}")
                return state.dram[address : address + geom.result_bytes]

            seed = torch.vmap(launch)(*inputs)
            k0 += count
            record["launches"] += len(ids)
            record["instructions_executed"] += len(ids) * len(ins)
        if k0 != tk:
            raise ValueError("launch sequence did not cover the reduction")
        logical = (
            seed.contiguous()
            .view(torch.uint16)
            .reshape(len(ids), geom.result_registers, geom.tile_m, geom.tile_n // geom.result_registers)
            .transpose(1, 2)
            .reshape(len(ids), geom.tile_m, geom.tile_n)
        )
        result[row, col] = logical.numpy()
    out = result.transpose(0, 2, 1, 3).reshape(tm * geom.tile_m, tn * geom.tile_n)[:m, :n].copy()
    np.save(root / "output.npy", out)
    return {
        "mkn": [m, k, n],
        "npu_model": MODEL_PIN,
        "backend": "functional",
        "numerics": "qualified_native_model47",
        "programs": records,
        "image_directories": request["images"],
        "k32_instructions": tm * tn * tk,
        "operand_sha256": [sha256(x.tobytes()).hexdigest() for x in (a, w)],
        "output_sha256": sha256(out.tobytes()).hexdigest(),
        **metadata,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cache = Path(os.environ["ATLAS_CHECKER_QUALIFICATION"]).parent / "qualified-build"
    cache.mkdir(parents=True, exist_ok=True)
    adapter = None
    for line in sys.stdin:
        try:
            if adapter is None:
                authenticate_model(ORIGINAL)
                adapter, metadata = math_adapter(cache)
            answer = execute(json.loads(line), adapter, metadata)
        except Exception:
            answer = {"error": traceback.format_exc()}
        print(json.dumps(answer), flush=True)
