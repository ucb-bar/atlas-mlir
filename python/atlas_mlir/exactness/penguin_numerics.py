"""penguin-perfmodel's RTL numerics for Python checkers, through a C ABI over its rtl-math crate.

The arithmetic is penguin-perfmodel's own (rtl-math at the pinned checkout, ATLAS_PENGUIN_ROOT). This module only
builds penguin_rtl_math/lib.rs, a loop-over-arrays C ABI, against that crate with cargo, and calls it with ctypes.
Arrays are numpy uint16 (BF16 bits)
and uint8 (E4M3 bits).
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

import penguin_model

UNARY = ("rcp", "exp", "exp2", "relu", "sin", "cos", "tanh", "log2", "sqrt", "square", "cube")
BINARY = ("add", "sub", "mul", "min", "max")
_SOURCE = Path(__file__).with_name("penguin_rtl_math") / "lib.rs"


@lru_cache(maxsize=None)
def library() -> ct.CDLL:
    root = penguin_model.penguin_root()
    identity = penguin_model.penguin_identity(root)
    source = _SOURCE.read_bytes()
    key = sha256(source + str(root).encode() + penguin_model.PENGUIN_PIN.encode()).hexdigest()[:16]
    # Beside the model binary, in ROOT/target, the cargo target directory it was built in.
    cache = Path(identity["binary"]).parents[1] / "atlas-rtl-math-ffi" / key
    built = cache / "target/release/libpenguin_rtl_math.so"
    if not built.exists():
        (cache / "src").mkdir(parents=True, exist_ok=True)
        (cache / "src/lib.rs").write_bytes(source)
        (cache / "Cargo.toml").write_text(
            '[package]\nname = "penguin_rtl_math"\nversion = "0.1.0"\nedition = "2024"\n\n'
            '[lib]\ncrate-type = ["cdylib"]\n\n[workspace]\n\n'
            f'[dependencies]\nrtl-math = {{ path = "{root / "rtl-math"}" }}\n')
        subprocess.run(["cargo", "build", "--release", "--offline", "--quiet",
                        "--target-dir", str(cache / "target")], cwd=cache, check=True)
    lib = ct.CDLL(str(built))
    p16, p8 = ct.POINTER(ct.c_uint16), ct.POINTER(ct.c_uint8)
    lib.prm_binary.argtypes = [ct.c_uint32, p16, p16, p16, ct.c_size_t]
    lib.prm_unary.argtypes = [ct.c_uint32, p16, p16, ct.c_size_t]
    lib.prm_row_sum.argtypes = lib.prm_column_sum.argtypes = [p16, ct.c_size_t, ct.c_size_t, p16]
    lib.prm_pack.argtypes = [ct.c_uint32, p16, ct.c_uint8, p8, ct.c_size_t]
    lib.prm_unpack.argtypes = [p8, ct.c_uint8, p16, ct.c_size_t]
    lib.prm_matmul.argtypes = [ct.c_uint32, p8, p8, p16, p16, ct.c_size_t, ct.c_size_t, ct.c_size_t]
    return lib


def _p(array, kind):
    return array.ctypes.data_as(ct.POINTER(kind))


def _u16(x):
    return np.ascontiguousarray(x, dtype=np.uint16)


def _u8(x):
    return np.ascontiguousarray(x, dtype=np.uint8)


def binary(name: str, a, b) -> np.ndarray:
    a, b = np.broadcast_arrays(_u16(a), _u16(b))
    a, b = _u16(a), _u16(b)
    out = np.empty_like(a)
    if library().prm_binary(BINARY.index(name), _p(a, ct.c_uint16), _p(b, ct.c_uint16), _p(out, ct.c_uint16), a.size):
        raise ValueError(name)
    return out


def unary(name: str, x) -> np.ndarray:
    x = _u16(x)
    out = np.empty_like(x)
    library().prm_unary(UNARY.index(name), _p(x, ct.c_uint16), _p(out, ct.c_uint16), x.size)
    return out


def row_sum(x) -> np.ndarray:
    x = _u16(x)
    out = np.empty(x.shape[0], np.uint16)
    library().prm_row_sum(_p(x, ct.c_uint16), x.shape[0], x.shape[1], _p(out, ct.c_uint16))
    return out


def column_sum(x) -> np.ndarray:
    x = _u16(x)
    out = np.empty(x.shape[1], np.uint16)
    library().prm_column_sum(_p(x, ct.c_uint16), x.shape[0], x.shape[1], _p(out, ct.c_uint16))
    return out


def to_fp8(x, scale: int, *, accumulator: bool = False) -> np.ndarray:
    x = _u16(x)
    out = np.empty(x.shape, np.uint8)
    library().prm_pack(1 if accumulator else 0, _p(x, ct.c_uint16), scale, _p(out, ct.c_uint8), x.size)
    return out


def from_fp8(x, scale: int) -> np.ndarray:
    x = _u8(x)
    out = np.empty(x.shape, np.uint16)
    library().prm_unpack(_p(x, ct.c_uint8), scale, _p(out, ct.c_uint16), x.size)
    return out


def matmul(unit: str, a, w, partial=None) -> np.ndarray:
    """mxu0 (systolic, rounds every multiply-accumulate) or mxu1 (inner product, rounds each output once)."""
    a, w = _u8(a), _u8(w)
    (m, k), (k2, n) = a.shape, w.shape
    if k != k2:
        raise ValueError("inner dimensions differ")
    partial = _u16(np.zeros((m, n), np.uint16) if partial is None else partial)
    out = np.empty((m, n), np.uint16)
    library().prm_matmul({"mxu0": 0, "mxu1": 1}[unit], _p(a, ct.c_uint8), _p(w, ct.c_uint8),
                         _p(partial, ct.c_uint16), _p(out, ct.c_uint16), m, k, n)
    return out
