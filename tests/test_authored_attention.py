"""Exercise the native attention callback's tile, head, and readout ABI."""

import ctypes
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_mlir_native.authored_application import _attention, _attention_contract
from atlas_mlir_native.source_ops import PVMatmulOp
from xdsl.dialects.builtin import StringAttr, TensorType, f32, i8, i32
from xdsl.ir import Block


@pytest.mark.parametrize("shared", [(False, False), (True, False), (False, True), (True, True)])
def test_two_head_tiled_attention_callback(tmp_path, shared):
    cc = shutil.which("cc")
    if cc is None:
        if os.environ.get("ATLAS_CHECKER_QUALIFICATION"):
            pytest.fail("host C compiler is required in qualification")
        pytest.skip("host C compiler is unavailable")
    shift = 1
    lhs_scale, rhs_scale = [TensorType(i32, () if whole else (2, 1, 1)) for whole in shared]
    operands = Block(arg_types=[TensorType(i8, (2, 3, 3)), lhs_scale,
                                TensorType(i8, (2, 5, 3)), rhs_scale]).args
    op = PVMatmulOp.build(operands=operands, result_types=[TensorType(f32, (2, 3, 5))],
                          attributes={"m2m.literal.pop_shift": StringAttr(str(shift))})
    shape = _attention_contract(op)
    geometry = SimpleNamespace(tile_m=2, tile_n=4, tile_k=2, result_registers=2)
    c = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint16_t result[8]; } atlas_authored_context;
static float atlas_float(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}
static int atlas_tile_0(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                        size_t k, size_t start, size_t rows, size_t cols) {
  size_t end = start + 2 < k ? start + 2 : k;
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      size_t physical = (j / 2) * 4 + i * 2 + j % 2;
      float value = start ? atlas_float((uint32_t)ctx->result[physical] << 16) : 0;
      for (size_t p = start; p < end; ++p) value += a[i*k+p] * b[j*k+p];
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      ctx->result[physical] = bits >> 16;
    }
  }
  return 0;
}
"""
    source, library = tmp_path / "attention.c", tmp_path / "attention.so"
    source.write_text(c + _attention(geometry, shape, [0, 0], [1], "attention"))
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    callback = ctypes.CDLL(str(library)).attention
    ptr = ctypes.c_void_p
    callback.argtypes = [ptr, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
    callback.restype = ctypes.c_int
    rng = np.random.default_rng(19)
    lhs = rng.integers(0, 5, (2, 3, 3), dtype=np.uint8)
    rhs = rng.integers(0, 5, (2, 5, 3), dtype=np.uint8)
    lhs_exp = np.array(-4 if shared[0] else [-4, 2], np.int32)
    rhs_exp = np.array(2 if shared[1] else [2, 1], np.int32)
    result = np.empty((2, 3, 5), np.float32)
    state = (ctypes.c_uint16 * 8)()
    inputs = (ptr * 4)(*(value.ctypes.data for value in (lhs, lhs_exp, rhs, rhs_exp)))
    assert callback(state, inputs, (ptr * 1)(result.ctypes.data)) == 0
    expected = (lhs.astype(np.float32) @ rhs.astype(np.float32).transpose(0, 2, 1))
    expected *= np.exp2(lhs_exp + rhs_exp + shift)[..., None, None]
    np.testing.assert_array_equal(result, expected)
