"""Exercise the native attention callback's tile, head, and readout ABI."""

import ctypes
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_mlir_native.authored_application import _attention, _attention_contract, _streamed_attention
from atlas_mlir_native.source_ops import PVMatmulOp
from xdsl.dialects.builtin import StringAttr, TensorType, f32, i8, i32
from xdsl.ir import Block


@pytest.mark.parametrize("shared", [(False, False), (True, False), (False, True), (True, True)])
def test_two_head_tiled_attention_callback(tmp_path, shared):
    cc = shutil.which("cc")
    assert cc, "a host C compiler is required"
    lhs_scale, rhs_scale = [TensorType(i32, () if whole else (2, 1, 1)) for whole in shared]
    operands = Block(arg_types=[TensorType(i8, (2, 3, 3)), lhs_scale,
                                TensorType(i8, (2, 5, 3)), rhs_scale]).args
    op = PVMatmulOp.build(operands=operands, result_types=[TensorType(f32, (2, 3, 5))],
                          attributes={"m2m.literal.pop_shift": StringAttr("1")})
    with pytest.raises(ValueError, match="unsupported attention readout shift"):
        _attention_contract(op)
    op.attributes["m2m.literal.pop_shift"] = StringAttr("0")
    shape = _attention_contract(op)
    geometry = SimpleNamespace(tile_m=2, tile_n=4, tile_k=2, result_registers=2)
    c = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint16_t result[8], scale[4]; size_t stages; } atlas_authored_context;
static float atlas_float(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}
static uint16_t atlas_scale_word(int64_t exponent) {
  return (uint16_t)((exponent + 127) << 7);
}
static int atlas_scale_admitted(int64_t exponent) { return exponent >= -133 && exponent <= 127; }
static int atlas_readout_admitted(uint16_t word, uint16_t bias) {
  return (word & 0x7f80) != 0x7f80;
}
static int atlas_tile_0(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                        size_t k, size_t start, size_t rows, size_t cols) {
  size_t end = start + 2 < k ? start + 2 : k;
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      size_t physical = (j / 2) * 4 + i * 2 + j % 2;
      float value = start ? atlas_float((uint32_t)ctx->result[physical] << 16) : 0;
      for (size_t p = start; p < end; ++p) value += a[i*k+p] * b[j*k+p];
      if (end == k) value *= atlas_float((uint32_t)ctx->scale[j] << 16);
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      ctx->result[physical] = bits >> 16;
    }
  }
  return 0;
}
static int atlas_tile_1(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                       size_t k, size_t start, size_t rows, size_t cols, const uint16_t *scale) {
  memcpy(ctx->scale, scale, sizeof(ctx->scale));
  ++ctx->stages;
  return atlas_tile_0(ctx, a, b, k, start, rows, cols);
}
"""
    source, library = tmp_path / "attention.c", tmp_path / "attention.so"
    source.write_text(c + _attention(geometry, shape, [(1, {1: 1, 0: 0}), (1, {0: 0})], "attention"))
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
    class State(ctypes.Structure):
        _fields_ = [("result", ctypes.c_uint16 * 8), ("scale", ctypes.c_uint16 * 4), ("stages", ctypes.c_size_t)]

    state = State()
    inputs = (ptr * 4)(*(value.ctypes.data for value in (lhs, lhs_exp, rhs, rhs_exp)))
    assert callback(ctypes.byref(state), inputs, (ptr * 1)(result.ctypes.data)) == 0
    assert state.stages == (1 if all(shared) else 2)
    expected = (lhs.astype(np.float32) @ rhs.astype(np.float32).transpose(0, 2, 1))
    expected *= np.exp2(lhs_exp + rhs_exp)[..., None, None]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shared, sizes, images", [
    ((False, False), [3, 1], {(3, 1): 1, (1, 0): 0}),
    ((True, True), [3, 3, 2], {(3, 1): 1, (3, 0): 2, (2, 0): 3}),
    ((True, True), [8], {(8, 1): 1}),
])
def test_streamed_attention_callback(tmp_path, shared, sizes, images):
    cc = shutil.which("cc")
    assert cc, "a host C compiler is required"
    geometry = SimpleNamespace(tile_m=2, tile_n=4, tile_k=4, result_registers=2)
    shape = (2, 3, 5, 3, shared)
    c = [r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint16_t result[64], scale[4]; size_t stages, launches; } atlas_authored_context;
static float atlas_float(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}
static uint16_t atlas_scale_word(int64_t exponent) { return (uint16_t)((exponent + 127) << 7); }
static int atlas_scale_admitted(int64_t exponent) { return exponent >= -133 && exponent <= 127; }
static int atlas_readout_admitted(uint16_t word, uint16_t bias) { return (word & 0x7f80) != 0x7f80; }
static void atlas_compute(atlas_authored_context *ctx, size_t slot, const uint8_t *a, const uint8_t *b,
                          size_t k, size_t rows, size_t cols) {
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 4; ++j) {
      float value = 0;
      for (size_t p = 0; i < rows && j < cols && p < k; ++p) value += a[i * k + p] * b[j * k + p];
      value *= atlas_float((uint32_t)ctx->scale[j] << 16);
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      ctx->result[slot * 8 + (j / 2) * 4 + i * 2 + j % 2] = bits >> 16;
    }
}
static inline int atlas_tile_0(atlas_authored_context *ctx, const uint8_t *a, const uint8_t *b,
                               size_t k, size_t start, size_t rows, size_t cols) {
  ++ctx->launches;
  atlas_compute(ctx, 0, a, b, k, rows, cols);
  return start;
}
"""]
    for (count, first), index in images.items():
        if count == 1:
            continue
        side = ", const uint16_t *scale" if first else ""
        load = "memcpy(ctx->scale, scale, sizeof(ctx->scale));\n  ++ctx->stages;" if first else ""
        c.append(f"""static int atlas_tiles_{index}(atlas_authored_context *ctx, const uint8_t *const *a,
                              const uint8_t *const *b, size_t k, const size_t *rows, const size_t *cols{side}) {{
  {load}
  ++ctx->launches;
  for (size_t tile = 0; tile < {count}u; ++tile) atlas_compute(ctx, tile, a[tile], b[tile], k, rows[tile], cols[tile]);
  return 0;
}}
""")
    source, library = tmp_path / "attention.c", tmp_path / "attention.so"
    source.write_text("".join(c) + _streamed_attention(geometry, shape, sizes, images, "attention"))
    subprocess.run([cc, "-O2", "-Wall", "-Werror", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    callback = ctypes.CDLL(str(library)).attention
    ptr = ctypes.c_void_p
    callback.argtypes = [ptr, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
    callback.restype = ctypes.c_int
    rng = np.random.default_rng(23)
    lhs = rng.integers(0, 5, (2, 3, 3), dtype=np.uint8)
    rhs = rng.integers(0, 5, (2, 5, 3), dtype=np.uint8)
    lhs_exp = np.array(-4 if shared[0] else [-4, 2], np.int32)
    rhs_exp = np.array(2 if shared[1] else [2, 1], np.int32)
    result = np.empty((2, 3, 5), np.float32)

    class State(ctypes.Structure):
        _fields_ = [("result", ctypes.c_uint16 * 64), ("scale", ctypes.c_uint16 * 4),
                    ("stages", ctypes.c_size_t), ("launches", ctypes.c_size_t)]

    state = State()
    inputs = (ptr * 4)(*(value.ctypes.data for value in (lhs, lhs_exp, rhs, rhs_exp)))
    assert callback(ctypes.byref(state), inputs, (ptr * 1)(result.ctypes.data)) == 0
    assert (state.stages, state.launches) == (1 if all(shared) else 2, len(sizes) * (1 if all(shared) else 2))
    expected = (lhs.astype(np.float32) @ rhs.astype(np.float32).transpose(0, 2, 1))
    expected *= np.exp2(lhs_exp + rhs_exp)[..., None, None]
    np.testing.assert_array_equal(result, expected)


def test_streamed_score_images_stay_within_the_proved_bounds():
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _tile_image
    from atlas_mlir_native.authored_images import ImageSelection

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    assert design_path, "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    tiles = ImageSelection(load_design(design_path), bin_dir()).candidates
    geometry = tiles.selection.geometry
    key, build = _tile_image(tiles, 2, False, "qk_scale", 1, 3)
    assert tiles.admits(key, build)
    _, _, (inputs, outputs), _, sides = tiles.image(key, build)
    base = geometry.input_base
    assert [port["address"] for port in inputs] == [base + 1024 * i for i in range(13)]
    assert [port["address"] for port in outputs] == [base + 12 * 1024 + 64 + 2048 * i for i in range(3)]
    assert sides["loads"] == [dict(slot=0, address=base + 12 * 1024)]
    assert tiles.admits(*_tile_image(tiles, 2, False, "qk_scale", 1, 35))
    assert not tiles.admits(*_tile_image(tiles, 2, False, "qk_scale", 1, 36))
