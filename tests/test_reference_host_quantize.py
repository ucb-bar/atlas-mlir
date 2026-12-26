"""Known codes and exponents of the raw activation quantizer."""
import numpy as np
import pytest

from atlas_mlir_native.reference_eval import device


def source(dtype):
    values = np.array([[1, -2], [0.5, 4]], np.float32)
    return values if dtype == "f32" else (values.view(np.uint32) >> 16).astype(np.uint16)


def invoke(dtype="f32", mode="dynamic", reduce="tensor", *, x=None, rule="ref", static_exp=0, rows=32):
    return device.quantize_act(source(dtype) if x is None else x, mode, reduce, rule,
                               static_exp if mode == "static" else None, rows)


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
@pytest.mark.parametrize("mode", ["static", "dynamic"])
def test_nonzero_quantizer_known_codes(dtype, mode):
    codes, exponent = invoke(dtype, mode)
    assert codes.dtype == np.uint8 and exponent.dtype == np.int32
    np.testing.assert_array_equal(codes, [[56, 192], [48, 72]] if mode == "static" else [[104, 240], [96, 120]])
    assert exponent.shape == ()
    assert exponent == (0 if mode == "static" else -6)


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
@pytest.mark.parametrize("reduce", ["token", "block", "head_block"])
def test_dynamic_row_groups(dtype, reduce):
    codes, exponent = invoke(dtype, reduce=reduce, rows=1)
    np.testing.assert_array_equal(exponent, [[-7], [-6]])
    np.testing.assert_array_equal(codes, [[112, 248], [96, 120]])


def test_head_reduction_and_nc_scale():
    _, exponent = invoke(reduce="head")
    np.testing.assert_array_equal(exponent, [[-6]])
    x = np.array([[3.75]], np.float32)
    codes, exponent = invoke(x=x, rule="nc")
    assert exponent == -6
    np.testing.assert_array_equal(codes, [[119]])


def test_f32_rounds_to_bf16_before_fp8():
    # This BF16 halfway value rounds down to 1.0625, then FP8 ties to 1.0.
    # Direct FP8 rounding of the F32 source would instead produce 1.125.
    x = np.array([[1.06640625]], np.float32)
    codes, _ = invoke(mode="static", x=x)
    np.testing.assert_array_equal(codes, [[56]])


def test_static_requires_fixed_supported_exponent():
    for exponent in (None, 128, -(1 << 31) - 1):
        with pytest.raises(ValueError):
            invoke(mode="static", static_exp=exponent)
