"""Atlas OOT policy checks independent of hardware or model checkpoints."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao.float8.float8_utils")
from atlas_mlir_native.mxu1_capture import QuantizePair, _restore, quantize_section, reference_tile
from atlas_mlir_native.pack_lane import pack_bf16_lane


@pytest.mark.parametrize("exponent", [-8, 0, 8])
def test_finite_bf16_packing_against_rtl(exponent):
    # Exercise both zero signs, signed subnormals, midpoint carries and cap448.
    bits = np.arange(65536, dtype=np.uint16)
    bits = bits[((bits >> 7) & 255) != 255]
    source = torch.from_numpy(bits).view(torch.bfloat16).float()
    actual = QuantizePair.encode(source, 2.**-exponent).view(torch.uint8).numpy()
    expected = [pack_bf16_lane(int(word), exponent + 127) for word in bits]
    np.testing.assert_array_equal(actual, np.asarray(expected, dtype=np.uint8))


@pytest.mark.parametrize("code", [1, 7, 127, 128, 135, 255])
def test_invalid_prequantized_code_refuses(code):
    codes = torch.full((32, 32), code, dtype=torch.uint8).view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="outside"):
        reference_tile(codes, codes)


def test_seed_and_restore_never_fold_source_bias():
    codes = torch.full((32, 32), 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn)
    initial = reference_tile(codes, codes)
    following = reference_tile(codes, codes, initial)
    assert torch.all(initial == 32) and torch.all(following == 64)
    expected = torch.full((32, 32), 4., dtype=torch.bfloat16).view(torch.uint16).numpy()
    np.testing.assert_array_equal(_restore(following, -4), expected)
    for exponent in [127, -133]:
        with pytest.raises(ValueError, match="restoration"):
            _restore(initial, exponent)


@pytest.mark.skipif(not os.environ.get("ATLAS_TORCHAO_ROOT"), reason="pinned Atlas exporter source required")
def test_actual_export_quantizer_and_ir(tmp_path):
    x = np.arange(1024, dtype=np.float32).reshape(32, 32) / 23
    y = -x.T.copy() + 3
    outputs, exponents = quantize_section(x, y, tmp_path)
    assert exponents == [-3, -3]
    assert len(outputs) == 2 and (tmp_path / "quantizer.mlir").is_file()
    replay = torch.export.load(tmp_path / "quantizer.pt2").module()(torch.from_numpy(x), torch.from_numpy(y))
    for actual, expected in zip(replay, outputs, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not os.environ.get("ATLAS_TORCHAO_ROOT"), reason="pinned Atlas exporter source required")
def test_short_sum_selects_correct_exporter_variant():
    from atlas_mlir_native.mxu1_capture import IPT_FILE, IPT_SHA256, _exporter_module
    from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane

    # First reset panel of the PR53 cancellation chain in test_quantized_k32_domain.
    a = (0x50, 0xd0, 0x09, 0x88) + (0,) * 28
    b = (0x50, 0x50, 0x09, 0x0a) + (0,) * 28
    inputs = [torch.tensor([x], dtype=torch.uint8) for x in (a, b)]
    ipt = _exporter_module(IPT_FILE, IPT_SHA256)
    assert mxu1_cap448_lane(a, b) == ipt.ipt_linear_bits(*inputs, variant="numba").item() == 0x3680
    assert ipt.ipt_linear_bits(*inputs, variant="model47").item() == 0x3681


@pytest.mark.skipif(not os.environ.get("MERLIN_OOT_DESIGN"), reason="selected Atlas design required")
def test_only_bound_native_recipe_is_admitted():
    import json
    from pathlib import Path

    from atlas_mlir_native.mxu1_capture import recipe
    from merlin.contracts import load_design
    from merlin.oot.repository.hooks import admit_recipe

    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    schemes = json.loads((Path(__file__).resolve().parents[2] / "global-opt/quantization/schemes.json").read_text())
    body = recipe(design)
    assert not admit_recipe(schemes, body)
    for field, changed in (("mapping", "mxu0_matmul"), ("scale_rule", "nc"), ("contract_sha256", "0" * 64)):
        assert admit_recipe(schemes, {**body, field: changed})
