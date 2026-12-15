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


@pytest.mark.skipif(not (os.environ.get("ATLAS_TORCHAO_ROOT") and os.environ.get("MERLIN_OOT_DESIGN")),
                    reason="pinned Atlas exporter and selected design are required")
@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_complete_reduction_observes_parents_before_positive_zero_tail(tmp_path, mapping):
    from pathlib import Path

    from atlas_mlir_native.mxu1_capture import instruction_inputs
    from merlin.oot.repository.quantization import QuantizationProvider
    from merlin.contracts import load_design

    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    oot = Path(__file__).resolve().parents[2]
    a = np.ones((33, 33), np.float32)
    w = np.ones((33, 35), np.float32)
    a[-1, 0] = 8.
    w[0, -1] = 32.
    dest = tmp_path / "capture"
    r = QuantizationProvider(oot, design).capture(mapping, a, w, dest, full_reduction=True)
    assert r["mapping"] == mapping
    assert r["instruction_count"] == 2 and r["logical_k"] == 33
    assert r["scale_exponents"] == [-5, -3]
    assert [o["logical_shape"] for o in r["scale_observations"]] == [[33, 33], [33, 35]]
    with np.load(dest / "tensors.npz") as data:
        assert data["lhs"].shape == (32, 33) and data["rhs"].shape == (33, 32)
        physical = [torch.from_numpy(data[key]).view(torch.float8_e4m3fn) for key in ("lhs_fp8", "rhs_fp8")]
        for x in physical:
            assert tuple(x.shape) == (32, 64)
            assert not x.view(torch.uint8)[:, 33:].any()
        inputs = instruction_inputs(*physical)
        raw = torch.export.load(dest / "program.pt2").module()(*inputs)
        np.testing.assert_array_equal(raw.view(torch.uint16).numpy(), data["result_bf16"], strict=True)
        restored = torch.from_numpy(data["restored_bf16"]).view(torch.bfloat16)
        assert torch.all(restored == 33.)


@pytest.mark.parametrize("capture_first", [False, True])
def test_ordered_registration_and_seed_are_shared(monkeypatch, capture_first):
    from pathlib import Path
    from m2m import contract_tile
    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.contracts import load_design
    from merlin.testgen.workload.tile_references import register_tile
    from atlas_mlir_native import mxu1_capture

    monkeypatch.setattr(contract_tile, "_implementations", {})
    spec = os.environ.get("MERLIN_OOT_DESIGN", Path(__file__).resolve().parents[3] / "merlin/examples/designs/atlas/spec")
    design = load_design(spec)
    mapping = "mxu0_matmul"
    recipe = reference_recipe(design, mapping)
    reference = {"kind": "ordered_fp8_bf16", "unit": design.name, "output_shape": [32, 32]}
    if capture_first:
        mxu1_capture.register_tile(design, mapping)
    identity = register_tile(recipe, reference)
    assert identity == mxu1_capture.register_tile(load_design(spec), mapping)
    a = torch.zeros(32, 32, dtype=torch.uint8)
    a[0, :2] = 0x38
    panel = a.view(torch.float8_e4m3fn)
    seed = torch.full((32, 32), -0., dtype=torch.bfloat16)
    seed[0, 0] = 256
    result = contract_tile.tile(panel, panel, *identity, seed)
    assert torch.equal(result.view(torch.uint16), seed.view(torch.uint16))
    assert contract_tile.tile(panel, panel, *identity)[0, 0] == 2
    seed[1, 1] = float("inf")
    with pytest.raises(ValueError, match="BF16"):
        contract_tile.tile(panel, panel, *identity, seed)
