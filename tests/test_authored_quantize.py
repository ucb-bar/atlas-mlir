import json
import os
from pathlib import Path
import re

from merlin.contracts import load_design
import numpy as np
import pytest
import torch

from atlas_mlir.toolchain import bin_dir
from atlas_mlir.torchao import activate
from atlas_mlir_native.authored_quantize import QuantizerImage, compile_image
from atlas_mlir_native.limits import functional_instruction_limit
from atlas_mlir_native.reference_eval import device
from atlas_mlir_native.tile_abi import TileABI
from atlas_mlir_native.vpu_image import handoff_masks


@pytest.fixture(scope="module")
def target():
    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    binaries = bin_dir()
    return design, TileABI.selected(design, binaries), binaries


@pytest.fixture(scope="module")
def quantize():
    activate()
    from exporter.atlas_fx_ops import quantize_act

    return quantize_act


def replay(plan, image, ports, words, out):
    input_port, *masks = ports[0]
    codes, exponents = ports[1]
    groups = getattr(plan, "groups", 1)
    data = np.zeros((groups, plan.padded), dtype="<u2")
    data[:, :words.shape[-1]] = words
    dram = [(input_port["address"], data.tobytes())]
    dram.extend((port["address"], np.array(mask, "<u2").tobytes())
                for port, mask in zip(masks, handoff_masks() if masks else (), strict=True))
    model, _ = device.penguin()
    run = model.run_program(image, interlocked=True, trace=True, scratch=out, dram=dram,
                            dump_dram=[(p["address"], p["bytes"]) for p in (codes, exponents)])
    assert run.halted and run.halt in ("ecall", "ebreak"), (run.stop, run.error)
    codes = np.frombuffer(run.dram[0], np.uint8).reshape(groups, plan.padded)[:, :words.shape[-1]]
    exponents = np.frombuffer(run.dram[1], "<i4")[:groups]
    return codes, exponents, run


@pytest.mark.parametrize("exponent", [-127, 0, 127])
def test_static_edges_match_atlas_torchao(target, quantize, tmp_path, exponent):
    words = np.array([[0, 0x8000, 1, 0x807F, 0x3F80, 0x3F88, 0x3F98, 0x43E0, 0x43F0,
                       0x7F7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0]], dtype="<u2")
    plan = QuantizerImage(words.size, exponent, target[1].input_base)
    image, ports = compile_image(plan, *target, tmp_path / "image")
    codes, exponents, _ = replay(plan, image, ports, words, tmp_path)
    ref_codes, ref_exponent = quantize(torch.from_numpy(words).view(torch.bfloat16),
                                      "static", "tensor", "ref", exponent, "uint8")
    np.testing.assert_array_equal(codes, ref_codes.numpy())
    np.testing.assert_array_equal(exponents, [ref_exponent.item()])


@pytest.mark.parametrize("width", [31, 1057])
def test_dynamic_edges_match_atlas_torchao(target, quantize, tmp_path, width):
    from atlas_mlir_native import families
    from atlas_mlir_native.reference_eval import placed_device

    inputs = np.zeros((12, width), dtype="<u2")
    inputs[1, :] = 0x8000
    inputs[2:8, 0] = (0x0001, 0x807F, 0x0080, 0x0380, 0x0400, 0x7F7F)
    inputs[8, 0] = 0x3F80
    inputs[9, min(width - 1, 512)] = 0xC200
    inputs[10, :4] = (0x7F80, 0xFF80, 0x7FC5, 0xFFC3)
    inputs[11, :4] = inputs[10, :4]
    inputs[11, -1] = 0x4080

    plan = QuantizerImage(inputs.size, None, target[1].input_base, len(inputs), "last2")
    image, ports = compile_image(plan, *target, tmp_path / "image")
    proof = json.loads((tmp_path / "image" / "instruction_bound.json").read_text())
    baseline = None
    for case in ("original", "one-byte", "finite"):
        words = inputs.copy()
        if case == "one-byte":
            words.view(np.uint8)[8, 1] ^= 0x80
        elif case == "finite":
            words[10:12, :4] = 0
        codes, exponents, run = replay(plan, image, ports, words, tmp_path)
        ref_codes, ref_exponents = quantize(torch.from_numpy(words[:, :, None]).view(torch.bfloat16),
                                            "dynamic", "head", "ref", None, "uint8")
        np.testing.assert_array_equal(codes, ref_codes.numpy()[:, :, 0])
        np.testing.assert_array_equal(exponents, ref_exponents.numpy().reshape(-1))
        assert exponents.tolist() == [0, 0, -141, -135, -134, -128, -127, 119, -8, -3, 0, -6]
        rtl = placed_device._PenguinRtl(device.penguin()[1])
        evaluated = placed_device.evaluate_sequence(rtl, families.family("atlas.quantize_act"), (words,), guarded=False)
        np.testing.assert_array_equal(codes, evaluated[0])
        np.testing.assert_array_equal(exponents, evaluated[1].reshape(-1))
        assert run.instructions <= proof["instruction_bound"] <= 1_000_000
        traffic = plan.traffic()
        executed = re.findall(r"^L\t\d+\t0\t\s*\d+: dma\.(load|store)\b", run.trace, flags=re.MULTILINE)
        extra = 0 if case == "finite" else 2 * traffic["exceptional_group_load_commands"]
        assert executed.count("load") == traffic["load_commands"] + extra
        assert executed.count("store") == traffic["store_commands"]
        if case == "original":
            baseline = codes.copy()
        elif case == "one-byte":
            assert np.flatnonzero(codes != baseline).tolist() == [8 * width]


@pytest.mark.parametrize("groups,width,expected", [
    (32, 4096, (8, 8, 8, 8)),
    (15, 3200, (8, 7)),
    (15, 11328, (2, 2, 2, 2, 2, 2, 2, 1)),
    (15, 14528, (2, 2, 2, 2, 2, 2, 2, 1)),
    (12, 65536, ()),
    (8, 4928, (4, 4)),
    (48, 12608, (2,) * 24),
    (8, 1536, (8,)),
])
def test_dynamic_head_batches(groups, width, expected):
    plan = QuantizerImage(groups * width, None, 0, groups, "last2")
    batches = plan.batches()
    assert tuple(batch.groups for batch in batches) == expected
    assert all(batch.group_elements == width for batch in batches)
    if batches:
        assert sum(batch.elements for batch in batches) == plan.elements


@pytest.mark.parametrize("width", [31, 4128])
def test_dynamic_capacity_estimate_bounds_emitted_program(target, tmp_path, width):
    base = target[1].input_base
    one = QuantizerImage(width, None, base, 1, "last2")
    per_group = one.dynamic_group_instructions
    capacity = min(256, (functional_instruction_limit() - 512) // per_group)
    plan = QuantizerImage(width * capacity, None, base, capacity, "last2")
    assert plan.batches() == (plan,)
    out = tmp_path / "image"
    compile_image(plan, *target, out)
    proof = json.loads((out / "instruction_bound.json").read_text())
    assert proof["admitted"] and proof["instruction_bound"] <= 512 + capacity * per_group
