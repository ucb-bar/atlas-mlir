"""Bit-level qualification of the default authored floating-point conversions."""

import os

import numpy as np
import pytest

from atlas_mlir_native.families import source_family
from atlas_mlir_native.reference_eval.evaluator import Tensor, _convert, _device_site_rules


NARROW_WORDS = np.array([
    0x3F800000, 0x00000000, 0x80000000, 0x00000001, 0x00008000, 0x00008001,
    0x007FFFFF, 0x00800000, 0x3F807FFF, 0x3F808000, 0x3F808001, 0x3F818000,
    0xBF808000, 0xBF818000, 0x7F7F7FFF, 0x7F7F8000, 0xFF7FFFFF,
    0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00001, 0xFF810000, 0xFFFFFFFF,
], dtype=np.uint32)

NARROW_EXPECTED = np.array([
    0x3F80, 0x0000, 0x8000, 0x0000, 0x0000, 0x0001, 0x0080, 0x0080, 0x3F80,
    0x3F80, 0x3F81, 0x3F82, 0xBF80, 0xBF82, 0x7F7F, 0x7F80, 0xFF80, 0x7F80,
    0xFF80, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0,
], dtype=np.uint16)


def test_narrowing_reference_includes_c10_special_values():
    row = source_family("aten.to.dtype", "f32_to_bf16")
    result = _convert(Tensor(NARROW_WORDS, "f32"), "bf16", cast_policy=row.cast[2])
    np.testing.assert_array_equal(result.raw, NARROW_EXPECTED)


@pytest.mark.parametrize("name", ("f32_to_bf16", "bf16_to_f32"))
@pytest.mark.parametrize("target", ("aten.to.dtype", "aten._to_copy.default"))
def test_authored_cast_uses_the_shared_source_claim_check(name, target):
    row = source_family(target, name)
    src, dst, _ = row.cast
    ref = "value:x"
    operand = Tensor(np.zeros(3, np.uint32 if src == "f32" else np.uint16), src)
    def cast_to(dtype):
        args, kwargs = ([{"value_id": ref}, dtype], {}) if target == "aten.to.dtype" else (
            [{"value_id": ref}], {"dtype": dtype})
        actual = [operand, dtype] if target == "aten.to.dtype" else [operand]
        return dict(target=target, args=args, kwargs=kwargs,
                    results=[{"id": "value:cast", "dtype": dst, "shape": [3]}]), actual

    node, args = cast_to(dst)
    producers = {ref: {"results": [{"id": ref}]}}
    rules = {"device_source_sites": {"cast": name}}
    selected = _device_site_rules(node, rules, args, producers, {})
    assert selected["source_family"] == name
    with pytest.raises(ValueError, match="dtype differs from the selected row"):
        wrong, wrong_args = cast_to(src)
        _device_site_rules(wrong, rules, wrong_args, producers, {})
    with pytest.raises(ValueError, match="operand maps differ"):
        forged = {**rules, "device_source_operand_maps": {"cast": [[False]]}}
        _device_site_rules(node, forged, args, producers, {})


@pytest.mark.skipif(not os.getenv("ATLAS_PENGUIN_ROOT") or not os.getenv("ATLAS_OOT_BIN_DIR"),
                    reason="requires pinned Penguin and Atlas tools")
@pytest.mark.parametrize(("name", "cap"), (("f32_to_bf16", 26_112), ("bf16_to_f32", 43_520)))
def test_authored_cast_images_run_full_slices_and_tail(name, cap):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_at
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _cast_phase
    from atlas_mlir_native.authored_images import ImageSelection

    binaries = bin_dir()
    design = deployment_design(None)
    tiles = ImageSelection(design, binaries).candidates
    row = source_family("aten.to.dtype", name)
    if name == "f32_to_bf16":
        inputs = np.resize(NARROW_WORDS, cap + 35)
        outputs = np.resize(NARROW_EXPECTED, inputs.size)
        byte_in_slice = 2
        byte_in_result = 0
    else:
        inputs = np.arange(65536, dtype=np.uint16)
        outputs = inputs.astype(np.uint32) << 16
        byte_in_slice = 0
        byte_in_result = 2
    binary = penguin_identity()["binary"]
    _, launches, traffic = _cast_phase(tiles, row, (inputs.size,), "test_cast")
    assert len(launches) == -(-inputs.size // cap) and len(tiles) == 2
    assert tuple(key[-1] for key in tiles) == (cap, inputs.size - cap)
    by_index = {tile[0]: tile for tile in tiles.values()}
    observed = [0, 0]
    for start, index in zip(range(0, inputs.size, cap), launches, strict=True):
        _, image, ([source], (result, status)), _, _ = by_index[index]
        raw = inputs[start:start + cap].tobytes()
        expected = outputs[start:start + cap].tobytes()
        guard = bytes([0xA5]) * 32
        frame = guard + raw.ljust(source["bytes"], b"\0") + guard * ((result["bytes"] + 64) // 32)
        base = source["address"] - len(guard)
        out = result["address"] - base
        flag = status["address"] - base
        run, positive = run_at(image, base, frame, binary=binary, interlocked=True)
        assert run.halted and run.halt in ("ecall", "ebreak")
        assert positive[out:out + len(expected)] == expected
        assert positive[flag:flag + 32] == bytes(32)
        assert positive[:32] == positive[-32:] == guard
        for axis, kind in enumerate(("load", "store")):
            observed[axis] += sum(event["bytes"] for event in run.dma if event["op"] == kind)
        if start == 0:
            changed = bytearray(frame)
            changed[32 + byte_in_slice] ^= 1
            retry, negative = run_at(image, base, changed, binary=binary, interlocked=True)
            changed_output = bytearray(expected)
            changed_output[byte_in_result] ^= 1
            assert retry.halted and retry.halt in ("ecall", "ebreak")
            assert negative[out:out + len(expected)] == changed_output
            assert negative[flag:flag + 32] == bytes(32)
            assert negative[:32] == negative[-32:] == guard
    assert tuple(observed) == traffic
