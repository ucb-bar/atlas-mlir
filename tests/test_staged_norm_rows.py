import os

import numpy as np
import pytest
from atlas_mlir.deploy_authored import deployment_design
from atlas_mlir.exactness import penguin_model
from atlas_mlir.exactness.penguin_model import bus_target
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.families import Family, bind_norm, source_family
from atlas_mlir_native.reference_eval import device, placed_device
from atlas_mlir_native.tile_abi import TileABI
from atlas_mlir_native.vpu_image import compile_staged_image


def physical(words):
    return words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def independent(row, x, operands, rules, design, geometry, directory):
    rtl = placed_device._rtl(rules, placed_device._row_tables(row.sequence))
    expected = placed_device.evaluate_sequence(rtl, row, operands, guarded=False)
    expected = np.broadcast_to(expected, x.shape)
    actual = replay(row, operands, design, geometry, directory)
    np.testing.assert_array_equal(actual, expected)


def replay(row, operands, design, geometry, directory):
    x = operands[0]
    rows, width = x.shape
    parts = -(-width // 1024)
    per_tile = 32 if width <= 32 else 1
    capacity = 1024 // per_tile
    count = -(-rows // per_tile) * parts
    binary, (ports, outputs) = compile_staged_image(
        row, count, design, geometry, bin_dir(), directory, group_width=width)
    by_name = dict(zip(row.inputs, operands, strict=True))
    transfers = []
    for port in ports:
        name = port.get("operand")
        if name:
            tile, _ = divmod(port["index"], len(row.inputs))
            block, part = divmod(tile, parts)
            r0, c0 = block * per_tile, part * 1024
            values = np.zeros((per_tile, capacity), np.uint16)
            if name == "x":
                live = x[r0:r0 + per_tile, c0:c0 + capacity]
                values[:live.shape[0], :live.shape[1]] = live
            else:
                live = by_name[name][c0:c0 + capacity]
                values[:, :live.size] = live
        else:
            values = np.frombuffer(bytes.fromhex(port["bf16_row_major"]), "<u2")
        kind, address = bus_target(port["address"], port["bytes"])
        if kind != "dram":
            raise ValueError("directed replay expected the DDR deployment path")
        transfers.append((address, physical(values)))
    size = sum(port["bytes"] for port in outputs)
    _, start = bus_target(outputs[0]["address"], size)
    run = penguin_model.run_program(binary, dram=transfers, dump_dram=[(start, size)],
                                    interlocked=True, trace=True, scratch=directory)
    if run.halt not in {"ecall", "ebreak"} or run.instructions > 1_000_000:
        raise ValueError(f"image did not finish within its bound: {run}")
    tiles = np.frombuffer(run.dram[0], "<u2").reshape(-1, 2, 32, 16).transpose(0, 2, 1, 3)
    tiles = tiles.reshape(-1, per_tile, capacity)
    actual = tiles.reshape(-1, parts, per_tile, capacity).transpose(0, 2, 1, 3)
    return actual.reshape(-1, parts * capacity)[:rows, :width]


@pytest.fixture(scope="module")
def target():
    design = deployment_design(None)
    return design, TileABI.selected(design, bin_dir())


@pytest.mark.parametrize("kind,pad", [("row_sum", 0), ("row_max", 0xFF80)])
@pytest.mark.parametrize("width", [24, 32, 33, 64, 65, 77, 100, 130, 177, 227, 300, 512, 1024, 1025, 2048, 2049])
def test_emitted_reduction_tree(kind, pad, width, penguin_rules, target, tmp_path):
    row = Family(kind, sequence=(("y", kind, ("x", pad)),), plan="staged_row",
                 layout="chunk_rows")
    rows = 34 if width <= 32 else 3
    x = device.bf16_bits(np.random.default_rng(width).normal(size=(rows, width)))
    x[0] = 0x8000 if kind == "row_sum" else 0xFFC1
    if width == 1025:
        x[1] = 0x3C00
        x[1, -1] = 0x4000
    independent(row, x, (x,), penguin_rules, *target, tmp_path / "image")


WIDTHS = {
    "aten._softmax.default": (1, 2, 24, 31, 32, 33, 63, 64, 65, 77, 100, 130, 177, 197, 227, 300, 512,
                              720, 768, 960, 1023, 1024),
    "aten.layer_norm.default": (31, 32, 33, 65, 100, 130, 197, 227, 300, 512, 768, 1024),
    "aten.rms_norm.default": (64, 100, 130, 227, 300, 512, 960, 1024, 1025, 2048, 2049),
}
CASES = [(name, width) for name, widths in WIDTHS.items() for width in widths]


@pytest.mark.parametrize("source,width", CASES)
def test_emitted_normalization(source, width, penguin_rules, target, tmp_path):
    row = source_family(source)
    rng = np.random.default_rng(width)
    rows = 36 if width <= 32 else 5
    x = device.bf16_bits(rng.normal(size=(rows, width)))
    if row.name == "softmax":
        x[0] = 0xFFC1
        x[1] = 0xFF80
        x[2, 0] = 0x7F80
        if width > 1:
            x[3, 1] = 0xC700
        inputs = (x,)
    else:
        x[0] = 0x8000
        x[1] = 0xFFC1
        x[2, -1] = 0x4000
        w = device.bf16_bits(rng.uniform(0.5, 1.5, size=width))
        b = device.bf16_bits(rng.normal(size=width) / 10) if row.name == "layer_norm" else None
        row = bind_norm(row, 1e-5, ("weight", "bias") if b is not None else ("weight",))
        inputs = (x, w, b) if b is not None else (x, w)
    independent(row, x, inputs, penguin_rules, *target, tmp_path / "image")


@pytest.mark.parametrize("width", [24, 65, 227])
@pytest.mark.parametrize("affine", [(), ("bias",)])
def test_layer_norm_restores_the_second_sum_tail(width, affine, penguin_rules, target, tmp_path):
    row = bind_norm(source_family("aten.layer_norm.default"), 1e-5, affine)
    # A nonzero mean makes the centered padding nonzero before the second sum.
    x = device.bf16_bits(np.linspace(1, 2, width, dtype=np.float32)[None, :])
    inputs = (x, device.bf16_bits(np.ones(width, np.float32))) if affine else (x,)
    independent(row, x, inputs, penguin_rules, *target, tmp_path / "image")


@pytest.fixture(scope="module")
def chip_router():
    if os.environ.get("ATLAS_TEST_CHIP_PROFILE") != "1":
        pytest.skip("set ATLAS_TEST_CHIP_PROFILE=1 with ATLAS_TORCHAO_ROOT at eea3fae and its reference submodules")

    from types import SimpleNamespace

    from atlas_mlir.provenance import OOT_EXPORTER
    from atlas_mlir.torchao import activate, source_root

    exporter = activate()
    assert exporter["revision"] == OOT_EXPORTER
    from chip import chip_coverage, chip_ops
    from reference import ref_loader

    assert ref_loader.REPO_ROOT == source_root()
    assert not ref_loader.check_pins()
    return SimpleNamespace(vpu=chip_ops.ChipVPU(), dec=chip_coverage._decomp())


def chip_reference(router, family, x, epsilon=None, *, axis=-1):
    import torch
    from chip import chip_coverage

    if axis not in (-1, x.ndim - 1):
        raise ValueError("contiguous row reference requires the last axis")
    if family == "softmax":
        y = chip_coverage._softmax(router, None, "_softmax", (x, -1, False), {})
    else:
        assert family == "rms_norm" and epsilon is not None
        args = (x, [x.shape[-1]], None, epsilon)
        y, _ = chip_coverage._rms_norm(router, None, "_fused_rms_norm", args, {})
    return y.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def merlin_reference(design, mapping, x):
    import torch
    from pathlib import Path
    from xdsl.dialects.builtin import TensorType, bf16, f32
    from xdsl.ir import Block
    from merlin.compiler.interface.tiles import reduction_op
    from merlin.verification.reference import storage_dtype
    from merlin.verification.tile import evaluator

    root = Path(os.environ["ATLAS_PENGUIN_ROOT"]) / "rtl-math/src/tables"
    tables = {name: (root / ("rcp.bin" if name == "recip" else name + ".bin")).read_bytes()
              for name in design.reduction_policy(mapping)["tables"]}
    raw = x.dtype == torch.float32
    typ = TensorType(f32 if raw else bf16, tuple(x.shape))
    operand, = Block(arg_types=[typ]).args
    op = reduction_op(design, mapping, operand, source=False)
    data = x.numpy() if raw else x.view(torch.int16).numpy().view(storage_dtype("bf16"))
    result, = evaluator([design], tables=tables)(op, {id(operand): data})
    return result.view(np.uint16)


@pytest.mark.parametrize("source,width", [
    *(("aten.softmax.int", w) for w in (24, 64, 177, 227, 1024)),
    *(("aten.rms_norm.default", w) for w in (720, 960, 2048)),
])
def test_staged_row_matches_chip_profile(source, width, chip_router, target, tmp_path):
    import torch

    row = source_family(source)
    x = torch.randn((3, width), generator=torch.Generator().manual_seed(width)).bfloat16()
    x[0, 0] = 2
    if row.name == "softmax":
        x[1, 1:] = -1000
        x[2] = -4
    else:
        row = bind_norm(row, 1e-5, ())
        x[1] = 0
        x[2, -1] = 64
    expected = chip_reference(chip_router, row.name, x, 1e-5)
    words = x.view(torch.int16).numpy().view(np.uint16)
    actual = replay(row, (words,), *target, tmp_path / "positive")
    np.testing.assert_array_equal(actual, merlin_reference(target[0], row.name, x))
    assert actual.any()
    np.testing.assert_array_equal(actual, expected)
    changed = words.copy()
    changed[0, 0] ^= 0x8000
    negative = replay(row, (changed,), *target, tmp_path / "negative")
    assert not np.array_equal(negative, expected)
    mutated = torch.from_numpy(changed.view(np.int16)).view(torch.bfloat16)
    np.testing.assert_array_equal(negative, chip_reference(chip_router, row.name, mutated, 1e-5))


@pytest.mark.parametrize("family", ["rms_norm", "softmax"])
def test_contiguous_reference_refuses_non_last_axis(chip_router, family):
    import torch

    x = torch.ones(2, 8, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="last axis"):
        chip_reference(chip_router, family, x, 1e-5, axis=-2)


def test_finite_additive_mask(chip_router, target, tmp_path):
    import torch

    scores = torch.randn((3, 64), generator=torch.Generator().manual_seed(32))
    mask = torch.full_like(scores, -10000).triu(1)
    mask[1, 2:] = torch.finfo(torch.bfloat16).min
    assert (mask == 0).any(dim=-1).all()
    x = scores + mask
    expected = chip_reference(chip_router, "softmax", x)
    words = x.bfloat16().view(torch.int16).numpy().view(np.uint16)
    actual = replay(source_family("aten.softmax.int"), (words,), *target, tmp_path / "masked")
    np.testing.assert_array_equal(actual, merlin_reference(target[0], "softmax_rne", x))
    assert actual.any()
    np.testing.assert_array_equal(actual, expected)


def test_bound_packer_checks_the_selected_domain(target, tmp_path):
    import subprocess
    from types import SimpleNamespace
    from xdsl.dialects.builtin import TensorType, bf16, f32
    from xdsl.ir import Block
    from atlas_mlir_native.authored_application import _staged_phase

    design, geometry = target
    ports = ([{"address": 0, "bytes": 2048}], [{"address": 2048, "bytes": 2048}])
    tiles = SimpleNamespace(selection=SimpleNamespace(design=design, geometry=geometry),
                            image=lambda *_: (0, None, ports, None, None))
    x, y = Block(arg_types=[TensorType(t, (1, 16)) for t in (f32, bf16)]).args
    op = SimpleNamespace(results=[y])
    row = source_family("aten.softmax.int")
    match = row, [], [x], 16, 1
    phase, _, _ = _staged_phase(tiles, match, op, "run", mapping="softmax_rne")
    unbound, _, _ = _staged_phase(tiles, (row, [], [y], 16, 1), op, "run")
    assert "0x7f80u" not in unbound
    source = tmp_path / "check.c"
    source.write_text("""
#include <stdint.h>
#include <stddef.h>
typedef struct { struct { void *context; int (*read)(); int (*write)(); } io; } atlas_authored_context;
#define atlas_host_ensure_loaded(...) 1
#define atlas_host_start(...) 1
#define atlas_host_wait(...) 1
""" + phase + """
int main(void) {
    uint32_t words[16] = {0};
    uint16_t result[16];
    const void *x[] = {words};
    void *y[] = {result};
    atlas_authored_context ctx = {0};
    uint32_t refused[] = {0xff800000u, 0xff7fffffu, 0x7f800000u, 0x7fc00000u};
    for (int i = 0; i < 4; i++) {
        words[0] = refused[i];
        if (run(&ctx, x, y) != -2) return 1;
    }
    return 0;
}
""")
    executable = tmp_path / "check"
    subprocess.run(["cc", source, "-o", executable], check=True)
    subprocess.run([executable], check=True)
