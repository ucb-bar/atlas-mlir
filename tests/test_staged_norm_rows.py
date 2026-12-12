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
    actual = actual.reshape(-1, parts * capacity)[:rows, :width]
    np.testing.assert_array_equal(actual, expected)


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
