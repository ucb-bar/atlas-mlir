"""One VPU program per kind, compiled and run on penguin-perfmodel, equals penguin's rtl-math on the same words.

Both sides use the same rtl-math, so this checks what the compiler adds: encoding, operand order, constant
loading, tile layout, ports, and DMA. Unary kinds run every BF16 word; binary kinds run every word against a
seeded permutation of every word.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from atlas_mlir_native import vpu_image
from atlas_mlir_native.families import BINARY_KINDS, FAMILIES, Family
from atlas_mlir_native.reference_eval import device
from atlas_mlir_native.reference_eval import placed_device as placed

REQUIRED = ("MERLIN_OOT_DESIGN", "ATLAS_OOT_BIN_DIR", "ATLAS_PENGUIN_ROOT")
WORDS = np.arange(65536, dtype=np.uint32).astype(np.uint16)
TILE = 1024
KINDS = ["add", "sub", "mul", "min", "max", "relu", "exp", "recip", "tanh"]


@pytest.fixture(scope="module")
def target():
    from merlin.contracts import load_design
    from atlas_mlir_native.tile_abi import TileABI

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    assert not missing, "set " + ", ".join(missing)
    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    binaries = Path(os.environ["ATLAS_OOT_BIN_DIR"])
    return design, binaries, TileABI.selected(design, binaries)


def run(target, sequence, inputs, out):
    """Compile `sequence` for len(inputs[0]) // 1024 tiles, run it once on penguin, return the result words."""
    design, binaries, geometry = target
    tiles = inputs[0].size // TILE
    image, (ports_in, ports_out) = vpu_image.compile_image(Family("probe", sequence=sequence), tiles, design, geometry, binaries, out)
    penguin_model, _ = device.penguin()
    count = len(inputs)
    dram = [(port["address"], inputs[port["index"] % count][(port["index"] // count) * TILE:][:TILE].tobytes())
            for port in ports_in]
    length = tiles * geometry.result_bytes
    # Interlocked, as the deployment runtime runs penguin (exactness/penguin_runtime.py).
    run = penguin_model.run_program(image, dram=dram, dump_dram=[(ports_out[0]["address"], length)],
                                    scratch=out, interlocked=True)
    assert run.halted, (run.stop, run.error, run.stderr[-400:])
    return np.frombuffer(run.dram[0], np.uint16)


@pytest.mark.parametrize("kind", KINDS)
def test_one_kind_on_every_word(target, kind, tmp_path):
    _, numerics = device.penguin()
    binary = kind in BINARY_KINDS
    sequence = (("y", kind, ("x", "w") if binary else ("x",)),)
    if binary:
        partner = np.random.default_rng(2026).permutation(WORDS)
        halves = [(WORDS[:32768], partner[:32768]), (WORDS[32768:], partner[32768:])]
        for index, (x, w) in enumerate(halves):
            got = run(target, sequence, [x, w], tmp_path / f"half{index}")
            np.testing.assert_array_equal(got, numerics.binary(kind, x, w))
    else:
        got = run(target, sequence, [WORDS], tmp_path / "all")
        np.testing.assert_array_equal(got, numerics.unary(placed._TABLES.get(kind, kind), WORDS))


@pytest.mark.parametrize("name", ["silu", "sigmoid", "gelu_tanh"])
def test_sequence_program_equals_its_steps(target, tmp_path, name):
    row = next(row for row in FAMILIES if row.name == name)
    assert row.inputs == ("x",)
    got = run(target, row.sequence, [WORDS], tmp_path / name)
    rtl = placed._PenguinRtl(device.penguin()[1])
    np.testing.assert_array_equal(got, placed.evaluate_sequence(rtl, row, [WORDS], guarded=False))


SUB = (("y", "sub", ("x", "w")),)
X, W = WORDS[0x3F00:0x3F00 + TILE], WORDS[0x4000:0x4000 + TILE]


def test_one_byte_mutation_changes_only_its_word(target, tmp_path):
    _, numerics = device.penguin()
    before = run(target, SUB, [X, W], tmp_path / "before")
    raw = bytearray(X.tobytes())
    raw[2 * 7 + 1] ^= 0x80
    mutated = np.frombuffer(bytes(raw), np.uint16)
    after = run(target, SUB, [mutated, W], tmp_path / "after")
    assert np.flatnonzero(after != before).tolist() == [7]
    np.testing.assert_array_equal(after, numerics.binary("sub", mutated, W))


def test_swapped_operands_give_the_swapped_result(target, tmp_path):
    _, numerics = device.penguin()
    got = run(target, (("y", "sub", ("w", "x")),), [X, W], tmp_path / "swapped")
    np.testing.assert_array_equal(got, numerics.binary("sub", W, X))
    assert np.all(got != numerics.binary("sub", X, W))
