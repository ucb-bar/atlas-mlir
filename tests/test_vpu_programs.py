"""One VPU program per kind, compiled and run on penguin-perfmodel, equals penguin's rtl-math on the same words.

Both sides use the same rtl-math, so this checks what the compiler adds: encoding, operand order, constant
loading, tile layout, ports, and DMA. The binary tests sample operand pairs with a seeded permutation.
"""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_mlir_native import vpu_image
from atlas_mlir_native.families import BINARY_KINDS, FAMILIES, Family
from atlas_mlir_native.reference_eval import device
from atlas_mlir_native.reference_eval import placed_device as placed
from atlas_mlir_native.soc import SOC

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


def run(target, sequence, inputs, out, *, arithmetic_sha256=""):
    """Compile `sequence` for len(inputs[0]) // 1024 tiles, run it once on penguin, return the result words."""
    design, binaries, geometry = target
    tiles = inputs[0].size // TILE
    row = Family("probe", sequence=sequence, arithmetic_sha256=arithmetic_sha256)
    image, (ports_in, ports_out) = vpu_image.compile_image(row, tiles, design, geometry, binaries, out)
    penguin_model, _ = device.penguin()
    count = len(inputs)
    kind, _ = penguin_model.bus_target(ports_in[0]["address"], tiles * count * geometry.result_bytes)
    preload = [(penguin_model.bus_target(port["address"], port["bytes"])[1],
                inputs[port["index"] % count][(port["index"] // count) * TILE:][:TILE].tobytes())
               for port in ports_in]
    length = tiles * geometry.result_bytes
    output_kind, output_at = penguin_model.bus_target(ports_out[0]["address"], length)
    # Interlocked, as the deployment runtime runs penguin (exactness/penguin_runtime.py).
    memory = {kind: preload, f"dump_{output_kind}": [(output_at, length)]}
    run = penguin_model.run_program(image, scratch=out, interlocked=True, **memory)
    assert run.halted, (run.stop, run.error, run.stderr[-400:])
    return np.frombuffer(getattr(run, output_kind)[0], np.uint16)


@pytest.mark.parametrize("kind", KINDS)
def test_each_kind_matches_penguin(target, kind, tmp_path):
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


@pytest.mark.parametrize("row", [row for row in FAMILIES if row.arithmetic_sha256], ids=lambda row: row.name)
def test_sequence_program_equals_its_steps(target, tmp_path, row):
    assert row.inputs == ("x",)
    got = run(target, row.sequence, [WORDS], tmp_path / row.name, arithmetic_sha256=row.arithmetic_sha256)
    rtl = placed._PenguinRtl(device.penguin()[1])
    np.testing.assert_array_equal(got, placed.evaluate_sequence(rtl, row, [WORDS], guarded=False))


@pytest.fixture
def jtag_target(target):
    design, binaries, geometry = target
    return design, binaries, replace(geometry, input_base=SOC.memory_region("atlas_data").base)


@pytest.mark.parametrize("name", ["silu", "gelu_none", "gelu_tanh"])
def test_activation_image_matches_chip_on_every_bf16_word(target, tmp_path, name):
    import torch

    from atlas_mlir.torchao import activate

    activate()
    from chip import chip_coverage, chip_ops
    from reference import ref_loader

    assert not ref_loader.check_pins()
    row = next(row for row in FAMILIES if row.name == name)
    router = SimpleNamespace(vpu=chip_ops.ChipVPU(), dec=chip_coverage._decomp())
    operation = row.source.split(".")[1]
    handler = chip_coverage._silu if operation == "silu" else chip_coverage._gelu
    kwargs = {key: value for key, value, _ in row.kwargs}
    words = torch.from_numpy(WORDS.view(np.int16)).view(torch.bfloat16)
    expected = handler(router, None, operation, (words,), kwargs).view(torch.int16).numpy().view(np.uint16)
    got = run(target, row.sequence, [WORDS], tmp_path / name, arithmetic_sha256=row.arithmetic_sha256)
    np.testing.assert_array_equal(got, expected)


def test_jtag_unary_image_passes_digest(jtag_target, tmp_path):
    design, binaries, geometry = jtag_target
    exp = next(row for row in FAMILIES if row.name == "exp")
    out = tmp_path / "jtag"
    image, (inputs, outputs) = vpu_image.compile_image(
        exp, 1, design, geometry, binaries, out,
    )
    record = json.loads((out / "compile.json").read_text())
    assert record["inputs"] == inputs and record["outputs"] == outputs
    assert inputs[0]["address"] == SOC.memory_region("atlas_data").base
    assert record["sha256"] == sha256(image).hexdigest()
    assert record["arithmetic_sha256"] == exp.arithmetic_sha256


@pytest.mark.parametrize("placement", ["target", "jtag_target"])
def test_mutated_arithmetic_digest_refuses_publication(placement, request, tmp_path):
    target = request.getfixturevalue(placement)
    exp = next(row for row in FAMILIES if row.name == "exp")
    with pytest.raises(ValueError, match="VPU arithmetic digest mismatch"):
        run(target, (("y", "tanh", ("x",)),), [WORDS[:TILE]], tmp_path / "changed", arithmetic_sha256=exp.arithmetic_sha256)
    assert not (tmp_path / "changed/compile.json").exists()


def test_alternate_initial_state_must_produce_the_same_block(target, tmp_path, monkeypatch):
    model, _ = device.penguin()
    run_program = model.run_program

    def change_alternate_output(image, **options):
        result = run_program(image, **options)
        if options.get("register_seed", model.REGISTER_SEED) != model.REGISTER_SEED:
            assert options["vmem_fill"] != model.VMEM_FILL
            block = result.dram[0]
            result.dram[0] = bytes([block[0] ^ 1]) + block[1:]
        return result

    monkeypatch.setattr(model, "run_program", change_alternate_output)
    exp = next(row for row in FAMILIES if row.name == "exp")
    with pytest.raises(ValueError, match="depends on the initial model state"):
        run(target, exp.sequence, [WORDS[:TILE]], tmp_path / "changed", arithmetic_sha256=exp.arithmetic_sha256)
    assert not (tmp_path / "changed/compile.json").exists()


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
