"""Replay the authored pack against the exporter's two original results."""

from functools import partial
import json
import math
import os
import struct
import subprocess

import numpy as np
import pytest
import torch
from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule, rewrite

from atlas_mlir.image_graph import image_capacity
from atlas_mlir.torchao import activate
from atlas_mlir_native import (export_capture as capture, launch_link, vector_capture, virtual_quantizer as quantizer,
                               window_panels)
from atlas_mlir.deploy_placed import lanes_match
from atlas_mlir.exactness import goldens
from atlas_mlir.exactness.goldens import hardware
from atlas_mlir.exactness.penguin_model import penguin_binary
from atlas_mlir_native.layout import pack_bf16_pair_halves
from atlas_mlir_native.virtual_quantizer import packs
import copy
from dataclasses import replace
from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface.functions import emit_function
from merlin.compiler.interface.unary import emit
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import isa, load_design, write_design
from merlin.oot.repository import forms, hooks, manifest
from merlin.verification import reference
from merlin.verification.reference import evaluate, storage_dtype
from pathlib import Path
from safetensors.torch import save_file
import sys
from test_loop_image import image
from tools.check_compiled_tile import _execute_penguin, check_signature
from tools.compile import check_image, checked_input
from types import SimpleNamespace
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

design = load_design(os.environ["MERLIN_OOT_DESIGN"])


class Pack(torch.nn.Module):
    def forward(self, x):
        return torch.ops.atlas.quantize_act.default(x, "static", "tensor", "ref", -6, "uint8")


def test_fp32_rounds_to_bf16_before_pack(tmp_path):
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    # Just above an E4M3 tie, still a tie after BF16 rounding.
    x = torch.tensor([1.06251, -1.06251, 1.07, 0.0]).repeat(1, 50, 8)
    source = torch.export.export(Pack(), (x,))
    rule = capture.pack_rule({"exponent": [-127, 127]}, 8, 128)
    model, _ = rewrite(source, AuthoredQuantizer([rule]))
    path = tmp_path / "pack.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    codes, exponent = deployed.module()(x)
    expected, scale = Pack()(x)
    assert torch.equal(codes.view(torch.uint8), expected)
    assert torch.equal(exponent, scale)
    packs = [n for n in deployed.graph.nodes if n.target == torch.ops.atlas_contract.pack_fp8.default]
    pack, = packs
    cast, _ = pack.args[0].args  # the rounded value, reshaped to the matrix the lanes see
    assert cast.target == torch.ops.aten._to_copy.default and cast.kwargs == {"dtype": torch.bfloat16}
    with pytest.raises(ValueError, match="nonempty CPU BF16"):
        rewrite(torch.export.export(Pack(), (x.half(),)), AuthoredQuantizer([rule]))


class LivePack(torch.nn.Module):
    def forward(self, x):
        return torch.ops.atlas.quantize_act.default(x, "dynamic", "head", "ref", None, "uint8")


def _lane_image(design, tmp_path, name, tiles, chain=1, compiled_for=None):
    """Place `tiles` calls of one live lane alone, compile their device image, and return its runner.

    Exponent calls come in chains, each call seeded with the one before it. `chain` is their common length
    or the length of each.
    """
    side = design.software["configuration"]["tile"]
    source, scale = builtin.TensorType(builtin.bf16, (side, side)), builtin.TensorType(builtin.i32, (1, 1))
    if name == "power_of_two":
        # Each call reads its own exponent and one that all share, and one more call reads the shared one twice.
        body = func.FuncOp("forward", ([scale] * tiles, [source] * tiles))
        shared = body.args[tiles - 1]
        ops = [emit_function(design, "power_of_two", arg, shared, shape=(side, side)) for arg in body.args]
        results = [pair[1].results[0] for pair in ops]
    elif name == "peak_exponent":
        lengths = [chain] * (tiles // chain) if type(chain) is int else list(chain)
        first = {sum(lengths[:n]) for n in range(len(lengths))}
        body = func.FuncOp("forward", ([source] * tiles, [scale] * len(lengths)))
        ops = []
        for n, arg in enumerate(body.args):
            ops.append(emit_function(design, "peak_exponent", arg, None if n in first else ops[-1][-1].results[0]))
        results = [ops[n - 1][-1].results[0] for n in sorted(first | {tiles})[1:]]
        name = f"{name}_{'_'.join(map(str, lengths))}"
    elif name == "transpose":
        codes = builtin.TensorType(builtin.Float8E4M3FNType(), (side, side))
        body = func.FuncOp("forward", ([codes] * tiles, [codes] * tiles))
        ops = [emit(arg, "transpose_e4m3") for arg in body.args]
        results = [pair[1].results[0] for pair in ops]
    else:
        codes = builtin.TensorType(builtin.Float8E4M3FNType(), (side, side))
        body = func.FuncOp("forward", ([*[source] * tiles, scale], [codes] * tiles))
        ops = [emit_function(design, "pack_scaled", arg, body.args[-1]) for arg in body.args[:-1]]
        results = [pair[1].results[0] for pair in ops]
    body.body.block.add_ops([*(op for pair in ops for op in pair), func.ReturnOp(*results)])
    program = FrontendProgram.from_prepared_ir(name, ir.print_generic(builtin.ModuleOp([body])))
    capability = SimpleNamespace(accepts=("dispatch_elementwise",), dispatch_schedules=())
    lowered = lower_prepared(program, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}},
                             supports_region=lambda region: forms.supports_region(capability, region))
    assert lowered.placement["dispatches"] == tiles
    chosen = compiled_for or design
    (tmp_path / f"{name}.mlir").write_text(lowered.text.replace(design.sha256, chosen.sha256))
    root = Path(__file__).resolve().parents[1]
    spec = tmp_path / "spec"
    if not spec.exists():
        write_design(chosen, spec)
    policy = hooks.load(root, manifest.load(root))
    (tmp_path / "context.json").write_text(json.dumps(hooks.context(policy, designs={design.name: str(spec)})))
    subprocess.run([sys.executable, root / "tools/compile.py", f"{name}.mlir",
                    "--context", "context.json", "--out", name], cwd=tmp_path, check=True)
    abi = json.loads((tmp_path / name / "abi.json").read_text())
    code = (tmp_path / name / "program.bin").read_bytes()
    # The image halts once, at its last word before the runs and routines that it calls, so it can join its neighbors.
    words, halt = [code[at:at + 4] for at in range(0, len(code), 4)], (0x73).to_bytes(4, "little")
    called = json.loads((tmp_path / name / "compile.json").read_text()).get("transfer_calls")
    end = min([*called["routines"], *(run["word"] for run in called["runs"])]) if called else len(words)
    assert words.count(halt) == 1 and words.index(halt) == end - 1

    def run(*inputs):
        poison = [b"\xa5" * port.get("logical_bytes", port["bytes"]) for port in abi["outputs"]]
        results, _ = _execute_penguin(penguin_binary(), code, abi, list(inputs), poison, 2_000_000, 600)
        return [data[:len(fill)] for data, fill in zip(results, poison, strict=True)]
    return run


def _peak_reference(tile):
    """floor(log2) of the largest finite nonzero BF16 magnitude less 8, read through float32 without torch."""
    magnitude = (np.frombuffer(tile, np.uint16) & 0x7fff).astype(np.uint32)
    finite = magnitude[(magnitude < 0x7f80) & (magnitude > 0)]
    return int(np.frexp((finite.max() << 16).view(np.float32))[1]) - 9 if finite.size else -1 << 31


def test_live_head_pack_lanes_on_atlas(tmp_path):
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    # One scale covers four tiles. Include a subnormal-only head, signed zeros,
    # and a head with nonfinite extrema whose finite maximum is in another tile.
    x = torch.zeros((1, 4, 64, 64), dtype=torch.bfloat16)
    x[0, 0, 0, 0] = -0.0
    x[0, 1, 0, 0] = 2.0 ** -133
    x[0, 2, 0, :3] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    x[0, 2, -1, -1] = -3
    x[0, 3] = torch.arange(4096).reshape(64, 64)
    source = torch.export.export(LivePack(), (x,))
    offset = -design.software["programming"]["scaled_pack_headroom"]
    slots = image_capacity(design)["row_input_slots"]
    model, reports = rewrite(source, AuthoredQuantizer([capture.pack_rule({}, offset, slots)]))
    path = tmp_path / "live.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    origins = capture.lineage(source, deployed, reports, {}, design)
    _, sites = capture.convert_checked(deployed, (x,), origins, design, capture.vector_capture.decompositions(design))
    targets = [row["target"] for row in sites.values()]
    assert targets.count("atlas_contract.peak_exponent.default") == targets.count("atlas_contract.pack_scaled.default") == 16
    seeds = [n for n in deployed.graph.nodes if n.target is torch.ops.atlas_contract.peak_exponent.default]
    # Each head is one chain of four: only its first tile has no seed, and each seed is the tile before it.
    assert [len(n.args) for n in seeds] == [1, 2, 2, 2] * 4
    assert all(n.args[1] is seeds[i - 1] for i, n in enumerate(seeds) if i % 4)
    assert not any(n.target is torch.ops.aten.amax.default for n in deployed.graph.nodes)
    peaks, packs = (_lane_image(design, tmp_path, name, 4) for name in ("peak_exponent", "pack_scaled"))
    # One image of two heads, each a chain of four tiles, and one whose chains differ in length.
    heads = _lane_image(design, tmp_path, "peak_exponent", 8, chain=4)
    mixed = _lane_image(design, tmp_path, "peak_exponent", 8, chain=(2, 1, 1, 4))
    for change in (False, True):
        if change:
            x[0, 3, 5, 5] = 2.0 ** 13
        codes, exponent = LivePack()(x)
        for head in range(4):
            tiles = [capture._bytes(x[0, head, r:r + 32, c:c + 32]) for r in (0, 32) for c in (0, 32)]
            found = [int.from_bytes(word, "little", signed=True) for word in peaks(*tiles)]
            assert found == [_peak_reference(tile) for tile in tiles]
            # The chain returns the largest of the four panel exponents in one cell, beside another head's.
            other = [capture._bytes(x[0, head - 1, r:r + 32, c:c + 32]) for r in (0, 32) for c in (0, 32)]
            chained = [int.from_bytes(word, "little", signed=True) for word in heads(*other, *tiles)]
            assert chained == [max(map(_peak_reference, other)), max(found)]
            parts = [int.from_bytes(word, "little", signed=True) for word in mixed(*tiles, *other)]
            assert parts == [max(found[:2]), found[2], found[3], max(map(_peak_reference, other))]
            # The pack takes the exponent as the peak wrote it. Any other reader gets 0 for a head with no finite value.
            scale = max(found)
            assert (scale if scale != -1 << 31 else 0) == int(exponent[0, head])
            packed = packs(*tiles, scale.to_bytes(4, "little", signed=True))
            expected = [capture._bytes(codes[0, head, r:r + 32, c:c + 32]) for r in (0, 32) for c in (0, 32)]
            assert packed == expected
            if head == 3:
                assert packs(*tiles, (scale + 1).to_bytes(4, "little", signed=True)) != expected
        if change:
            assert int(exponent[0, 3]) != original
        original = int(exponent[0, 3])
    # A seed from another head, a chain that skips a tile, a first tile with a seed, and a wrong bias.
    for node, seed, refusal in ((seeds[5], seeds[0], "changed"), (seeds[2], seeds[0], "changed live exponent chain"),
                                (seeds[4], seeds[3], "changed"), (seeds[3], None, "changed live exponent chain")):
        kept = node.args
        node.args = (node.args[0], seed) if seed is not None else node.args[:1]
        with pytest.raises(ValueError, match=refusal):
            capture.lineage(source, deployed, reports, {}, design)
        node.args = kept
    capture.lineage(source, deployed, reports, {}, design)
    seeds[5].kwargs = {"offset": -7}
    with pytest.raises(ValueError, match="changed operand edge"):
        capture.lineage(source, deployed, reports, {}, design)
    seeds[5].kwargs = seeds[4].kwargs
    absent = next(n for n in deployed.graph.nodes if n.target is torch.ops.aten.ne.Scalar)
    absent.update_arg(1, 0)
    with pytest.raises(ValueError, match="changed live exponent"):
        capture.lineage(source, deployed, reports, {}, design)


def test_a_live_pack_with_another_function_is_refused(tmp_path, capfd):
    changed = copy.deepcopy(design)
    record = changed.numerics["functions"]["pack_scaled"]
    text = json.dumps(record["expression"])
    assert '["const", -127]' in text  # the lower limit of the exponent
    record["expression"] = json.loads(text.replace('["const", -127]', '["const", -126]'))
    # The program holds the changed pack and names the digest of the right design.
    with pytest.raises(subprocess.CalledProcessError):
        _lane_image(changed, tmp_path, "pack_scaled", 1, compiled_for=design)
    assert "elementwise body exceeds the mapping's shape or numerical limits" in capfd.readouterr().err
    # The program and the design agree on the changed pack.
    (tmp_path / "other").mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        _lane_image(changed, tmp_path / "other", "pack_scaled", 1)
    assert f"does not admit design {changed.sha256}" in capfd.readouterr().err


def test_a_head_of_more_tiles_than_one_image_reads_is_refused_at_capture(tmp_path):
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    slots = image_capacity(design)["row_input_slots"]
    rule = capture.pack_rule({}, -design.software["programming"]["scaled_pack_headroom"], slots)
    # The largest head that one image reads is one chain, and its image returns the head's exponent.
    x = torch.randn((1, 32 * slots, 32), generator=torch.Generator().manual_seed(11)).bfloat16()
    x[0, 32 * (slots - 1)] = 2.0 ** 40
    model, _ = rewrite(torch.export.export(LivePack(), (x,)), AuthoredQuantizer([rule]))
    deployed = torch.export.export(model, (x,))
    seeds = [n for n in deployed.graph.nodes if n.target is torch.ops.atlas_contract.peak_exponent.default]
    assert [len(n.args) for n in seeds] == [1] + [2] * (slots - 1)
    assert [capture._bytes(value) for value in deployed.module()(x)] == [capture._bytes(value) for value in LivePack()(x)]
    tiles = [capture._bytes(x[0, row:row + 32]) for row in range(0, 32 * slots, 32)]
    found, = _lane_image(design, tmp_path, "peak_exponent", slots, chain=slots)(*tiles)
    assert int.from_bytes(found, "little", signed=True) == max(map(_peak_reference, tiles)) == 32
    # One tile more would cut the chain, so the capture refuses that head by name.
    wide = torch.zeros((1, 32 * (slots + 1), 32), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=f"heads of at most {slots} tiles, and a head here has {slots + 1}"):
        rewrite(torch.export.export(LivePack(), (wide,)), AuthoredQuantizer([rule]))


def test_the_linker_can_walk_an_instruction_memory_of_exponents(tmp_path, monkeypatch):
    _lane_image(design, tmp_path, "peak_exponent", 4, chain=4)
    code = (tmp_path / "peak_exponent_4/program.bin").read_bytes()
    abi = json.loads((tmp_path / "peak_exponent_4/abi.json").read_text())
    # A small image may take its share of the limit.
    share = len(code) / image_capacity(design)["imem_bytes"]
    monkeypatch.setattr(launch_link, "WALK_WORDS", int(launch_link.WALK_WORDS * share))
    assert launch_link._walk(code, abi, design)
    # An image that moves alone is walked again, so words that kept an old address do not pass.
    move = launch_link.move_ports
    moved = [[address + (1 << 20) for address in launch_link.port_addresses(abi)]]
    assert launch_link.join_images([("alone", code, abi)], moved, design) != code
    monkeypatch.setattr(launch_link, "move_ports", lambda code, *rest: (
        [word for word, in struct.iter_unpack("<I", code)], move(code, *rest)[1]))
    with pytest.raises(ValueError, match="does not use its slot"):
        launch_link.join_images([("alone", code, abi)], moved, design)


def test_exponent_and_pack_images_read_a_tile_as_its_producer_stored_it(tmp_path):
    side = design.software["configuration"]["tile"]
    peaks, packs = (_lane_image(design, tmp_path, name, 2, chain=2) for name in ("peak_exponent", "pack_scaled"))
    abis = {name: json.loads((tmp_path / folder / "abi.json").read_text())
            for name, folder in (("peak_exponent", "peak_exponent_2"), ("pack_scaled", "pack_scaled"))}
    # A product or a lane stores a BF16 tile as two halves of columns, and both images read it so.
    assert [port["layout"] for port in abis["peak_exponent"]["inputs"]] == ["bf16_column_halves"] * 2
    assert [port["layout"] for port in abis["pack_scaled"]["inputs"]] == ["bf16_column_halves"] * 2 + ["row_major"]
    values = torch.randn((2, side, side), generator=torch.Generator().manual_seed(5)).bfloat16()
    values[1, 3, 20] = 2.0 ** 9
    rows = [capture._bytes(tile) for tile in values]
    halves = [pack_bf16_pair_halves(tile) for tile in rows]
    assert halves != rows
    # The runner stores each tile as its port says. The same words in either order give the same exponent, and other
    # codes.
    assert peaks(*rows) == peaks(*halves) == [(1).to_bytes(4, "little", signed=True)]
    scale = (1).to_bytes(4, "little", signed=True)
    codes = [capture._bytes(capture.vector_capture.pack_scaled(tile, torch.tensor([[1]], dtype=torch.int32)))
             for tile in values]
    assert packs(*rows, scale) == codes != packs(*halves, scale)
    geometry = SimpleNamespace(tile_m=side, tile_n=side, tile_k=side, register_bytes=side * side,
                               result_bytes=2 * side * side)
    tile, cell = builtin.TensorType(builtin.bf16, (side, side)), builtin.TensorType(builtin.i32, (1, 1))
    codes = builtin.TensorType(builtin.Float8E4M3FNType(), (side, side))
    signatures = {"peak_exponent": SimpleNamespace(inputs=[tile, tile], outputs=[cell]),
                  "pack_scaled": SimpleNamespace(inputs=[tile, tile, cell], outputs=[codes, codes])}
    other = {"row_major": "bf16_column_halves", "bf16_column_halves": "row_major"}
    for name, abi in abis.items():
        check_signature(abi, signatures[name], geometry, (name,), design=design)
        # Each image is refused with the layout of the other.
        abi["inputs"][0]["layout"] = other[abi["inputs"][0]["layout"]]
        with pytest.raises(ValueError, match="tensor and image layout disagree"):
            check_signature(abi, signatures[name], geometry, (name,), design=design)
        abi["inputs"][0].update(layout=other[abi["inputs"][0]["layout"]], dtype="i8")
        with pytest.raises(ValueError, match="unsupported Atlas buffer type"):
            check_signature(abi, signatures[name], geometry, (name,), design=design)


def test_the_exponent_image_keeps_the_magnitude_of_every_finite_bf16_word(tmp_path):
    """Every BF16 word through the vector words of one lane, and chains whose lanes that are not finite must not count."""
    base, bf16, state_type = 0x90000000, quantizer.BF16, quantizer.STATE
    abi = quantizer._abi("forward", base, ["bf16"] * 8, ["bf16"] * 8)
    b = quantizer.Builder()
    state = b.op("virtual_start", [], [], [state_type])
    zero = b.op("virtual_vpu_splat", [], [], [bf16], "bits = 0 : i32")
    for source, result in zip(abi["inputs"], abi["outputs"]):
        state, tile = b.op("virtual_dma_load_bf16", [state, b.constant(source["address"]), b.constant(2048)],
                           [state_type, "i32", "i32"], [state_type, bf16])
        state = b.op("virtual_dma_store_bf16",
                     [state, quantizer.magnitudes(b, tile, zero), b.constant(result["address"]), b.constant(2048)],
                     [state_type, bf16, "i32", "i32"], [state_type])

    def run(code, abi, tiles):
        poison = [b"\xa5" * port.get("logical_bytes", port["bytes"]) for port in abi["outputs"]]
        inputs = [tile.astype(np.uint16).tobytes() for tile in tiles]
        results, timing = _execute_penguin(penguin_binary(), code, abi, inputs, poison, 2_000_000, 600)
        return [data[:len(fill)] for data, fill in zip(results, poison, strict=True)], timing["cycles"]

    code, words = image(tmp_path, b.module(state, abi)), np.arange(65536).reshape(8, 8, 1024)
    found = np.concatenate([np.frombuffer(b"".join(run(code, abi, tiles)[0]), np.uint16) for tiles in words])
    magnitude = np.arange(65536) & 0x7fff
    assert np.array_equal(found, np.where(magnitude < 0x7f80, magnitude, 0))
    # Every lane of a chain holds one word that must not count, but for one lane of three chains, in the first
    # tile, in both tiles, and in a middle tile. A sum of the two equal words would have the next exponent.
    chains, special = (3, 1, 2, 9), (0x7f80, 0xff80, 0x7fc0, 0xffff, 0x7f81, 0x8000)
    text, abi = quantizer.peaks("forward", base, chains, 0)
    code, cycles = image(tmp_path, text), set()
    for word in special:
        tiles = np.full((sum(chains), 1024), word)
        tiles[[0, 4, 5, 10], [7, 1023, 1023, 512]] = 0x8003, 0x0080, 0x0080, 0xff7f
        results, taken = run(code, abi, tiles)
        assert [int.from_bytes(result, "little", signed=True) for result in results] == [-132, -1 << 31, -126, 127]
        cycles.add(taken)
    assert len(cycles) == 1


def test_live_pack_operators_on_every_bf16_word():
    """The exponent of every word alone in a tile, and the pack of every word at each of the 255 exponents.

    The exponent is compared with a reading of the word's bits, and the pack with atlas-torchao's static pack.
    """
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    vector = capture.vector_capture
    words = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    x = torch.from_numpy(words.view(np.int16).copy()).view(torch.bfloat16)
    tile = torch.zeros((32, 32), dtype=torch.bfloat16)
    for word in range(65536):
        field, fraction = word >> 7 & 0xff, word & 0x7f
        expected = (vector.ABSENT if field == 0xff or not field | fraction
                    else field - 127 if field else fraction.bit_length() - 134)
        tile[5, 7] = x[word]
        assert int(vector.peak_exponent(tile, offset=0)) == expected, word
        # A seed of either sign, and the absent one, gives the larger of the two.
        for seed in (vector.ABSENT, -(word % 150) - 1, word % 130):
            cell = torch.full((1, 1), seed, dtype=torch.int32)
            assert int(vector.peak_exponent(tile, cell, offset=0)) == max(expected, seed)
    quantize = torch.ops.atlas.quantize_act.default
    tiles = x.reshape(64, 32, 32)
    for exponent in range(-127, 128):
        scale = torch.full((1, 1), exponent, dtype=torch.int32)
        codes, _ = quantize(tiles, "static", "tensor", "ref", exponent, "uint8")
        packed = torch.stack([vector.pack_scaled(t, scale) for t in tiles]).view(torch.uint8)
        assert torch.equal(packed, codes), exponent
    # A scale that is one too large must be seen.
    assert not torch.equal(torch.stack([vector.pack_scaled(t, scale - 1) for t in tiles]).view(torch.uint8), codes)


def test_the_pack_image_gives_the_codes_of_every_bf16_word(tmp_path):
    """All words in 64 tiles that several scales share, so one block holds two scales, against the operator."""
    vector = capture.vector_capture
    words = np.arange(65536, dtype=np.uint16).view(np.int16).copy()
    tiles = torch.from_numpy(words).view(torch.bfloat16).reshape(64, 32, 32)
    exponents = [torch.full((1, 1), n, dtype=torch.int32) for n in (vector.ABSENT, -120, 3, 128)]
    text, abi = packs("forward", 0x90000000, ["bf16"] * 64 + ["i32"] * 4,
                      [(n, 64 + e) for e in range(4) for n in range(64)])
    want = [capture._bytes(vector.pack_scaled(tile, exponent)) for exponent in exponents for tile in tiles]

    def run(text, exponents=exponents):
        poison = [b"\xa5" * port["bytes"] for port in abi["outputs"]]
        inputs = [capture._bytes(value) for value in (*tiles, *exponents)]
        results, _ = _execute_penguin(penguin_binary(), image(tmp_path, text), abi, inputs, poison, 2_000_000, 600)
        return [bytes(result[:1024]) for result in results]

    assert run(text) == want
    # A scale that is one too large, and a turn that scales by two.
    assert run(text, [*exponents[:2], exponents[2] + 1, exponents[3]]) != want
    assert run(text.replace("scale_code = 127", "scale_code = 128")) != want


def test_live_head_pack_pads_heads_to_whole_tiles(tmp_path):
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    x = torch.randn((2, 3, 17, 40), generator=torch.Generator().manual_seed(7)).bfloat16()
    x[0, 1] = 0
    x[1, 2, 16, 39] = torch.inf
    source = torch.export.export(LivePack(), (x,))
    offset = -design.software["programming"]["scaled_pack_headroom"]
    slots = image_capacity(design)["row_input_slots"]
    model, reports = rewrite(source, AuthoredQuantizer([capture.pack_rule({}, offset, slots)]))
    path = tmp_path / "live.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    deployed = torch.export.load(path)
    origins = capture.lineage(source, deployed, reports, {}, design)
    converted, _ = capture.convert_checked(deployed, (x,), origins, design, capture.vector_capture.decompositions(design))
    words = x.view(torch.uint16).numpy().view(reference.storage_dtype("bf16"))
    results = reference.evaluate(converted.module, [words])
    assert [value.tobytes() for value in results] == [capture._bytes(value) for value in LivePack()(x)]


def test_linear_widens_restored_bf16_after_cropping():
    hw = hardware()
    identity = capture.mxu1_capture.register_tile(design)
    x = torch.randint(8, 112, (1, 33, 32), generator=torch.Generator().manual_seed(51), dtype=torch.uint8)
    w = torch.randint(8, 112, (48, 32), generator=torch.Generator().manual_seed(31), dtype=torch.uint8)
    sx = torch.tensor(-6, dtype=torch.int32)
    sw = torch.full((48, 1), -4, dtype=torch.int32)
    sw[32:] = -5
    expected, _, _ = hw.hw_node(hw.QLINEAR, (x, sx, w, sw, None, "float32", "atlas_e4m3"), {},
                                "mxu1", compile=False, ipt_variant="numba")
    layer = capture.FrozenLinear(identity, w, [-10, -11], shape=x.shape)
    actual = layer(x.view(capture.FP8), sx, None, None, None, "float32", "atlas_e4m3")
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("rows,columns,depth", [(32, 64, 64), (24, 20, 40)])
@pytest.mark.parametrize("product", ["QK", "PV"])
def test_head_product_restores_after_last_depth_panel(product, rows, columns, depth):
    hw = hardware()
    layer = capture.HeadProduct(capture._tile_identity(design, "mxu1"))
    rng = torch.Generator().manual_seed(19)
    a = torch.randint(8, 112, (1, 2, rows, depth), generator=rng, dtype=torch.uint8)
    b = torch.randint(8, 112, (1, 2, columns, depth), generator=rng, dtype=torch.uint8)
    sl = torch.tensor([-5, -6], dtype=torch.int32).reshape(1, 2, 1, 1)
    if product == "PV":
        sl = torch.tensor(-8, dtype=torch.int32)
        b = b.reshape(1, 2, depth, columns).transpose(-1, -2)
    sr = torch.tensor([-7, -4], dtype=torch.int32).reshape(1, 2, 1, 1)
    expected, _, _ = hw.hw_node(getattr(hw, product), (a, sl, b, sr), {}, "mxu1",
                                compile=False, ipt_variant="numba")
    args = a.view(capture.FP8), sl, b.view(capture.FP8), sr
    assert capture._bytes(layer(*args)) == capture._bytes(expected)
    sr[0, 1] += 1
    assert capture._bytes(layer(*args)) != capture._bytes(expected)
    far = sr - 128  # a scale below every normal BF16
    expected, _, _ = hw.hw_node(getattr(hw, product), (a, sl, b, far), {}, "mxu1", compile=False, ipt_variant="numba")
    assert capture._bytes(layer(*args[:3], far)) == capture._bytes(expected)


def _head_layer():
    return hardware(), capture.HeadProduct(capture._tile_identity(design, "mxu1"))


def _head_operands(total):
    """One row whose two products cancel to -2**-18, a row of the largest codes, one pair of the least codes, and zeros.

    The two exponents add to `total` and lie in what a live pack returns, -141 to 119.
    """
    a = torch.zeros((1, 1, 32, 32), dtype=torch.uint8)
    b = a.clone()
    a[..., 0, 0], a[..., 0, 1], b[..., 0, 0], b[..., 0, 1] = 0x0a, 0x09, 0x08, 0x89
    a[..., 1, :] = b[..., 1, :] = 0x7e
    a[..., 2, 0] = b[..., 2, 0] = 0x08
    first = max(-141, min(119, total // 2))
    sl, sr = (torch.full((1, 1, 1, 1), v, dtype=torch.int32) for v in (first, total - first))
    return a, sl, b, sr


def test_head_product_equals_the_reference_on_every_exponent_sum():
    """Two live packs return sums from -282 to 238. Each is compared with atlas-torchao's hardware readout."""
    hw, layer = _head_layer()
    least = torch.finfo(torch.bfloat16).smallest_normal
    seen = set()
    for total in range(-282, 239):
        a, sl, b, sr = _head_operands(total)
        expected, _, _ = hw.hw_node(hw.QK, (a, sl, b, sr), {}, "mxu1", compile=False, ipt_variant="numba")
        actual = layer(a.view(capture.FP8), sl, b.view(capture.FP8), sr)
        assert capture._bytes(actual) == capture._bytes(expected), total
        size = actual.abs()
        seen |= {name for name, found in (("nan", actual.isnan()), ("infinite", actual.isinf()), ("normal", size >= least),
                                          ("subnormal", (size > 0) & (size < least))) if found.any()}
        if total == -114:  # the cancelled row restores to a BF16 subnormal
            assert actual[0, 0, 0, 0].item() == -(2.0 ** -132)
    assert seen == {"nan", "infinite", "normal", "subnormal"}


class LiveProduct(torch.nn.Module):
    def forward(self, q, k):
        quantize = torch.ops.atlas.quantize_act.default
        (a, sa), (b, sb) = (quantize(x, "dynamic", "head", "ref", None, "uint8") for x in (q, k))
        return torch.ops.atlas.qk_matmul.default(a, sa, b, sb)


def _saved_product(tmp_path, *sizes):
    """A product of two live packs with these numbers of rows, rewritten and saved, with what its lineage needs."""
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    identity = capture._tile_identity(design, "mxu1")
    bindings = {}

    def bind(node):
        bindings[node.name] = dict(site="attention", unit="mxu1", product="qk")
        return capture.HeadProduct(identity)

    rng = torch.Generator().manual_seed(23)
    size = torch.tensor([1.0, 8.0]).reshape(1, 2, 1, 1)  # the heads have different exponents
    inputs = tuple((size * torch.randn((1, 2, rows, 32), generator=rng)).to(torch.bfloat16) for rows in sizes)
    source = torch.export.export(LiveProduct(), inputs)
    offset = -design.software["programming"]["scaled_pack_headroom"]
    slots = image_capacity(design)["row_input_slots"]
    rules = [capture.pack_rule({}, offset, slots),
             AuthoredRule(torch.ops.atlas.qk_matmul.default, None, capture._head_check, "atlas.qk_matmul", bind=bind)]
    model, reports = rewrite(source, AuthoredQuantizer(rules))
    path = tmp_path / "product.pt2"
    torch.export.save(torch.export.export(model, inputs), path)
    return design, source, path, reports, bindings, inputs


def test_each_part_of_a_live_scale_is_checked(tmp_path):
    """Two heads of 40 rows and 50 columns, so a mask zeroes the scale that the tiles of a head share beside the product."""
    design, source, path, reports, bindings, inputs = _saved_product(tmp_path, 40, 50)
    aten, contract = torch.ops.aten, torch.ops.atlas_contract
    deployed = torch.export.load(path)
    capture.lineage(source, deployed, reports, bindings, design)
    expected = capture._bytes(deployed.module()(*inputs))

    def changes(program):  # A name, a call, its attribute, the wrong value, and whether the result changes
        scales, packs, (least, *_) = ([n for n in program.graph.nodes if n.target is target] for target in (
            contract.power_of_two.default, contract.pack_scaled.default, contract.min_bf16.default))
        mask = next(n for n in program.graph.nodes if n.target is aten.full.default and n.args[1] == math.inf)
        first = next(n for n in program.graph.nodes if (
            n.target is aten.slice.Tensor and n.meta["val"].shape == (1, 1) and n.args[2:] == (0, 1)))
        pad, last = next(iter(mask.users)), [*scales[1].users][-1]
        left, right = scales[0].args
        return (
            ("one exponent twice", scales[0], "args", (left, left), True),
            ("the exponents turned", scales[0], "args", (right, left), False),
            ("an exponent of the other head", first, "args", (*first.args[:2], 1, 2), True),
            ("the scale of the other head", last, "args", tuple(scales[0] if a is scales[1] else a for a in last.args), True),
            ("an exponent of the other operand", packs[-1], "args", (packs[-1].args[0], packs[0].args[1]), True),
            ("a mask of 4", mask, "args", (mask.args[0], 4.0), False),
            ("a mask of one row", mask, "args", ([1, mask.args[0][1]], math.inf), None),
            ("1 beside the mask", pad, "args", (*pad.args[:2], "constant", 1.0), False),
            ("the maximum", least, "target", contract.max_bf16.default, True),
            ("the mask before the scale", least, "args", least.args[::-1], False))

    for case in range(len(changes(deployed))):
        program = torch.export.load(path)
        name, node, attribute, value, seen = changes(program)[case]
        setattr(node, attribute, value)
        if seen is not None:  # A mask of one row does not run.
            assert (capture._bytes(program.module()(*inputs)) != expected) is seen, name
        with pytest.raises(ValueError, match="changed"):
            capture.lineage(source, program, reports, bindings, design)
            pytest.fail(f"the check passes {name}")


def _power_word(total):
    """The BF16 word of a power of two, from the layout of the format."""
    if total > 127:
        return 0x7f80
    return total + 127 << 7 if total > -127 else 1 << total + 133 if total >= -133 else 0


def test_a_power_of_two_fills_its_tile_on_atlas_as_torch_and_the_export_give_it(tmp_path):
    """Every sum of two live exponents, and an exponent of no value on either side and on both."""
    absent, count = capture.vector_capture.ABSENT, 16
    run = _lane_image(design, tmp_path, "power_of_two", count)
    abi = json.loads((tmp_path / "power_of_two/abi.json").read_text())
    assert [port["layout"] for port in abi["outputs"]] == ["bf16_column_halves"] * count
    seen, owns = set(), [absent, *range(-141, 120)]
    for shared in (absent, -141, -8, 119):
        for at in range(0, len(owns), count - 1):
            part = (owns[at:at + count - 1] * count)[:count - 1]
            tiles = run(*(e.to_bytes(4, "little", signed=True) for e in (*part, shared)))
            for (left, right), tile in zip([*((own, shared) for own in part), (shared, shared)], tiles, strict=True):
                total = sum(e for e in (left, right) if e != absent)
                word = _power_word(total).to_bytes(2, "little")
                cells = [torch.tensor([[e]], dtype=torch.int32) for e in (left, right)]
                assert tile == word * 1024 == capture._bytes(capture.vector_capture.power_of_two(*cells)), (left, right)
                seen.add(total)
    assert seen >= set(range(-282, 239))


@pytest.mark.parametrize("size", [(20, 32), (32, 20), (5, 9)])
def test_a_scale_is_zero_beside_the_product_at_every_power(size):
    inside = (torch.arange(32)[:, None] < size[0]) & (torch.arange(32) < size[1])
    for total in range(-134, 129):
        word = _power_word(total)
        scale = torch.full((32, 32), word - (word >> 15 << 16), dtype=torch.int16).view(torch.bfloat16)
        found = capture._beside(scale, *size).view(torch.int16)
        assert torch.equal(found, torch.where(inside, word, 0).short()), total  # +0, and never -0


class LiveValue(torch.nn.Module):
    def __init__(self, shown=True):
        super().__init__()
        self.shown = shown

    def forward(self, p, v):
        quantize = torch.ops.atlas.quantize_act.default
        (a, sa), (b, sb) = (quantize(x, "dynamic", "head", "ref", None, "uint8") for x in (p, v))
        turned = b.transpose(-1, -2)
        product = torch.ops.atlas.pv_matmul.default(a, sa, turned, sb)
        return (product, turned) if self.shown else product


def _saved_value(tmp_path, queries, keys, depth, shown=True):
    """Rewrite a product of transposed live codes, and return what its lineage needs."""
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    identity = capture._tile_identity(design, "mxu1")
    bindings = {}

    def bind(node):
        bindings[node.name] = dict(site="attention", unit="mxu1", product="pv")
        return capture.HeadProduct(identity)

    rng = torch.Generator().manual_seed(29)
    inputs = tuple(torch.randn(shape, generator=rng).to(torch.bfloat16)
                   for shape in ((1, 2, queries, keys), (1, 2, keys, depth)))
    source = torch.export.export(LiveValue(shown), inputs)
    aten = torch.ops.aten
    offset = -design.software["programming"]["scaled_pack_headroom"]
    rules = [capture.pack_rule({}, offset, image_capacity(design)["row_input_slots"]),
             AuthoredRule(aten.transpose.int, capture._transpose, capture._check_transpose, "atlas.transpose_fp8",
                          capture.FP8),
             AuthoredRule(torch.ops.atlas.pv_matmul.default, None, capture._head_check, "atlas.pv_matmul", bind=bind)]
    model, reports = rewrite(source, AuthoredQuantizer(rules))
    path = tmp_path / "value.pt2"
    torch.export.save(torch.export.export(model, inputs), path)
    return design, inputs, source, path, reports, bindings


@pytest.mark.parametrize("queries,keys,depth", [(32, 64, 96), (20, 40, 24)])
def test_a_code_transpose_turns_each_tile_once_and_swaps_whole_tiles(tmp_path, queries, keys, depth):
    design, inputs, source, path, reports, bindings = _saved_value(tmp_path, queries, keys, depth)
    aten, turn = torch.ops.aten, torch.ops.atlas_contract.transpose_fp8.default
    deployed = torch.export.load(path)
    capture.lineage(source, deployed, reports, bindings, design)
    expected = capture._bytes(LiveValue()(*inputs)[1])
    assert capture._bytes(deployed.module()(*inputs)[1]) == expected
    assert sum(n.target is turn for n in deployed.graph.nodes) == 2 * -(-keys // 32) * -(-depth // 32)
    assert not any(n.target is aten.transpose.int for n in deployed.graph.nodes)

    def skipped(first, second):
        first.replace_all_uses_with(first.args[0])

    def twice(first, second):
        with first.graph.inserting_after(first):
            again = first.graph.call_function(turn, (first,))
        first.replace_all_uses_with(again, delete_user_cb=lambda user: user is not again)

    def swapped(first, second):
        a, b = first.args[0], second.args[0]
        first.update_arg(0, b)
        second.update_arg(0, a)

    for edit in (skipped, twice, swapped):
        program = torch.export.load(path)
        edit(*[n for n in program.graph.nodes if n.target is turn][:2])
        assert capture._bytes(program.module()(*inputs)[1]) != expected
        with pytest.raises(ValueError, match="^transpose: changed"):
            capture.lineage(source, program, reports, bindings, design)
    # A host reader of the transposed value keeps its join, and the product still reads the tiles in place.

    joined = window_panels.panelize(deployed, capture.lineage(source, deployed, reports, bindings, design))
    assert "transpose" not in joined
    product = torch.ops.merlin_contract.tile.default
    assert all({user.target for user in n.users} == {product, aten.cat.default}
               for n in deployed.graph.nodes if n.target is turn)
    assert capture._bytes(deployed.module()(*inputs)[1]) == expected


@pytest.mark.parametrize("queries,keys,depth", [(32, 64, 96), (20, 40, 24)])
def test_a_swapped_tile_is_named_after_its_product_reads_it_in_place(tmp_path, queries, keys, depth):
    """No host step holds the transposed value once the product reads its tiles, so it is put together from them."""
    design, inputs, source, path, reports, bindings = _saved_value(tmp_path, queries, keys, depth, shown=False)
    deployed = torch.export.load(path)
    origins = capture.lineage(source, deployed, reports, bindings, design)
    turn, product = torch.ops.atlas_contract.transpose_fp8.default, torch.ops.merlin_contract.tile.default
    assert any(user.target is not product for n in deployed.graph.nodes if n.target is turn for user in n.users)
    joined = window_panels.panelize(deployed, origins)
    turns = [n for n in deployed.graph.nodes if n.target is turn]
    assert len(turns) == 2 * -(-keys // 32) * -(-depth // 32)
    assert all(user.target is product for tile in turns for user in tile.users)
    assert list(joined) == ["quantize_act", "quantize_act_1", "transpose"]

    def wrong():
        deployed.graph_module.recompile()
        export = goldens.replay(goldens.hardware(), source.module(), {"pv_matmul": ("attention", "mxu1")})
        placed = torch.fx.Interpreter(deployed.module(), garbage_collect_values=False)
        export.garbage_collect_values = False
        with torch.no_grad():
            export.run(*inputs)
            placed.run(*inputs)
        return window_panels.check_sites(export, placed, origins, joined)

    assert wrong() == []
    first, second = turns[0].args[0], turns[1].args[0]
    turns[0].update_arg(0, second)
    turns[1].update_arg(0, first)
    assert wrong() == ["transpose", "pv_matmul"]


def test_tile_transposes_run_on_atlas_and_each_word_is_bound_to_its_source(tmp_path):
    turn = _lane_image(design, tmp_path, "transpose", 3)
    rng = torch.Generator().manual_seed(31)
    # Every code four times in the first tile, and random codes in the other two.
    tiles = [torch.arange(1024).reshape(32, 32).to(torch.uint8),
             *(torch.randint(256, (32, 32), dtype=torch.uint8, generator=rng) for _ in range(2))]
    assert turn(*map(capture._bytes, tiles)) == [capture._bytes(tile.t()) for tile in tiles]

    checked = checked_input(tmp_path / "transpose.mlir", json.loads((tmp_path / "context.json").read_text()))
    products, sources = checked[5], sorted(checked[-1])
    assert products["VTRPOSE_XLU"] == len(sources) == 3
    image = (tmp_path / "transpose/program.bin").read_bytes()
    modes = design.isa["instructions"]
    words = [pc for pc, (word,) in enumerate(struct.iter_unpack("<I", image))
             if isa.decode(modes, word)[0] == "VTRPOSE_XLU"]

    def check(names, code=image):
        check_image(design, code, products, mappings=(), residency=[], sites=dict(zip(words, names)),
                    transposes=sources)

    check(sources)
    for names in ([sources[0], sources[0], sources[2]], [sources[0], "other", sources[2]], sources[:2]):
        with pytest.raises(ValueError, match="VTRPOSE_XLU differs from verified source"):
            check(names)
    code = bytearray(image)
    struct.pack_into("<I", code, 4 * words[1], isa.encode(modes, "DELAY", {"cycles": 1}))
    with pytest.raises(ValueError, match="requires 3 occurrences of VTRPOSE_XLU, emitted 2"):
        check(sources, bytes(code))


def test_capture_places_the_code_transpose_and_keeps_the_head_transpose(tmp_path):
    """Capture's own quantizer binds a PV product over the rewritten transpose, and a refused one stays as exported."""
    class Head(torch.nn.Module):
        def forward(self, p, v):
            quantize = torch.ops.atlas.quantize_act.default
            (a, sa), (b, sb) = (quantize(x, "dynamic", "head", "ref", None, "uint8", f"attention:{role}")
                                for x, role in ((p, "p"), (v, "v")))
            return torch.ops.atlas.pv_matmul.default(a, sa, b.transpose(-1, -2), sb)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Head()

        def forward(self, p, v):
            return self.attention(p, v).transpose(1, 2)

    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    operand = dict(dtype="f8E4M3", finite_max=448, rounding="rne", subnormal_flush=True, saturate=True,
                   signed_zero=False)
    site = dict(kind="attention", status="quantized", operands=dict.fromkeys("pv", {"mode": "dynamic"}))
    policy = dict(operand=operand, scale={"encoding": "e8m0_exponent_int32"}, accumulate={"readout": "bf16"},
                  sites={"attention": site})
    save_file({}, tmp_path / "model.safetensors")
    bundle = SimpleNamespace(metadata={"policy": policy, "fx_policy": policy}, export_dir=tmp_path)
    rng = torch.Generator().manual_seed(37)
    inputs = tuple(torch.randn(shape, generator=rng).to(torch.bfloat16) for shape in ((1, 2, 32, 64), (1, 2, 64, 32)))
    source = torch.export.export(Model(), inputs)
    source._atlas_export_prefix = ""
    bindings = {}
    model, reports = rewrite(source, capture.quantizer(design, source, bundle, bindings))
    assert bindings == {"pv_matmul": dict(site="attention", unit="mxu1", product="pv")}
    status = {row["site"]: (row["rule"], row["status"]) for row in reports}
    assert status["transpose"] == ("atlas.transpose_fp8", "replaced") and "transpose_1" not in status
    targets = [n.target for n in torch.export.export(model, inputs).graph.nodes]
    assert targets.count(torch.ops.atlas_contract.transpose_fp8.default) == 4
    assert targets.count(torch.ops.aten.transpose.int) == 1
    hosts = {row["site"]: row for row in capture._host_operations(source, reports)}
    assert "transpose" not in hosts and hosts["transpose_1"] == {
        "site": "transpose_1", "target": "aten.transpose.int",
        "reason": "requires nonempty CPU E4M3 codes and their last two dimensions"}


def test_a_transpose_of_other_values_stays_on_the_host():
    class Other(torch.nn.Module):
        def forward(self, x):
            codes, _ = torch.ops.atlas.quantize_act.default(x, "dynamic", "head", "ref", None, "uint8")
            return x.transpose(-1, -2), codes.transpose(1, 2), codes.flip(-1).transpose(-1, -2)

    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    graph = torch.export.export(Other(), (torch.randn(1, 2, 32, 32).to(torch.bfloat16),)).graph
    reasons = [capture._check_transpose(n) for n in graph.nodes if n.target is torch.ops.aten.transpose.int]
    assert reasons == ["requires nonempty CPU E4M3 codes and their last two dimensions"] * 2 + [
        "requires the codes of a quantizer"]


def test_lane_launches_must_equal_the_captured_calls():
    class Live(torch.nn.Module):
        def forward(self, x):
            peak = vector_capture.peak_exponent(x, offset=0)
            return vector_capture.pack_scaled(x, peak - 8), peak

    def raw(t):
        return t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    x = torch.randn((32, 32), generator=torch.Generator().manual_seed(3)).bfloat16()
    engine = torch.fx.Interpreter(torch.export.export(Live(), (x,)).module(), garbage_collect_values=False)
    codes, peak = engine.run(x)

    def launches(exponent, x=x):
        scale = exponent - 8
        return [((raw(x),), raw(exponent)), ((raw(x), raw(scale)), raw(vector_capture.pack_scaled(x, scale)))]

    assert lanes_match(launches(peak), engine, raw, {})
    # One exponent too high keeps the codes and their scale consistent, and usually keeps the model output.
    assert not lanes_match(launches(peak + 1), engine, raw, {})
    assert not lanes_match(launches(peak)[1:], engine, raw, {})
    assert not lanes_match(launches(peak) + launches(peak)[:1], engine, raw, {})
    # An exponent that stays fixed is wrong on an input of another magnitude.
    engine.run(x * 4)
    (tile, moved), pack = launches(peak + 2, x * 4)
    assert lanes_match([(tile, moved), pack], engine, raw, {})
    assert not lanes_match([(tile, raw(peak)), pack], engine, raw, {})

    class Chain(torch.nn.Module):
        def forward(self, x, y):
            return vector_capture.peak_exponent(y, vector_capture.peak_exponent(x, offset=0), offset=0)

    y = x * 64
    engine = torch.fx.Interpreter(torch.export.export(Chain(), (x, y)).module(), garbage_collect_values=False)
    both = engine.run(x, y)
    assert int(both) == int(peak) + 6
    # A seed stays on the device, so one launch shows both tiles in order and the result of the last call.
    assert lanes_match([((raw(x), raw(y)), raw(both))], engine, raw, {})
    for wrong in ([((raw(x), raw(y)), raw(peak))], [((raw(y), raw(x)), raw(both))], [((raw(y),), raw(both))],
                  [((raw(x),), raw(peak)), ((raw(y),), raw(both))]):
        assert not lanes_match(wrong, engine, raw, {})

    class Shared(torch.nn.Module):
        def forward(self, x, y, z):
            # Two heads of one key, the first exponent of that chain alone, and another tile that holds the same words.
            peak = partial(vector_capture.peak_exponent, offset=0)
            return *(peak(y, peak(x)) for _ in range(2)), peak(x), peak(z)

    engine = torch.fx.Interpreter(torch.export.export(Shared(), (x, y, x.clone())).module(), garbage_collect_values=False)
    engine.run(x, y, x.clone())
    chain, tile = ((raw(x), raw(y)), raw(both)), ((raw(x),), raw(peak))
    # Lowering keeps one of the equal calls. A stale exponent and a missing launch of any tile are refused.
    assert lanes_match([chain, tile, tile], engine, raw, {})
    for wrong in ([chain, tile], [tile, tile], [chain, chain, tile, tile], [(chain[0], raw(both - 1)), tile, tile],
                  [chain, tile, (tile[0], raw(both))]):
        assert not lanes_match(wrong, engine, raw, {})


@pytest.mark.parametrize("wide,narrow", [(torch.float32, torch.bfloat16), (torch.float64, torch.float32)])
def test_a_cast_that_can_change_a_word_is_not_folded_with_its_inverse(wide, narrow):
    """Widening a BF16 NaN and rounding it again, or rounding FP64 and widening it again, can change the word."""
    source = wide if wide == torch.float64 else narrow
    other = narrow if wide == torch.float64 else wide

    class Casts(torch.nn.Module):
        def forward(self, x):
            there = torch.ops.aten._to_copy.default(x, dtype=other)
            back = torch.ops.aten._to_copy.default(there, dtype=source)
            return torch.ops.aten.neg.default(there), torch.ops.aten.neg.default(back)

    program = torch.export.export(Casts(), (torch.ones(2, 2, dtype=source),))
    calls = [n.name for n in program.graph.nodes if n.op == "call_function"]
    window_panels.panelize(program, {"widen": calls[::2], "round": calls[1::2]})
    assert [n.name for n in program.graph.nodes if n.op == "call_function"] == calls


@pytest.mark.parametrize("model", [lambda x: x, lambda x: x.to(torch.bfloat16).to(torch.float32)], ids=["pair", "model"])
def test_a_cast_pair_after_a_lane_with_one_nan_word_is_folded(model):
    """bias_bf16 and mul_bf16 give every NaN as 0x7fc0, the word of the reference rounding, so no reader needs the pair.
    Casts of the model between the two change nothing else."""
    class Casts(torch.nn.Module):
        def forward(self, x):
            wide = torch.ops.aten._to_copy.default(torch.ops.atlas_contract.mul_bf16.default(x, x), dtype=torch.float32)
            rounded = torch.ops.aten._to_copy.default(model(wide), dtype=torch.bfloat16)
            return torch.ops.aten.neg.default(wide), torch.ops.aten.neg.default(rounded)

    program = torch.export.export(Casts(), (torch.ones(2, 2, dtype=torch.bfloat16),))
    mul, widen, *between, rounded, first, second = (n.name for n in program.graph.nodes if n.op == "call_function")
    window_panels.panelize(program, {
        "first": [mul, widen, first], "second": [rounded, second], **{name: [name] for name in between}})
    # Only the rounding goes. The widening keeps its own FP32 reader.
    calls = {n.name: n for n in program.graph.nodes if n.op == "call_function"}
    assert [*calls] == [mul, widen, *between, first, second] and calls[second].args[0].name == mul


WORDS = np.arange(1 << 16, dtype=np.uint16)


@pytest.fixture(scope="module")
def lanes():
    """Return the lane function of a design row on every BF16 word, as Merlin lowers it, and one word for each result."""
    rows = design.numerics["elementwise"]
    # Without its reduction the peak exponent gives the exponent of each word.
    alone = {key: value for key, value in rows["peak_exponent"].items() if key != "reduction"}
    changed = replace(design, numerics=design.numerics | {"elementwise": rows | {"peak_exponent": alone}})
    source, cell = builtin.TensorType(builtin.bf16, (256, 256)), builtin.TensorType(builtin.i32, (1, 1))

    def run(name, literal=None, exponent=None):
        body = Block(arg_types=[source] if exponent is None else [source, cell])
        ops = emit_function(changed, name, body.args[0], literal if exponent is None else body.args[1])
        body.add_ops([*ops, func.ReturnOp(ops[-1].results[0])])
        entry = func.FuncOp("f", (body.arg_types, ops[-1].result_types), Region(body))
        inputs = [WORDS.reshape(256, 256).view(storage_dtype("bf16"))]
        if exponent is not None:
            inputs.append(np.array([[exponent]], np.int32))
        result = np.asarray(evaluate(builtin.ModuleOp([entry]), inputs)[0]).reshape(-1)
        return result.view(f"u{result.itemsize}") if name != "peak_exponent" else result

    return run


@pytest.fixture(scope="module")
def packed():
    """The byte that the capture packs for every word at every scale code."""
    x = torch.from_numpy(WORDS.view(np.int16).copy()).view(torch.bfloat16)
    return np.stack([vector_capture.pack_fp8(x, code).view(torch.uint8).numpy() for code in range(256)])


def test_the_relu_and_the_exponent_of_the_design_are_those_of_the_capture_on_every_word(lanes):
    x = torch.from_numpy(WORDS.view(np.int16).copy()).view(torch.bfloat16)
    assert np.array_equal(lanes("relu"), vector_capture.relu_bf16(x).view(torch.int16).numpy().view(np.uint16))
    # A tile that repeats one word has the exponent of this word.
    offset = -design.software["programming"]["scaled_pack_headroom"]
    exponents = [int(vector_capture.peak_exponent(word.expand(32, 32), offset=offset)) for word in x]
    assert np.array_equal(lanes("peak_exponent"), exponents)


def test_the_pack_of_the_design_is_that_of_the_capture_on_every_word_and_scale(lanes, packed):
    wrong = [code for code in range(256) if not np.array_equal(lanes("pack_fp8", literal=code), packed[code])]
    assert not wrong


def test_the_live_pack_of_the_design_is_that_of_the_capture_on_every_word_and_exponent(lanes, packed, monkeypatch):
    # The capture clamps the exponent and then packs as a literal does, so its bytes are not computed again.
    monkeypatch.setattr(vector_capture, "_codes", lambda _, code: torch.from_numpy(packed[code]))
    x = torch.empty(0, dtype=torch.bfloat16)
    # A peak exponent lies from -141 to 119, or is the least i32 when no word counts. The rest is beyond both clamps.
    exponents = [-1 << 31, *range(-142, 141), (1 << 31) - 1]
    wrong = [exponent for exponent in exponents if not np.array_equal(
        lanes("pack_scaled", exponent=exponent),
        vector_capture.pack_scaled(x, torch.tensor([[exponent]], dtype=torch.int32)).numpy())]
    assert not wrong
