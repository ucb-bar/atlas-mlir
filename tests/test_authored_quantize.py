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
from atlas_mlir_native import device_image
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.authored_quantize import QuantizerImage, compile_image
from atlas_mlir_native.limits import functional_instruction_limit
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.reference_eval import device
from atlas_mlir_native.source_ops import QuantizeActOp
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
    data = np.zeros((groups, plan.padded), dtype="<u4" if plan.dtype == "f32" else "<u2")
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


def test_large_static_quantizer_has_one_proved_launch(target, tmp_path):
    plan = QuantizerImage(12 * 1024 * 1024, -8, target[1].input_base)
    assert plan.batches() == (plan,)
    out = tmp_path / "image"
    _, (_, (_, exponent)) = compile_image(plan, *target, out)
    proof = json.loads((out / "instruction_bound.json").read_text())
    assert proof["admitted"] and proof["instruction_bound"] <= 512 + 64 * plan.tiles
    assert exponent["bytes"] == 32 and plan.groups == 1


@pytest.mark.parametrize("kind,elements,reject_at", [("bf16", 12 * 1024 * 1024, 1), ("f32", 32768, 2)])
def test_authored_quantizer_keeps_host_route_when_image_bound_fails(target, monkeypatch, kind, elements, reject_at):
    from xdsl.dialects.builtin import StringAttr, TensorType, bf16, f32, i8, i32
    from xdsl.ir import Block

    from atlas_mlir_native.authored_application import _quantize_phase

    shape = (elements,)
    source, = Block(arg_types=[TensorType(bf16 if kind == "bf16" else f32, shape)]).args
    attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in
             dict(mode="static", reduce="tensor", rule="ref", static_exp=-8, code_dtype="uint8").items()}
    op = QuantizeActOp.build(operands=[source], result_types=[TensorType(i8, shape), TensorType(i32, ())],
                             attributes=attrs)
    design, _, binaries = target
    adapter = AuthoredSource.__new__(AuthoredSource)
    adapter.gathers = {}
    adapter.image_selection = ImageSelection(design, binaries)
    assert adapter.target(op, op.name) == "device"
    failed = []
    prove = device_image.prove_instruction_budget

    def reject(*args, **kwargs):
        failed.append(args)
        if len(failed) == reject_at:
            raise ValueError("injected instruction budget rejection")
        return prove(*args, **kwargs)

    monkeypatch.setattr(device_image, "prove_instruction_budget", reject)
    adapter.image_selection = ImageSelection(design, binaries)
    assert adapter.target(op, op.name) == "host"
    assert len(failed) == reject_at

    # An internal proof failure must propagate without retries or host fallback.
    def broken_proof(*args, **kwargs):
        failed.append(args)
        raise RuntimeError("analyzer failed")

    monkeypatch.setattr(device_image, "prove_instruction_budget", broken_proof)
    adapter.image_selection = ImageSelection(design, binaries)
    with pytest.raises(RuntimeError, match="analyzer failed"):
        adapter.target(op, op.name)
    assert len(failed) == reject_at + 1
    phase = _quantize_phase("test_pack", op, list(op.results))
    assert "outputs[0]" in phase and "outputs[1]" in phase


def test_fp32_static_pack_rounds_before_packing(target, quantize, tmp_path):
    # Include signed zeros, denormals, ties, both infinities, NaNs that
    # would round to infinity, and NaNs that would wrap under integer RNE.
    edges = [0, 0x80000000, 1, 0x807fffff, 0x3f888000, 0x3f888001,
             0x3f978000, 0x3f988000, 0x7f7f7fff, 0x7f7f8000,
             0x7f800000, 0xff800000, 0x7f800001, 0xffffffff]
    words = np.resize(np.asarray(edges, dtype="<u4"), (1, 521))
    plan = QuantizerImage(words.size, -8, target[1].input_base, dtype="f32")
    image, ports = compile_image(plan, *target, tmp_path / "image")
    baseline = None
    for flip in (False, True):
        if flip:
            words.view(np.uint8)[0, 5 * 4 + 3] ^= 0x80
        codes, exponents, run = replay(plan, image, ports, words, tmp_path)
        ref_codes, ref_exponent = quantize(torch.from_numpy(words).view(torch.float32),
                                          "static", "tensor", "ref", -8, "uint8")
        np.testing.assert_array_equal(codes, ref_codes.numpy())
        np.testing.assert_array_equal(exponents, [ref_exponent.item()])
        assert sum(event["bytes"] for event in run.dma if event["op"] == "load") == plan.traffic()["load_bytes"]
        if flip:
            assert np.flatnonzero(codes != baseline).tolist() == [5]
        baseline = codes.copy()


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


def test_split_head_proof_requires_both_images(target, monkeypatch):
    from xdsl.dialects.builtin import StringAttr, TensorType, bf16, i8, i32
    from xdsl.ir import Block

    from atlas_mlir_native.authored_application import _quantize_phase

    design, geometry, binaries = target
    plan = QuantizerImage(12 * 65536, None, geometry.input_base, 12, "last2")
    assert not plan.batches()
    partial, pack = plan.split()
    assert partial.elements == 32768 and pack.elements == plan.elements

    shape = (12, 1024, 64)
    source, = Block(arg_types=[TensorType(bf16, shape)]).args
    attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in
             dict(mode="dynamic", reduce="head", rule="ref", static_exp=None, code_dtype="uint8").items()}
    op = QuantizeActOp.build(operands=[source],
                             result_types=[TensorType(i8, shape), TensorType(i32, (12, 1, 1))],
                             attributes=attrs)
    adapter = AuthoredSource.__new__(AuthoredSource)
    adapter.gathers = {}
    adapter.image_selection = ImageSelection(design, binaries)
    assert adapter.target(op, op.name) == "device"

    proof_ports = []
    prove = device_image.prove_instruction_budget

    def reject_pack(directory, binaries):
        proof_ports.append(json.loads((directory / "quantizer.json").read_text())["outputs"])
        if len(proof_ports[-1]) == 2:
            raise ValueError("injected instruction budget rejection")
        return prove(directory, binaries)

    monkeypatch.setattr(device_image, "prove_instruction_budget", reject_pack)
    adapter.image_selection = ImageSelection(design, binaries)
    assert adapter.target(op, op.name) == "host"
    assert proof_ports == [list(partial.ports()[1]), list(pack.ports()[1])]
    phase = _quantize_phase("test_pack", op, list(op.results))
    assert "outputs[0]" in phase and "outputs[1]" in phase


def test_repeated_head_staging_reads_the_original_words(tmp_path):
    import shutil
    import subprocess

    from atlas_mlir_native.authored_quantize import _write_input, view_run

    cc = shutil.which("cc")
    assert cc, "a C compiler is required"
    index_shape, strides = (2, 3, 32), (32, 0, 1)
    assert view_run(index_shape, strides) == 32
    code = _write_input("32u", 96, "96u", (index_shape, strides), "  ")
    path = tmp_path / "stage.c"
    path.write_text("""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static uint16_t input[64], output[112];
typedef struct { struct { void *context; int (*write)(void *, size_t, const uint8_t *, size_t); } io; } context;
static int write(void *opaque, size_t address, const uint8_t *value, size_t bytes) {
  (void)opaque;
  if (address < 32 || address + bytes > sizeof output) return -1;
  memcpy((uint8_t *)output + address, value, bytes);
  return 0;
}
static int stage(context *ctx, const uint16_t *source) {
""" + code + """
  return 0;
}
int main(void) {
  context ctx = {{0, write}};
  for (size_t i = 0; i < 64; ++i) input[i] = (uint16_t)i;
  if (stage(&ctx, input)) return 1;
  ((uint8_t *)input)[66] ^= 128;
  if (stage(&ctx, input)) return 1;
  for (size_t i = 0; i < 16; ++i) if (output[i]) return 1;
  for (size_t i = 0; i < 96; ++i) if (output[16 + i] != input[32 + i % 32]) return 1;
  return 0;
}
""")
    binary = tmp_path / "stage"
    subprocess.run([cc, "-std=c11", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", path, "-o", binary],
                   check=True)
    subprocess.run([binary], check=True)


def test_strided_staging_feeds_pack(target, quantize, tmp_path):
    import shutil
    import subprocess

    from exporter import atlas_fx_ops

    from atlas_mlir_native.authored_quantize import _dynamic_source

    cc = shutil.which("cc")
    assert cc, "a C compiler is required"
    shape, strides, offset = (3, 2, 32), (192, 48, 1), 16
    plan = QuantizerImage(192, None, target[1].input_base, 3, "last2")
    image, ports = compile_image(plan, *target, tmp_path / "image")
    staged_port = ports[0][0]
    path = tmp_path / "stage.c"
    path.write_text(f"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {{
  void *host;
  struct {{
    int (*write)(void *, uintptr_t, const uint8_t *, size_t);
    int (*read)(void *, uintptr_t, uint8_t *, size_t);
    void *context;
  }} io;
  size_t polls;
}} atlas_authored_context;
static const uint32_t tile_image_0[1];
static const uint32_t tile_buffers_0[1];
static uint8_t staged[{staged_port['bytes']}];
static int write(void *opaque, uintptr_t address, const uint8_t *value, size_t bytes) {{
  (void)opaque;
  if (address < {staged_port['address']}u) return -1;
  if (address >= {staged_port['address'] + staged_port['bytes']}u) return 0;
  if (address + bytes > {staged_port['address'] + staged_port['bytes']}u) return -1;
  memcpy(staged + (address - {staged_port['address']}u), value, bytes);
  return 0;
}}
static int atlas_host_ensure_loaded(void *host, const uint32_t *image, size_t words) {{
  (void)host, (void)image, (void)words;
  return 0;
}}
static int atlas_host_start(void *host, const uint32_t *buffers, size_t count) {{
  (void)host, (void)buffers, (void)count;
  return fwrite(staged, 1, sizeof staged, stdout) == sizeof staged ? 7 : 1;
}}
static int atlas_host_wait(void *host, size_t polls) {{
  (void)host, (void)polls;
  return 0;
}}
{_dynamic_source(plan, 0, "stage", (0, 1), (shape, strides), 0)}
int main(void) {{
  static uint16_t input[576];
  static uint8_t codes[192];
  static int32_t exponents[3];
  atlas_authored_context ctx = {{0, {{write, 0, 0}}, 0}};
  if (fread(input, 1, sizeof input, stdin) != sizeof input) return 1;
  return stage(&ctx, (const void *[]){{input + {offset}}}, (void *[]){{codes, exponents}}) == 7 ? 0 : 1;
}}
""")
    binary = tmp_path / "stage"
    subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", path, "-o", binary], check=True)

    rng = np.random.default_rng(0)
    source = (rng.integers(0x3C00, 0x3F80, 576) | rng.integers(0, 2, 576) << 15).astype("<u2")
    view = np.lib.stride_tricks.as_strided(source[offset:], shape, [2 * stride for stride in strides])
    baseline = None
    for case in ("original", "outside", "inside"):
        words = source.copy()
        if case == "outside":
            words.view(np.uint8)[2 * offset - 1] ^= 0x80
        elif case == "inside":
            words.view(np.uint8)[2 * (offset + 48)] ^= 0x10
        staged = np.frombuffer(subprocess.run([binary], input=words.tobytes(), stdout=subprocess.PIPE,
                                              check=True).stdout, "<u2").reshape(3, plan.padded)
        expected = np.lib.stride_tricks.as_strided(words[offset:], shape, view.strides).reshape(3, 64)
        np.testing.assert_array_equal(staged[:, :64], expected)
        assert not staged[:, 64:].any()
        codes, exponents, _ = replay(plan, image, ports, staged, tmp_path)
        bf16 = torch.from_numpy(staged[:, :64].reshape(shape).copy()).view(torch.bfloat16)
        ref_exponents = atlas_fx_ops.scale_exp(bf16, (-2, -1), "ref")
        ref_codes = atlas_fx_ops.rn.e4m3_vpack(bf16, ref_exponents)
        np.testing.assert_array_equal(codes[:, :64], ref_codes.numpy().reshape(3, 64))
        np.testing.assert_array_equal(exponents, ref_exponents.numpy().reshape(-1))
        if case == "original":
            baseline = codes.copy()
        else:
            assert np.flatnonzero(codes != baseline).tolist() == ([] if case == "outside" else [32])


def test_quantizer_relocation_checks_full_dma_frame(target):
    from dataclasses import replace

    design, geometry, binaries = target
    ddr = ImageSelection(design, binaries)
    onchip = ImageSelection(design, binaries, onchip=True)
    original = QuantizerImage(2048, -8, geometry.input_base)
    moved = replace(original, base=onchip.memory.base)
    image = bytes(4)
    ddr._check_frame(image, original.ports())
    onchip._check_frame(image, moved.ports())
    delta = moved.base - original.base
    for before, after in zip(original.ports(), moved.ports(), strict=True):
        assert list(after) == [dict(port, address=port["address"] + delta) for port in before]
    for base in (True, 0, -32, moved.base + 1, moved.base - 32, 0xffffffe0, 1 << 32):
        with pytest.raises(ValueError, match="DMA span"):
            onchip._check_frame(image, replace(moved, base=base).ports())
    inputs, (codes, exponents) = moved.ports()
    last = dict(exponents, address=onchip.memory.end - 32)
    onchip._check_frame(image, (inputs, (codes, last)))
    with pytest.raises(ValueError, match="DMA span"):
        onchip._check_frame(image, (inputs, (codes, dict(last, bytes=64))))


@pytest.mark.parametrize("name", ["static", "ref_head"])
def test_emitted_quantizer_matches_frozen_vectors(target, tmp_path, name):
    case = json.loads((Path(__file__).parents[1] / "test/examples/vector_quantize_oracle.json").read_text())[name]
    directed = [0, 0x8000, 1, 127, 128, 0x3f88, 0x3f98, 0x3ff8, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0xffff]
    words = np.resize(np.array(directed, "<u2"), (1, case["count"]))
    plan = QuantizerImage(words.size, -127 if name == "static" else None, target[1].input_base)
    image, ports = compile_image(plan, *target, tmp_path / "image")
    codes, exponents, run = replay(plan, image, ports, words, tmp_path)
    assert codes.tobytes().hex() == case["codes"]
    assert exponents.tobytes().hex() == case["exponents"]
    assert sum(event["bytes"] for event in run.dma if event["op"] == "load") == plan.traffic()["load_bytes"]


@pytest.mark.parametrize("exceptional", [False, True])
def test_dynamic_groups_preserve_peak_exponent_and_padding(target, quantize, tmp_path, exceptional):
    words = np.full((4, 2048), 0x3f80, "<u2")
    if exceptional:
        words[:, ::2] = 0x7f80
    words[0, 1], words[1, -1], words[2, 1023] = 0xc200, 0x4400, 0x4080
    plan = QuantizerImage(words.size, None, target[1].input_base, 4, "last2")
    image, ports = compile_image(plan, *target, tmp_path / "image")
    codes, exponents, run = replay(plan, image, ports, words, tmp_path)
    assert exponents.tolist() == [-3, 1, -6, -8]
    expected, scales = quantize(torch.from_numpy(words[:, :, None]).view(torch.bfloat16),
                                "dynamic", "head", "ref", None, "uint8")
    np.testing.assert_array_equal(codes, expected.numpy()[:, :, 0])
    np.testing.assert_array_equal(exponents[:, None, None], scales.numpy())
    assert run.dram[1][4 * plan.groups:] == bytes(32 - 4 * plan.groups)
    reads = [event for event in run.dma if event["op"] == "load"]
    # A nonfinite peak still triggers a third pass over the whole multi-tile group.
    passes = 3 if exceptional else 2
    assert sum(e["bytes"] for e in reads) == passes * words.nbytes + 128
    for index in range(plan.groups):
        start = plan.base + index * words.strides[0]
        assert sum(e["bytes"] for e in reads if start <= e["addr"] < start + words.strides[0]) == passes * words.strides[0]
