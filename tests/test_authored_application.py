"""Check the physical ports for a two-panel contraction."""

from dataclasses import asdict
from pathlib import Path

import pytest
from xdsl.dialects import arith, builtin, math

from atlas_mlir_native.authored_application import _native_object_flags, _tile_ports
from atlas_mlir_native.tile_abi import TileABI


def test_vpu_match_checks_ordered_affine_maps():
    from m2m.ir.decompositions import _broadcast_map, _elementwise
    from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType
    from xdsl.ir import Block
    from xdsl.ir.affine import AffineMap

    from atlas_mlir_native.mixed_authored import vpu_match

    shape = (2, 3, 4, 5)
    source_type = TensorType(builtin.bf16, shape)

    def binary(side_shape, maps):
        args = Block(arg_types=[TensorType(builtin.bf16, side_shape), source_type]).args

        def compute(values, _):
            mul = arith.MulfOp(*values)
            return [mul], mul.result

        (_, op), _ = _elementwise(list(args), source_type, compute, input_maps=maps)
        op.attributes["prov.original_sites"] = ArrayAttr([StringAttr("mul")])
        op.attributes["prov.aten"] = StringAttr("aten.mul.Tensor")
        return op

    identity = AffineMap.identity(4)
    head_shape = (2, 1, 4, 5)
    head = _broadcast_map(head_shape, shape)
    assert vpu_match(binary(head_shape, [head, identity]))[0].name == "mul"
    assert vpu_match(binary(head_shape, [identity, head])) is None
    other_shape = (2, 3, 1, 5)
    assert vpu_match(binary(other_shape, [_broadcast_map(other_shape, shape), identity])) is None


@pytest.mark.parametrize(("name", "compute_op"), [("add", arith.AddfOp), ("mul", arith.MulfOp)])
@pytest.mark.parametrize("position", [0, 1])
def test_vpu_literal_requires_authenticated_single_use_constant_and_splat(name, compute_op, position):
    from m2m.ir.decompositions import _elementwise, _splat_scalar
    from xdsl.ir import Block

    from atlas_mlir_native.mixed_authored import vpu_match

    kind = builtin.TensorType(builtin.bf16, (3, 4))
    lhs, = Block(arg_types=[kind]).args
    (constant, splat), rhs = _splat_scalar(1.5, kind)

    def compute(values, _):
        instruction = compute_op(*values)
        return [instruction], instruction.result

    operands = [rhs, lhs] if position == 0 else [lhs, rhs]
    (_, op), _ = _elementwise(operands, kind, compute)
    for member in (constant, splat, op):
        member.attributes["prov.original_sites"] = builtin.ArrayAttr([builtin.StringAttr(name)])
        member.attributes["prov.aten"] = builtin.StringAttr(f"aten.{name}.Tensor")
    literal = {"operand": position, "dtype": "bf16", "bits": 0x3fc0}
    assert vpu_match(op, literal)[0].name == name
    assert vpu_match(op) is None
    assert vpu_match(op, {**literal, "bits": 0x3f80}) is None
    assert vpu_match(op, {**literal, "dtype": "f32"}) is None
    assert vpu_match(op, {**literal, "operand": 1 - position}) is None

    another_splat = splat.clone()
    assert vpu_match(op, literal) is None
    another_splat.erase()
    _elementwise(operands, kind, compute)
    assert vpu_match(op, literal) is None


def test_native_fma_requires_host_support(monkeypatch):
    triple = "x86_64-linux-gnu"
    arg = arith.ConstantOp(builtin.FloatAttr(1.0, builtin.f32))
    fma = math.FmaOp(arg, arg, arg)
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma\nflags : avx")
    assert _native_object_flags(triple, [arg]) == ("-relocation-model=pic",)
    with pytest.raises(ValueError, match="requires verified x86-64 AVX and FMA support"):
        _native_object_flags(triple, [fma])
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma")
    assert _native_object_flags(triple, [fma]) == ("-relocation-model=pic", "-mattr=+fma")


def test_reindexed_k64_operand_swap_is_refused():
    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    inputs = [dict(index=i, address=geometry.input_base + 1024 * i, dtype="fp8_e4m3fn",
                   layout="row_major", bytes=1024) for i in range(4)]
    output = dict(index=0, address=geometry.input_base + 4096, dtype="bf16",
                  layout="bf16_column_halves", bytes=2048)
    residency = dict(address=0x200bf000, bytes=4096, reads=1, loads=[])
    abi = dict(schema="atlas.oot.tile-abi.v1", entry="forward", geometry=asdict(geometry),
               inputs=inputs, outputs=[output], resident_vmem=residency)
    assert _tile_ports(abi, geometry, 2, False, "scale") == ((inputs, output), residency)
    with pytest.raises(ValueError, match="resident side ABI"):
        _tile_ports(dict(abi, resident_vmem=dict(residency, address=0x90000000)), geometry, 2, False, "scale")
    inputs[2]["address"], inputs[3]["address"] = inputs[3]["address"], inputs[2]["address"]
    with pytest.raises(ValueError, match="ordered operand"):
        _tile_ports(abi, geometry, 2, False, "scale")



def test_weight_parameters_require_compatible_consumers(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application

    weight = object()
    linear = SimpleNamespace(rhs_codes=weight)
    adapter = SimpleNamespace(constants={"w": None}, slots={"w": weight}, returns=(),
                              nodes={"linear": linear}, intrinsics={"linear": ("atlas.qlinear",)})
    graph = SimpleNamespace(steps=[SimpleNamespace(target="device", inputs=("x", "sx", "w", "sw"))] * 2,
                            storage=lambda slot: slot)
    regions = [{"operations": ["linear"]}] * 2
    mixed = SimpleNamespace(adapter=adapter, graph=graph, manifest={"regions": regions})
    admitted = []
    monkeypatch.setattr(authored_application, "_linear_phase", lambda tiles, adapter, operation, entry:
                        admitted.append(operation))
    assert authored_application._packed_parameters(mixed, None) == {"w"}
    assert admitted == [linear, linear]
    graph.steps[1] = SimpleNamespace(target="host", inputs=("w",))
    assert not authored_application._packed_parameters(mixed, None)
    graph.steps.pop()
    regions.pop()
    adapter.returns = ("w",)
    assert not authored_application._packed_parameters(mixed, None)


def test_weight_view_reader_keeps_the_binding_dense(monkeypatch):
    from types import SimpleNamespace

    from merlin.runtime.graph import assemble_regions, link_regions

    from atlas_mlir_native import authored_application

    weight = object()
    linear = SimpleNamespace(rhs_codes=weight)
    adapter = SimpleNamespace(constants={"w": None, "sw": None}, slots={"w": weight, "sw": object()}, returns=(),
                              nodes={"linear": linear, "qk": SimpleNamespace()},
                              intrinsics={"linear": ("atlas.qlinear",), "qk": ("atlas.qk_matmul",)})
    commands = [dict(key="linear", target="device", reads=["x", "sx", "w", "sw"], writes=["y"], intrinsic=True),
                dict(key="qk", target="device", reads=["q", "sq", "k", "sw"], writes=["s"], intrinsic=True)]
    inputs = ["x", "sx", "q", "sq", "w", "sw"]
    aliases = {"k": {"base": "w", "offset": 1024, "strides": [64, 1]}}
    regions = assemble_regions(commands, ["y", "s"], inputs=inputs, aliases=aliases)
    graph = link_regions(regions, ["y", "s"], lambda _: None, inputs=inputs, aliases=aliases)
    mixed = SimpleNamespace(adapter=adapter, graph=graph, manifest={"regions": regions})
    monkeypatch.setattr(authored_application, "_linear_phase", lambda *args: None)
    assert not authored_application._packed_parameters(mixed, None)
    mixed.graph = link_regions(regions[:1], ["y"], lambda _: None, inputs=inputs)
    mixed.manifest = {"regions": regions[:1]}
    assert authored_application._packed_parameters(mixed, None) == {"w"}


def test_packed_parameter_overflow_keeps_dense_publication(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application

    selection = SimpleNamespace(publication=lambda *args, **kwargs: SimpleNamespace(packed_weights=set()))
    mixed = SimpleNamespace(adapter=SimpleNamespace(image_selection=selection))
    attempts = []

    def publish(mixed, out, *, clock, runtime, tiles, host_root=None):
        attempts.append((tiles.packed_weights, host_root))
        if tiles.packed_weights:
            raise authored_application.DeviceWindowOverflow("packed weights exceed the window")

    monkeypatch.setattr(authored_application, "_packed_parameters", lambda *args: {"weight"})
    monkeypatch.setattr(authored_application, "_publish_application", publish)
    authored_application.publish_application(mixed, None, tmp_path / "application", clock=1,
                                             binaries=None, runtime=None)
    assert attempts[0] == ({"weight"}, None)
    assert attempts[1][0] == set() and attempts[1][1] is not None

def test_emitted_readout_edges_and_seed(tmp_path):
    import ctypes
    from hashlib import sha256
    import json
    import os
    import subprocess

    import numpy as np
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir.exactness.sources import bind
    from atlas_mlir_native.authored_application import _tile_source
    from atlas_mlir_native.authored_readout import check_exponents, check_result
    from atlas_mlir_native.model_executor import _compile
    from tools.check_delay_floors import check_image

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    root = data_root()
    bind(root / "python/atlas_mlir/exactness", root)
    from penguin_runtime import PenguinFunctionalRuntime

    geometry = TileABI.selected(design, bin_dir())

    def compile_tile(name, panels, seeded, readout):
        folder = tmp_path / name
        _compile(design, geometry, panels, seeded, folder, readout=readout,
                 load_sides={"partial": 0, "scale": 1, "bias": 3}[readout])
        image = (folder / "compiled/program.bin").read_bytes()
        abi = json.loads((folder / "compiled/abi.json").read_text())
        assert not check_image(design, image)
        return image, abi

    def words(value):
        return np.full((2, 32, 16), value, dtype="<u2").view(np.uint8)

    def invoke(compiled, panels, sides=()):
        image, abi = compiled
        output, = abi["outputs"]
        packed = [np.full(32, side, dtype="<u2").view(np.uint8) for side in sides]
        plan = dict(input_addresses=[p["address"] for p in abi["inputs"]],
                    input_payload_bytes=[p["bytes"] for p in abi["inputs"]],
                    output_addresses=[output["address"]], output_bytes=output["bytes"],
                    resident_vmem=abi["resident_vmem"])
        runtime = PenguinFunctionalRuntime(root, None, [image], tmp_path / "edge-execution",
                                           memory_base=geometry.input_base, trace_payloads=False,
                                           image_plans={sha256(image).hexdigest(): plan})
        for port, data in zip(abi["inputs"], [*panels, *packed], strict=True):
            start = port["address"] - geometry.input_base
            raw = np.ascontiguousarray(data, np.uint8).tobytes()
            assert len(raw) == port["bytes"]
            runtime.memory[start:start + len(raw)] = raw
        for index in range(0, len(image), 4):
            runtime.write(None, 0x20000 + index, int.from_bytes(image[index:index + 4], "little"))
        runtime.write(None, 0x40018, 1)
        launch, = runtime.finish()["launches"]
        if sides:
            assert launch["instructions"] > len(image) // 4
        for port, data in zip(abi["inputs"], [*panels, *packed], strict=True):
            start = port["address"] - geometry.input_base
            assert runtime.memory[start:start + port["bytes"]] == np.ascontiguousarray(data, np.uint8).tobytes()
        start = output["address"] - geometry.input_base
        return np.frombuffer(runtime.memory, dtype=np.uint8, count=output["bytes"], offset=start)

    helper = tmp_path / "guard.c"
    helper.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                      + _tile_source(geometry, [], [], [], [], [])
                      + '''int scale(int64_t e) {
  return atlas_scale_admitted(e) ? atlas_scale_word(e) : -3;
}
int admit(uint16_t result, uint16_t bias) { return atlas_readout_admitted(result, bias); }
''')
    library = helper.with_suffix(".so")
    subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", helper, "-o", library], check=True)
    guards = ctypes.CDLL(str(library))
    guards.scale.argtypes = [ctypes.c_int64]
    guards.admit.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
    for e in (-4294967296, -134, 128, 4294967294):
        assert guards.scale(e) == -3
        with pytest.raises(ValueError, match="exponent sums"):
            check_exponents(np.array(e, dtype=np.int64))

    activation = np.zeros((32, 32), dtype=np.uint8)
    weight = activation.copy()
    activation[:, 0] = 0x38
    weight[:, 0] = 0x38
    scale = compile_tile("scale", 1, False, "scale")
    bias = compile_tile("bias", 1, False, "bias")
    for e, expected in ((-133, 0x0001), (-127, 0x0040), (-126, 0x0080), (127, 0x7f00)):
        check_exponents(np.array(e, dtype=np.int64))
        actual = invoke(scale, (activation, weight), (guards.scale(e),))
        np.testing.assert_array_equal(actual, words(expected).ravel())
        assert guards.admit(expected, 0)

    tie = invoke(bias, (activation, weight), (guards.scale(119), 0x7f7f))
    np.testing.assert_array_equal(tie, words(0x7f7f).ravel())
    assert not guards.admit(0x7f7f, 0x7f7f)
    with pytest.raises(ValueError, match="host-compatible"):
        check_result(tie.view("<u2"), 0x7f7f)
    check_result(tie.view("<u2"), 0)

    weight[:, 0] = 0xb8
    factor = guards.scale(-133)
    np.testing.assert_array_equal(invoke(scale, (activation, weight), (factor,)), words(0x8001).ravel())
    weight[:, 0] = 0x88
    np.testing.assert_array_equal(invoke(scale, (activation, weight), (factor,)), words(0x8000).ravel())
    np.testing.assert_array_equal(invoke(bias, (activation, weight), (factor, 0x8000)), words(0x8000).ravel())
    np.testing.assert_array_equal(invoke(bias, (activation, weight), (factor, 0)), words(0).ravel())

    weight[:, 0] = 0x38
    zeros = np.zeros_like(activation)
    partial = compile_tile("partial", 2, False, "partial")
    seed = invoke(partial, (activation, weight, zeros, zeros))
    np.testing.assert_array_equal(seed, words(0x3f80).ravel())
    terminal = compile_tile("terminal", 1, True, "bias")
    seeded = invoke(terminal, (activation, weight, seed), (guards.scale(-1), 0x3bc0))
    np.testing.assert_array_equal(seeded, words(0x3f80).ravel())


def test_authored_linear_refuses_out_of_range_exponents_and_nonfinite_bias():
    import json
    from types import SimpleNamespace

    import numpy as np
    from xdsl.dialects.builtin import BFloat16Type, StringAttr, TensorType, i8, i32
    from xdsl.ir import Block

    from atlas_mlir_native.authored_application import _linear_contract
    from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp

    def literals(**values):
        return {"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}

    bf16 = BFloat16Type()
    x, w, we, bias = Block(arg_types=[TensorType(bf16, (2, 32)), TensorType(i8, (3, 32)),
                                      TensorType(i32, (3, 1)), TensorType(bf16, (3,))]).args
    pack = QuantizeActOp.build(operands=[x], result_types=[TensorType(i8, (2, 32)), TensorType(i32, ())],
                               attributes=literals(mode="static", reduce="tensor", rule="ref",
                                                   code_dtype="uint8", static_exp=-6))
    linear = QLinearOp.build(operands=[*pack.results, w, we, bias], result_types=[TensorType(bf16, (2, 3))],
                             attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
    exponent = np.array([[-127], [127], [133]], dtype=np.int32)
    bias_words = np.zeros(3, dtype=np.uint16)
    adapter = SimpleNamespace(slots={"w": w, "we": we, "bias": bias},
                              constants={"w": np.zeros((3, 32), np.uint8), "we": exponent, "bias": bias_words})
    assert _linear_contract(adapter, pack, linear) == (2, 3, 32, None)
    for channel, bad in ((0, -128), (2, 134)):
        original = exponent[channel, 0]
        exponent[channel, 0] = bad
        with pytest.raises(ValueError, match="exponent sums"):
            _linear_contract(adapter, pack, linear)
        exponent[channel, 0] = original
    for word in (0x7f80, 0xff80, 0x7fc0):
        bias_words[1] = word
        with pytest.raises(ValueError, match="finite BF16 bias"):
            _linear_contract(adapter, pack, linear)


@pytest.mark.parametrize("tail", [(2,), ()], ids=["next-call", "next-invocation"])
def test_packed_sides_load_once_per_channel_slice_across_split_k(tmp_path, tail):
    import ctypes as ct
    from hashlib import sha256
    import os
    import subprocess
    from types import SimpleNamespace

    import numpy as np
    from merlin.contracts import load_design

    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_application import _linear, _tile_source, _tiles
    from atlas_mlir_native.authored_images import ImageSelection
    from tools.check_delay_floors import check_image
    from tools.run_model_images import EXACT, bind

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    root = data_root()
    bind(EXACT, root)
    from penguin_runtime import PenguinFunctionalRuntime

    selection = ImageSelection(design, bin_dir())
    geometry = selection.geometry
    m, n, k = 33, 33, 2049
    tiles = selection.candidates
    selected = _tiles(tiles, k, bias=True, first_masks=(3, 0))
    _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
    plans = {}
    for raw, (inputs, output), sides in zip(images, ports, residency, strict=True):
        assert not check_image(design, raw)
        plans[sha256(raw).hexdigest()] = dict(input_addresses=[p["address"] for p in inputs],
            input_payload_bytes=[p["bytes"] for p in inputs], output_addresses=[output["address"]],
            output_bytes=output["bytes"], resident_vmem=sides)

    source = tmp_path / "phase.c"
    source.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                      + _tile_source(geometry, images, ports, vpu, residency, tiles)
                      + _linear(geometry, (m, n, k, None), SimpleNamespace(bias=True),
                                selected, True, "phase")
                      + '''
int run(atlas_host_read32 read32, atlas_host_write32 write32, atlas_tile_write write,
        atlas_tile_read read, const void *const *inputs, void *const *outputs) {
  atlas_host host;
  atlas_host_map map = {0x20000, 0x40000, 0x20000};
  atlas_host_mmio mmio = {read32, write32, 0};
  atlas_host_memory memory = {1, 0, 0};
  atlas_authored_context ctx = {.host = &host, .io = {write, read, 0}, .polls = 16};
  int status = atlas_host_init(&host, map, mmio, memory);
  return status ? status : phase(&ctx, inputs, outputs);
}
''')
    library = source.with_suffix(".so")
    subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", source,
                    root / "runtime/atlas_host.c", "-o", library], check=True)
    runner = ct.CDLL(str(library)).run
    deployment = dict(provider={}, calls=[dict(launches_per_invocation=count) for count in (8, 0, 8, *tail)])
    runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / "execution", image_plans=plans,
                                       memory_base=geometry.input_base, trace_payloads=False, deployment=deployment)
    runner.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    lhs, rhs = np.zeros((m, k), dtype=np.uint8), np.zeros((n, k), dtype=np.uint8)
    lhs[:, [0, k - 1]] = rhs[:, [0, k - 1]] = 0x38
    activation_exp = np.array(0, dtype=np.int32)
    result = np.zeros((m, n), dtype="<u2")
    for invocation in range(2):
        exponent = (np.arange(n, dtype=np.int32) % 5 - 2 + invocation).reshape(n, 1)
        bias = np.full(n, 0x3f00 if invocation == 0 else 0x3f80, dtype="<u2")
        args = (ct.c_void_p * 5)(*(x.ctypes.data for x in (lhs, activation_exp, rhs, exponent, bias)))
        outputs = (ct.c_void_p * 1)(result.ctypes.data)
        start = len(runtime.launches)
        if invocation == 0:
            for word in (0x7f80, 0xff80, 0x7fc0):
                bias[0] = word
                assert runner(*runtime.callbacks, args, outputs) == -3
                assert runtime.starts == 0
            bias[0] = 0x3f00
        assert runner(*runtime.callbacks, args, outputs) == 0, runtime.errors
        expected = np.ldexp(np.full(n, 2, np.float32), exponent.ravel()) + (0.5 if invocation == 0 else 1)
        np.testing.assert_array_equal(result, np.broadcast_to((expected.view("<u4") >> 16), (m, n)))
        launches = runtime.launches[start:]
        assert len(launches) == 8
        for col, base in enumerate(range(0, n, 32)):
            initialize, terminal, partial_reuse, terminal_reuse = launches[4 * col:4 * col + 4]
            assert [r["resident_vmem"]["reads"] for r in (plans[x["image_sha256"]] for x in
                    (initialize, terminal, partial_reuse, terminal_reuse))] == [0, 2, 0, 2]
            assert [row["resident_side_loads"] for row in (terminal, partial_reuse, terminal_reuse)] == [[], [], []]
            assert len({x["resident_vmem_sha256"] for x in launches[4 * col:4 * col + 4]}) == 1
            scale = ((exponent.ravel() + 127) << 7).astype("<u2")
            for slot, (load, values) in enumerate(zip(initialize["resident_side_loads"], (scale, bias), strict=True)):
                channels = values[base:base + 32]
                payload = np.pad(channels, (0, 32 - len(channels)),
                                 constant_values=0x3f80 if slot == 0 else 0).tobytes()
                assert (load["slot"], load["bytes"], load["sha256"]) == (slot, 64, sha256(payload).hexdigest())
    record = runtime.finish()
    assert record["dma_bounds"]["commands"] == {"load": 2 * (4 * (2 * 65 + 1) + 4), "store": 16}
    assert all(row["address"] >= geometry.input_base for row in record["transfers"])

    # The next contraction cannot start with a terminal image that reuses the last contraction's slots.
    terminal_raw = next(raw for raw in images if plans[sha256(raw).hexdigest()]["resident_vmem"]["reads"] == 2)
    for index in range(0, len(terminal_raw), 4):
        runtime.write(None, 0x20000 + index, int.from_bytes(terminal_raw[index:index + 4], "little"))
    runtime.write(None, 0x40018, 1)
    with pytest.raises(AssertionError, match="resident contraction sides were read before DMA initialization"):
        runtime.finish()
    assert len(runtime.launches) == 16

    # An actual store in a partial image must fail even though that image reads no sides.
    from merlin.contracts import isa
    import penguin_model

    partial, = [raw for raw in images if plans[sha256(raw).hexdigest()]["resident_vmem"]["reads"] == 0
                and not plans[sha256(raw).hexdigest()]["resident_vmem"]["loads"]]
    plan = plans[sha256(partial).hexdigest()]
    _, offset = penguin_model.bus_target(plan["resident_vmem"]["address"], plan["resident_vmem"]["bytes"])
    modes = design.isa["instructions"]
    assert partial[-4:] == isa.encode(modes, "ECALL", {}).to_bytes(4, "little")
    writes = [
        isa.encode(modes, "LUI", dict(rd=31, upper_immediate=offset >> 12)),
        isa.encode(modes, "SW", dict(rs1=31, rs2=0, immediate_low=0, immediate_high=0)),
        isa.encode(modes, "DELAY", dict(cycles=7)),
    ]
    assert offset % 4096 == 0
    mutant = partial[:-4] + b"".join(word.to_bytes(4, "little") for word in writes) + partial[-4:]
    corrupted = PenguinFunctionalRuntime(root, None, [mutant], tmp_path / "corruption",
                                         image_plans={sha256(mutant).hexdigest(): plan},
                                         memory_base=geometry.input_base, trace_payloads=False)
    corrupted.memory[:] = runtime.memory
    corrupted.resident_vmem = runtime.resident_vmem
    for index in range(0, len(mutant), 4):
        corrupted.write(None, 0x20000 + index, int.from_bytes(mutant[index:index + 4], "little"))
    corrupted.write(None, 0x40018, 1)
    with pytest.raises(AssertionError, match="device VMEM sides differ"):
        corrupted.finish()


def test_row_batches_share_weights_and_match_single_tiles(tmp_path):
    import ctypes as ct
    from hashlib import sha256
    import os
    import subprocess
    from types import SimpleNamespace

    import numpy as np
    from merlin.contracts import load_design

    from atlas_mlir.exactness.check_model import FixedWindow
    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_weights import pack
    from atlas_mlir_native.authored_application import _linear, _row_batches, _tile_source, _tiles
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles
    from tools.check_delay_floors import check_image
    from tools.run_model_images import EXACT, bind

    design_path = os.environ.get("MERLIN_OOT_DESIGN")
    if not design_path:
        pytest.skip("set MERLIN_OOT_DESIGN to the selected Atlas spec")
    design = load_design(design_path)
    root = data_root()
    bind(EXACT, root)
    from penguin_runtime import PenguinFunctionalRuntime

    selection = ImageSelection(design, bin_dir())
    geometry = selection.geometry
    # Five row tiles with a ragged last tile, two ragged column slices, and a
    # ragged K tail in one 64-panel segment. The window holds two such tiles;
    # in DDR one image streams all five, 393,344 operand bytes.
    m, n, k = 4 * 32 + 9, 33, 2048 - 5
    masks = (3, 0)
    batched_tiles = ImageTiles(selection, building=True)
    plan = _row_batches(batched_tiles, k, bias=True, masks=masks, row_tiles=5)
    count, admitted = plan
    assert count == 5 and set(admitted) == {2, 3, 4, 5}
    images_by_use = {(5, 3): batched_tiles.image(*admitted[5][3])[0]}
    inputs, _ = batched_tiles[admitted[5][3][0]][2]
    assert inputs[-1]["address"] + inputs[-1]["bytes"] - inputs[0]["address"] > geometry.input_slots * 2048
    # On chip, a window too small for two tiles of this reduction keeps today's launches.
    narrow = ImageSelection(design, bin_dir())
    narrow.geometry = type(geometry)(**{**asdict(geometry), "input_slots": 96})
    narrow.onchip = True
    assert _row_batches(ImageTiles(narrow, building=True), k, bias=True, masks=masks, row_tiles=5) is None

    single_tiles = ImageTiles(selection, building=True)
    selected = _tiles(single_tiles, k, bias=True, first_masks=masks)

    def library(name, tiles, linear):
        _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
        plans = {}
        for raw, (inputs, outputs), sides in zip(images, ports, residency, strict=True):
            assert not check_image(design, raw)
            outputs = (outputs,) if isinstance(outputs, dict) else outputs
            plans[sha256(raw).hexdigest()] = dict(
                input_addresses=[p["address"] for p in inputs], input_payload_bytes=[p["bytes"] for p in inputs],
                output_addresses=[outputs[0]["address"]], resident_vmem=sides,
                output_bytes=outputs[-1]["address"] + outputs[-1]["bytes"] - outputs[0]["address"])
            for port in inputs:
                if "weight_descriptor" in port:
                    plans[sha256(raw).hexdigest()]["weight_descriptor"] = dict(
                        address=port["address"], **port["weight_descriptor"])
        source = tmp_path / f"{name}.c"
        source.write_text('#include "atlas_host.h"\n#include <string.h>\n'
                          + _tile_source(geometry, images, ports, vpu, residency, tiles) + linear + '''
int run(atlas_host_read32 read32, atlas_host_write32 write32, atlas_tile_write write,
        atlas_tile_read read, const void *const *inputs, void *const *outputs) {
  atlas_host host;
  atlas_host_map map = {0x20000, 0x40000, 0x20000};
  atlas_host_mmio mmio = {read32, write32, 0};
  atlas_host_memory memory = {1, 0, 0};
  atlas_authored_context ctx = {.host = &host, .io = {write, read, 0}, .polls = 16};
  int status = atlas_host_init(&host, map, mmio, memory);
  return status ? status : phase(&ctx, inputs, outputs);
}
''')
        shared = source.with_suffix(".so")
        subprocess.run(["cc", "-shared", "-fPIC", "-I", root / "runtime", source,
                        root / "runtime/atlas_host.c", "-o", shared], check=True)
        return ct.CDLL(str(shared)).run, list(images), plans

    shape, linear = (m, n, k, None), SimpleNamespace(bias=True)
    batched = library("batched", batched_tiles, _linear(geometry, shape, linear, None, True, "phase",
                                                       batched=(count, images_by_use)))
    reference = library("single", single_tiles, _linear(geometry, shape, linear, selected, True, "phase"))

    resident_tiles = ImageTiles(selection, building=False)
    resident_by_use = {(5, 3): resident_tiles.resident(admitted[5][3][0])[0]}
    resident = library("resident", resident_tiles, _linear(geometry, shape, linear, None, True, "phase",
        batched=(count, resident_by_use), packed=True))

    rng = np.random.default_rng(7)
    codes = np.array([0] + [c for c in range(256) if 8 <= c & 0x7f < 127], dtype=np.uint8)
    lhs = rng.choice(codes, (m, k)).astype(np.uint8)
    rhs = rng.choice(codes, (n, k)).astype(np.uint8)
    # Exact cancellation and a sign-only difference in the last row tile.
    lhs[-1] = lhs[0]
    rhs[1, :] = rhs[0, :] ^ 0x80
    rhs[1, rhs[0, :] == 0] = 0
    activation_exp = np.array(-9, dtype=np.int32)
    exponent = (np.arange(n, dtype=np.int32) // 2 % 3 - 1).reshape(n, 1)
    bias = (np.arange(n, dtype=np.uint16) * 0x0101 % 0x3f00).astype("<u2")
    bias[:2] = 0

    def execute(entry, values, packed=False):
        run, images, plans = entry
        deployment = dict(provider={}, calls=[dict(launches_per_invocation=0)])
        staging = 1 << 20
        weight = geometry.input_base + staging
        immutable = {}
        window = None
        if packed:
            data = pack(rhs, geometry)
            deployment["parameters"] = dict(address=weight, packed_weights={"rhs": {"offset": 0, "bytes": len(data)}})
            immutable = dict(immutable_loads=[(weight, data)], capacity_base=geometry.input_base,
                             capacity_bytes=staging + len(data))
            window = FixedWindow(weight, staging)
        try:
            runtime = PenguinFunctionalRuntime(root, None, images, tmp_path / f"run-{len(os.listdir(tmp_path))}",
                                               image_plans=plans, memory_base=geometry.input_base,
                                               memory_bytes=staging, trace_payloads=False, deployment=deployment,
                                               **immutable)
            run.argtypes = [*map(type, runtime.callbacks), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
            result = np.zeros((m, n), dtype="<u2")
            args = (ct.c_void_p * 5)(values.ctypes.data, activation_exp.ctypes.data,
                                     weight if packed else rhs.ctypes.data, exponent.ctypes.data, bias.ctypes.data)
            assert run(*runtime.callbacks, args, (ct.c_void_p * 1)(result.ctypes.data)) == 0, runtime.errors
            return result, runtime.finish()
        finally:
            if window is not None:
                window.close()

    expected, single_record = execute(reference, lhs)
    actual, batched_record = execute(batched, lhs)
    np.testing.assert_array_equal(actual, expected)
    resident_actual, resident_record = execute(resident, lhs, packed=True)
    np.testing.assert_array_equal(resident_actual, expected)
    assert len(resident_record["launches"]) == len(batched_record["launches"])
    assert resident_record["dma_bounds"]["bytes"]["load"] == batched_record["dma_bounds"]["bytes"]["load"] + 64
    assert np.count_nonzero(expected) > m * n // 2
    nonzero = expected[:, 0] != 0
    np.testing.assert_array_equal(expected[nonzero, 1], expected[nonzero, 0] ^ 0x8000)
    assert len(single_record["launches"]) == 2 * 5 and len(batched_record["launches"]) == 2
    weights = 64
    assert single_record["dma_bounds"]["commands"] == {"load": 2 * (5 * 2 * weights + 2), "store": 2 * 5}
    assert batched_record["dma_bounds"]["commands"] == {
        "load": 2 * (5 * weights + weights + 2), "store": 2 * 5}

    # A one-byte activation change in the second tile of the batch
    # changes exactly that output row, identically on both paths.
    mutated = lhs.copy()
    mutated[33, 7] ^= 0x01
    changed, _ = execute(batched, mutated)
    reference_changed, _ = execute(reference, mutated)
    np.testing.assert_array_equal(changed, reference_changed)
    resident_changed, _ = execute(resident, mutated, packed=True)
    np.testing.assert_array_equal(resident_changed, reference_changed)
    assert {int(row) for row in np.nonzero((changed != actual).any(axis=1))[0]} == {33}


def test_row_batch_compiler_exhaustion_is_a_recorded_refusal(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import model_executor
    from atlas_mlir_native.authored_application import _row_batches
    from atlas_mlir_native.authored_images import ImageSelection, ImageTiles

    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    attempts = []

    def exhausted(design, geometry, panels, seeded, job, **kwargs):
        attempts.append(kwargs["rows"])
        raise RuntimeError("VMEM spill frame exhausted")

    monkeypatch.setattr(model_executor, "_compile", exhausted)
    selection = ImageSelection.__new__(ImageSelection)
    selection.__dict__.update(design=SimpleNamespace(), binaries=Path("."), onchip=False, geometry=geometry,
                              memory=None, _images={}, _refusals={})
    assert _row_batches(ImageTiles(selection, building=True), 64, bias=False, masks=(1, 0), row_tiles=8) is None
    # Binary search from the window bound: each refused size is tried once.
    assert attempts == [5, 3, 2]
    assert all("independent output tiles" in reason for reason in selection._refusals.values())
    assert _row_batches(ImageTiles(selection, building=False), 64, bias=False, masks=(1, 0), row_tiles=8) is None
    assert attempts == [5, 3, 2]


@pytest.mark.parametrize("onchip, expected, tried", [
    (True, 6, [4, 5, 6]),
    (False, 20, [4, 5, 6, 9, 11, 12, 18, 21, 19, 20]),
])
def test_row_batches_pass_the_window_only_in_ddr(monkeypatch, onchip, expected, tried):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application

    # Eight 2 KiB slots hold at most six two-panel row tiles and their weights.
    geometry = TileABI(32, 32, 32, 1024, 2, 8, 8, 131072, 0x90000000)
    attempts = []

    def gate(tiles, panels, readout, masks, count):
        attempts.append(count)
        return {mask: count for mask in masks} if count <= 20 else None

    monkeypatch.setattr(authored_application, "_row_tiles", gate)
    tiles = SimpleNamespace(selection=SimpleNamespace(geometry=geometry, onchip=onchip))
    count, admitted = authored_application._row_batches(tiles, 64, bias=False, masks=(1, 0), row_tiles=40)
    assert count == expected and attempts == tried
    assert max(admitted) == expected


def test_row_batches_run_a_split_reduction_whole_only_in_ddr(monkeypatch):
    from types import SimpleNamespace

    from atlas_mlir_native import authored_application

    # 65 panels exceed one 64-panel window segment.
    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    attempts = []

    def gate(tiles, panels, readout, masks, count):
        attempts.append((panels, count))
        return {mask: count for mask in masks} if count <= 3 else None

    monkeypatch.setattr(authored_application, "_row_tiles", gate)
    tiles = SimpleNamespace(selection=SimpleNamespace(geometry=geometry, onchip=True))
    assert authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1, 0), row_tiles=4) is None
    assert attempts == []
    tiles.selection.onchip = False
    count, admitted = authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1, 0), row_tiles=4)
    assert count == 3 and sorted(admitted) == [1, 2, 3]
    assert attempts == [(65, 1), (65, 2), (65, 3), (65, 4)]
    # A single row tile also runs whole; a refused whole tile keeps the segments.
    assert authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1,), row_tiles=1)[0] == 1
    monkeypatch.setattr(authored_application, "_row_tiles", lambda *args: None)
    assert authored_application._row_batches(tiles, 65 * 32, bias=False, masks=(1,), row_tiles=1) is None


def test_host_exp2_uses_qualified_powf(tmp_path):
    from atlas_mlir_native.authored_host import static_host_ir

    source = tmp_path / 'source.mlir'
    source.write_text('''module {
      func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
        %out = tensor.empty() : tensor<4xf32>
        %y = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>,
          affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
          ins(%x: tensor<4xf32>) outs(%out: tensor<4xf32>) {
          ^bb0(%a: f32, %b: f32):
            %r = math.exp2 %a : f32
            linalg.yield %r : f32
          } -> tensor<4xf32>
        return %y : tensor<4xf32>
      }}''')
    buffered, _ = static_host_ir(source)
    text = buffered.read_text()
    assert 'math.exp2' not in text
    assert 'math.powf' in text
