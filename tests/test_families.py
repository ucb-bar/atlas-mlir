"""The family table is plain data and agrees with the typed ops and builders."""

from dataclasses import fields

from atlas_mlir_native import authored_application
import pytest
from m2m.ir.text import parse_module

from atlas_mlir_native.families import DEVICE_OPS, FAMILIES, VPU_SOURCES, family
from atlas_mlir_native.mixed_authored import TypedSource, vpu_match
from atlas_mlir_native.source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp


def vpu_row(op):
    match = vpu_match(op)
    return match and match[0]


def test_rows_hold_plain_data():
    for row in FAMILIES:
        for field in fields(row):
            assert isinstance(getattr(row, field.name), (str, int, tuple)), (row.name, field.name)


def test_rows_name_the_typed_ops():
    typed_ops = {cls.name for cls in (QLinearOp, QConv2DOp, QKMatmulOp, PVMatmulOp, QuantizeActOp)}
    assert {row.op for row in FAMILIES if row.op} == typed_ops
    assert set(DEVICE_OPS) == typed_ops
    assert TypedSource.device_operations == (*DEVICE_OPS, *VPU_SOURCES)
    assert family(QuantizeActOp.name).placement == "device"
    assert family("atlas.unknown") is None


def test_builders_cover_contractions_and_the_quantizer_host_fallback():
    host = {row.name for row in FAMILIES if row.op and row.placement == "host"}
    device = {row.name for row in FAMILIES if row.op and row.placement == "device"}
    quantize = family(QuantizeActOp.name).name
    assert set(authored_application._HOST_BUILDERS) == host | {quantize}
    assert set(authored_application._DEVICE_BUILDERS) == device - {quantize}


T = "tensor<2x3xbf16>"
MAP = "affine_map<(d0, d1) -> (d0, d1)>"
RELU = """      %c = "arith.constant"() <{value = 0.000000e+00 : bf16}> : () -> bf16
      %p = "arith.cmpf"(%a0, %c) <{predicate = 4 : i64, fastmath = #arith.fastmath<none>}> : (bf16, bf16) -> i1
      %r = "arith.select"(%p, %c, %a0) : (i1, bf16, bf16) -> bf16"""
ADD = """      %r = "arith.addf"(%a0, %a1) <{fastmath = #arith.fastmath<none>}> : (bf16, bf16) -> bf16"""
SUB = ADD.replace("addf", "subf")


def module(body, aten, operands):
    """One function whose result is one tagged linalg.generic over OPERANDS (indices of its two arguments)."""
    ins = ", ".join(f"%{i}" for i in operands)
    types = ", ".join([T] * (len(operands) + 1))
    blocks = ", ".join([f"%a{i}: bf16" for i in range(len(operands))] + ["%out: bf16"])
    return f"""
"builtin.module"() ({{
  "func.func"() <{{function_type = ({T}, {T}) -> {T}, sym_name = "forward"}}> ({{
  ^bb0(%0: {T}, %1: {T}):
    %k = "arith.constant"() <{{value = 1.000000e+00 : bf16}}> : () -> bf16
    %2 = "tensor.splat"(%k) {{prov.original_sites = ["site"]}} : (bf16) -> {T}
    %e = "tensor.empty"() : () -> {T}
    %g = "linalg.generic"({ins}, %e) <{{indexing_maps = [{", ".join([MAP] * (len(operands) + 1))}], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: {len(operands)}, 1>}}> ({{
    ^bb0({blocks}):
{body}
      "linalg.yield"(%r) : (bf16) -> ()
    }}) {{prov.original_sites = ["site"], prov.aten = "{aten}"}} : ({types}) -> {T}
    "func.return"(%g) : ({T}) -> ()
  }}) : () -> ()
}}) : () -> ()
"""


@pytest.mark.parametrize("body, aten, operands, expected", [
    (RELU, "aten.relu.default", (0,), "relu"), (RELU, "aten.relu_.default", (0,), None),
    (RELU, "aten.add.Tensor", (0,), None), (ADD, "aten.add.Tensor", (0, 1), "add"),
    (ADD, "aten.add.Tensor", (0, 0), None), (ADD, "aten.add.Tensor", (0, 2), None),
    (ADD, "aten.mul.Tensor", (0, 1), None), (ADD.replace("addf", "mulf"), "aten.mul.Tensor", (0, 1), "mul"),
    (SUB, "aten.sub.Tensor", (0, 1), "sub"),
    (ADD.replace("addf", "minimumf"), "aten.minimum.default", (0, 1), "min"),
    (ADD.replace("addf", "maximumf"), "aten.maximum.default", (0, 1), "max"),
    (SUB, "aten.add.Tensor", (0, 1), None),
])
def test_vpu_row_matches_a_standalone_tagged_generic(body, aten, operands, expected):
    generic, = [op for op in parse_module(module(body, aten, operands)).walk() if op.name == "linalg.generic"]
    assert getattr(vpu_row(generic), "name", None) == expected


@pytest.mark.parametrize("body, aten", [
    (SUB, "aten.sub.Tensor"),
    (ADD.replace("addf", "minimumf"), "aten.minimum.default"),
    (ADD.replace("addf", "maximumf"), "aten.maximum.default"),
])
@pytest.mark.parametrize("operands, yielded", [
    ("%a1, %a0", "%r"),
    ("%a0, %a0", "%r"),
    ("%a0, %a1", "%a0"),
])
def test_vpu_row_refuses_binary_body_with_different_dataflow(body, aten, operands, yielded):
    ir = module(body.replace("%a0, %a1", operands), aten, (0, 1))
    ir = ir.replace('"linalg.yield"(%r)', f'"linalg.yield"({yielded})')
    generic, = [op for op in parse_module(ir).walk() if op.name == "linalg.generic"]
    assert vpu_row(generic) is None


@pytest.mark.parametrize("argument, selected", [("%a0", "exp"), ("%out", None)])
def test_guarded_unary_uses_its_input(argument, selected):
    body = f'      %r = "math.exp"({argument}) : (bf16) -> bf16'
    generic, = [op for op in parse_module(module(body, "aten.exp.default", (0,))).walk()
                if op.name == "linalg.generic"]
    assert getattr(vpu_row(generic), "name", None) == selected


@pytest.mark.parametrize("exponent, constant, selected", [
    (3, "3.000000e+00", "pow3"),
    (3.001, "3.000000e+00", None),
    (3, "2.000000e+00", None),
])
def test_scalar_power_checks_the_source_literal_and_body(exponent, constant, selected):
    body = f'''      %c = "arith.constant"() <{{value = {constant} : bf16}}> : () -> bf16
      %r = "math.powf"(%a0, %c) : (bf16, bf16) -> bf16'''
    aten = "aten.pow.Tensor_Scalar"
    ir = module(body, aten, (0,)).replace(f'prov.aten = "{aten}"',
                                         f'prov.aten = "{aten}", m2m.literal.exponent = "{exponent}"')
    generic, = [op for op in parse_module(ir).walk() if op.name == "linalg.generic"]
    assert getattr(vpu_row(generic), "name", None) == selected


SILU_BODY = '''      %one = "arith.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
      %n = "arith.negf"(%a) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      %x = "math.exp"(%n) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32
      %d = "arith.addf"(%one, %x) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
      %r = "arith.divf"(%a, %d) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32'''


GELU_TANH_BODY = '''      %c1 = "arith.constant"() <{value = 4.471500e-02 : f32}> : () -> f32
      %c0 = "arith.constant"() <{value = 7.978846e-01 : f32}> : () -> f32
      %one = "arith.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
      %half = "arith.constant"() <{value = 5.000000e-01 : f32}> : () -> f32
      %x2 = "arith.mulf"(%a, %a) : (f32, f32) -> f32
      %x3 = "arith.mulf"(%x2, %a) : (f32, f32) -> f32
      %cubic = "arith.mulf"(%x3, %c1) : (f32, f32) -> f32
      %inner = "arith.addf"(%a, %cubic) : (f32, f32) -> f32
      %scaled = "arith.mulf"(%inner, %c0) : (f32, f32) -> f32
      %t = "math.tanh"(%scaled) : (f32) -> f32
      %sum = "arith.addf"(%t, %one) : (f32, f32) -> f32
      %gate = "arith.mulf"(%sum, %half) : (f32, f32) -> f32
      %r = "arith.mulf"(%a, %gate) : (f32, f32) -> f32'''

GELU_ERF_BODY = '''      %half = "arith.constant"() <{value = 5.000000e-01 : f32}> : () -> f32
      %one = "arith.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
      %c = "arith.constant"() <{value = 7.071067e-01 : f32}> : () -> f32
      %inner = "arith.mulf"(%a, %c) : (f32, f32) -> f32
      %erf = "math.erf"(%inner) : (f32) -> f32
      %gate = "arith.addf"(%one, %erf) : (f32, f32) -> f32
      %half_x = "arith.mulf"(%half, %a) : (f32, f32) -> f32
      %r = "arith.mulf"(%half_x, %gate) : (f32, f32) -> f32'''


def activation_chain(aten, body):
    F = "tensor<2x3xf32>"
    tag = f'{{prov.original_sites = ["activation"], prov.aten = "{aten}"}}'
    maps = f"indexing_maps = [{MAP}, {MAP}], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>"
    return f"""
"builtin.module"() ({{
  "func.func"() <{{function_type = ({T}) -> {T}, sym_name = "forward"}}> ({{
  ^bb0(%0: {T}):
    %e1 = "tensor.empty"() : () -> {F}
    %w = "linalg.generic"(%0, %e1) <{{{maps}}}> ({{
    ^bb0(%a: bf16, %o: f32):
      %r = "arith.extf"(%a) : (bf16) -> f32
      "linalg.yield"(%r) : (f32) -> ()
    }}) {tag} : ({T}, {F}) -> {F}
    %e2 = "tensor.empty"() : () -> {F}
    %s = "linalg.generic"(%w, %e2) <{{{maps}}}> ({{
    ^bb0(%a: f32, %o: f32):
{body}
      "linalg.yield"(%r) : (f32) -> ()
    }}) {tag} : ({F}, {F}) -> {F}
    %e3 = "tensor.empty"() : () -> {T}
    %g = "linalg.generic"(%s, %e3) <{{{maps}}}> ({{
    ^bb0(%a: f32, %o: bf16):
      %r = "arith.truncf"(%a) : (f32) -> bf16
      "linalg.yield"(%r) : (bf16) -> ()
    }}) {tag} : ({F}, {T}) -> {T}
    "func.return"(%g) : ({T}) -> ()
  }}) : () -> ()
}}) : () -> ()
"""


@pytest.mark.parametrize("aten, body, expected", [
    ("aten.silu.default", SILU_BODY, "silu"),
    ("aten.sigmoid.default", SILU_BODY, "sigmoid"),
    ("aten.gelu.default", SILU_BODY, None),
    ("aten.gelu.default", GELU_TANH_BODY, "gelu_tanh"),
    ("aten.gelu.default", GELU_ERF_BODY, "gelu_none"),
])
def test_vpu_row_matches_a_tagged_chain_from_its_last_stage(aten, body, expected):
    module_ = parse_module(activation_chain(aten, body))
    first, middle, last = [op for op in module_.walk() if op.name == "linalg.generic"]
    assert getattr(vpu_row(last), "name", None) == expected
    assert vpu_row(first) is None and vpu_row(middle) is None
