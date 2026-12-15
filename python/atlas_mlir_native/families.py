"""The Atlas op families as plain data.

A VPU row's `sequence` is SSA steps `(result, kind, operands)`. See docs/design.md for operands
and reduction plans. The last step's result is the output. `kwargs` holds each admitted source keyword
as (name, required value, source default). A row with `lowered` (one tuple of body
ops per linalg.generic its source op lowers to, in order) runs on the VPU where the placement rule in docs/design.md
admits it. `bound` is the largest (ulp, absolute) difference from the host route that tests/test_family_bounds.py
admits, and `declared` lists every `(input words, host word, device word)` whose bits differ at zero (a signed zero
the ulp metric cannot see), which that test requires exactly. A placed row without a host bound carries the
SHA-256 of its 65,536 result words (little-endian, in input word order). The compiler checks the emitted image
against that digest before publication and the row admits every BF16 word. The digests come from pinned penguin
and agree with the pinned chip profile except for the trigonometric range reduction.
"""

from dataclasses import dataclass, field, replace
from math import isfinite, prod
import struct


PYTORCH_RNE = "pytorch-f32-to-bf16-rne-v1"
RAW_BF16_WIDEN = "bf16-to-f32-raw-shift-v1"
INTEGER_CASTS = {
    "u8_to_i64": ("u8", "i64", "u8-to-i64-zero-extend-v1"),
    "i32_to_f32": ("i32", "f32", "i32-to-f32-rne-v1"),
    "i64_to_f32": ("i64", "f32", "i64-to-f32-rne-v1"),
    "f32_to_bool": ("f32", "bool", "f32-to-bool-unordered-nonzero-v1"),
}


@dataclass(frozen=True)
class Family:
    name: str
    op: str = ""
    placement: str = "device"
    source: str = ""
    kwargs: tuple = ()
    sequence: tuple = ()
    lowered: tuple = ()
    bound: tuple = ()
    declared: tuple = ()
    arithmetic_sha256: str = ""
    literals: tuple = ()
    standalone_device_producers: tuple = ()
    standalone_broadcast: bool = False
    cast: tuple = ()  # input dtype, output dtype, exact float policy
    plan: str = ""
    axes: str = ""
    layout: str = ""
    transport: str = ""
    params: tuple = ()
    fp32_binary: str = ""
    inputs: tuple = field(init=False, default=())

    @property
    def checks_source(self):
        return bool(self.lowered or self.fp32_binary or self.plan == "staged_row" or self.name == "qk_scale")

    def __post_init__(self):
        if self.cast:
            if self.sequence or len(self.cast) != 3 or len(self.lowered) != 1:
                raise ValueError(f"{self.name}: expected one standalone typed cast")
            object.__setattr__(self, "inputs", ("x",))
        elif self.sequence or self.plan or self.params or self.axes or self.layout:
            object.__setattr__(self, "inputs", check_sequence(self))
        if self.fp32_binary:
            object.__setattr__(self, "inputs", ("x",) if self.fp32_binary in ("mul_one", "integral_exp2") else ("x", "w"))
        if self.lowered and not self.cast and bool(self.bound) == bool(self.arithmetic_sha256):
            raise ValueError(f"{self.name}: expected either a host bound or a full-word digest")
        if self.arithmetic_sha256 and (self.inputs != ("x",) or self.plan):
            raise ValueError(f"{self.name}: a full-word digest requires one BF16 input")

    def group_shape(self, shape):
        """Return the outer shape and the number of elements in each tile-plan group."""
        if self.axes == "all":
            return (), prod(shape)
        if self.axes == "last2" and len(shape) >= 2:
            return shape[:-2], prod(shape[-2:])
        raise ValueError("tile row requires the declared reduction dimensions")


BINARY_KINDS = ("add", "sub", "mul", "min", "max")
UNARY_KINDS = ("recip", "exp", "exp2", "square", "cube", "relu", "sin", "cos", "tanh", "log2", "sqrt")
REDUCE_KINDS = ("row_sum", "row_min", "row_max", "col_sum", "col_min", "col_max")
STEP_ARITY = {**dict.fromkeys(BINARY_KINDS + REDUCE_KINDS + ("quantize_exponent", "pack"), 2),
              **dict.fromkeys(UNARY_KINDS, 1)}


def standalone_operand_maps(row, shape, operands):
    """Return source-ordered affine results (output axes or None for zero)."""
    if len(operands) != len(row.inputs) or any(size <= 0 for size in shape):
        return None
    rank = len(shape)
    identity = tuple(range(rank))
    if all(operand == shape for operand in operands):
        return (identity,) * len(operands)
    if row.fp32_binary:
        if any(len(operand) > rank or not all(size in (1, shape[axis]) for axis, size in
               enumerate(operand, start=rank - len(operand))) for operand in operands):
            return None
        if any(max(operand[axis - rank] if len(operand) >= rank - axis else 1 for operand in operands)
               != shape[axis] for axis in identity):
            return None
        return tuple(tuple(None if size != shape[axis] else axis for axis, size in
                           enumerate(operand, start=rank - len(operand))) for operand in operands)
    if not row.standalone_broadcast or operands.count(shape) != 1:
        return None
    side, = (operand for operand in operands if operand != shape)
    if rank > 1 and side == shape[-1:]:
        projected = (rank - 1,)
    elif rank in (3, 4) and side == (shape[0], 1, *shape[2:]):
        # Singleton token (rank 3) or singleton head (rank 4).
        projected = (0, None, *identity[2:])
    elif rank == 4 and side == (1, shape[1], 1, 1):
        projected = tuple(axis if size == shape[axis] else None for axis, size in enumerate(side))
    else:
        return None
    return tuple(identity if operand == shape else projected for operand in operands)


def bf16_literal_word(value):
    """Encode a numeric source literal that already has an exact finite BF16 value."""
    maximum = float.fromhex("0x1.fep127")
    if type(value) not in (int, float) or not -maximum <= value <= maximum:
        return None
    packed = struct.pack("<f", value)
    low, word = struct.unpack("<HH", packed)
    if low == 0 and struct.unpack("<f", packed)[0] == value:
        return word
    return None


def bind_vpu_literal(row, literal):
    """Bind a standalone binary operand as a BF16 word in source order."""
    ((result, kind, _),) = row.sequence
    word = literal["bits"]
    operands = (word, "x") if literal["operand"] == 0 else ("x", word)
    return replace(row, sequence=((result, kind, operands),))


def _bf16_word(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def reduction_params(row, width):
    if not row.params:
        return {}
    return {"inv_n": _bf16_word(1.0 / width)}


def check_sequence(row):
    """Validate a family row's step operands, results, and reduction plan."""
    sequence = row.sequence
    if not sequence:
        raise ValueError("empty VPU sequence")
    if row.plan == "tile":
        if row.layout != "flat" or row.axes not in ("all", "last2"):
            raise ValueError("tile requires flat tensor or head groups")
        inputs = ("x",)
    elif row.plan == "staged_row":
        if row.layout != "chunk_rows" or row.axes:
            raise ValueError("staged_row requires resolved chunk_rows groups")
        inputs = ("x", "w", "b")
    elif row.plan or row.layout or row.axes:
        raise ValueError("invalid VPU reduction plan, axes, or layout")
    else:
        inputs = ("x", "w")
    if row.params and (row.plan != "staged_row" or row.params != ("inv_n",)):
        raise ValueError("only staged_row binds inv_n")
    defined = dict.fromkeys((*inputs, *row.params), "bf16")
    for result, kind, operands in sequence:
        expected = STEP_ARITY.get(kind)
        if expected is None or len(operands) != expected:
            raise ValueError(f"step {result}: unknown kind or arity {kind}/{len(operands)}")
        if kind in REDUCE_KINDS:
            if not row.plan:
                raise ValueError(f"step {result}: reduction requires a plan")
            if kind.endswith("_sum") and row.layout == "flat":
                raise ValueError(f"step {result}: flat layout admits extrema only")
            if kind.startswith("col_") and row.plan == "staged_row":
                raise ValueError(f"step {result}: staged_row requires a row reduction")
            if type(operands[1]) is not int or not 0 <= operands[1] <= 0xFFFF:
                raise ValueError(f"step {result}: pad is not a BF16 word")
            if row.plan == "tile" and operands[1] != 0:
                raise ValueError(f"step {result}: tile requires zero-padded DMA")
        if kind in ("quantize_exponent", "pack") and row.plan != "tile":
            raise ValueError(f"step {result}: {kind} requires a tile quantization row")
        for position, operand in enumerate(operands):
            dtype = "i32" if kind == "pack" and position == 1 else "bf16"
            if type(operand) is int:
                lo, hi = (-127, 127) if dtype == "i32" else (0, 0xFFFF)
                if not lo <= operand <= hi:
                    raise ValueError(f"step {result}: constant {operand} is outside {dtype} range")
            elif not isinstance(operand, str) or operand not in defined:
                raise ValueError(f"step {result}: {operand} is not defined")
            elif defined[operand] != dtype:
                raise ValueError(f"step {result}: {operand} requires {dtype}")
        if not isinstance(result, str) or not result.isascii() or not result.isidentifier():
            raise ValueError(f"invalid VPU step result {result!r}")
        if result in defined:
            raise ValueError(f"step {result}: redefined")
        defined[result] = {"quantize_exponent": "i32", "pack": "fp8"}.get(kind, "bf16")

    if row.plan == "tile":
        kinds = tuple(kind for _, kind, _ in sequence)
        if kinds != ("row_min", "col_min", "row_max", "col_max", "quantize_exponent", "pack"):
            raise ValueError("tile quantization requires row and column extrema, exponent, and PACK")
        (min_rows, _, lower), (minimum, _, columns_min), (max_rows, _, upper), (maximum, _, columns_max), (
            exponent, _, extremes), (_, _, pack) = sequence
        if (lower, columns_min, upper, columns_max, extremes, pack) != (
            ("x", 0), (min_rows, 0), ("x", 0), (max_rows, 0), (minimum, maximum), ("x", exponent)
        ):
            raise ValueError("tile quantization requires extrema and PACK of its original input")

    bound = tuple(name for name in inputs if any(name in operands for _, _, operands in sequence))
    if "x" not in bound:
        raise ValueError("VPU sequence requires x")
    return bound


ONE, HALF = 0x3F80, 0x3F00
LN2 = 0x3F31
EXP_FLOOR = 0xC300
GELU_C1, GELU_C0 = 0x3D37, 0x3F4C
GELU_STEPS = (
    ("x2", "mul", ("x", "x")), ("x3", "mul", ("x2", "x")), ("cubic", "mul", ("x3", GELU_C1)),
    ("inner", "add", ("x", "cubic")), ("scaled", "mul", ("inner", GELU_C0)),
    ("t", "tanh", ("scaled",)), ("sum", "add", ("t", ONE)), ("gate", "mul", ("sum", HALF)),
    ("y", "mul", ("x", "gate")),
)

SIGMOID_STEPS = (
    ("n", "sub", (0, "x")),
    ("f", "max", ("n", EXP_FLOOR)),
    ("e", "exp", ("f",)),
    ("d", "add", (ONE, "e")),
    ("s", "recip", ("d",)),
)

SIGMOID_LOWERED = (
    ("arith.extf", "linalg.yield"),
    ("arith.constant", "arith.negf", "math.exp", "arith.addf", "arith.divf", "linalg.yield"),
    ("arith.truncf", "linalg.yield"),
)

SOFTMAX_STEPS = (
    ("m", "row_max", ("x", 0xFF80)),
    ("d", "sub", ("x", "m")),
    ("f", "max", ("d", EXP_FLOOR)),
    ("e", "exp", ("f",)),
    ("s", "row_sum", ("e", 0x0000)),
    ("r", "recip", ("s",)),
    ("y", "mul", ("e", "r")),
)

LAYERNORM_STEPS = (
    ("s", "row_sum", ("x", 0)),
    ("m", "mul", ("s", "inv_n")),
    ("d", "sub", ("x", "m")),
    ("q", "mul", ("d", "d")),
    ("t", "row_sum", ("q", 0)),
    ("v", "mul", ("t", "inv_n")),
    ("p", "add", ("v", 0x3728)),
    ("sd", "sqrt", ("p",)),
    ("r", "recip", ("sd",)),
    ("n", "mul", ("d", "r")),
)

RMS_EPSILON = 1e-5
RMSNORM_STEPS = (
    ("q", "square", ("x",)),
    ("s", "row_sum", ("q", 0)),
    ("v", "mul", ("s", "inv_n")),
    ("p", "add", ("v", _bf16_word(RMS_EPSILON))),
    ("sd", "sqrt", ("p",)),
    ("r", "recip", ("sd",)),
    ("n", "mul", ("x", "r")),
)

QUANTIZE_REDUCTIONS = (
    ("min_rows", "row_min", ("x", 0)),
    ("minimum", "col_min", ("min_rows", 0)),
    ("max_rows", "row_max", ("x", 0)),
    ("maximum", "col_max", ("max_rows", 0)),
    ("exponent", "quantize_exponent", ("minimum", "maximum")),
    ("codes", "pack", ("x", "exponent")),
)

QUANTIZE_ROW = Family("quantize_act", sequence=QUANTIZE_REDUCTIONS, plan="tile", axes="last2", layout="flat")
FP32_ADD = Family("fp32_add", source="aten.add.Tensor", fp32_binary="add",
                  kwargs=(("alpha", 1, 1),))
FP32_SUB = Family("fp32_sub", source="aten.sub.Tensor", fp32_binary="sub",
                  kwargs=(("alpha", 1, 1),))
FP32_MUL = Family("fp32_mul", source="aten.mul.Tensor", fp32_binary="mul")
FP32_MUL_ONE = Family("fp32_mul_one", source="aten.mul.Tensor", fp32_binary="mul_one",
                      literals=(("other", 1.0),))
FP32_INTEGRAL_EXP2 = Family("fp32_integral_exp2", source="aten.exp2.default", fp32_binary="integral_exp2")
FP32_ROTARY = Family("fp32_rotary", fp32_binary="rotary")
QK_SCALE = Family("qk_scale", source="aten.mul.Tensor", literals=(("scale", 0.125),))

FAMILIES = (
    Family("qlinear", "atlas.qlinear"),
    Family("qconv2d", "atlas.qconv2d"),
    Family("qk_matmul", "atlas.qk_matmul"),
    Family("pv_matmul", "atlas.pv_matmul"),
    Family("f32_to_bf16", source="aten.to.dtype", lowered=(("arith.truncf", "linalg.yield"),),
           cast=("f32", "bf16", PYTORCH_RNE),
           standalone_device_producers=("qk_matmul", "pv_matmul")),
    Family("bf16_to_f32", source="aten.to.dtype", lowered=(("arith.extf", "linalg.yield"),),
           cast=("bf16", "f32", RAW_BF16_WIDEN),
           standalone_device_producers=("qlinear", "qconv2d")),
    *(Family(name, source="aten.to.dtype", cast=cast, lowered=(body,))
      for (name, cast), body in zip(INTEGER_CASTS.items(), (
          ("arith.extui", "linalg.yield"),
          ("arith.sitofp", "linalg.yield"),
          ("arith.sitofp", "linalg.yield"),
          ("arith.constant", "arith.cmpf", "linalg.yield"),
      ), strict=True)),
    Family("quantize_act", "atlas.quantize_act", source="atlas.quantize_act.default",
           kwargs=(("rule", "ref", None), ("code_dtype", "uint8", None)), sequence=QUANTIZE_REDUCTIONS,
           plan="tile", axes=QUANTIZE_ROW.axes, layout="flat"),
    Family("relu", source="aten.relu.default", sequence=(("y", "relu", ("x",)),),
           lowered=(("arith.constant", "arith.cmpf", "arith.select", "linalg.yield"),), bound=(0, 0.0),
           standalone_device_producers=("qlinear", "qconv2d"),
           declared=(((0x8000,), 0x8000, 0x0000),)),  # -0.0 gives +0.0 on penguin and atlas-torchao --modes chip
    Family("add", source="aten.add.Tensor", kwargs=(("alpha", 1, 1),), sequence=(("y", "add", ("x", "w")),),
           lowered=(("arith.addf", "linalg.yield"),), bound=(1, 2.0 ** 56),
           standalone_device_producers=("qlinear", "qconv2d"), standalone_broadcast=True),
    Family("sub", source="aten.sub.Tensor", kwargs=(("alpha", 1, 1),), sequence=(("y", "sub", ("x", "w")),),
           lowered=(("arith.subf", "linalg.yield"),), bound=(1, 2.0 ** 56)),
    Family("mul", source="aten.mul.Tensor", sequence=(("y", "mul", ("x", "w")),),
           lowered=(("arith.mulf", "linalg.yield"),), bound=(0, 0.0),
           standalone_device_producers=("qlinear", "qconv2d"), standalone_broadcast=True),
    QK_SCALE,
    FP32_ROTARY,
    FP32_ADD,
    FP32_SUB,
    FP32_MUL,
    FP32_MUL_ONE,
    Family("patch_gather", source="aten.im2col.default", transport="window"),
    Family("max_pool2d", source="aten.max_pool2d.default", transport="window"),
    Family("static_gather", source="aten.index.Tensor"),
    Family("min", source="aten.minimum.default", sequence=(("y", "min", ("x", "w")),),
           lowered=(("arith.minimumf", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x8000, 0x0000), 0x0000, 0x8000),)),  # IEEE -0.0 on penguin and atlas-torchao --modes chip
    Family("max", source="aten.maximum.default", sequence=(("y", "max", ("x", "w")),),
           lowered=(("arith.maximumf", "linalg.yield"),), bound=(0, 0.0),
           declared=(((0x0000, 0x8000), 0x8000, 0x0000),)),  # IEEE +0.0 on penguin and atlas-torchao --modes chip
    Family("sigmoid", source="aten.sigmoid.default", sequence=SIGMOID_STEPS, lowered=SIGMOID_LOWERED,
           arithmetic_sha256="9092b93a73f0c56062330220d7851a77c5a533e0e1545c1e823b7afe056a4abd"),
    Family("tanh", source="aten.tanh.default", sequence=(("y", "tanh", ("x",)),),
           lowered=(("math.tanh", "linalg.yield"),),
           arithmetic_sha256="b3aa936ac8b5591f3cf38ded8b7d383b9c6729a3ab304d0b53f029af55accbc6"),
    Family("sqrt", source="aten.sqrt.default", sequence=(("y", "sqrt", ("x",)),),
           lowered=(("math.sqrt", "linalg.yield"),),
           arithmetic_sha256="7bd5222d1e3af2b82b6a5fc56c3c763fc8d1aa231bd8104790368c663148eed9"),
    Family("reciprocal", source="aten.reciprocal.default", sequence=(("y", "recip", ("x",)),),
           lowered=(("arith.constant", "arith.divf", "linalg.yield"),),
           arithmetic_sha256="c61286dc1754fcd6be2cb578042df5162395050ae300f064206863060e2c0109"),
    Family("rsqrt", source="aten.rsqrt.default", sequence=(("root", "sqrt", ("x",)), ("y", "recip", ("root",))),
           lowered=(("math.rsqrt", "linalg.yield"),),
           arithmetic_sha256="7badbc5277c26e3ef3329c52dbfcfd35000ef98bdeb69ceba98a3da7b3873db4"),
    Family("exp", source="aten.exp.default", sequence=(("y", "exp", ("x",)),),
           lowered=(("math.exp", "linalg.yield"),),
           arithmetic_sha256="2a7c2926e33679d733be4da69c15e9bdd790c9399dcefdbfaa4bc5059a34b59c"),
    Family("exp2", source="aten.exp2.default", sequence=(("y", "exp2", ("x",)),),
           lowered=(("math.exp2", "linalg.yield"),),
           arithmetic_sha256="5e3f0205d1ea7112de5cb0579c6940c01cba4be054aaf3c407325c81911c90c7"),
    Family("log2", source="aten.log2.default", sequence=(("y", "log2", ("x",)),),
           lowered=(("math.log2", "linalg.yield"),),
           arithmetic_sha256="0a375259239eacf82dfb86f7ff3ecd258e6ac41402adacfe28347dbb4aea7a6a"),
    Family("log", source="aten.log.default", sequence=(("exponent", "log2", ("x",)), ("y", "mul", ("exponent", LN2))),
           lowered=(("math.log", "linalg.yield"),),
           arithmetic_sha256="1e750da216ad2a8cc66f35df41f49cf78c55b89065441abe7c2e93f398d4e164"),
    Family("sin", source="aten.sin.default", sequence=(("y", "sin", ("x",)),),
           lowered=(("math.sin", "linalg.yield"),),
           arithmetic_sha256="4d79d2af9d2cf5fe6f843356e3fd35dd76414dbd6990c2666c2ddda4b1e9e925"),
    Family("cos", source="aten.cos.default", sequence=(("y", "cos", ("x",)),),
           lowered=(("math.cos", "linalg.yield"),),
           arithmetic_sha256="0e3fd07a75e0c0dd99727787e388a956fb74b2493da2dc5a47116796692e754d"),
    Family("neg", source="aten.neg.default", sequence=(("y", "sub", (0, "x")),),
           lowered=(("arith.negf", "linalg.yield"),),
           arithmetic_sha256="6b44c107063648f41a57969a38986ae04b84128b1bbd4263d1c6324cfefb695b"),
    Family("pow2", source="aten.pow.Tensor_Scalar", literals=(("exponent", 2),),
           sequence=(("y", "square", ("x",)),),
           lowered=(("arith.mulf", "linalg.yield"),),
           arithmetic_sha256="6f08614d1fe61cbfd7b4f4275808cf1b5e79c4da403194fb08b9a98965ddba17"),
    Family("pow3", source="aten.pow.Tensor_Scalar", literals=(("exponent", 3),),
           sequence=(("y", "cube", ("x",)),),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="8c1b2ee7b0ff3607f0f8beeea65a102f8dc7c58982fab8090ff291016833625d"),
    Family("pow_half", source="aten.pow.Tensor_Scalar", literals=(("exponent", 0.5),),
           sequence=(("y", "sqrt", ("x",)),),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="7bd5222d1e3af2b82b6a5fc56c3c763fc8d1aa231bd8104790368c663148eed9"),
    Family("pow_neg1", source="aten.pow.Tensor_Scalar", literals=(("exponent", -1),),
           sequence=(("y", "recip", ("x",)),),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="c61286dc1754fcd6be2cb578042df5162395050ae300f064206863060e2c0109"),
    Family("pow_neg_half", source="aten.pow.Tensor_Scalar", literals=(("exponent", -0.5),),
           sequence=(("root", "sqrt", ("x",)), ("y", "recip", ("root",))),
           lowered=(("arith.constant", "math.powf", "linalg.yield"),),
           arithmetic_sha256="7badbc5277c26e3ef3329c52dbfcfd35000ef98bdeb69ceba98a3da7b3873db4"),
    Family("silu", source="aten.silu.default", sequence=(*SIGMOID_STEPS, ("y", "mul", ("x", "s"))),
           lowered=SIGMOID_LOWERED, standalone_device_producers=("qlinear",),
           arithmetic_sha256="0243686f28718512cfe22cf01367ce36a4a3f80b81cd339be29467e9b4e98e9d"),
    Family("gelu_tanh", source="aten.gelu.default", kwargs=(("approximate", "tanh", "none"),),
           sequence=GELU_STEPS, standalone_device_producers=("qlinear",),
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant",) * 4 + ("arith.mulf",) * 3
                    + ("arith.addf", "arith.mulf", "math.tanh", "arith.addf", "arith.mulf", "arith.mulf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield")),
           arithmetic_sha256="ca2fe59039497b5dc9230127bf78bda35ece32e0a03a54c1753aee599973db07"),
    Family("gelu_none", source="aten.gelu.default", kwargs=(("approximate", "none", "none"),),
           sequence=GELU_STEPS, standalone_device_producers=("qlinear",),
           lowered=(("arith.extf", "linalg.yield"),
                    ("arith.constant",) * 3 + ("arith.mulf", "math.erf", "arith.addf",
                                              "arith.mulf", "arith.mulf", "linalg.yield"),
                    ("arith.truncf", "linalg.yield")),
           arithmetic_sha256="ca2fe59039497b5dc9230127bf78bda35ece32e0a03a54c1753aee599973db07"),
    Family("softmax", source="aten._softmax.default", sequence=SOFTMAX_STEPS,
           plan="staged_row", layout="chunk_rows"),
    Family("layer_norm", source="aten.layer_norm.default", sequence=LAYERNORM_STEPS,
           plan="staged_row", layout="chunk_rows", params=("inv_n",)),
    Family("rms_norm", source="aten.rms_norm.default", sequence=RMSNORM_STEPS,
           plan="staged_row", layout="chunk_rows", params=("inv_n",)),
    Family("permute", source="aten.permute.default", transport="aligned_dma"),
    FP32_INTEGRAL_EXP2,
    Family("concat", source="aten.cat.default", transport="aligned_dma"),
    Family("repeat_reshape", source="aten.reshape.default", transport="aligned_dma"),
    Family("materialize_slice", source="aten.slice.Tensor", transport="affine_view"),
    Family("materialize_select", source="aten.select.int", transport="affine_view"),
    Family("materialize_unsqueeze", source="aten.unsqueeze.default", transport="affine_view"),
    Family("materialize_expand", source="aten.expand_as.default", transport="affine_view"),
)

_BY_OP = {row.op: row for row in FAMILIES if row.op}
_BY_SOURCE = {}
for _row in FAMILIES:
    if _row.source:
        _BY_SOURCE.setdefault(_row.source, []).append(_row)
if len({row.name for row in FAMILIES}) != len(FAMILIES) or len(_BY_OP) != sum(bool(row.op) for row in FAMILIES):
    raise AssertionError("family names and typed ops must be unique")


def vpu_implementation(row):
    return row.source if row.source and _BY_SOURCE[row.source][0] == row else f"vpu.{row.name}"


_BY_IMPLEMENTATION = {vpu_implementation(row): row for row in FAMILIES if row.checks_source}

_BY_SOURCE["aten.embedding.default"] = _BY_SOURCE["aten.index.Tensor"]
_BY_SOURCE["aten.softmax.int"] = _BY_SOURCE["aten._softmax.default"]
_BY_SOURCE["aten.native_layer_norm.default"] = _BY_SOURCE["aten.layer_norm.default"]
_BY_SOURCE["aten._to_copy.default"] = _BY_SOURCE["aten.to.dtype"]
_BY_SOURCE["aten.to.dtype_layout"] = _BY_SOURCE["aten.to.dtype"]
_BY_SOURCE["aten.transpose.int"] = _BY_SOURCE["aten.permute.default"]
_BY_SOURCE["aten.to.device"] = _BY_SOURCE["aten.to.dtype"]


def bind_norm(row, epsilon, affine):
    """Bind the source epsilon and select the sequence for its affine operands."""
    if not isfinite(epsilon) or not 0 <= epsilon <= 3.3895313892515355e38:
        raise ValueError("normalization epsilon is outside the BF16 domain")
    eps = _bf16_word(epsilon)
    sequence = tuple((result, kind, ("v", eps) if result == "p" else operands)
                     for result, kind, operands in row.sequence)
    if row.name == "layer_norm" or "weight" in affine:
        sequence += (("a", "mul", ("n", "w" if "weight" in affine else ONE)),)
    if "bias" in affine:
        sequence += (("y", "add", ("a", "b")),)
    return replace(row, sequence=sequence)


DEVICE_OPS = tuple(row.op for row in FAMILIES if row.op and row.placement == "device")
VPU_SOURCES = tuple(_BY_IMPLEMENTATION)
LAYOUT_SOURCES = tuple(row.source for row in FAMILIES if row.transport)


def family(op_name):
    """The row for a typed op name, or None."""
    return _BY_OP.get(op_name)


def vpu_family(implementation):
    """The standalone VPU row selected by the mixed program, or None."""
    return _BY_IMPLEMENTATION.get(implementation)


def source_families(target):
    """Device rows declared for this FX target."""
    return _BY_SOURCE.get(target, ())


def source_family(target, name=None):
    """The named device row for this FX target, or its default row."""
    return next((row for row in source_families(target) if name is None or row.name == name), None)
