"""Boolean keep-mask softmax with a finite exclusion sentinel.

Source pattern (for example SmolVLA expert attention)::

    masked = select(keep, scores, broadcast(S))   # S finite and negative
    result = row_softmax(masked)                  # max/sub/exp/sum/div

``keep`` is an ``i1`` tensor where *true keeps* the score. This is the
opposite polarity of ``guarded_softmax_source`` (``select(mask,-inf,score)``)
and, unlike the additive finite-mask policy, the sentinel is a compile-time
constant rather than a runtime addend.

Equivalence to the device masked row-softmax (keep mask, excluded
probabilities +0) holds under these explicit conditions, which are proven or
checked here and in the generated C preparation:

1. ``S`` is finite and strictly below every admitted score, so a row that has
   at least one kept score attains its maximum at a kept score.
2. ``fl32(S - m) <= -128`` for every admitted row maximum ``m``. The source
   exponential (``source_f32_exp_unqualified``) is assumed to return +0 for
   such arguments; binary32 ``exp`` underflows to +0 below about -103.98.
   Excluded terms then contribute exactly +0 to the denominator and give a +0
   probability, matching the device policy.
3. Rows with no kept score are rejected before device I/O. The source would
   produce a uniform row (``S - S = 0``), which the device policy does not
   represent; the selected policy name says ``nonempty``.

Source score values at excluded positions do not influence the source result,
so they are neither encoded nor checked against the score domain.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from math import prod

from merlin.semantic_compiler.model import IndexMap, TensorType, pointwise_identity_maps
from merlin.semantic_compiler.softmax_source import (
    MaskedRowSoftmaxSource,
    recognize_row_softmax,
)

SELECT_KEEP_MASK_POLICY = "i1-true-keeps-finite-sentinel-nonempty-to-bf16-mask-v1"
EXP_UNDERFLOW_ARGUMENT = -128.0


@dataclass(frozen=True)
class SelectKeepMaskedRowSoftmaxSource(MaskedRowSoftmaxSource):
    sentinel: str
    sentinel_bits: int
    constant_keep: bytes | None = None

    def record(self) -> dict:
        import hashlib

        return {
            **super().record(),
            **({"constant_keep_sha256": hashlib.sha256(self.constant_keep).hexdigest()}
               if self.constant_keep is not None else {}),
            "mask_values": "boolean-true-keeps-score",
            "excluded_score": "finite-f32-sentinel-constant",
            "sentinel": self.sentinel,
            "sentinel_f32_bits": f"0x{self.sentinel_bits:08x}",
            "all_masked_rows": "source-uniform-rejected-by-nonempty-policy",
        }


def recognize_select_keep_masked_row_softmax(request, result_id) -> SelectKeepMaskedRowSoftmaxSource:
    """Recognize ``row_softmax(select(keep, scores, broadcast(S)))``.

    Checks exact select operand order, Boolean keep type, affine in-bounds
    broadcast maps, a scalar or uniform f32 constant sentinel and that no
    intermediate escapes. Numerical admission of ``S`` belongs to
    :func:`prove_sentinel_exclusion`.
    """

    def require(condition, message):
        if not condition:
            raise ValueError("source select-keep softmax: " + message)

    core = recognize_row_softmax(request, result_id)
    shape, rank = core.shape, len(core.shape)
    identity = pointwise_identity_maps(rank, 1)[0]
    selected = request.node(core.scores)
    require(
        selected.op == "select"
        and selected.effect == "pure"
        and len(selected.inputs) == 3
        and not selected.attrs
        and selected.index_maps == (identity,) * 4
        and selected.type == TensorType(shape, "f32", "raw-bit-pattern"),
        "expected select(keep, scores, sentinel) feeding the row softmax",
    )
    computations = {*core.computations, selected.id}

    keep_view = request.node(selected.inputs[0])
    if keep_view.op == "gather":
        require(
            keep_view.effect == "pure"
            and len(keep_view.inputs) == 1
            and not keep_view.attrs
            and len(keep_view.index_maps) == 2
            and keep_view.index_maps[-1] == identity
            and keep_view.type == TensorType(shape, "i1", "boolean"),
            "keep broadcast differs",
        )
        computations.add(keep_view.id)
        mask = request.node(keep_view.inputs[0])
        mapping = keep_view.index_maps[0]
    else:
        mask, mapping = keep_view, identity
    require(
        mask.type == TensorType(mask.type.shape, "i1", "boolean")
        and mask.effect in {"input", "constant", "pure"}
        and mapping.loop_rank == rank
        and len(mapping.coefficients) == len(mask.type.shape)
        and len(mapping.offsets) == len(mask.type.shape),
        "keep mask must be an affine i1 view",
    )
    for row, offset, extent in zip(mapping.coefficients, mapping.offsets, mask.type.shape, strict=True):
        require(len(row) == rank, "keep map rank differs")
        low = offset + sum(min(0, c * (n - 1)) for c, n in zip(row, shape, strict=True))
        high = offset + sum(max(0, c * (n - 1)) for c, n in zip(row, shape, strict=True))
        require(0 <= low <= high < extent, "keep map leaves its source")

    scores = request.node(selected.inputs[1])
    require(
        scores.type == selected.type and scores.effect in {"input", "constant", "pure"} and scores.id != mask.id,
        "kept scores must be an f32 tensor of the softmax shape",
    )

    fill = request.node(selected.inputs[2])
    if fill.op == "gather":
        require(
            fill.effect == "pure"
            and len(fill.inputs) == 1
            and not fill.attrs
            and fill.index_maps == (IndexMap(rank, (), ()), identity)
            and fill.type == selected.type,
            "sentinel broadcast is not a scalar broadcast",
        )
        computations.add(fill.id)
        literal = request.node(fill.inputs[0])
        require(literal.type == TensorType((), "f32", "raw-bit-pattern"), "broadcast sentinel is not scalar")
    else:
        literal = fill
        require(literal.type == selected.type, "sentinel type differs")
    binding = next((b for b in request.constants if b.node_id == literal.id), None)
    require(
        literal.op == "constant"
        and literal.effect == "constant"
        and not literal.attrs
        and not literal.index_maps
        and binding is not None
        and binding.encoding == "f32-le-raw",
        "sentinel must be an explicit f32 constant",
    )
    raw = bytes.fromhex(binding.data_hex)
    require(len(raw) == 4 * prod(literal.type.shape) and raw == raw[:4] * prod(literal.type.shape),
            "sentinel constant is not uniform")
    sentinel_bits = int.from_bytes(raw[:4], "little")

    hidden = computations - {core.result}
    require(not hidden.intersection(request.outputs), "an intermediate is a graph output")
    require(
        not any(n.id not in computations and hidden.intersection(n.inputs) for n in request.nodes),
        "an intermediate has an outside consumer",
    )
    return SelectKeepMaskedRowSoftmaxSource(
        core.source_digest,
        scores.id,
        core.result,
        shape,
        tuple(n.id for n in request.nodes if n.id in computations),
        tuple(n.id for n in request.nodes if n.id in {*core.initializers, literal.id}),
        mask.id,
        mapping,
        selected.id,
        mask.type.shape,
        literal.id,
        sentinel_bits,
    )


def bind_constant_keep(request, region):
    """Return ``region`` with its compile-time keep mask after proving every row keeps a key.

    The mask must be an ``i1-raw`` constant (one 0/1 byte per element). A row
    without a kept key would make the source produce a uniform row, which the
    selected nonempty policy does not represent, so it is rejected here.
    """
    from dataclasses import replace

    node = request.node(region.mask)
    binding = next((b for b in request.constants if b.node_id == node.id), None)
    if node.op != "constant" or binding is None or binding.encoding != "i1-raw":
        raise ValueError("select-keep constant mask needs an explicit i1-raw constant")
    data = bytes.fromhex(binding.data_hex)
    if len(data) != prod(region.mask_shape) or any(value > 1 for value in data):
        raise ValueError("select-keep constant mask bytes must be 0 or 1")
    strides, stride = [], 1
    for extent in reversed(region.mask_shape):
        strides.insert(0, stride)
        stride *= extent
    shape, mapping = region.shape, region.mask_map
    columns = shape[-1]
    for row in range(prod(shape[:-1])):
        index, prefix = row, []
        for extent in reversed(shape[:-1]):
            prefix.insert(0, index % extent)
            index //= extent
        if not any(
            data[sum(s * (o + sum(c * x for c, x in zip(coefficients, (*prefix, column), strict=True)))
                     for s, o, coefficients in zip(strides, mapping.offsets, mapping.coefficients, strict=True))]
            for column in range(columns)
        ):
            raise ValueError("select-keep constant mask has a row without a kept key")
    return replace(region, constant_keep=data)


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _round_f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def admitted_score_bound(spec) -> float:
    """Largest magnitude of any admitted encoded BF16 score code."""
    ranges = spec.admitted_code_ranges
    if spec.format != "bf16" or not ranges or any(lo // 0x8000 != hi // 0x8000 for lo, hi in ranges):
        raise ValueError("select-keep sentinel needs bounded BF16 score encodings")
    largest = max(value & 0x7FFF for pair in ranges for value in pair)
    bound = _f32(largest << 16)
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("select-keep sentinel needs a finite score bound")
    return bound


def prove_sentinel_exclusion(sentinel_bits: int, spec) -> dict:
    """Return the proof record or raise if ``S`` is not provably excluded."""
    if type(sentinel_bits) is not int or not 0 <= sentinel_bits <= 0xFFFFFFFF:
        raise ValueError("select-keep sentinel needs a binary32 bit pattern")
    sentinel = _f32(sentinel_bits)
    bound = admitted_score_bound(spec)
    if not math.isfinite(sentinel) or sentinel >= 0:
        raise ValueError("select-keep sentinel must be finite and negative")
    if not sentinel < -bound:
        raise ValueError("select-keep sentinel does not lie below every admitted score")
    # fl32 is monotone, so fl32(S - m) <= fl32(S + bound) for |m| <= bound.
    worst = _round_f32(sentinel + bound)
    if not math.isfinite(worst) or worst > EXP_UNDERFLOW_ARGUMENT:
        raise ValueError("select-keep sentinel lacks an exponential-underflow proof")
    return {
        "policy": SELECT_KEEP_MASK_POLICY,
        "sentinel_f32_bits": f"0x{sentinel_bits:08x}",
        "admitted_score_abs_bound": bound,
        "largest_shifted_excluded_argument": worst,
        "assumed_source_exp_zero_at_or_below": EXP_UNDERFLOW_ARGUMENT,
        "all_masked_rows": "rejected_before_region_device_io",
    }


def render_select_keep_inputs(region, spec, pad_element: bytes, prefix: str) -> str:
    """C preparation: i1 keep bytes (1 keeps) + f32 scores -> BF16 scores/keeps.

    Rejects keep bytes other than 0/1 and rows without a kept score. Only kept
    scores are encoded and domain-checked; excluded positions receive the pad
    score and a zero keep code.
    """
    from merlin.compile.c_conversions import render_f32_array_c

    if not isinstance(region, SelectKeepMaskedRowSoftmaxSource):
        raise TypeError("select-keep preparation needs a recognized select-keep region")
    prove_sentinel_exclusion(region.sentinel_bits, spec)
    shape, mask_shape, mapping = region.shape, region.mask_shape, region.mask_map
    count = prod(shape)
    if (
        not prefix.isascii()
        or not prefix.isidentifier()
        or not prefix[0].isalpha()
        or spec.direction != "encode"
        or len(pad_element) != 2
        or count > 1 << 24
        or prod(mask_shape) > 1 << 24
    ):
        raise ValueError("select-keep packing needs bounded dense BF16 output")
    strides, stride = [], 1
    for extent in reversed(mask_shape):
        strides.insert(0, stride)
        stride *= extent
    coefficients = tuple(
        sum(row[d] * s for row, s in zip(mapping.coefficients, strides, strict=True)) for d in range(len(shape))
    )
    offset = sum(o * s for o, s in zip(mapping.offsets, strides, strict=True))
    low = offset + sum(min(0, c * (n - 1)) for c, n in zip(coefficients, shape, strict=True))
    high = offset + sum(max(0, c * (n - 1)) for c, n in zip(coefficients, shape, strict=True))
    if low < 0 or high >= prod(mask_shape):
        raise ValueError("select-keep affine map leaves its source")
    steps = [
        f"  size_t d{d}=index%{shape[d]}u; index/={shape[d]}u;" for d in reversed(range(len(shape)))
    ]
    expression = str(offset) + "".join(f"+({c}LL)*(int64_t)d{d}" for d, c in enumerate(coefficients))
    pad = int.from_bytes(pad_element, "little")
    constant_keep = ""
    if region.constant_keep is not None:
        body = ",".join(str(value) for value in region.constant_keep)
        constant_keep = f"static const uint8_t {prefix}_keep_constant[{len(region.constant_keep)}]={{{body}}};\n"
    return (
        render_f32_array_c(spec, 1, prefix + "_encode1")
        + f"""
static size_t {prefix}_mask_index(size_t index) {{
{chr(10).join(steps)}
  return (size_t)({expression});
}}
/* i1 keep: 1 keeps the source score, 0 selects the finite sentinel 0x{region.sentinel_bits:08x}. */
{constant_keep}static int {prefix}_prepare(const float *scores,const void *mask,uint8_t *encoded,uint8_t *keep) {{
  const uint8_t *flags=(const uint8_t *)mask;
  for (size_t i=0; i<{prod(mask_shape)}u; ++i)
    if (flags[i]>1u) return 1;
  for (size_t row=0; row<{prod(shape[:-1])}u; ++row) {{
    unsigned any=0;
    for (size_t col=0; col<{shape[-1]}u; ++col)
      any|=flags[{prefix}_mask_index(row*{shape[-1]}u+col)];
    if (!any) return 1;
  }}
  for (size_t i=0; i<{count}u; ++i) {{
    if (flags[{prefix}_mask_index(i)]) {{
      if ({prefix}_encode1(scores+i,encoded+i*2u)) return 1;
      keep[i*2u]=0x80u; keep[i*2u+1u]=0x3fu;
    }} else {{
      encoded[i*2u]={pad & 255}u; encoded[i*2u+1u]={pad >> 8}u;
      keep[i*2u]=0u; keep[i*2u+1u]=0u;
    }}
  }}
  return 0;
}}
"""
    )
