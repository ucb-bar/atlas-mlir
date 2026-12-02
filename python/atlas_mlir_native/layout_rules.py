"""Atlas facts for Merlin layout propagation (pure dimension permutations).

* A per-tensor activation quantizer (``reduce = tensor``, one exponent row)
  encodes each element independently given one exponent: its codes output is
  permutation-equivariant and its scalar exponent output is invariant. Any
  per-axis quantizer is neither, so propagation stops before it.
* An already-quantized contraction (``prequantized_contraction``) reads its
  code operands through ``lhs/rhs_storage_permutation``; the host tile packer
  addresses the stored bytes with the composed strides, so a permutation of a
  code operand is absorbed without moving data.
"""

from .source_translation import PERMUTATION_KEYS, storage_permutation

_QUANTIZER_OPS = {"atlas.quantize_act.codes": "equivariant", "atlas.quantize_act.exponent": "invariant"}
_CONTRACTION = "prequantized_contraction"


def _per_tensor(node):
    attrs = dict(node.attrs)
    return (attrs.get("semantic_kind") == "static_activation_quantizer" and attrs.get("reduce") == "tensor"
            and attrs.get("rows") == 1 and attrs.get("mode") == "static")


class AtlasLayoutRules:
    identity = "atlas.layout_rules.v1"

    def equivariant(self, node):
        return _QUANTIZER_OPS.get(node.op) == "equivariant" and _per_tensor(node)

    def invariant(self, node):
        return (_QUANTIZER_OPS.get(node.op) == "invariant" and _per_tensor(node) and node.type.shape == ())

    def absorb(self, node, index, read, operand):
        attrs = dict(node.attrs)
        if attrs.get("semantic_kind") != _CONTRACTION or index not in (0, 2) or len(node.inputs) not in (4, 5):
            return None
        rank = len(operand.type.shape)
        key = PERMUTATION_KEYS[index // 2]
        try:
            previous = storage_permutation(node.attrs, key, rank)
        except ValueError:
            return None
        columns = tuple(row.index(1) for row in read.coefficients)
        if previous == tuple(range(rank)) and rank >= 2:
            # Prefer DMA-friendly residual layouts: keep the stored innermost
            # dimension innermost and absorb at most the final two-axis swap.
            # The counted MXU1 routes then keep an identity-ordered operand.
            from dataclasses import replace as _replace
            from merlin.semantic_compiler.model import IndexMap

            inputs = list(node.inputs)
            inputs[index] = operand.id
            if columns[-1] == rank - 1:
                return _replace(node, inputs=tuple(inputs)), read
            if columns[-1] == rank - 2:
                swap = tuple(range(rank - 2)) + (rank - 1, rank - 2)
                residual = IndexMap(read.loop_rank, tuple(
                    tuple(row[swap[j]] for j in range(rank)) for row in read.coefficients), read.offsets)
                attrs[key] = ",".join(str(value) for value in swap)
                return _replace(node, inputs=tuple(inputs), attrs=tuple(sorted(attrs.items()))), residual
        composed = tuple(previous[column] for column in columns)
        attrs[key] = ",".join(str(value) for value in composed)
        if composed == tuple(range(rank)):
            del attrs[key]
        inputs = list(node.inputs)
        inputs[index] = operand.id
        from dataclasses import replace

        return replace(node, inputs=tuple(inputs), attrs=tuple(sorted(attrs.items())))


class AtlasRepresentationRules:
    """BF16-exact producers that can emit BF16 directly.

    The already-quantized contraction restores every MXU1 readout to a BF16
    word; its F32 output is that word widened, so without a fused bias (bias
    order after output cast) it is BF16-exact and may emit ``bfloat16``.
    """

    identity = "atlas.representation_rules.v2"

    def _contraction(self, node):
        attrs = dict(node.attrs)
        return (attrs.get("semantic_kind") == _CONTRACTION and attrs.get("output_dtype") == "float32"
                and len(node.inputs) == 4 and node.type.dtype == "f32")

    @staticmethod
    def _pointwise(node):
        # Atlas computes F32 add/sub/mul as BF16 pointwise arithmetic on encoded
        # operands and widens the BF16 result exactly (pointwise and qualified
        # RNE-add precision plans), so the published F32 value is BF16-exact.
        from .pointwise import NARROWED_OPS

        return (node.op in NARROWED_OPS and node.effect == "pure" and len(node.inputs) == 2
                and node.type.dtype == "f32" and node.type.numerical_policy == "raw-bit-pattern"
                and dict(node.attrs) == {"numeric_semantics": f"ieee754-f32-{node.op[4:]}-rne-v1"})

    def bf16_exact(self, node):
        return self._contraction(node) or self._pointwise(node)

    def narrow(self, node):
        from dataclasses import replace

        if self._pointwise(node):
            return replace(node, type=replace(node.type, dtype="bf16"))
        if not self._contraction(node):
            return None
        attrs = dict(node.attrs)
        attrs["output_dtype"] = "bfloat16"
        return replace(node, attrs=tuple(sorted(attrs.items())), type=replace(node.type, dtype="bf16"))


class AtlasValueRules:
    """Operations Atlas evaluates as deterministic functions of operands and attributes.

    Merlin's value numbering merges equal instances (same operation, operand
    values, semantic attributes and type): the exact F32 -> BF16 conversion and
    the static activation quantizer's code and exponent outputs. A merged
    quantizer is computed once and its codes fan out to every reader.
    """

    identity = "atlas.value_rules.v2"
    _QUANTIZER = ("atlas.quantize_act.codes", "atlas.quantize_act.exponent")

    def distributive(self, node):
        """Elementwise operations that commute with slicing their single operand (concat sinking)."""
        if node.effect != "pure" or len(node.inputs) != 1:
            return False
        # Static quantizer codes are elementwise too, but a sliced quantizer needs its own
        # exponent output, which only one slice could publish; the sink stops before it.
        return node.op == "f32_to_bf16"

    def data_independent(self, node):
        """A static quantizer's exponent output is its static exponent, whatever the operand data."""
        return (node.effect == "pure" and node.op == "atlas.quantize_act.exponent" and len(node.inputs) == 1
                and dict(node.attrs).get("mode") == "static")

    def mergeable(self, node):
        if node.effect != "pure":
            return False
        if node.op == "f32_to_bf16":
            return len(node.inputs) == 1
        return node.op in self._QUANTIZER and dict(node.attrs).get("mode") == "static"
