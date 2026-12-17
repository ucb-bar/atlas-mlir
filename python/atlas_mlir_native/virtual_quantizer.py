"""Counted full-tile quantization through the ordinary virtual Atlas IR.

A launch owns complete reduction groups. Vector extrema and PACK handle 1,024
lanes at a time; exceptional tiles use an indexed, counted finite-only scan.
The standard compiler owns resource placement, waits, scheduling and contracts.
"""

from .scalar_ssa import ScalarBuilder
from .vpu_image import _pointwise

STATE = '!atlas.virtual_state'
BF16 = '!atlas.virtual_bf16'
FP8 = '!atlas.virtual_fp8'
SLOT = '!atlas.virtual_spill'


class Builder(ScalarBuilder):
    def __init__(self):
        super().__init__([])

    def emit(self, text):
        self.lines.append('    ' + text)

    def op(self, name, operands, types, results, attrs=''):
        names = [f'%quant{self.serial + index}' for index in range(len(results))]
        self.serial += len(results)
        prefix = ', '.join(names) + ' = ' if names else ''
        attributes = ' {' + attrs + '}' if attrs else ''
        result_type = results[0] if len(results) == 1 else '(' + ', '.join(results) + ')'
        self.emit(f'{prefix}"atlas.{name}"({", ".join(operands)}){attributes} : ({", ".join(types)}) -> {result_type}')
        return names[0] if len(names) == 1 else names

    def cmp(self, pred, lhs, rhs):
        return self.value(f'arith.cmpi {pred}, {lhs}, {rhs} : i32', 'i1')

    def slot(self, kind, words):
        return self.op('virtual_slot', [], [], [SLOT],
                       f'kind = "{kind}", words = {words} : i32, slot_word = -1 : i32, purpose = "scratch"')

    def save(self, state, slot, value, dtype):
        return self.op('virtual_save', [state, slot, value], [STATE, SLOT, dtype], [STATE])

    def load(self, state, slot, index=None):
        operands, types = [state, slot], [STATE, SLOT]
        if index is not None:
            operands.append(index)
            types.append('i32')
        return self.op('virtual_slot_load', operands, types, [STATE, 'i32'],
                       'kind = "lhu", byte_offset = 0 : i32')

    def scan(self, label, state, slot, tile, count, maximum):
        state = self.save(state, slot, tile, BF16)

        def lane(state, index, maximum):
            state, value = self.load(state, slot, index)
            value = self.binary("and", value, self.constant(0x7fff))
            update = self.binary("and", self.compare("ult", maximum, value),
                                 self.compare("ult", value, self.constant(0x7f80)))
            return state, [self.select(value, maximum, update)]

        state, (maximum,) = self.loop(label, state, count, [(maximum, "i32")], lane)
        return state, maximum

    def loop(self, label, state, count, carry, body):
        if not count:
            return state, [value for value, _ in carry]
        index, entry, body_state, done = (f"%{label}_{name}" for name in ("i", "entry", "body", "done"))
        args = [f"%{label}_{i}" for i in range(len(carry))]
        types = [kind for _, kind in carry]

        def backedge(state, iv, values):
            operands = ", ".join([state, iv, *values])
            signature = ", ".join([STATE, "i32", *types])
            self.emit(f"cf.br ^{label}({operands} : {signature})")

        backedge(state, self.constant(0), [value for value, _ in carry])
        signature = ", ".join([f"{entry}: {STATE}", f"{index}: i32",
                               *(f"{arg}: {kind}" for arg, kind in zip(args, types, strict=True))])
        self.emit(f"^{label}({signature}):")
        more = self.cmp("ult", index, self.constant(count))
        self.emit(f"cf.cond_br {more}, ^{label}_body({entry} : {STATE}), ^{label}_done({entry} : {STATE})")
        self.emit(f"^{label}_body({body_state}: {STATE}):")
        state, values = body(body_state, index, *args)
        backedge(state, self.binary("add", index, self.constant(1)), values)
        self.emit(f"^{label}_done({done}: {STATE}):")
        return done, args

    def load_bf16(self, state, address, lanes):
        return self.op("virtual_dma_load_bf16", [state, address, self.constant(2 * lanes)],
                       [STATE, "i32", "i32"], [STATE, BF16])

    def pack(self, state, tile, dst, lanes, scale):
        codes = self.op("virtual_raw_pack_fp8", [tile, scale], [BF16, "i32"], [FP8])
        return self.op("virtual_dma_store_fp8", [state, codes, dst, self.constant(lanes)],
                       [STATE, FP8, "i32", "i32"], [STATE])

    def splat(self, bits):
        return self.op("virtual_vpu_splat", [], [], [BF16], f"bits = {bits} : i32")

    def combine(self, kind, lhs, rhs):
        return self.value(_pointwise(kind, (lhs, rhs)), BF16)

    def clear_exponents(self, state, slot, zero):
        codes = self.op("virtual_raw_pack_fp8", [zero, self.constant(127)], [BF16, "i32"], [FP8])
        return self.save(state, slot, codes, FP8)


def exponent(b, maximum):
    """Select the authored signed exponent, preserving finite subnormals."""
    zero = b.constant(0)
    encoded = b.binary('shr', maximum, b.constant(7))
    normal = b.binary('sub', encoded, b.constant(135))
    highest, residual = zero, maximum
    for bits in (4, 2, 1):
        high = b.compare('uge', residual, b.constant(1 << bits))
        residual = b.select(b.binary('shr', residual, b.constant(bits)), residual, high)
        highest = b.binary('add', highest, b.select(b.constant(bits), zero, high))
    selected = b.select(normal, b.binary('sub', highest, b.constant(141)), b.compare('ne', encoded, zero))
    nonzero = b.compare('ne', maximum, zero)
    selected = b.select(selected, zero, nonzero)
    clamped = b.select(b.constant(-127), selected, b.compare('slt', selected, b.constant(-127)))
    clamped = b.select(b.constant(127), clamped, b.compare('slt', b.constant(127), clamped))
    return selected, clamped
