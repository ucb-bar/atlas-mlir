"""Shared exponent-page geometry and virtual instruction emitter."""
from math import prod

STATE = '!atlas.virtual_state'
BF16 = '!atlas.virtual_bf16'
SLOT = '!atlas.virtual_spill'
# A page contains at most 32 signed i32 exponents; the rest of its 2 KiB ABI
# allocation is transport padding. Partial BF16 loads zero the unused lanes.
EXPONENT_PAGE_PAYLOAD_BYTES = 32 * 4


def exponent_geometry(plan):
    result = []
    for key, operand_key in zip(plan.exponent_ids, plan.operand_ids, strict=True):
        operand = plan.source.node(operand_key)
        shape = plan.source.node(key).type.shape
        batches = prod(operand.type.shape[:-2])
        rows = operand.type.shape[-2]
        mode = 'scalar' if not shape else 'batch' if shape[-2:] == (1, 1) else 'row'
        tiles = (rows + 31) // 32 if mode == 'row' else 1
        pages = 1 if mode == 'scalar' else batches * tiles
        result.append(dict(mode=mode, batches=batches, rows=rows, tiles=tiles,
                           pages=pages, bytes=pages * 2048))
    return result


class Emitter:
    def __init__(self, prefix):
        self.prefix = prefix
        self.lines = []
        self.serial = 0
        self.state = None

    def name(self, stem):
        self.serial += 1
        return f'{self.prefix}_{stem}_{self.serial}'

    def emit(self, text):
        self.lines.append('    ' + text)

    def const(self, value):
        name = self.name('c')
        if value >= 1 << 31:
            value -= 1 << 32
        self.emit(f'%{name} = arith.constant {value} : i32')
        return name

    def binary(self, op, lhs, rhs, dtype='i32'):
        name = self.name(op)
        self.emit(f'%{name} = arith.{op} %{lhs}, %{rhs} : {dtype}')
        return name

    def cmp(self, predicate, lhs, rhs):
        name = self.name('cmp')
        self.emit(f'%{name} = arith.cmpi {predicate}, %{lhs}, %{rhs} : i32')
        return name

    def flag(self, condition):
        name = self.name('flag')
        self.emit(f'%{name} = arith.extui %{condition} : i1 to i32')
        return name

    def combine(self, op, *conditions):
        value = conditions[0]
        for condition in conditions[1:]:
            value = self.binary(op, value, condition, 'i1')
        return value

    def effect(self, op, args, types, result_type=None, attrs=""):
        state = self.name('s')
        value = self.name('v') if result_type else None
        lhs = f'%{state}, %{value}' if result_type else f'%{state}'
        ret = f'({STATE}, {result_type})' if result_type else STATE
        self.emit(f'{lhs} = "atlas.virtual_{op}"(%{self.state}, ' + ', '.join('%'+v for v in args) +
                  f'){attrs} : ({STATE}, ' + ', '.join(types) + f') -> {ret}')
        self.state = state
        return value

    def load(self, slot, index):
        index = self.binary('andi', index, self.const(511))
        return self.effect('slot_load', [slot, index], [SLOT, 'i32'], 'i32', ' {kind = \"lw\", byte_offset = 0 : i32}')

    def store(self, slot, index, value):
        index = self.binary('andi', index, self.const(511))
        self.effect('slot_store', [slot, value, index], [SLOT, 'i32', 'i32'], attrs=' {kind = \"sw\", byte_offset = 0 : i32}')
