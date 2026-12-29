"""The live quantization lanes through the ordinary virtual Atlas IR.

`peak_exponent` reduces each BF16 tile to the exponent of its largest finite
magnitude. Vector words take 1,024 lanes at a time and clear those that hold an
infinity or a NaN, so the image has no conditional branch. `pack_scaled` packs each
tile with the signed exponent read from its second port. `power_of_two` fills
a tile with 2 to the sum of two of them. Every port owns one
2,048-byte slot. The standard compiler owns resource placement, waits,
scheduling, and contracts.
"""
from itertools import accumulate

from .scalar_ssa import ScalarBuilder

STATE = '!atlas.virtual_state'
BF16 = '!atlas.virtual_bf16'
FP8 = '!atlas.virtual_fp8'
SLOT = '!atlas.virtual_spill'
PORT = 2048        # one device slot per port
CELL = 32          # the DMA unit that carries one i32
ABSENT = -1 << 31  # a tile with no finite nonzero value


def _port(index, address, dtype, layout="row_major"):
    size = {"bf16": dict(bytes=PORT), "fp8_e4m3fn": dict(bytes=PORT // 2), "i32": dict(bytes=CELL, logical_bytes=4)}
    return dict(index=index, address=address, dtype=dtype, layout=layout, **size[dtype])


def _abi(entry, base, inputs, outputs, layout="row_major"):
    from .memory_windows import dma_span_in_window

    if base % PORT or not dma_span_in_window(base, PORT * (len(inputs) + len(outputs))):
        raise ValueError("live quantization requires an aligned DMA window")
    ports = [_port(n, base + PORT * n, dtype, layout) for n, dtype in enumerate(inputs)]
    results = [_port(n, base + PORT * (len(inputs) + n), dtype) for n, dtype in enumerate(outputs)]
    return {"schema": "atlas.oot.tile-abi.v1", "entry": entry, "inputs": ports, "outputs": results}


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

    def load(self, state, slot, kind):
        return self.op('virtual_slot_load', [state, slot], [STATE, SLOT], [STATE, 'i32'],
                       f'kind = "{kind}", byte_offset = 0 : i32')

    def module(self, state, abi):
        self.emit(f'return {state} : {STATE}')
        first, last = (end(abi["outputs"], key=lambda port: port["address"]) for end in (min, max))
        attrs = (f'atlas.input_dram_base = {abi["inputs"][0]["address"]} : i64, '
                 f'atlas.output_dram_base = {first["address"]} : i64, '
                 f'atlas.output_dram_bytes = {last["address"] + last["bytes"] - first["address"]} : i64')
        return ('module {\n  func.func @activation_quantizer() -> ' + STATE + ' attributes {' + attrs + '} {\n'
                + '\n'.join(self.lines) + '\n  }\n}\n')


def exponent(b, maximum, offset):
    """floor(log2) of a finite BF16 magnitude plus an offset, counting the leading bit of a subnormal."""
    zero = b.constant(0)
    encoded = b.binary('shr', maximum, b.constant(7))
    highest, residual = zero, maximum
    for bits in (4, 2, 1):
        high = b.compare('uge', residual, b.constant(1 << bits))
        residual = b.select(b.binary('shr', residual, b.constant(bits)), residual, high)
        highest = b.binary('add', highest, b.select(b.constant(bits), zero, high))
    selected = b.select(b.binary('sub', encoded, b.constant(127 - offset)),
                        b.binary('sub', highest, b.constant(133 - offset)), b.compare('ne', encoded, zero))
    return b.select(selected, b.constant(ABSENT), b.compare('ne', maximum, zero))


def magnitudes(b, tile, zero):
    """The magnitude of each finite lane of a BF16 tile, and a zero in any other lane.

    `tile - tile` is +0 in a finite lane and NaN in any other one, and its reciprocal is +inf or a zero. The minimum
    and the maximum compare raw bits, in which each finite magnitude lies between the two.
    """
    two = lambda kind, lhs, rhs: b.op('virtual_vpu_binary', [lhs, rhs], [BF16, BF16], [BF16], f'kind = "{kind}"')
    limit = b.op('virtual_vpu_unary', [two('sub', tile, tile)], [BF16], [BF16], 'kind = "recip"')
    return two('min', two('max', tile, two('sub', zero, tile)), limit)


def peaks(entry, base, chains, offset):
    """Store the exponent plus an offset of the largest finite magnitude of each chain of BF16 tiles, in port order.

    `chains` gives the number of tiles in each chain. A chain keeps the largest magnitude of each lane
    in one register pair and reduces that pair after its last tile. The largest magnitude does not depend on the order
    of the words, so each tile is read as a product or a lane stores it, and the host does not turn it between them.
    """
    abi = _abi(entry, base, ["bf16"] * sum(chains), ["i32"] * len(chains), "bf16_column_halves")
    b = Builder()
    c = b.constant
    state = b.op('virtual_start', [], [], [STATE])
    scratch, cell = b.slot('bf16', 512), b.slot('fp8', 256)
    zero = b.op('virtual_vpu_splat', [], [], [BF16], 'bits = 0 : i32')
    state = b.save(state, cell, b.op('virtual_raw_pack_fp8', [zero, c(127)], [BF16, 'i32'], [FP8]), FP8)
    ends = dict(zip(accumulate(chains), abi["outputs"], strict=True))
    held = zero
    for n, source in enumerate(abi["inputs"]):
        state, tile = b.op('virtual_dma_load_bf16', [state, c(source["address"]), c(PORT)], [STATE, 'i32', 'i32'],
                           [STATE, BF16])
        held = b.op('virtual_vpu_binary', [held, magnitudes(b, tile, zero)], [BF16, BF16], [BF16], 'kind = "max"')
        if n + 1 in ends:
            for kind in ('row_max', 'col_max'):
                held = b.op('virtual_vpu_reduce', [held], [BF16], [BF16], f'kind = "{kind}"')
            # Magnitudes order as their exponents do, and a chain with no finite value holds +0.
            state, peak = b.load(b.save(state, scratch, held, BF16), scratch, 'lhu')
            state = b.op('virtual_slot_store', [state, cell, exponent(b, peak, offset), c(0)],
                         [STATE, SLOT, 'i32', 'i32'], [STATE], 'kind = "sw", byte_offset = 0 : i32')
            state, word = b.op('virtual_restore', [state, cell], [STATE, SLOT], [STATE, FP8])
            state = b.op('virtual_dma_store_fp8', [state, word, c(ends[n + 1]["address"]), c(CELL)],
                         [STATE, FP8, 'i32', 'i32'], [STATE])
            held = zero
            # A block for each chain keeps the work of the scheduler small.
            if n + 1 < len(abi["inputs"]):
                b.emit(f'cf.br ^chain{n}({state} : {STATE})')
                b.emit(f'^chain{n}(%chain{n}: {STATE}):')
                state = f'%chain{n}'
    return b.module(state, abi), abi


def packs(entry, base, inputs, calls):
    """Pack each (tile port, exponent port) pair of `calls`; `inputs` names the type of every port.

    Heads that share a tile have a scale each, so their packs follow the one load of that tile. A tile lies in two
    halves of columns, as a product or a lane stores it, so its codes are turned to rows after the PACK.
    """
    abi = _abi(entry, base, inputs, ["fp8_e4m3fn"] * len(calls))
    for port in abi["inputs"]:
        if port["dtype"] == "bf16":
            port["layout"] = "bf16_column_halves"
    b = Builder()
    c = b.constant
    state = b.op('virtual_start', [], [], [STATE])
    turns = [b.slot('fp8', 256) for _ in range(2)]

    def unscaled(value):
        return b.op('virtual_static_raw_pack_fp8', [value], [BF16], [FP8], 'scale_code = 127 : i32')

    empty = unscaled(b.op('virtual_vpu_splat', [], [], [BF16], 'bits = 0 : i32'))
    for turn in turns:
        state = b.save(state, turn, empty, FP8)
    # Two products with a permutation, each with a transpose, move each code to its place in the rows. Bit take[n]
    # of a permutation's column is bit 4 - n of its row, and 0x38 is the code of one.
    for turn, take in zip(turns, ((4, 2, 1, 0, 3), (2, 1, 0, 4, 3))):
        for column in range(32):
            row = sum((column >> t & 1) << 4 - n for n, t in enumerate(take))
            state = b.op('virtual_slot_store', [state, turn, c(0x38 << 8 * (column % 4))],
                         [STATE, SLOT, 'i32'], [STATE],
                         f'kind = "sw", byte_offset = {32 * row + column // 4 * 4} : i32')
    cell, scales = b.slot('fp8', 256), {}
    order = list(dict.fromkeys(source for source, _ in calls))
    loaded = None
    for at, (n, (source, port)) in enumerate(sorted(enumerate(calls), key=lambda row: order.index(row[1][0]))):
        # Two packs a block have the fewest words for heads of several tiles. The scheduler moves the next load into the
        # waits of a pack.
        if at % 2 == 0:
            b.emit(f'cf.br ^pack{n}({state} : {STATE})')
            b.emit(f'^pack{n}(%ps{n}: {STATE}):')
            state = f'%ps{n}'
        if port not in scales:
            state, word = b.op('virtual_dma_load_fp8', [state, c(abi["inputs"][port]["address"]), c(CELL)],
                               [STATE, 'i32', 'i32'], [STATE, FP8])
            state, value = b.load(b.save(state, cell, word, FP8), cell, 'lw')
            value = b.select(c(-127), value, b.compare('slt', value, c(-127)))
            value = b.select(c(127), value, b.compare('slt', c(127), value))
            scales[port] = b.binary('add', value, c(127))
        if source != loaded:
            state, tile = b.op('virtual_dma_load_bf16', [state, c(abi["inputs"][source]["address"]), c(PORT)],
                               [STATE, 'i32', 'i32'], [STATE, BF16])
            loaded = source
        codes = b.op('virtual_raw_pack_fp8', [tile, scales[port]], [BF16, 'i32'], [FP8])
        for turn in turns:
            state, permutation = b.op('virtual_restore', [state, turn], [STATE, SLOT], [STATE, FP8])
            half = b.op('virtual_mxu_matmul', [permutation, b.op('virtual_xlu_transpose', [codes], [FP8], [FP8])],
                        [FP8, FP8], [BF16], 'unit = 1 : i32')
            codes = unscaled(half)
        state = b.op('virtual_dma_store_fp8', [state, codes, c(abi["outputs"][n]["address"]), c(PORT // 2)],
                     [STATE, FP8, 'i32', 'i32'], [STATE])
    return b.module(state, abi), abi


def powers(entry, base, ports, calls):
    """Fill one tile for each pair of exponent ports of `calls` with 2 to their sum, rounded to BF16."""
    abi = _abi(entry, base, ["i32"] * ports, ["bf16"] * len(calls))
    for port in abi["outputs"]:
        port["layout"] = "bf16_column_halves"  # every word of the tile is the same
    b = Builder()
    c = b.constant
    state = b.op('virtual_start', [], [], [STATE])
    cell, tile, values = b.slot('fp8', 256), b.slot('bf16', 512), []
    state = b.save(state, tile, b.op('virtual_vpu_splat', [], [], [BF16], 'bits = 0 : i32'), BF16)
    for port in abi["inputs"]:
        state, word = b.op('virtual_dma_load_fp8', [state, c(port["address"]), c(CELL)], [STATE, 'i32', 'i32'],
                           [STATE, FP8])
        state, value = b.load(b.save(state, cell, word, FP8), cell, 'lw')
        values.append(b.select(value, c(0), b.compare('ne', value, c(ABSENT))))
    for (left, right), port in zip(calls, abi["outputs"], strict=True):
        total = b.binary('add', values[left], values[right])
        # A subnormal is one bit. It moves by the total plus 133 in three steps, since shifts here take a constant.
        low, small = b.binary('add', total, c(133)), c(1)
        for bit in (4, 2, 1):
            small = b.select(b.binary('shl', small, c(bit)), small, b.compare('ne', b.binary('and', low, c(bit)), c(0)))
        word = b.select(b.binary('shl', b.binary('add', total, c(127)), c(7)), small, b.compare('sle', c(-126), total))
        word = b.select(word, c(0), b.compare('sle', c(-133), total))
        word = b.select(c(0x7f80), word, b.compare('slt', c(127), total))
        # The other words of the tile are zero, so the largest one of its row and of its column fills it.
        state = b.op('virtual_slot_store', [state, tile, word], [STATE, SLOT, 'i32'], [STATE],
                     'kind = "sw", byte_offset = 0 : i32')
        state, filled = b.op('virtual_restore', [state, tile], [STATE, SLOT], [STATE, BF16])
        for kind in ('row_max', 'col_max'):
            filled = b.op('virtual_vpu_reduce', [filled], [BF16], [BF16], f'kind = "{kind}"')
        state = b.op('virtual_dma_store_bf16', [state, filled, c(port["address"]), c(PORT)],
                     [STATE, BF16, 'i32', 'i32'], [STATE])
    return b.module(state, abi), abi
