"""One image that packs a BF16 image and gathers the windows of a convolution from its codes.

The scalar core lays the packed codes out in VMEM with zero padding and copies the codes of one window after another into
a band of 32 rows, which goes out as complete tiles. The codes reach no address, no size, and no branch.
"""
from dataclasses import dataclass, replace
from math import prod

import numpy as np

from .launch_link import SLOT_BYTES as SPACING  # A product image can share each tile's address.
from .virtual_quantizer import BF16, FP8, PORT, SLOT, STATE, Builder

CODES = PORT // 2  # the bytes of one tile of codes


def limits(design):
    """The bytes that an image can use for its slots and for its words, and that a scalar load can add to its register.

    The words get half of the instruction memory, so that images of products share the launch.
    """
    from atlas_mlir.image_graph import image_capacity

    capacity, load = image_capacity(design), next(row for row in design.isa["instructions"] if row["id"] == "LBU")
    if capacity["slot_bytes"] != PORT or capacity["tile_bytes"] != CODES:
        raise ValueError("a gather is written for tiles of another size than those of the design")
    return capacity["spill_bytes"], capacity["imem_bytes"] // 2, load["operand_domains"][0]["maximum"] + 1


@dataclass(frozen=True)
class Spread:
    """Rows of output pixels that lie apart, so that the same row of neighbouring tiles holds neighbouring pixels.

    A tile holds LINES of pixels, the STEP apart, from its place in the GRID on, and ORDER names these places. A pixel
    beyond the output leaves its row blank.
    """
    lines: tuple[int, int]
    step: tuple[int, int]
    grid: tuple[int, int]
    order: tuple[int, ...]

    def fits(self):
        return prod(self.lines) <= 32 and sorted(self.order) == list(range(prod(self.grid)))

    def rows(self, out):
        """The output pixel of each row of the tiles, or -1 for a blank row."""
        y, x = (first[:, None] + step * line for first, step, line in zip(
            np.divmod(self.order, self.grid[1]), self.step, np.divmod(np.arange(prod(self.lines)), self.lines[1])))
        pixels = np.where((y < out[0]) & (x < out[1]), y * out[1] + x, -1)
        return np.pad(pixels, ((0, 0), (0, 32 - prod(self.lines))), constant_values=-1).reshape(-1)


@dataclass(frozen=True)
class Window:
    """The windows of one image in rows, each in channel, height, and width order. Zeros complete the tiles.

    AFTER counts the zeros behind the image where PAD, those before it, differs. The image comes as tiles in memory
    order. If it is CUT, they are the tiles of a matrix whose rows are the lines of the image, channel after channel.
    """
    channels: int
    size: tuple[int, int]
    kernel: tuple[int, int]
    stride: tuple[int, int]
    pad: tuple[int, int]
    dilation: tuple[int, int]
    after: tuple[int, int] | None = None
    spread: Spread | None = None
    cut: bool = False

    @property
    def across(self):
        """The tiles that hold one line of a cut image."""
        return -(-self.size[1] // 32)

    @property
    def padded(self):
        return tuple(map(sum, zip(self.size, self.pad, self.after or self.pad)))

    @property
    def out(self):
        return tuple((size - step * (kernel - 1) - 1) // stride + 1 for size, kernel, stride, step in zip(
            self.padded, self.kernel, self.stride, self.dilation))

    @property
    def depth(self):
        return self.channels * prod(self.kernel)

    @property
    def codes(self):
        return self.channels * prod(self.size)

    @property
    def tiles(self):
        """The tiles that go in, and the rows and columns of tiles that come out."""
        rows = len(self.spread.order) if self.spread else -(-prod(self.out) // 32)
        count = -(-self.channels * self.size[0] // 32) * self.across if self.cut else -(-self.codes // CODES)
        return count, rows, -(-self.depth // 32)

    @property
    def plane(self):
        """The mask of an index into one padded plane, which the compiler takes as the proof of its range."""
        return (1 << (prod(self.padded) - 1).bit_length()) - 1

    @property
    def whole(self):
        """As PLANE, for all padded planes."""
        return (1 << (self.channels * prod(self.padded) - 1).bit_length()) - 1

    @property
    def reach(self):
        """The offset of a window's last code from its first one, inside one plane."""
        return (self.kernel[0] - 1) * self.dilation[0] * self.padded[1] + (self.kernel[1] - 1) * self.dilation[1]

    @property
    def slots(self):
        """The bytes of the codes, which wait in the stages if the image is cut, and of the padded image, in whole tiles."""
        room = self.plane + (self.channels - 1) * prod(self.padded) + self.reach + 1
        if self.cut:
            room = max(room, self.whole + self.size[1])
        return tuple(-(-size // CODES) * CODES for size in (0 if self.cut else self.codes, room))

    @property
    def words(self):
        """No fewer than the words of the image. A code takes one load and one store, with their addresses, and a channel
        takes the address of its plane."""
        return (6 * self.depth + 3 * self.channels + 600 + (220 * self.across if self.cut else 0)
                + (8 * sum(self.spread.lines) if self.spread else 0))

    def fits(self, limits):
        slots, words, offsets = limits
        stages = self.across if self.cut else 1
        return (sum(self.slots) + CODES * (stages + self.tiles[2]) <= slots and self.reach < offsets
                and 4 * self.words <= words and (self.spread is None or self.spread.fits()))

    def numbers(self):
        """The number of the code at each place of the tiles, from 1 in the order of the image, or 0 for a zero."""
        numbers = np.arange(1, self.codes + 1)
        if self.cut:
            tiles = np.arange(1, self.tiles[0] * CODES + 1).reshape(-1, self.across, 32, 32)
            lines = tiles.swapaxes(1, 2).reshape(-1, 32 * self.across)
            numbers = lines[:self.channels * self.size[0], :self.size[1]]
        image = np.pad(numbers.reshape(self.channels, *self.size),
                       ((0, 0), *zip(self.pad, self.after or self.pad)))
        rows = [image[:, y * self.stride[0]:, x * self.stride[1]:][
                    :, :self.dilation[0] * self.kernel[0]:self.dilation[0],
                    :self.dilation[1] * self.kernel[1]:self.dilation[1]].reshape(-1)
                for y in range(self.out[0]) for x in range(self.out[1])]
        _, height, width = self.tiles
        matrix = np.pad(np.array(rows), ((0, 32 * height - len(rows) if self.spread is None else 1),
                                         (0, 32 * width - self.depth)))
        if self.spread:
            matrix = matrix[self.spread.rows(self.out)]
        return matrix.reshape(height, 32, width, 32).swapaxes(1, 2).reshape(-1, 32, 32)


def _spread(found, maps):
    """The same windows with the rows spread that the numbers MAPS show, or None. The caller compares the numbers."""
    width = found.tiles[2]
    if len(maps) % width:
        return None
    numbers, rows = (tiles.reshape(-1, width, 32, 32).swapaxes(1, 2).reshape(-1, 32 * width)
                     for tiles in (found.numbers(), maps))
    pixels = {row.tobytes(): pixel for pixel, row in enumerate(numbers[:prod(found.out)]) if row.any()}
    tiles = np.array([pixels.get(row.tobytes(), -1) for row in rows]).reshape(-1, 32)
    first = tiles[:, 0]
    if 0 not in first or min(first) < 0:
        return None
    y, x = np.divmod(tiles[list(first).index(0)], found.out[1])
    held, below = np.flatnonzero(y >= 0), np.flatnonzero(y > 0)
    across = int(below[0]) if len(below) else len(held)
    lines = int(held[-1]) // across + 1
    step = int(y[across]) if lines > 1 else 1, int(x[1]) if across > 1 else 1
    order = np.divmod(first, found.out[1])
    grid = tuple(int(max(places)) + 1 for places in order)
    return replace(found, spread=Spread((lines, across), step, grid,
                                        tuple((order[0] * grid[1] + order[1]).tolist())))


def window(block, maps, limits):
    """The windows that a body of static moves gathers, or None if no image within the LIMITS gathers them.

    MAPS are the numbers that Merlin traced through the body. The sizes read from its operations have to give them too.
    """
    from merlin.compiler.interface.moves import copies
    from xdsl.dialects.tensor import InsertSliceOp

    gathers = [op for op in block.ops if copies(op) and op.indexing_maps.data[0] != op.indexing_maps.data[1]]
    if len(gathers) != 1 or len(shape := gathers[0].results[0].type.get_shape()) != 6 or shape[0] != 1:
        return None
    gather, = gathers
    access = gather.indexing_maps.data[0].data.results
    if len(access) != 4:
        return None

    def step(axis, dim):
        return access[axis].eval([int(n == dim) for n in range(6)], ()) - access[axis].eval([0] * 6, ())

    padded, pad = gather.inputs[0].type.get_shape()[2:], (0, 0)
    size = padded
    if isinstance(insert := gather.inputs[0].owner, InsertSliceOp):
        pad, size = tuple(insert.static_offsets.get_values())[2:], insert.source.type.get_shape()[2:]
    after = tuple(whole - zeros - inner for whole, zeros, inner in zip(padded, pad, size))
    strides, dilation = ((step(2, a), step(3, b)) for a, b in ((4, 5), (2, 3)))
    if len(size) != 2 or min(*size, *strides, *dilation) < 1 or min(*pad, *after) < 0:
        return None
    found = Window(shape[1], tuple(size), tuple(shape[2:4]), strides, pad, dilation, after if after != pad else None)
    shapes, maps = [value.type.get_shape() for value in block.args], np.array(maps)
    if found.out != tuple(shape[4:]) or len(shapes) > 1 and set(shapes) != {(32, 32)}:
        return None
    count = sum(-(-prod(shape) // CODES) for shape in shapes)
    for one in (found, replace(found, cut=True)):
        if one.fits(limits) and one.tiles[0] == count:  # An image that the moves crop has more tiles than its windows read.
            if np.array_equal(one.numbers(), maps):
                return one
            if (one := _spread(one, maps)) and one.fits(limits) and np.array_equal(one.numbers(), maps):
                return one
    return None


class Program(Builder):
    """The builder with its state threaded, slots declared first, and the loops whose path a launch can follow."""

    def __init__(self):
        super().__init__()
        self.state = self.op('virtual_start', [], [], [STATE])

    def add(self, value, number):
        return value if number == 0 else self.binary('add', value, self.constant(number))

    def mask(self, value, bits):
        return self.binary('and', value, self.constant(bits))

    def read(self, slot, kind, index, offset):
        self.state, value = self.op('virtual_slot_load', [self.state, slot, index], [STATE, SLOT, 'i32'], [STATE, 'i32'],
                                    f'kind = "{kind}", byte_offset = {offset} : i32')
        return value

    def write(self, slot, kind, index, offset, value):
        self.state = self.op('virtual_slot_store', [self.state, slot, value, index], [STATE, SLOT, 'i32', 'i32'],
                             [STATE], f'kind = "{kind}", byte_offset = {offset} : i32')

    def _to(self, label, values):
        return f'^{label}({", ".join((self.state, *values))} : {", ".join((STATE, *["i32"] * len(values)))})'

    def repeat(self, count, values, body, *, known=True):
        """Run the body COUNT times on the values that it carries.

        A loop of a known count tests it first, which the compiler takes as the proof of an address or a filled slot.
        Any other count is at least one, and the loop counts it down. Both end on a comparison with a constant.
        """
        self.serial += 1
        name, kinds = f'n{self.serial}', ['i32'] * len(values)

        def block(label, carried):
            names = [f'%{label}_{n}' for n in range(len(carried) + 1)]
            self.emit(f'^{label}({", ".join(f"{n}: {t}" for n, t in zip(names, (STATE, *carried)))}):')
            self.state = names[0]
            return names[1:]

        self.emit(f'cf.br {self._to(f"loop_{name}", [self.constant(0) if known else count, *values])}')
        turn, *carried = block(f'loop_{name}', ['i32', *kinds])
        if known:
            more = self.cmp('ult', turn, self.constant(count))
            self.emit(f'cf.cond_br {more}, {self._to(f"body_{name}", [])}, '
                      f'{self._to(f"done_{name}", carried)}')
            block(f'body_{name}', [])
            carried = body(carried)
            self.emit(f'cf.br {self._to(f"loop_{name}", [self.add(turn, 1), *carried])}')
        else:
            carried = body(carried)
            left = self.add(turn, -1)
            last = self.cmp('ult', left, self.constant(1))
            self.emit(f'cf.cond_br {last}, {self._to(f"done_{name}", carried)}, '
                      f'{self._to(f"loop_{name}", [left, *carried])}')
        return block(f'done_{name}', kinds)

    def choose(self, test, yes, no):
        """The values YES or NO, by a branch, whose two ways a launch can follow."""
        self.serial += 1
        name = f'choose_{self.serial}'
        self.emit(f'cf.cond_br {test}, {self._to(name, yes)}, {self._to(name, no)}')
        names = [f'%{name}_{n}' for n in range(len(yes) + 1)]
        self.emit(f'^{name}({", ".join(f"{n}: {t}" for n, t in zip(names, (STATE, *["i32"] * len(yes))))}):')
        self.state = names[0]
        return names[1:]

    def least(self, value, most):
        """The smaller of a value and a constant."""
        return self.choose(self.cmp('ult', value, self.constant(most)), [value], [self.constant(most)])[0]


def program(entry, base, window, scale, dense, limits):
    """The virtual program and its ports. The host writes DENSE tiles row by row, and an image writes column halves."""
    (count, rows, columns), (stride, _), (_, width) = window.tiles, window.stride, window.padded
    plane, spreads, out = prod(window.padded), window.spread, base + -(-count * PORT // SPACING) * SPACING
    b = Program()
    c = b.constant
    stages = [b.slot('fp8', CODES // 4) for _ in range(window.across if window.cut else 1)]
    codes, image = (b.slot('raw', size // 4) if size else None for size in window.slots)
    band = [b.slot('fp8', CODES // 4) for _ in range(columns)]

    def clear(slot, size):
        words = 16 if size // 64 < limits[2] else 32  # a launch follows a loop whose count is in its comparison

        def line(index):
            zero = c(0)
            for word in range(words):
                b.write(slot, 'sw', index[0], 4 * word, zero)
            return [b.add(index[0], words)]
        b.repeat(size // (4 * words), [c(0)], line)

    def load(address, stage):
        b.state, tile = b.op('virtual_dma_load_bf16', [b.state, address, c(PORT)], [STATE, 'i32', 'i32'], [STATE, BF16])
        b.state = b.save(b.state, stage, b.op('virtual_raw_pack_fp8', [tile, c(scale)], [BF16, 'i32'], [FP8]), FP8)

    def pack(places):
        address, place = places
        load(address, stages[0])

        def copy(index):
            source = b.mask(index[0], 240)
            target = b.binary('add', place, source)
            if not dense:  # The PACK leaves 16 codes of each row in either half of the stage.
                source = b.binary('shr', source, c(1))
            for word in range(16):
                at = word if dense else word % 8 // 4 * 128 + word // 8 * 4 + word % 4
                b.write(codes, 'sw', target, 4 * word, b.read(stages[0], 'lw', source, 4 * at))
            return [b.add(index[0], 16)]
        b.repeat(c(16), [c(0)], copy, known=False)
        return [b.add(address, PORT), b.add(place, CODES // 4)]

    def unpack():
        """Lay the codes out as the padded image, one line after another."""
        run = max(n for n in range(1, 9) if window.size[1] % n == 0)

        def pixels(places):
            for n in range(run):
                b.write(image, 'sb', places[1], n, b.read(codes, 'lbu', places[0], n))
            return [b.add(place, run) for place in places]

        def line(places):
            b.repeat(window.size[1] // run, places, pixels)
            return [b.add(places[0], window.size[1]), b.add(places[1], width)]

        def channel(places):
            b.repeat(window.size[0], places, line)
            return [b.add(places[0], prod(window.size)), b.add(places[1], plane)]
        b.repeat(window.channels, [c(0), c(corner)], channel)

    def lines(places):
        """Pack the tiles that hold up to 32 lines of a cut image, and lay their codes out."""
        address, left, target, y = places
        row = 32 if dense else 16  # the codes of a row that lie together in the stage
        for n, stage in enumerate(stages):
            load(b.add(address, PORT * n), stage)

        def line(places):
            source, target, y = places
            for n in range(0, window.size[1], row):
                stage, half = stages[n // 32], n % 32 * 32

                def pixels(places, count=8):
                    first, to = b.mask(places[0], 32 * row - 8), b.mask(places[1], window.whole)
                    for lane in range(count):
                        b.write(image, 'sb', to, lane, b.read(stage, 'lbu', first, half + lane))
                    return [b.add(place, 8) for place in places]
                whole, rest = divmod(min(row, window.size[1] - n), 8)
                places = [source, b.add(target, n)]
                if whole:
                    places = b.repeat(whole, places, pixels)
                if rest:
                    pixels(places, rest)
            y, below = b.add(y, 1), b.add(target, width)
            return [b.add(source, row), *b.choose(b.cmp('ult', y, c(window.size[0])), [below, y],
                                                 [b.add(below, plane - window.size[0] * width), c(0)])]
        _, target, y = b.repeat(b.least(left, 32), [c(0), target, y], line, known=False)
        return [b.add(address, PORT * len(stages)), b.add(left, -32), target, y]

    # A slot counts as written only by a counted fill, so it is cleared before its codes come.
    corner = window.pad[0] * width + window.pad[1]
    if window.cut:
        clear(image, window.slots[1])
        b.repeat(count // window.across, [c(base), c(window.channels * window.size[0]), c(corner), c(0)], lines)
    else:
        clear(codes, window.slots[0])
        b.repeat(count, [c(base), c(0)], pack)
        clear(image, window.slots[1])
        unpack()

    def copy_window(source, row):
        """Copy the codes of one window to its row of the band."""
        first, target = b.mask(source, window.plane), b.mask(row, CODES - 32)
        for channel in range(window.channels):
            corner = b.add(first, channel * plane)
            for y in range(window.kernel[0]):
                for x in range(window.kernel[1]):
                    lane = (channel * window.kernel[0] + y) * window.kernel[1] + x
                    offset = y * window.dilation[0] * width + x * window.dilation[1]
                    b.write(band[lane // 32], 'sb', target, lane % 32, b.read(image, 'lbu', corner, offset))

    def position(places):
        """Copy one window, and step to the next one, at the end of a line to the next line."""
        source, row, across = places
        copy_window(source, row)
        across = b.add(across, 1)
        wrap = b.compare('eq', across, c(window.out[1]))
        down = b.binary('and', b.binary('sub', c(0), wrap), c(stride * width - window.out[1] * window.stride[1]))
        return [b.binary('add', b.add(source, window.stride[1]), down), b.add(row, 32),
                b.binary('and', across, b.binary('sub', wrap, c(1)))]

    def store(address, tile):
        b.state = b.op('virtual_dma_store_fp8', [b.state, tile, address, c(CODES)], [STATE, FP8, 'i32', 'i32'], [STATE])

    def blank():
        zero = b.op('virtual_raw_pack_fp8', [b.op('virtual_vpu_splat', [], [], [BF16], 'bits = 0 : i32'), c(127)],
                    [BF16, 'i32'], [FP8])
        for slot in band:
            b.state = b.save(b.state, slot, zero, FP8)

    def send(address):
        for n, slot in enumerate(band):
            b.state, tile = b.op('virtual_restore', [b.state, slot], [STATE, SLOT], [STATE, FP8])
            store(b.add(address, SPACING * n), tile)
        return b.add(address, SPACING * columns)

    def gather(places):
        address, source, across, left = places
        blank()
        source, _, across = b.repeat(b.least(left, 32), [source, c(0), across], position, known=False)
        return [send(address), source, across, b.add(left, -32)]

    def spread(places):
        """Gather the tile of one place of the grid, whose last lines and columns can lie beyond the output."""
        address, source, across, down = places

        def held(axis, place):
            bounds = [window.out[axis] - n * spreads.step[axis] for n in range(spreads.lines[axis])]
            number = c(sum(spreads.grid[axis] <= bound for bound in bounds))
            for bound in bounds:
                if 0 < bound < spreads.grid[axis]:
                    number, = b.choose(b.cmp('ult', place, c(bound)), [b.add(number, 1)], [number])
            return number
        lines, columns = held(0, down), held(1, across)
        blank()

        def pixel(places):
            copy_window(*places)
            return [b.add(places[0], spreads.step[1] * window.stride[1]), b.add(places[1], 32)]

        def line(places):
            b.repeat(columns, places, pixel, known=False)
            return [b.add(places[0], spreads.step[0] * stride * width), b.add(places[1], 32 * spreads.lines[1])]
        b.repeat(lines, [source, c(0)], line, known=False)
        address, across = send(address), b.add(across, 1)
        within, past = b.add(source, window.stride[1]), stride * width - (spreads.grid[1] - 1) * window.stride[1]
        return [address, *b.choose(b.cmp('ult', across, c(spreads.grid[1])), [within, across, down],
                                   [b.add(source, past), c(0), b.add(down, 1)])]

    b.repeat(rows, [c(out), c(0), c(0), c(0 if spreads else prod(window.out))], spread if spreads else gather)

    def port(index, address, dtype, size, layout="row_major"):
        return dict(index=index, address=address, dtype=dtype, layout=layout, bytes=size)
    abi = {"schema": "atlas.oot.tile-abi.v1", "entry": entry,
           "inputs": [port(n, base + PORT * n, "bf16", PORT, "row_major" if dense else "bf16_column_halves")
                      for n in range(count)],
           "outputs": [port(row * columns + n, out + SPACING * (place * columns + n), "fp8_e4m3fn", CODES)
                       for row, place in enumerate(spreads.order if spreads else range(rows)) for n in range(columns)],
           "loop": {"input_base": base, "input_bytes": PORT * count,
                    "output_base": out, "output_bytes": SPACING * rows * columns}}
    return b.module(b.state, abi), abi


def numbered(window, scale):
    """Runs that show where every code goes. Each gives the BF16 input tiles and the tiles of codes that they become.

    A code is one digit of its place in the image, counted from 1, and no digit is the zero of the padding. The places
    of a cut image are those of its tiles. A lane beside the image holds a code too, which no tile may read. PACK takes the exponent byte 255 as 254.
    """
    scale = min(scale, 254)
    codes = np.array([code for code in range(256) if 8 <= code & 127 < 127
                      and 0 < (code >> 3 & 15) - 7 + scale < 255], np.int64)
    values = (codes >> 7 << 15 | (codes >> 3 & 15) - 7 + scale << 7 | (codes & 7) << 4).astype(np.uint16)
    count = window.tiles[0] * CODES if window.cut else window.codes
    places, numbers, power = np.arange(1, count + 1), window.numbers(), 1
    while power <= count:
        lanes = np.full(window.tiles[0] * CODES, values[0], np.uint16)
        lanes[:count] = values[places // power % len(codes)]
        expected = np.where(numbers > 0, codes[numbers // power % len(codes)], 0).astype(np.uint8)
        yield ([tile.tobytes() for tile in lanes.reshape(-1, CODES)], [tile.tobytes() for tile in expected])
        power *= len(codes)
