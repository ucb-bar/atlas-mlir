"""Distribute each static pack and ReLU over the checked panel edges around it, and keep lanes on the panels before them."""

import copy
import math
import operator
import typing
import warnings

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from . import row_capture, vector_capture  # register the row and lane calls

_LANES = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default,
          torch.ops.atlas_contract.sub_bf16.default, torch.ops.atlas_contract.relu_bf16.default)
_LAYOUT = (torch.ops.aten.reshape.default, torch.ops.aten.permute.default, torch.ops.aten.expand.default,
           torch.ops.aten.pad.default, torch.ops.aten.slice.Tensor, torch.ops.aten.cat.default,
           torch.ops.aten.view.default, torch.ops.aten.transpose.int, torch.ops.aten.contiguous.default,
           torch.ops.aten.unsqueeze.default, torch.ops.aten.select.int)
# The layout calls that take every element of one operand and add no padding. All but expand take each one once.
_KEEPS = (torch.ops.aten.reshape.default, torch.ops.aten.permute.default, torch.ops.aten.expand.default)
_PEAK = torch.ops.atlas_contract.peak_exponent.default
_POWER = torch.ops.atlas_contract.power_of_two.default
_LARGEST = torch.ops.atlas_contract.max_bf16.default
_PACK = torch.ops.atlas_contract.pack_fp8.default
_PACKS = ("atlas_contract.pack_fp8.default", "atlas_contract.pack_scaled.default")
# The calls that read more than one lane of a row at a time.
_REDUCTIONS = tuple(f"atlas_contract.{name}.default" for name in ("row_span", "softmax", "rms_norm", "layer_norm"))
# Beside the lanes, the calls that work on each row of a tile alone, and that Atlas defines for every word. A live
# exponent reads the whole tile, and a transpose turns rows into columns, so neither is here.
_ROWS = (*_PACKS, "atlas_contract.unary.default", *_REDUCTIONS)
_PRODUCT = "merlin_contract.tile.default"
# A PACK gives code 0 for a zero of either sign and for a NaN, and an exponent ignores them.
_MASKED = (torch.ops.atlas_contract.pack_fp8.default, torch.ops.atlas_contract.pack_scaled.default, _PEAK)
# Every NaN word gives these readers one result.
_ANY_NAN = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default,
            torch.ops.atlas_contract.sub_bf16.default, *_MASKED)
# These give every NaN as 0x7fc0, whatever NaN goes in.
_ONE_NAN = (torch.ops.atlas_contract.bias_bf16.default, torch.ops.atlas_contract.mul_bf16.default)


def _casts(node):
    """Whether a call keeps the type of its operand, widens BF16 to FP32, or rounds FP32 to BF16."""
    if node.target not in (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default):
        return False
    types = {node.meta["val"].dtype, node.args[0].meta["val"].dtype}
    return len(types) == 1 or types == {torch.bfloat16, torch.float32}


def _rounds(node):
    """Whether a call rounds FP32 to BF16, which rewrites a NaN word."""
    return _casts(node) and node.meta["val"].dtype == torch.bfloat16 != node.args[0].meta["val"].dtype


def _moves(node):
    """Whether a call only moves or casts elements. The numbers of a value say which casts change no bit."""
    return node.target in _LAYOUT or _casts(node)


def _through(node, passes):
    """A value, and everything that the calls which passes accepts make of it."""
    found, pending = {node}, [node]
    while pending:
        more = {user for user in pending.pop().users if passes(user)} - found
        found |= more
        pending += more
    return found


def _reduces(node):
    """Whether a device call reads each row of its tiles alone, and more than one lane of it at a time."""
    return str(node.target) in _REDUCTIONS


def _read(call, slot):
    """Return an operand of a lane call, or the tile of values in whose place a row call writes."""
    return call.args[slot][call.args[4]] if isinstance(call.args[slot], (list, tuple)) else call.args[slot]


def _writes(node, values):
    """Whether a pad call writes lanes of the model, by its name or by a mode or word of its own, and no padding."""
    return node.target == torch.ops.aten.pad.default and (node.name in values or len(node.args) > 2)


def _same_nans(tiles, readers):
    """Whether no reader can tell a NaN word that a cast to BF16 rewrites from the word of the panel."""
    return all(reader.target in _ANY_NAN for reader in readers) or not any(map(_rounds, _layout(tiles)))


def _one_nan(value):
    """Whether lanes that give every NaN as 0x7fc0 made all the words of a value, which no rounding rewrote since."""
    layout = _layout([value])
    made = [v for node in layout for v in node.all_input_nodes if v not in layout] if layout else [value]
    return all(v.target in _ONE_NAN for v in made) and not any(map(_rounds, layout))


def _words(values, constants=()):
    """Return the grades met so far, and a function that grades the word that may stand on each lane of a value.

    0 is the word 0, 1 a zero of either sign or a NaN, and 2 any word. A layout call moves the grades of its operand.
    """
    grades = {}

    def device(node, held):
        target = str(node.target).removeprefix("atlas_contract.").removesuffix(".default")
        if target == "transpose_fp8":
            return held[0].t()
        if target in ("pack_fp8", "pack_scaled"):
            return held[0] // 2 * 2
        if target == "min_bf16" and node.args[0].target == _POWER:  # No power is below zero.
            return 2 * (held[1] > 0).to(torch.uint8)
        if target == "mul_bf16" and len(held) == 2:  # Zero takes the other sign, and with an infinity it is a NaN.
            low, high = torch.minimum(*held), torch.maximum(*held)
            return torch.where(low < 2, high.clamp(max=1), 2)
        if target in ("bias_bf16", "sub_bf16") and len(held) == 2:
            return torch.maximum(*held)
        if str(node.target) == _PRODUCT:  # Lane (i, j) sums row i of the left codes times row j of the right ones.
            grade = 2 * (held[0].int() @ held[1].int().t() > 0).to(torch.uint8)
            return torch.maximum(grade, held[2]) if len(held) == 3 else grade
        if target == "relu_bf16" or target == "aten.mul.Tensor" and (
                str(getattr(node.args[0], "target", "")) == _PRODUCT):
            return held[0]  # The literal that restores a product is a power of two.
        if target == "mul_bf16" and node.args[2] & 0x7f80 != 0x7f80:  # A finite literal gives zero its sign.
            return held[0].clamp(min=node.args[2] >> 15)
        return torch.full((32, 32), 2, dtype=torch.uint8)

    def words(node):
        if node not in grades:
            shape = getattr(node.meta["val"], "shape", ())  # a call may return a list
            if _casts(node):
                grade = words(node.args[0]).contiguous()
            elif _moves(node) and not _writes(node, values):
                grade = node.target(*torch.fx.node.map_arg(node.args, words), **node.kwargs)
            elif node.op == "call_function" and shape == (32, 32):
                grade = device(node, [words(arg) for arg in node.args if isinstance(arg, torch.fx.Node)])
            elif node.name in constants and shape == (32, 32):
                grade = 2 * constants[node.name].contiguous().view(torch.uint8).view(32, 32, -1).any(-1).to(torch.uint8)
            else:
                grade = torch.tensor(2, dtype=torch.uint8).expand(shape)
            grades[node] = grade
        return grades[node]

    return grades, words


def _alone(reader, tile, panel):
    """Whether a device call works on each row of an operand alone, whatever words the panel in its place holds.

    A call that is not named here does not.
    """
    if str(reader.target) == _PRODUCT:
        # Row i reads row i of the left codes and of the partial. A PACK and a product write only words that it admits.
        made = {0: _PACKS, 6: (_PRODUCT,)}
        return all(str(panel.target) in made.get(i, ()) for i, arg in enumerate(reader.args) if arg is tile)
    if reader.target == torch.ops.aten.mul.Tensor:  # the literal that restores a product
        return str(tile.target) == _PRODUCT and not isinstance(reader.args[1], torch.fx.Node)
    return reader.target in _LANES or str(reader.target) in _ROWS


def _alike(node, repeated, number):
    """Whether a device call gives 32 equal rows, since it reads equal rows and works on each one alone."""
    if str(node.target) == _PRODUCT:
        read = [arg for i, arg in enumerate(node.args) if i in (0, 6)]
    elif node.target in _LANES or str(node.target) in _ROWS or (
            node.target == torch.ops.aten.mul.Tensor and str(getattr(node.args[0], "target", "")) == _PRODUCT):
        read = [arg for arg in node.all_input_nodes if len(arg.meta["val"].shape) > 1]  # A bias is one row for all.
    else:
        return False
    return all(arg in repeated or _moves(arg) and torch.equal(rows := number(arg), rows[:1].expand_as(rows))
               for arg in read)


def _padded(nodes, panel, rows, number, kept):
    """Return the device calls that the rows of panel below the first ones reach through nodes, or None.

    A device call that works on each row alone keeps them in the same rows, and the host crops them on every other
    path. None says that a value holds one. A panel that the program returns has the rows in kept. Without a panel
    each of the nodes stays.
    """
    reached, values, seen = [], [(node, node) for node in nodes], set()
    for value, tile in values:
        if (value, tile) in seen:
            continue
        seen.add((value, tile))
        low, high = number(tile)[rows:].aminmax()
        for user in value.users:
            if _moves(user):
                if ((low <= number(user)) & (number(user) <= high)).any():
                    values.append((user, tile))
            elif value is tile and _alone(user, tile, panel if panel and tile in nodes else tile):
                reached.append(user)
                values.append((user, user))
            elif user.op != "output" or value is not tile or kept.get(tile, 32) > rows:
                return None
    return reached


def _returned(graph, shape):
    """Each returned panel with the rows and columns that the result keeps of it, in the order of the result."""
    if not shape:
        return []
    rows, columns, wide = math.prod(shape[:-1]), shape[-1], -(-shape[-1] // 32)
    return [(node, rows - i // wide * 32, columns - i % wide * 32)
            for i, node in enumerate(graph.output_node().args[0])]


def _beside(held, words, returned):
    """Follow lanes that change their word through the program, or return None where a call may read one.

    held gives a mask of these lanes for each value that has some, and the result adds the values that they reach.
    A call passes if it is named here with what it makes of them. Layout moves them, and a cast, a lane call, a PACK,
    or a multiply keeps them in place. A product drops a code that meets only zeros, since no PACK makes a NaN. The
    program's result drops what it crops from a returned panel, and without returned it keeps every lane.
    """
    held = {node: mask for node, mask in held.items() if mask.any()}
    pending = {user for node in held for user in node.users}

    def mask(node):
        return held[node] if node in held else torch.zeros(node.meta["val"].shape, dtype=torch.bool)

    while pending:
        node = min(pending)  # in program order, after all that it reads
        pending.remove(node)
        if node.op == "output":
            if not returned or any(mask(panel)[:rows, :columns].any() for panel, rows, columns in returned):
                return None
            continue
        if node.target in _LAYOUT and (node.target != torch.ops.aten.pad.default or len(node.args) == 2):
            lanes = node.target(*torch.fx.node.map_arg(node.args, mask), **node.kwargs)
        elif _casts(node) or node.target in (*_LANES, torch.ops.aten.mul.Tensor) or str(node.target) in _PACKS:
            lanes = sum(map(mask, node.all_input_nodes), mask(node))
        elif str(node.target) == _PRODUCT:
            (left, right), partial = map(mask, node.args[:2]), map(mask, node.args[6:])
            codes, weights = words(node.args[0]) > 0, right | (words(node.args[1]) > 0)
            lanes = sum(partial, left.int() @ weights.int().t() + codes.int() @ right.int().t()) > 0
        else:
            return None
        if lanes.any():
            held[node] = lanes
            pending.update(node.users)
    return held


def _replace(signature, old, new):
    """Let every reader of a call read another one. The signature names a call only when the program returns it."""
    returned = any(user.op == "output" for user in old.users)
    old.replace_all_uses_with(new)
    if returned:  # A search of the signature costs as much as the model has weights.
        signature.replace_all_uses(old.name, new.name)


def _numbers(values, repeated=()):
    """Return the producing panels met so far, and a function that numbers the elements of a value.

    Each element of each producing panel has a number of its own from 1. The padding of a tile gives 0. Each
    element of any other value has a negative number of its own, and so has each lane that a pad call named
    in values adds, since the model wrote it. The layout calls run on the numbers. A cast keeps them, except that
    a cast from FP32 to BF16 rounds: there only the lanes of a BF16 panel, which an earlier cast widened, and the
    padding of a tile keep theirs, and every other lane has a new number, one for all lanes that hold the same
    word. A widened word that is no NaN rounds to itself. The rows of a panel in repeated hold the same words, so
    they have the numbers of the first one.
    """
    numbered, panels = {}, []

    def other(node):
        shape = node.meta["val"].shape
        return -torch.arange(1, shape.numel() + 1).reshape(shape) - (len(numbered) << 32)

    def number(node):
        if node in numbered:
            return numbered[node]
        if _moves(node):
            args = torch.fx.node.map_arg(node.args, number)
            value = args[0].contiguous() if _casts(node) else node.target(*args, **node.kwargs)
            if _writes(node, values):
                value = torch.where(node.target(torch.ones_like(args[0]), args[1]) > 0, value, other(node))
            elif _casts(node) and node.meta["val"].dtype != node.args[0].meta["val"].dtype == torch.float32:
                narrow = torch.tensor([False] + [panel.meta["val"].dtype == torch.bfloat16 for panel in panels])
                kept = (value == 0) | narrow[(value.clamp(min=0) + 1023) // 1024]
                same = value.unique(return_inverse=True)[1].reshape(value.shape)
                value = torch.where(kept, value, -1 - same - (len(numbered) << 32))
        elif node.op == "call_function" and node.meta["val"].shape == (32, 32):
            panels.append(node)
            value = torch.arange(1024).reshape(32, 32) + 1024 * len(panels) - 1023
            if node in repeated:
                value = value[:1].expand(32, 32)
        else:
            value = other(node)
        numbered[node] = value
        return value

    return panels, number


def _written(cell):
    """The exponent call whose result one i32 cell holds, or the cell itself when the host made its number."""
    made = []

    def place(node):
        if _moves(node):
            return node.target(*torch.fx.node.map_arg(node.args, place), **node.kwargs)
        made.append(node)
        return torch.full(node.meta["val"].shape, len(made) - 1)

    source = made[int(place(cell))]
    # The quantizer multiplies a peak by whether it is there, which the power of two sees itself.
    if source.target == torch.ops.aten.mul.Tensor:
        peak, there = source.args
        if (getattr(peak, "target", None) == _PEAK and getattr(there, "target", None) == torch.ops.aten.ne.Scalar
                and there.args == (peak, vector_capture.ABSENT)):
            return peak
    return cell


def _layout(nodes):
    """Return the layout calls that make the given values, in program order."""
    found, pending = set(), list(nodes)
    while pending:
        node = pending.pop()
        if _moves(node) and node not in found:
            found.add(node)
            pending += node.all_input_nodes
    return sorted(found)


def _blocks(lanes, turns=False):
    """Cut a tile of lane numbers into rows of blocks that each read one box of one tile, or return None.

    A lane number is 1 + 1024 * tile + 32 * row + column. Zero is padding, below and to the right alone. A tile
    whose elements move within their lanes, as after a transpose, gives None. So does one with two boxes of one
    panel, which are a permutation, or two heads that lie in one panel. With turns the rows may come in any order.
    """
    height, width = int((lanes[:, 0] > 0).sum()), int((lanes[0] > 0).sum())
    first = lanes[:height, :width] - 1
    if not height * width or (lanes > 0).sum() != height * width or first.min() < 0:
        return None
    rows = [r for r in range(height) if not r or first[r, 0] - first[r - 1, 0] != 32
            or first[r, 0] // 1024 != first[r - 1, 0] // 1024] + [height]
    columns = [c for c in range(width) if not c or first[0, c] - first[0, c - 1] != 1 or not first[0, c] % 32] + [width]
    blocks = [[(int(first[r, c]), below - r, right - c) for c, right in zip(columns, columns[1:])]
              for r, below in zip(rows, rows[1:])]
    if _turns(blocks) and not (turns and len(blocks[0]) == 1):
        return None
    spelled = torch.cat([torch.cat([lane + 32 * torch.arange(tall)[:, None] + torch.arange(wide)
                                    for lane, tall, wide in row], 1) for row in blocks])
    return blocks if torch.equal(spelled, first) else None


def _turns(blocks):
    """Whether a tile takes two boxes of one panel."""
    read = [block[0] // 1024 for row in blocks for block in row]
    return len(set(read)) != len(read)


def _whole(blocks):
    """Whether a tile is one tile of its sources from its top left corner, so that no host call makes it."""
    return len(blocks) == len(blocks[0]) == 1 and not blocks[0][0][0] % 1024


def _stranded(nodes, dead, kept, number, own=()):
    """Whether the layout calls in nodes, once the readers in dead are gone, leave a value without a reader.

    Lowering drops a call that nothing reads. So each producing panel outside kept, and each layout value of
    a site outside own with lanes that no panel holds, keeps a reader.
    """
    def gone(node):
        # A layout call goes with its last reader.
        if node not in dead and _moves(node) and all(gone(user) for user in node.users):
            dead.add(node)
        return node in dead

    for node in reversed(nodes):
        if gone(node) and (node.name not in own and number(node).min() < 0 or any(
                arg.op == "call_function" and not _moves(arg) and arg.meta["val"].shape == (32, 32)
                and arg not in kept and all(gone(user) for user in arg.users) for arg in node.all_input_nodes)):
            return True
    return False


class _Plan(typing.NamedTuple):
    """How the calls of one lane site run on the panels that hold one operand."""
    slot: int  # the operand that lies on panels
    panels: list  # the panels that hold it, with one new call each
    others: list  # for each of them the other operand, a panel, or the (elements, blocks) of a tile to put together
    seconds: list  # the old tiles of the other operand
    results: list  # for each old call the blocks of the new results that hold its value
    prepared: list  # the layout calls that made the old operands
    cuts: bool  # whether the host cuts tiles for it
    turns: bool  # whether a tile takes two boxes of one panel, which are cuts too
    beside: dict  # the lanes of each value that hold another word then, since nobody reads them
    spans: dict  # for each panel of a row over several tiles, the panels of the row and its place among them


def _plan(owners, values, words, calls, returned):
    """Decide whether one site's sums, products, or ReLUs run on the panels that hold an operand.

    The site cut its operands into tiles of its own. When each lane of one operand lies on a producing panel,
    and once, the site can run on those panels, whatever layout lies between. The other operand is the panel
    that already holds the same lanes, or it is put together from its tiles. Return None when lanes move within
    a tile, when an operand comes after the first call, when a value would lose its last reader, or when a call
    reads what an old one made of padding, since the new one makes something else there. A row or a whole value is no
    tile, so its call stays.
    """
    if any(arg.meta["val"].shape != (32, 32) for call in calls for arg in call.args[:2]
           if isinstance(arg, torch.fx.Node)):
        return None
    own = owners[calls[0].name]
    panels, number = _numbers(values)
    reduces = _reduces(calls[0])
    operands = 1 if reduces else sum(isinstance(arg, torch.fx.Node) for arg in calls[0].args[:2])
    for slot in range(operands):
        firsts = [_read(call, slot) for call in calls]
        held = torch.stack([number(node) for node in firsts]).reshape(-1)
        lanes = held[held > 0]
        used = ((lanes - 1) // 1024).unique().tolist()
        if (any(_moves(node) for node in firsts) and held.min() >= 0 and len(lanes)
                and len(lanes.unique()) == len(lanes) and _same_nans(firsts, calls)):
            break
    else:
        return None
    seconds = [call.args[1 - slot] for call in calls] if operands == 2 else []
    place = torch.zeros(1024 * len(panels) + 1, dtype=torch.long)
    place[lanes] = torch.nonzero(held > 0).reshape(-1) + 1  # for each panel lane, where it lies in the old tiles
    spans = {}
    if reduces:  # Each row of a panel must hold a row of the old tiles from its start, and the word 0 beside it.
        spelled = isinstance(calls[0].args[0], (list, tuple))
        width, heads, groups = calls[0].args[2] if spelled else 32, {}, {}
        count = math.ceil(width / 32)
        # For each call, which tiles its rows span, and in the place of which of them it writes.
        places = [(heads.setdefault(tuple(call.args[0][:count]) if spelled else call, len(heads)),
                   call.args[4] if spelled else 0) for call in calls]
        for k in used:
            tile, panel = place[1024 * k + 1:1024 * k + 1025].reshape(32, 32), panels[k]
            rows = tile[:, 0] > 0
            starts = tile[rows, 0] - 1
            sources = [places[i] for i in (starts // 1024).tolist()]
            if len({index for _, index in sources}) != 1:
                return None
            index = sources[0][1]
            real = torch.arange(32) < width - 32 * index
            whole = (tile[:, :1] + torch.arange(32)) * real
            if (tile[~rows].any() or (starts % 32).any() or not torch.equal(tile[rows], whole[rows])
                    or words(panel)[rows][:, ~real].any()):
                return None
            # The panels of one row hold the same rows of the same old tiles in the same places.
            key = *rows.tolist(), *(head for head, _ in sources), *(starts % 1024 // 32).tolist()
            groups.setdefault(key, {})[index] = panel
        if any(len(group) != count for group in groups.values()):
            return None
        spans = {panel: ([group[i] for i in range(count)], index)
                 for group in groups.values() for index, panel in group.items()}
    rank = torch.zeros(len(panels), dtype=torch.long)
    rank[used] = torch.arange(len(used))  # for each panel, which new call runs on it
    # For each lane of the old tiles, where it lies in the new results.
    back = torch.where(held > 0, 1024 * rank[(held - 1).clamp(min=0) // 1024] + (held - 1) % 1024 + 1, 0)
    results = [_blocks(tile, True) for tile in back.reshape(-1, 32, 32)]
    others = []
    if seconds:
        other = torch.stack([number(node) for node in seconds]).reshape(-1)
        for k in used:
            tile = place[1024 * k + 1:1024 * k + 1025].reshape(32, 32)
            wanted = other[tile[tile > 0] - 1]
            panel = panels[(int(wanted.max()) - 1) // 1024] if wanted.max() > 0 else None
            if panel is not None and torch.equal(wanted, number(panel)[tile > 0]):
                others.append(panel)
            else:  # The same elements on the same lanes are one tile.
                others.append(((tuple(wanted.tolist()), tuple((tile > 0).reshape(-1).tolist())), _blocks(tile, True)))
    gathered = [other for other in others if isinstance(other, tuple)]
    if (any(calls[0] < node for node in firsts + seconds)
            or any(blocks is None for blocks in results) or any(blocks is None for _, blocks in gathered)):
        return None
    kept = [panels[k] for k in used] + [other for other in others if not isinstance(other, tuple)]
    if _stranded(_layout(firsts if gathered else firsts + seconds), set(calls), kept, number, own):
        return None
    # A result put together from boxes has the word 0 beside them. One that is a panel has what the call makes there of
    # the panel. A reduction masks the columns beside its rows, so only whole rows differ then.
    changed = {}
    for call, tile, blocks in zip(calls, held.reshape(-1, 32, 32) == 0, results):
        rows = tile[:, :1].expand(32, 32) if reduces else tile
        changed[call] = rows if _whole(blocks) else tile & (words(call) > 0)
    beside = _beside(changed, words, returned)
    if beside is None:
        return None
    made = results + [blocks for _, blocks in gathered]
    return _Plan(slot, [panels[k] for k in used], others, seconds, results, _layout(firsts + seconds),
                 not all(map(_whole, made)), any(map(_turns, made)), beside, spans)


def _retile(graph, signature, owners, calls, plan, start):
    """Run one site's calls on the panels of its plan.

    Each call moves next to the panel that feeds it, so no host step stays between them. Each old result is
    put together from the new ones, so every reader keeps its value.
    """
    aten, own, made = torch.ops.aten, owners[calls[0].name], []

    def call(target, *args):
        node = graph.call_function(target, args)
        node.meta = dict(calls[0].meta, val=target(*torch.fx.node.map_arg(args, lambda n: n.meta["val"])))
        made.append(node)
        return node

    def gather(blocks, sources):
        # A site crops the padding of its tiles, so the top left box of a tile is that tile.
        if _whole(blocks):
            return sources[blocks[0][0][0] // 1024]
        rows = []
        for row in blocks:
            parts = []
            for lane, tall, wide in row:
                part = sources[lane // 1024]
                for dim, first, size in ((0, lane % 1024 // 32, tall), (1, lane % 32, wide)):
                    if size != 32:
                        part = call(aten.slice.Tensor, part, dim, first, first + size)
                parts.append(part)
            rows.append(parts[0] if len(parts) == 1 else call(aten.cat.default, parts, 1))
        tile = rows[0] if len(rows) == 1 else call(aten.cat.default, rows, 0)
        tall, wide = tile.meta["val"].shape
        return tile if (tall, wide) == (32, 32) else call(aten.pad.default, tile, [0, 32 - wide, 0, 32 - tall])

    with graph.inserting_before(calls[0]):
        shared, fresh = {}, []
        for panel, other in zip(plan.panels, plan.others or [()] * len(plan.panels)):
            if isinstance(other, tuple) and other:
                key, blocks = other
                other = shared.get(key) or shared.setdefault(key, gather(blocks, plan.seconds))
            first = calls[0].args[0]
            if isinstance(first, (list, tuple)):
                row, index = plan.spans[panel]
                args = [*row, *first[len(row):]], *calls[0].args[1:4], index
            else:
                args = (panel, *([other] if plan.others else []))[::-1 if plan.slot else 1]
            fresh.append(graph.call_function(calls[0].target, (*args, *calls[0].args[len(args):])))
            fresh[-1].meta = dict(calls[0].meta)
        results = [gather(blocks, fresh) for blocks in plan.results]
    gone = {old.name for old in calls}
    for old, node in zip(calls, results):
        _replace(signature, old, node)
        graph.erase_node(old)
    for node in reversed(plan.prepared):
        if owners[node.name] is own and not node.users:
            gone.add(node.name)
            graph.erase_node(node)
    own[:] = [name for name in own if name not in gone] + [node.name for node in fresh + made]
    owners.update({node.name: own for node in fresh + made})
    # Lowering launches the device calls that follow each other. So each new call follows its panel, and the
    # layout that the host still owes it comes as early as its operands exist.
    last = start
    for node in _layout(arg for node in fresh for arg in node.all_input_nodes):
        # A layout call of another site moves when its operands exist already.
        if owners[node.name] is own or not last < max(node.all_input_nodes):
            last = max(last, *node.all_input_nodes)
            last.append(node)
            last = node
    behind = {}  # The calls of a row over several tiles read the same panels, and each follows the one before it.
    for node in fresh:
        # A ReLU already on this panel moves with it.
        for node in (node, *(user for user in node.users if user.target in _LANES and user.all_input_nodes == [node])):
            where = max(last, *node.all_input_nodes)
            behind.get(where, where).append(node)
            if plan.spans:
                behind[where] = node
            last = node if where is last else last


def _lay(steps, value):
    """Run layout calls of _KEEPS on another value of the same shape."""
    for node in steps:
        value = node.target(value, *node.args[1:])
    return value


def _undo(steps, value):
    """Take a value that layout calls of _KEEPS laid out back to where it was. Every copy of an element is the same."""
    for node in reversed(steps):
        shape = node.args[0].meta["val"].shape
        if node.target == torch.ops.aten.permute.default:
            dims = [d % len(shape) for d in node.args[1]]
            value = value.permute([dims.index(d) for d in range(len(shape))])
        else:
            if node.target == torch.ops.aten.expand.default:
                value = value[tuple(slice(size) for size in (1,) * (value.ndim - len(shape)) + tuple(shape))]
            value = value.reshape(shape)
    return value


def _trade(graph, signature, owners, number, calls, late):
    """Let the sum, product, ReLU, or PACK of one site trade places with the layout beside it, and say whether it did.

    For a layout L that keeps every word, L(f(x, y)) is f(L(x), L(y)). So a site on host values alone runs after the
    layout, on the tiles that a device call reads. Where L takes each element once, f(L(x), y) is L(f(x, M(y))), where
    M undoes L. So a site that reads a value of Atlas runs before the layout, on the tiles that Atlas made, unless each
    of its own tiles is put together from boxes of them, which _plan does. Neither takes more tiles than the site had.
    A ReLU or a static PACK of a whole value has the tiles that other calls read of it. Zero stays zero in both.
    A site that cuts a part of an operand stays, and a warning names it. The capture has checked that a site joins whole
    results. Only a PACK that is cut into tiles joins none, since a product reads them, so it stays.
    """
    from .export_capture import _crop, _split

    aten, own, (target, args) = torch.ops.aten, owners[calls[0].name], (calls[0].target, calls[0].args)
    count = sum(isinstance(arg, torch.fx.Node) for arg in args)
    single, most = getattr(calls[0].meta["val"], "shape", ()) != (32, 32), len(calls)  # A call may return a tuple.
    if target not in ((*_LANES, _PACK) if single else _LANES) or any(
            (call.target, call.args[count:]) != (target, args[count:]) for call in calls):
        return False
    if single:
        relu = torch.ops.atlas_contract.relu_bf16.default
        made = _through(calls[0], lambda user: _moves(user) or user.target in (_PACK, relu))
        most = sum(any(user not in made for user in value.users) for value in made)
    result, operands, traded = calls[0], [], None
    while not single and (user := next(iter(result.users), None)) and user.name in own and user.target in (
            aten.cat.default, aten.slice.Tensor):
        result = user
    for whole in args[:count]:
        while not single and whole.name in own and whole.target in (aten.slice.Tensor, aten.pad.default):
            whole = whole.args[0]
        operands.append(whole)

    def fits(steps, node):
        shape = node.meta["val"].shape
        return steps and len(shape) == 2 and math.prod(math.ceil(size / 32) for size in shape) <= most

    def run(*wholes):
        return _crop([target(*tiles, *args[count:]) for tiles in zip(*map(_split, wholes))], wholes[0].shape)

    if late.intersection(operands):
        for slot, node in enumerate(operands):
            steps = []
            while node.target in _KEEPS and node.meta["val"].numel() == node.args[0].meta["val"].numel():
                steps.insert(0, node)
                node = node.args[0]
            if (fits(steps, node) and (single or any(_blocks(number(call.args[slot])) is None for call in calls))
                    and all((blocks := _blocks(box)) and _whole(blocks)
                            for row in number(node).split(32) for box in row.split(32, 1))):
                traded = [*operands[:slot], node, *operands[slot + 1:]], [result], lambda *wholes: [
                    _lay(steps, run(*(value if i == slot else _undo(steps, value) for i, value in enumerate(wholes))))]
                break
    else:
        node, steps = result, []
        while len(node.users) == 1 and (user := next(iter(node.users))).target in _KEEPS:
            node = user
            steps.append(node)
        if fits(steps, node):
            traded = operands, [node, result], lambda *wholes: [
                made := run(*(_lay(steps, value) for value in wholes)), _undo(steps, made)]
    if traded is None:
        return False
    for at, whole in enumerate(() if single else operands):  # The new calls must read what the old ones read.
        lanes = number(whole).reshape(-1, whole.meta["val"].shape[-1])
        lanes = torch.nn.functional.pad(lanes, (0, -lanes.shape[1] % 32, 0, -lanes.shape[0] % 32))
        tiles = [tile for row in lanes.split(32) for tile in row.split(32, 1)]
        if len(tiles) != len(calls) or not all(map(torch.equal, tiles, (number(call.args[at]) for call in calls))):
            warnings.warn(f"the site of {calls[0].name} keeps its place, since it cuts a part of {whole.name}")
            return False
    sources, olds, function = traded
    dead = {*calls, *_layout([result, *(arg for call in calls for arg in call.all_input_nodes)])}
    trace = make_fx(function, pre_dispatch=True)(*(node.meta["val"] for node in sources)).graph
    copies = dict(zip((node for node in trace.nodes if node.op == "placeholder"), sources))
    with graph.inserting_before(calls[0]):
        news = graph.graph_copy(trace, copies)
    made = [copies[node] for node in trace.nodes if node.op == "call_function"]
    for old, new in zip(olds, news):
        _replace(signature, old, new)
    for node in sorted(dead, reverse=True):
        if node.name in own and not node.users:
            own.remove(node.name)
            graph.erase_node(node)
    own += [node.name for node in made]
    owners.update((node.name, own) for node in made)
    late.update(made)
    return True


def _runs(node):
    """Whether Atlas runs a call. All of aten runs on the host but the multiply that restores a product. One tensor of
    a call that returns several is where that call runs."""
    while node.target is operator.getitem:
        node = node.args[0]
    return node.op == "call_function" and (not str(node.target).startswith("aten.") or (
        node.target == torch.ops.aten.mul.Tensor and str(getattr(node.args[0], "target", "")) == _PRODUCT))


def _cost(graph):
    """Count the device steps that wait for each other, the bytes that cross to or from the host, and the host calls."""
    steps, crossed = {}, {}
    for node in graph.nodes:
        waits = [steps[arg] + (_runs(node) and not _runs(arg)) for arg in node.all_input_nodes]
        steps[node] = max([int(_runs(node)), *waits])
        crossed.update((arg, arg.meta["val"].nbytes) for arg in node.all_input_nodes if _runs(arg) != _runs(node))
    hosts = sum(node.op == "call_function" and node.target not in _LANES for node in graph.nodes)
    return max(steps.values()), sum(crossed.values()), hosts


def _sink_pooled(graph, owners):
    """Make each tile of a pooled convolution just before the first maximum that reads it, so that few are held."""
    pooled, names = set(), {}
    for node in reversed(list(graph.nodes)):
        if (node.op == "call_function" and not _moves(node) and node.users and node.target != _LARGEST
                and all(user.target == _LARGEST or user in pooled for user in node.users)):
            names.setdefault((id(owners[node.name]), node.target), []).append(node.name)
            min(node.users).prepend(node)
            pooled.add(node)
    # Decomposition numbers the calls of one target in their order, so they take their names again in the new one.
    ordered = [(node, names[id(owners[node.name]), node.target]) for node in graph.nodes if node in pooled]
    for node, left in ordered:
        node.name = left.pop()


def panelize(program, origins, shape=None):
    """Move each PACK and ReLU onto its panels, and let each sum, product, and ReLU run on the panels before it.

    Run after the reload walk has checked the slices, zeros, and bias. The
    original and distributed graphs have the same user arguments and results. A shape says that the program returns
    the panels of one result of that shape.
    Return where each element of a value that no longer has a join is on its panels, for check_sites.
    """
    inputs, outputs = program.graph_signature.input_specs, program.graph_signature.output_specs
    held, changed = {**program.constants, **program.state_dict}, {spec.target for spec in outputs}
    constants = {i.arg.name: held[i.target] for i in inputs if i.target in held and i.target not in changed}

    def panelized(cut, turn, trade):
        graph, sites = copy.deepcopy(program.graph), {site: list(calls) for site, calls in origins.items()}
        _, *found = _panelize(graph, copy.deepcopy(program.graph_signature), constants, sites, cut, turn, trade, shape)
        return _cost(graph), *found

    def choose(trade):
        # The host cuts tiles for a lane site only when it gets no more calls for it in the whole program.
        more, cutting, turning, traded = panelized(True, False, trade)
        less = panelized(False, False, trade)[0] if cutting else more
        cut = more[-1] <= less[-1]
        kept = (f"sites {sorted(cutting)} keep their tiles, since on the panels before them the host would make "
                f"{more[-1]} calls for {less[-1]}")
        return more if cut else less, cut, traded, turning, kept

    # All sites that can trade places do so, or none does. They do when fewer device steps wait for each other in the
    # whole program or fewer bytes cross, and neither rises. The host may get more layout calls.
    cost, cut, trade, turning, kept = choose(True)
    if trade:
        plain, *others = choose(False)
        if cost[:2] == plain[:2] or cost[0] > plain[0] or cost[1] > plain[1]:
            cost, (cut, trade, turning, kept) = plain, others
    # Rows of heads in turn are many boxes of few panels. All such sites run on their panels, whatever the host calls,
    # when fewer device steps wait for each other then and no more bytes cross.
    turn = False
    if turning:
        turned, *_ = panelized(True, True, trade)
        if turned[0] < cost[0] and turned[1] <= cost[1]:
            cut = turn = True
            if turned[-1] > cost[-1]:
                warnings.warn(f"sites {sorted(turning)} run on the panels of heads in turn, where the host makes "
                              f"{turned[-1]} calls for {cost[-1]}")
    if not cut:
        warnings.warn(kept)
    joined, *_ = _panelize(program.graph, program.graph_signature, constants, origins, cut, turn, trade, shape)
    program.graph_module.recompile()
    return joined


def _panelize(graph, signature, constants, origins, cut, turn, trade, shape):
    """Rewrite one graph for panelize. Give the lane sites for which the host cuts tiles and those with heads in turn,
    which stay as they are without cut and turn, and say whether a site traded places. Without trade no site does."""
    aten = torch.ops.aten
    pack = torch.ops.atlas_contract.pack_fp8.default
    relu = torch.ops.atlas_contract.relu_bf16.default
    tile = torch.ops.merlin_contract.tile.default
    owners = {name: calls for calls in origins.values() for name in calls}
    targets = {node.name: node.target for node in graph.nodes}
    # A site that is layout alone is the model's own, so the lanes that it pads are values.
    values = {name for calls in origins.values() if all(targets[n] in _LAYOUT for n in calls) for name in calls}

    def distribute(op, values, *, before=False):
        calls = owners[op.name]
        calls.remove(op.name)
        for value in values:
            # Keep the layout operations together and each lane next to its tile.
            where = graph.inserting_before(next(iter(value.users))) if before else graph.inserting_after(value)
            with where:
                result = graph.call_function(op.target, (value, *op.args[1:]))
            result.meta = dict(op.meta, val=value.meta["val"].to(op.meta["val"].dtype))
            calls.append(result.name)
            owners[result.name] = calls
            value.replace_all_uses_with(result, delete_user_cb=lambda user: user is not result)
        _replace(signature, op, op.args[0])
        graph.erase_node(op)

    def results(value):
        # A fanout must keep its original, unclamped operand.
        if len(value.users) != 1:
            return []
        if value.target in (aten.reshape.default, aten.permute.default, aten.slice.Tensor):
            return results(value.args[0])
        if value.target == aten.cat.default:
            children = [results(v) for v in value.args[0]]
            return [panel for row in children for panel in row] if all(children) else []
        contract = torch.ops.atlas_contract
        if value.target in (contract.bias_bf16.default, contract.mul_bf16.default, contract.sub_bf16.default) or (
                value.target == aten.mul.Tensor and value.args[0].target == tile):
            return [value]
        return []

    def cancel(node):
        """Read past a call and the next one that undoes it, while each site keeps a call."""
        inner = node.args[0]
        if inner.target != node.target or min(len(owners[n.name]) for n in (inner, node)) == 1:
            return
        source = inner.args[0]
        if any(getattr(node.meta["val"], key) != getattr(source.meta["val"], key) for key in ("shape", "dtype")):
            return
        _replace(signature, node, source)
        for dead in (node, inner):
            if not dead.users:
                owners[dead.name].remove(dead.name)
                graph.erase_node(dead)

    for node in list(graph.nodes):
        # A BF16 value that one site widens to FP32 and the next rounds again needs neither cast when its words hold
        # no NaN but 0x7fc0, the word that the reference rounding writes. A torch cast alone can write 0xffff. Casts of
        # the model between the two change nothing else.
        if node.target == aten._to_copy.default and _rounds(node):
            inner = node.args[0]
            while _casts(inner) and _casts(inner.args[0]):
                inner = inner.args[0]
            if inner.target == node.target and inner.meta["val"].dtype == torch.float32 and _one_nan(inner.args[0]):
                node.replace_input_with(node.args[0], inner)
                cancel(node)
    # A power of two counts an absent exponent as 0 itself, so it reads each exponent where Atlas wrote it.
    for node in [node for node in graph.nodes if node.target == _POWER]:
        node.args = tuple(_written(arg) for arg in node.args)
    for node in reversed(list(graph.nodes)):
        if not node.users and node.target in (*_LAYOUT, aten.mul.Tensor, aten.ne.Scalar):
            owners[node.name].remove(node.name)
            graph.erase_node(node)
    # late holds each call of Atlas and each host call that reads one, directly or through others. The host makes every
    # other value before Atlas starts.
    late, sites, traded, (_, number) = set(), {}, False, _numbers(values)
    for node in graph.nodes if trade else ():
        if node.target == aten.view.default:  # A trade may leave its operand in another order in memory.
            node.target = aten.reshape.default
        elif node.target == aten.flatten.using_ints:
            node.target, node.args = aten.reshape.default, (node.args[0], [*node.meta["val"].shape])
        if _runs(node) or node.op == "call_function" and late & {*node.all_input_nodes}:
            late.add(node)
        if node.op == "call_function" and not _moves(node) and (node.all_input_nodes or node.users):
            sites.setdefault(id(owners[node.name]), []).append(node)
    for op in list(graph.nodes):
        # A site trades places before a ReLU or a PACK after it moves onto its tiles.
        if (calls := sites.pop(id(owners.get(op.name)), None)):
            traded |= _trade(graph, signature, owners, number, calls, late)
        if op._erased:
            continue
        if op.target == pack:
            # One static exponent means every slice uses the same scale. Zero packs to zero.
            if all(user.target == tile for user in op.users):
                continue
            source = op.args[0]
            layout, panels = set(), []
            pending = list(op.users)
            while pending:
                node = pending.pop()
                if node.target not in (aten.pad.default, aten.slice.Tensor, aten.reshape.default):
                    raise ValueError("expected padding and slices before window tiles")
                layout.add(node)
                if all(user.target == tile for user in node.users):
                    panels.append(node)
                else:
                    pending.extend(node.users)
            for node in sorted(layout):  # in program order
                node.meta["val"] = node.meta["val"].to(torch.bfloat16)
                op.prepend(node)
            distribute(op, panels, before=True)
            while source.target == aten.reshape.default and all(user in layout for user in source.users):
                layout, source = {source}, source.args[0]
            if source.target == relu and all(user in layout for user in source.users):
                distribute(source, panels, before=True)
        elif op.target == relu and (panels := results(op.args[0])) not in ([], [op.args[0]]):
            distribute(op, panels)
    lanes, joined = {}, {}
    start = [node for node in graph.nodes if node.op == "placeholder"][-1]
    for node in graph.nodes:
        if node.target in _LANES or _reduces(node):
            # The new calls of a group are all like its first one, so its calls differ in nothing but their tiles, and
            # for a row in the place where they write.
            if isinstance(node.args[0], (list, tuple)):
                fixed = tuple(node.args[0][math.ceil(node.args[2] / 32):]), *node.args[1:4], *node.args[5:]
            else:
                fixed = tuple(torch.fx.Node if isinstance(arg, torch.fx.Node) else arg for arg in node.args)
            lanes.setdefault((id(owners[node.name]), node.target, fixed), []).append(node)
    names, cutting, turning = {id(calls): site for site, calls in origins.items()}, set(), set()
    grades, words = _words(values, constants)
    for node in graph.nodes:
        if node.op == "call_function" and isinstance(node.meta["val"], torch.Tensor):
            words(node)  # in program order, so that no call waits for a long chain before it
    for (site, *_), calls in lanes.items():
        plan = _plan(owners, values, words, calls, _returned(graph, shape))
        if plan and plan.cuts:
            (turning if plan.turns else cutting).add(names[site])
        # A plan that cuts no tile gives the host no call, so it needs no comparison.
        if plan and (cut or not plan.cuts) and (turn or not plan.turns):
            grades.update({node: words(node).masked_fill(lanes, 2) for node, lanes in plan.beside.items()})
            _retile(graph, signature, owners, calls, plan, start)
    # The first of several places that return one panel keeps the most rows.
    kept = {node: rows for node, rows, _ in reversed(_returned(graph, shape))}
    # A tile that starts with the one row of a value and is padding below it takes that row 32 times when each reader
    # works on each row alone, up to where the host crops. Then the panels after it hold the row 32 times too, and a
    # layout that repeats the row over the rows of another operand gives a panel that Atlas has already.
    (_, number), repeated = _numbers(values), set()
    for node in list(graph.nodes):
        if node.target != aten.pad.default or _writes(node, values):
            continue
        row, size = node.args[0], node.meta["val"].shape
        tiles = [node] if size == (32, 32) else list(node.users)
        if (len(size) == 2 and size[0] == 32 and row.meta["val"].shape == (1, size[1])
                and all(tile.meta["val"].shape == (32, 32) and _moves(tile) for tile in tiles)
                and _padded(tiles, None, 1, number, kept) is not None):
            with graph.inserting_before(node):
                rows = graph.call_function(aten.expand.default, (row, [*size]))
            rows.meta = dict(node.meta, val=row.meta["val"].expand(size))
            owners[rows.name] = owners[node.name]
            owners[node.name][owners[node.name].index(node.name)] = rows.name
            node.replace_all_uses_with(rows)
            graph.erase_node(node)
    _, number = _numbers(values, repeated)
    for node in graph.nodes:
        if (node.op == "call_function" and not _moves(node) and getattr(node.meta["val"], "shape", None) == (32, 32)
                and _alike(node, repeated, number)):
            repeated.add(node)
    # A tile that is one whole producing panel is that panel, whoever reads it. So is a tile of its first rows and
    # columns over padding, when no reader can tell the padding of the panel. Atlas clears it for a PACK or an exponent.
    panels, number = _numbers(values, repeated)
    cleared, ones, (_, known) = {}, {}, _words(values, constants)

    def clear(tile, panel, size):
        """Multiply a panel by one on its first rows and columns and by zero elsewhere, as its reader needs it."""
        own = owners[tile.name]

        def call(where, target, *args, **kwargs):
            with graph.inserting_after(where):
                node = graph.call_function(target, args, kwargs)
            shape = size if target == aten.full.default else (32, 32)
            node.meta = dict(tile.meta, val=panel.meta["val"].new_empty(shape))
            own.append(node.name)
            owners[node.name] = own
            return node

        if size not in ones:
            whole = call(start, aten.full.default, [*size], 1.0, dtype=torch.bfloat16)
            ones[size] = call(whole, aten.pad.default, whole, [0, 32 - size[1], 0, 32 - size[0]])
        if (panel, size) not in cleared:
            cleared[panel, size] = call(panel, torch.ops.atlas_contract.mul_bf16.default, panel, ones[size])
        return cleared[panel, size]

    for node in list(graph.nodes):
        if node.op == "call_function" and isinstance(node.meta["val"], torch.Tensor):
            known(node)  # after the tiles before it gave way to their panels
        if (_moves(node) and node.users and node.meta["val"].shape == (32, 32)
                and (first := int(number(node)[0, 0])) > 0):
            panel, tile = panels[(first - 1) // 1024], number(node)
            size = int((tile[:, 0] > 0).sum()), int((tile[0] > 0).sum())
            real = (torch.arange(32)[:, None] < size[0]) & (torch.arange(32) < size[1])
            if (torch.equal(tile, number(panel) * real) and torch.equal(tile > 0, real)
                    and node.meta["val"].dtype == panel.meta["val"].dtype and _same_nans([node], node.users)
                    and not _stranded(_layout([node]), {node}, [panel], number)):
                readers, reached, (rows, columns) = list(node.users), [], size
                if not real.all():
                    grade, masked = known(panel), all(user.target in _MASKED for user in readers)
                    if (grade[~real] <= masked).all() or not grade[:rows, columns:].any() and (
                            reached := _padded([node], panel, rows, number, kept)) is not None:
                        pass  # The panel holds the word 0 there too, or no reader tells the padding apart.
                    elif masked:
                        panel = clear(node, panel, size)
                    else:
                        continue
                _replace(signature, node, panel)
                for reader in reached or readers:  # The reference checks the domain of the real lanes.
                    real = rows, 32 if reached else columns
                    reader.meta["real"] = [*map(min, real, reader.meta.get("real", real))]
    # When all tiles of a joined row lie in one part, they are cut from it and do not wait for the others. The join goes
    # when nothing else reads it. An expand or a slice that the model wrote is a site, and keeps its value.
    for node in list(graph.nodes):
        if (node.target != aten.expand.default or node.name in values or node.args[0].target != aten.cat.default
                or any(part.meta["val"].ndim != 2 for part in node.args[0].args[0])):
            continue
        (cat, size), first = node.args, 0
        (parts, *dim), tiles = cat.args, [user for user in node.users if user.users]
        if len(size) != 2 or dim not in ([1], [-1]) or any(
                user.target != aten.slice.Tensor or user.name in values or user.args[1] != 1 for user in node.users):
            continue
        for part in parts:
            width = part.meta["val"].shape[1]
            if tiles and all(first <= tile.args[2] and tile.args[3] <= first + width for tile in tiles):
                break
            first += width
        else:
            continue
        (panels, number), alone = _numbers(values), len(cat.users) == 1
        # Lowering drops a call that nothing reads. So the join stays when it is all that reads a call of Atlas, or a
        # layout that is not folded below, since it is off the panels.
        stays, gone, pending = alone and owners[cat.name] != [cat.name], {cat}, [*parts] if alone else []
        while pending and not stays:
            other = pending.pop()
            if other is not part and other.op == "call_function" and set(other.users) <= gone:
                stays = not _moves(other) or bool(number(other).min() <= 0)
                gone.add(other)
                pending += other.all_input_nodes
        if stays:
            continue
        for tile in list(node.users):
            if tile in tiles:
                tile.args = node, 1, tile.args[2] - first, tile.args[3] - first
            else:
                owners[tile.name].remove(tile.name)
                graph.erase_node(tile)
        node.args = part, [size[0], width]
        node.meta["val"] = part.meta["val"].expand(size[0], width)
        if alone:
            names, places, before = [], [], 0
            for part in parts:
                lanes = number(part)
                if lanes.min() > 0:
                    used, index = ((lanes - 1) // 1024).unique(return_inverse=True)
                    places.append(before + 1024 * index + (lanes - 1) % 1024 + 1)
                    names += [panels[k].name for k in used.tolist()]
                    before += 1024 * len(used)
                else:  # The part has its words itself.
                    places.append(before + torch.arange(lanes.numel()).reshape(lanes.shape) + 1)
                    names.append(part.name)
                    before += lanes.numel()
            joined[id(owners[cat.name])] = names, torch.cat(places, 1)
            owners[cat.name].remove(cat.name)
            graph.erase_node(cat)
    # A cast to FP32 and back changes no word but a NaN. When every reader of the rounded value masks these, the
    # layout between the casts moves the BF16 words themselves.
    for node in [node for node in graph.nodes if _rounds(node)]:
        moved = _through(node, _moves)
        wide = [call for call in _layout([node]) if call.meta["val"].dtype == torch.float32]
        if (all(v in wide or v.meta["val"].dtype == torch.bfloat16 for call in (*wide, node) for v in call.all_input_nodes)
                and all(user in wide or user is node for call in wide for user in call.users)
                and not any(call.target == aten.pad.default and len(call.args) > 2 for call in wide)
                and all(user in moved or user.target in _MASKED and user.args[0] in moved
                        for call in moved for user in call.users)):
            for call in {*wide, *moved}:
                if call.target == aten.view.default:  # A cast makes a copy without gaps, and a slice of the words has some.
                    call.target = aten.reshape.default
            for call in (*wide, node):
                call.meta["val"] = call.meta["val"].to(torch.bfloat16)
                if _casts(call):
                    _replace(signature, call, call.args[0])
    # A layout call that nothing reads any more is folded. check_sites puts the value of its site together
    # from the panels and the element numbers returned here.
    final = {id(owners[node.name]): node for node in graph.nodes if node.name in owners}
    for node in reversed(list(graph.nodes)):
        if _moves(node) and not node.users:
            site = owners[node.name]
            if final[id(site)] is node:
                panels, number = _numbers(values)
                if number(node).min() <= 0:
                    continue
                lanes = number(node) - 1
                used, index = (lanes // 1024).unique(return_inverse=True)
                joined[id(site)] = ([panels[k].name for k in used.tolist()], 1024 * index + lanes % 1024 + 1)
            site.remove(node.name)
            graph.erase_node(node)
    layouts, repeated, chains, signs, whole, (_, number) = {}, {}, {}, {}, {}, _numbers(values)
    for node in graph.nodes:
        if node.target == _PEAK:  # The calls of one chain share one list.
            chains[node] = chains[node.args[1]] if len(node.args) > 1 else []
            chains[node].append(node.args[0])
    for chain in {id(chain): chain for chain in chains.values()}.values():
        content = b"".join(number(tile).contiguous().numpy().tobytes() for tile in chain)
        sign = signs.setdefault(content, len(signs))
        whole.update((node, sign) for tile in chain for node in (tile, *tile.all_input_nodes))
    for node in list(graph.nodes):
        if (node.target == aten.slice.Tensor and len(node.args) == 4 and node.args[1] == 0
                and 0 <= node.args[2] < node.args[3] <= node.args[0].meta["val"].shape[0]):
            # Rows of tiles that hold the same lanes of one source and the same padding are taken once, for example one
            # row for all rows, or a key that heads share. Lowering merges equal exponent calls, and an image runs a
            # chain straight, so rows that an exponent reads are taken once only when their whole chains are equal.
            source, _, first, stop = node.args
            rows = number(source)[first:stop].numpy().tobytes()
            same = repeated.setdefault((source, rows, whole.get(node)), first)
            node.args = (source, 0, same, same + stop - first)
        # Lowering shares equal layout calls, for example when two lanes split one operand.
        if node.target in (aten.reshape.default, aten.expand.default, aten.pad.default, aten.slice.Tensor):
            shared = layouts.setdefault((node.target, str(node.args), str(node.kwargs)), node)
            if shared is not node and len(owners[node.name]) > 1:
                _replace(signature, node, shared)
                owners[node.name].remove(node.name)
                graph.erase_node(node)
    for node in list(graph.nodes):
        # Lowering cancels a reshape that the next one undoes, so no host region can return it.
        if node.target == aten.reshape.default:
            cancel(node)
    for node in graph.nodes:
        # Rows that repeat are taken once now, so the host repeats a value only as often as its tiles reach: up to the
        # largest end of a slice, and every slice keeps its bounds. A shorter value may have other strides, so only
        # layout calls and calls of Atlas may read it, which see no storage. The value of a site that is layout alone is
        # checked, and stays whole.
        if (node.target != aten.reshape.default or (made := node.args[0]).target != aten.expand.default
                or len(made.users) > 1 or {node.name, made.name} & values or any(
                    user.target != aten.slice.Tensor or len(user.args) != 4 or user.args[1] != 0
                    or min(user.args[2:]) < 0 for user in node.users)):
            continue
        source, whole, value = made.args[0], made.meta["val"], node.meta["val"]
        shape = [1] * (whole.ndim - source.meta["val"].ndim) + [*source.meta["val"].shape]
        first = next((i for i, size in enumerate(whole.shape[:-1]) if size > 1), None)
        if (not whole.numel() or first is None or shape[first] > 1 or value.ndim != 2
                or value.shape[1] != whole.shape[-1]):
            continue
        moved = _through(made, _moves)
        if not all(user in moved or _runs(user) for call in moved for user in call.users):
            continue
        rows = math.prod(whole.shape[first + 1:-1])
        copies = min(whole.shape[first], math.ceil(max(user.args[3] for user in node.users) / rows))
        made.args = source, [*whole.shape[:first], copies, *whole.shape[first + 1:]]
        node.args = made, [-1, value.shape[1]]
        for call in sorted(moved):
            args = torch.fx.node.map_arg(call.args, lambda arg: arg.meta["val"])
            call.meta["val"] = call.target(*args, **call.kwargs)
    _sink_pooled(graph, owners)
    graph.lint()
    calls = [n.name for n in graph.nodes if n.op == "call_function"]
    if (any(not names and id(names) not in joined for names in origins.values())
            or sorted(calls) != sorted(name for names in origins.values() for name in names)):
        raise ValueError("each source site must keep its own calls")
    return {site: joined[id(calls)] for site, calls in origins.items() if id(calls) in joined}, cutting, turning, traded


def check_sites(replay, captured, lineage, joined):
    """Return the source sites whose logical value differs between the captured program and the untouched export.

    A value whose join panelize erased is put together from its panels. A PACK, or a ReLU on the panels of a
    contraction, has no logical value of its own. Its reader shows an error in it.
    """
    def key(value):
        # Leading dimensions are layout, and the export spells an E4M3 code as a byte.
        dtype = torch.uint8 if value.dtype == torch.float8_e4m3fn else value.dtype
        return value.numel(), value.shape[-1:], dtype

    def wide(value):
        # A site whose cast is gone holds the BF16 value that its export widens.
        return value.float() if value.dtype == torch.bfloat16 else value

    owners = {name: site for site, calls in lineage.items() for name in calls}
    held, last = {}, {}
    for at, (node, value) in enumerate(captured.env.items()):
        if isinstance(value, torch.Tensor) and node.name in owners:
            site, value = owners[node.name], wide(value)
            values = held.setdefault(site, {})
            if not str(node.target).startswith("aten."):
                values.clear()  # Only layout after the last contract call holds the result.
                last[site] = at
            values[key(value)] = value
    panels = {node.name: value for node, value in captured.env.items()}
    order = {name: at for at, name in enumerate(panels)}
    for site, (names, number) in joined.items():
        # A ReLU that a PACK takes onto its tiles has no value. Its last call reads the panels, so it comes after them.
        if last.get(site, -1) > max(map(order.get, names)):
            continue
        value = wide(torch.cat([panels[name].reshape(-1) for name in names])[number - 1])
        held.setdefault(site, {})[key(value)] = value
    sites = {n: wide(v) for n, v in replay.env.items() if n.name in lineage and isinstance(v, torch.Tensor)}
    find = {n: held.get(n.name, {}).get(key(v)) for n, v in sites.items()}

    # A clamp works on each word alone, so panelize may put it before layout. A trade makes a flatten a reshape first.
    # The value itself is clamped only where nothing else reads it. It may be the export's or its clamp, as a whole.
    relus, early = (torch.ops.aten.relu.default, torch.ops.atlas_contract.relu_bf16.default), set()
    for node in reversed(list(replay.env)):
        if all(user.target in relus or user in early and (
                _moves(user) or user.target == torch.ops.aten.flatten.using_ints) for user in node.users):
            early.add(node)

    def same(node, value):
        return torch.equal(*(v.contiguous().reshape(-1).view(torch.uint8) for v in (find[node], value)))

    def differs(node, value):
        if find[node] is None:  # Only a value left on panels, or on parts of them, has nothing to compare.
            return any(v.ndim != 2 or max(v.shape) > 32 for v in held.get(node.name, {}).values())
        return not (same(node, value) or node in early and same(node, value.masked_fill(value.signbit(), 0)))

    return [n.name for n, v in sites.items() if differs(n, v)]
