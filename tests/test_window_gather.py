"""Atlas packs an image once and gathers the windows of a convolution from its codes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from atlas_mlir.deploy import deploy, Refusal
from atlas_mlir.deploy_placed import gather_ports, gathered, PlacedStages, region_differences, taken_over
from atlas_mlir.toolchain import bin_dir, data_root
from atlas_mlir.torchao import activate
from atlas_mlir_native import export_capture, launch_link, virtual_gather, window_moves
from atlas_mlir_native.virtual_gather import Spread, Window
from atlas_mlir_native.window_moves import pack_before_windows
from merlin.compiler.frontend import ir
from merlin.compiler.interface.functions import emit_function
from merlin.compiler.interface.moves import REGION
from merlin.contracts import isa, load_design
from xdsl.dialects.builtin import DictionaryAttr, StringAttr
from xdsl.rewriter import Rewriter
from atlas_mlir import deploy_placed, deployment_link, image_graph
from atlas_mlir.image_graph import _runs, _to_plan, image_capacity
from merlin.compiler.placement.outlined import dispatches
from frozen_image import exact
from test_frozen_units import SmolVLMWithExpertModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import compile as native  # noqa: E402

design = load_design(os.environ["MERLIN_OOT_DESIGN"])

BASE, SCALE = 0x90000000, 121
LIMITS = 245760, 65536, 2048  # as virtual_gather.limits
# 9 by 14 pixels in tiles of 3 by 5, some of which lack one or two lines or columns. A window has 36 codes.
SPREAD = Window(3, (17, 15), (4, 3), (2, 1), (1, 0), (1, 1), (2, 1),
                Spread((3, 5), (4, 4), (5, 4), (4, 0, 9, 14, 1, 13, 2, 3, 19, 5, 6, 11, 18, 7, 8, 10, 15, 12, 17, 16)))


def pack(value, scale):
    """The operations of a PACK of one tile with a fixed exponent byte."""
    return emit_function(design, "pack_fp8", value, scale)


def gather(directory, window, dense=True, *, packed=False):
    """Compile the image of one window shape and return its words and ports."""
    virtual, abi = virtual_gather.program("forward", BASE, window, SCALE, dense, LIMITS, packed=packed)
    abi["geometry"] = {"input_base": BASE}
    (directory / "virtual.mlir").write_text(virtual)
    subprocess.run([bin_dir(ROOT) / "atlas-opt", "virtual.mlir", "--atlas-compile=mxu-pack-relayout=false", "-o",
                    "machine.mlir"], cwd=directory, check=True)
    return subprocess.check_output([bin_dir(ROOT) / "atlas-emit", "--raw-le32", "machine.mlir"], cwd=directory), abi


@pytest.mark.parametrize("window", [
    Window(3, (11, 14), (2, 3), (2, 3), (0, 2), (2, 1)),  # every number of one axis differs from the other's
    Window(40, (6, 7), (3, 3), (1, 1), (0, 0), (1, 1)),   # 360 codes in a window, 12 tiles in a band
    Window(1, (40, 40), (5, 5), (2, 2), (0, 0), (1, 1)),  # an image of two tiles, and a last band that is not full
    Window(11, (32, 32), (5, 5), (1, 1), (2, 2), (1, 1), single=True),  # the word loop would not fit
    SPREAD,
    Window(5, (7, 45), (2, 3), (1, 2), (1, 0), (1, 1), (0, 2), cut=True),  # 35 lines in two by two tiles
    Window(32, (49, 49), (3, 3), (2, 2), (1, 1), (1, 1), cut=True),  # an image of more than half of the slots
    Window(1, (215, 304), (1, 1), (2, 1), (9, 1), (3, 1), (9, 0)),  # most words beside those of its codes
    Window(256, (23, 13), (1, 2), (1, 1), (2, 0), (1, 1), (9, 0), cut=True),  # most words for its channels
])
@pytest.mark.parametrize("dense", [True, False], ids=["host", "image"])
def test_every_code_reaches_its_place(tmp_path, window, dense):
    _checked_gather(tmp_path, window, dense)


def _checked_gather(tmp_path, window, dense=True):
    image, abi = gather(tmp_path, window, dense)
    assert window.fits(LIMITS) and len(image) // 4 <= window.words
    native.check_gather(design, image, abi, window, SCALE)
    # A launch can move the image, since it can follow the path to each of its transfers.
    walked = launch_link._walk(image, abi, design)
    assert len(walked) == len(abi["inputs"]) + len(abi["outputs"])
    return image, abi


def test_gather_packs_a_range_that_would_exceed_vmem():
    slot, tile = launch_link.SLOT_BYTES, virtual_gather.CODES
    wide, packed = len(launch_link.KEPT) // slot, len(launch_link.KEPT) // tile
    for count, step in ((wide, slot), (wide + 1, tile), (packed, tile), (packed + 1, slot)):
        window = Window(1, (count, 32), (1, 1), (1, 1), (0, 0), (1, 1))
        _, abi = virtual_gather.program("forward", BASE, window, SCALE, True, LIMITS, packed=True)
        start = abi["loop"]["output_base"]
        assert abi["loop"]["output_bytes"] == count * step
        assert [p["address"] for p in abi["outputs"]] == [start + i * step for i in range(count)]


def test_a_flatten_with_only_a_lui_stays_with_its_gather(tmp_path):
    count = len(launch_link.KEPT) // launch_link.SLOT_BYTES + 3
    window = Window(1, (count, 32), (1, 1), (1, 1), (0, 0), (1, 1))
    flat = Window(1, (2, 16), (2, 16), (1, 1), (0, 0), (1, 1), cut=True, column_major=True)

    def image(form, packed=False):
        code, abi = gather(tmp_path, form, packed=packed)
        return SimpleNamespace(code=code, abi=abi), None

    images = {"gather": image(window), "flatten": image(flat)}
    args = ", ".join(f"%x{i}: tensor<32x32xbf16>" for i in range(window.tiles[0]))
    names = ", ".join(f"%x{i}" for i in range(window.tiles[0]))
    ins = ", ".join(["tensor<32x32xbf16>"] * window.tiles[0])
    tile = "tensor<32x32xf8E4M3FN>"
    outs = ", ".join([tile] * count)
    calls = list(ir.entry_function(ir.parse(f"""
func.func private @gather({ins}) -> ({outs})
func.func private @flatten({tile}) -> {tile}
func.func @forward({args}) -> {tile} {{
  %g:{count} = func.call @gather({names}) : ({ins}) -> ({outs})
  %last = func.call @flatten(%g#{count - 1}) : ({tile}) -> {tile}
  func.return %last : {tile}
}}""")).body.block.ops)[:-1]
    moves = {}
    groups = launch_link.launch_groups(calls, images, 1 << 17, design, moves)
    assert BASE in moves["flatten"][0]
    assert groups == [calls]
    trial = {"gather": image(window, packed=True)}
    assert not launch_link.keeps_gathers(calls, images, trial, 1 << 17, design, ())


def test_the_limits_of_an_image_are_those_of_the_design_and_the_native_compiler():
    assert virtual_gather.limits(design) == LIMITS


def test_a_spread_is_read_from_the_numbers_of_its_tiles():
    plain, numbers = replace(SPREAD, spread=None), SPREAD.numbers()
    assert virtual_gather._spread(plain, numbers) == SPREAD
    # A row more, a row less, and two rows that trade places are no spread of these windows.
    for wrong in ((0, 12, numbers[0, 3]), (0, 3, 0 * numbers[0, 3]), (8, slice(0, 2), numbers[8, [1, 0]])):
        tile, row, value = wrong
        other = numbers.copy()
        other[tile, row] = value
        found = virtual_gather._spread(plain, other)
        assert found is None or not (other == found.numbers()).all()


@pytest.mark.parametrize("channels,size,dense", [(8, (8, 8), True), (11, (13, 15), False), (32, (32, 32), True)])
def test_word_gather_transposes_four_pixels_at_a_time(tmp_path, channels, size, dense):
    window = Window(channels, size, (3, 3), (1, 1), (1, 1), (1, 1))
    image, abi = _checked_gather(tmp_path, window, dense)
    words = [word for word, in struct.iter_unpack("<I", image)]
    names = [isa.decode(design.isa["instructions"], word)[0] for word in words]
    assert not {"LB", "LBU", "SB"}.intersection(names)
    assert names.count("VTRPOSE_XLU") == window.tiles[2]
    if not dense:
        # Undo one edge correction. A word crossing a line will leak a neighbouring pixel.
        words[names.index("SH")] = 0x13
        with pytest.raises(ValueError, match="of the gather image differ"):
            native.check_gather(design, struct.pack(f"<{len(words)}I", *words), abi, window, SCALE)


def test_a_shifted_window_is_refused(tmp_path):
    # Both shapes have 48 windows of 27 codes. They differ in the side that the zeros stand on.
    window, other = (Window(3, (8, 8), (3, 3), (1, 1), pad, (1, 1)) for pad in ((1, 0), (0, 1)))
    image, abi = _checked_gather(tmp_path, window)
    with pytest.raises(ValueError, match="2 tiles of the gather image differ from the windows of its body"):
        native.check_gather(design, image, abi, other, SCALE)


def test_a_gather_without_one_of_its_vector_stores_is_refused(tmp_path):
    """The clears of the codes and of the padded image, and the PACK. VMEM holds no zeros when the program starts."""
    window = Window(3, (11, 14), (2, 3), (2, 3), (0, 2), (2, 1))
    image, abi = gather(tmp_path, window)
    modes = design.isa["instructions"]
    words = [word for word, in struct.iter_unpack("<I", image)]
    stores = [n for n, word in enumerate(words) if isa.decode(modes, word)[0] == "VSTORE"]
    assert len(stores) == 3
    for store in stores:
        image = struct.pack(f"<{len(words)}I", *words[:store], 0x13, *words[store + 1:])  # ADDI x0, x0, 0
        with pytest.raises(ValueError, match="of the gather image differ"):
            native.check_gather(design, image, abi, window, SCALE)


def test_codes_move_one_by_one_if_the_word_loop_does_not_fit():
    form = Window(11, (32, 32), (5, 5), (1, 1), (2, 2), (1, 1))
    assert form.horizontal and not form.fits(LIMITS) and replace(form, single=True).fits(LIMITS)
    module = windows((11, 32, 32), kernel=5)
    before = len(packs(module))
    assert pack_before_windows(module, LIMITS) == 1 and len(packs(module)) == form.tiles[0] < before


def windows(size, kernel=3, *, stride=1, crop=None, dense=False, count=None):
    """A program that packs the first COUNT tiles of the padded windows of a BF16 image of SIZE, or of its first rows."""
    channels, height, width = size
    high, pad, depth = crop or height, kernel // 2, channels * kernel ** 2
    lines, side = ((n - 1) // stride + 1 for n in (high, width))  # the padding keeps the size at STRIDE one
    pixels = lines * side
    image, part, room, all_ = (f"tensor<1x{channels}x{'x'.join(map(str, shape))}xbf16>" for shape in (
        (height, width), (high, width), (high + 2 * pad, width + 2 * pad), (kernel, kernel, lines, side)))
    rows, columns = (-(-n // 32) * 32 for n in (pixels, depth))
    matrix, tile = f"tensor<{rows}x{columns}xbf16>", "tensor<32x32xbf16>"
    places = [(row, column) for row in range(0, rows, 32) for column in range(0, columns, 32)][:count]
    dims = "d0, d1, d2, d3, d4, d5"
    text = "\n".join([
        f"func.func @f(%x: {image}) -> ({', '.join([tile] * len(places))}) {{",
        f"%part = tensor.extract_slice %x[0, 0, 0, 0] [1, {channels}, {high}, {width}] [1, 1, 1, 1] : {image} to {part}",
        "%zero = arith.constant 0.0 : bf16",
        f"%room = arith.constant dense<0.0> : {room}" if dense else f"%room = tensor.splat %zero : {room}",
        f"%padded = tensor.insert_slice %part into %room[0, 0, {pad}, {pad}] [1, {channels}, {high}, {width}] [1, 1, 1, 1]"
        f" : {part} into {room}",
        f"%any = tensor.empty() : {all_}",
        f"%all = linalg.generic {{indexing_maps = [affine_map<({dims}) -> (d0, d1, d2 + d4 * {stride}, d3 + d5 * {stride})>,"
        f" affine_map<({dims}) -> ({dims})>], iterator_types = [{', '.join(['\"parallel\"'] * 6)}]}}"
        f" ins(%padded : {room}) outs(%any : {all_}) {{",
        f"^bb0(%value: bf16, %unused: bf16): linalg.yield %value : bf16 }} -> {all_}",
        f"%lines = tensor.collapse_shape %all [[0, 1, 2, 3], [4, 5]] : {all_} into tensor<{depth}x{pixels}xbf16>",
        f"%other = tensor.empty() : tensor<{pixels}x{depth}xbf16>",
        f"%turned = linalg.transpose ins(%lines : tensor<{depth}x{pixels}xbf16>)"
        f" outs(%other : tensor<{pixels}x{depth}xbf16>) permutation = [1, 0]",
        f"%blank = tensor.splat %zero : {matrix}",
        f"%matrix = tensor.insert_slice %turned into %blank[0, 0] [{pixels}, {depth}] [1, 1]"
        f" : tensor<{pixels}x{depth}xbf16> into {matrix}",
        *(f"%t{n} = tensor.extract_slice %matrix[{row}, {column}] [32, 32] [1, 1] : {matrix} to {tile}"
          for n, (row, column) in enumerate(places)),
        f"return {', '.join(f'%t{n}' for n in range(len(places)))} : {', '.join([tile] * len(places))} }}"])
    module = ir.parse(text)
    entry = ir.entry_function(module)
    end, codes = entry.body.block.last_op, []
    for value in end.operands:
        ops = pack(value, SCALE)
        entry.body.block.insert_ops_before(ops, end)
        codes.append(ops[-1].results[0])
    end.operands = codes
    entry.function_type = type(entry.function_type).from_lists(
        list(entry.function_type.inputs), [value.type for value in codes])
    module.verify()
    return module


@pytest.mark.parametrize("dense", [False, True])
def test_the_padding_is_a_splat_or_a_dense_constant(dense):
    module = windows((3, 20, 20), dense=dense)
    assert len(packs(module)) == 13 and pack_before_windows(module, LIMITS) == 1 and len(packs(module)) == 2


def test_an_image_with_more_tiles_than_its_windows_is_packed_first():
    module = windows((32, 20, 20), kernel=1, stride=2)
    assert len(packs(module)) == 4 and pack_before_windows(module, LIMITS) == 1 and len(packs(module)) == 13


@pytest.mark.parametrize("module", [
    lambda: windows((1, 64, 32), crop=6),       # two tiles hold the image, and its windows read one of them
    lambda: windows((4, 16, 20), count=9),      # a window of 36 codes takes two tiles
], ids=["cropped", "odd"])
def test_windows_that_no_image_gathers_stay_as_they_are(module):
    module = module()
    text = ir.print_generic(module)
    assert pack_before_windows(module, LIMITS) == 0 and ir.print_generic(module) == text


def trade_the_last_two(patch, name):
    """Break one part of the rewrite, so that the last two tiles or codes of an image trade places."""
    kept, end = getattr(window_moves, name), slice(-2, None)

    def broken(first, *rest):
        if name == "_joined":
            return kept([*first[:-2], *first[end][::-1]], *rest)
        found = kept(first, *rest)
        return [*found[:-2], *found[end][::-1]]
    patch.setattr(window_moves, name, broken)


@pytest.mark.parametrize("name", ["_cut", "_joined"])
def test_two_tiles_of_an_image_that_trade_places_are_refused(monkeypatch, name):
    trade_the_last_two(monkeypatch, name)
    with pytest.raises(ValueError, match="the moves of the codes differ"):
        pack_before_windows(windows((3, 32, 32)), LIMITS)


class _Conv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class _Shared(torch.nn.Module):
    """Two convolutions that read one image, and one that reads two images side by side."""

    def __init__(self):
        super().__init__()
        self.near, self.far = (torch.nn.Conv2d(2, 8, size, padding=size // 2) for size in (3, 5))
        self.both = torch.nn.Conv2d(4, 8, 3, padding=1)

    def forward(self, x, y):
        return (self.near(x) + self.far(x) + self.both(torch.cat((x, y), 1))).flatten(1)


class _Row(torch.nn.Module):
    """A convolution of one tile to one row of pixels, whose windows take three tiles."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 32, (32, 3), padding=(0, 1))

    def forward(self, x):
        return self.conv(x.reshape(1, 1, 32, 32)).reshape(32, 32).t()


class _Residual(torch.nn.Module):
    """A convolution whose image an addition also reads, in the same tiles, without packing them."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)

    def forward(self, x):
        return self.conv(x) + x


class _Pooled(torch.nn.Module):
    """A convolution before a maximum, which reads tiles of pixels that lie apart, in the order of the maxima."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 4, 5, stride=2, padding=1)
        self.pool = torch.nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.conv(x))


class _Lines(torch.nn.Module):
    """A convolution of the tiles of a ReLU, which hold lines of the image."""

    def __init__(self, channels=4):
        super().__init__()
        self.conv = torch.nn.Conv2d(channels, 8, 3, padding=1)

    def forward(self, x):
        return self.conv(torch.nn.functional.relu(x))


def _deploy(path, build, shapes, spoil=None):
    """Deploy a model, and also return its imported program before the PACKs trade places with the windows.

    SPOIL changes the marks of every fixture. The deploy has to compare each gather with the captured program.
    """
    activate()
    from scripts.tile_flow import hw_fixtures
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    programs, compared, gathered = [], [], deploy_placed.gathered

    def trade(module, limits):
        programs.append(ir.print_generic(module))
        count = pack_before_windows(module, limits)
        if spoil:
            spoil([op for op in ir.entry_function(module).walk() if REGION in op.attributes])
        return count

    def compare(nodes, env, regions, moves, raw, size):
        compared.append(bool(moves))
        return gathered(nodes, env, regions, moves, raw, size)

    with torch.random.fork_rng(devices=[]), pytest.MonkeyPatch.context() as patch:
        torch.manual_seed(17)
        cases = [tuple(torch.randn(shape, dtype=torch.bfloat16) for shape in shapes) for _ in range(2)]
        assert export_module(lambda: build().bfloat16(), cases, cases, algo="atlas_v1_awq_tile_static",
                             out_dir=path / "source")["ok"]
        make_bundle_manifest(path / "source")
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        hw_fixtures.main(["--bundle", str(path / "source"), "--out", str(path / "source/hw"), "--units", "mxu1",
                          "--threads", "1", "--no-compile"])
        patch.setattr(export_capture, "pack_before_windows", trade)
        patch.setattr(deploy_placed, "gathered", compare)
        if spoil:  # A new process would not see the changes that this one makes to its modules.
            patch.setattr(deployment_link, "worker_pool", ThreadPoolExecutor)
            # xDSL builds the region of a linalg.copy with a hook that two threads break for the whole process.
            patch.setattr(image_graph, "worker_pool", lambda workers: ThreadPoolExecutor(1))
            loads, load = ThreadPoolExecutor(1), torch.export.load  # Torch refuses two loads at a time in one process.
            patch.setattr(torch.export, "load", lambda path: loads.submit(load, path).result())
        root = deploy(path / "source", out=path / "deployment")
    placed = json.loads((root / "kit/qualification/check.json").read_text())["placed"]
    assert any(compared) == bool(placed["moves_on_atlas"])
    return root, programs[0]


@pytest.fixture(scope="module")
def deployed(tmp_path_factory):
    return _deploy(tmp_path_factory.mktemp("conv"), _Conv, [(1, 3, 20, 20)])


def packs(module):
    return [op for op in ir.entry_function(module).body.block.ops
            if any(str(getattr(value.type, "element_type", "")) == "f8E4M3FN" for value in op.results)
            and ir.op_name(op) == "linalg.generic" and "bf16" in str(op.operands[0].type)]


def test_a_fixed_pack_trades_places_with_the_windows(deployed):
    module = ir.parse(deployed[1])
    assert len(packs(module)) == 13  # 400 windows of 27 elements
    assert pack_before_windows(module, LIMITS) == 1 and len(packs(module)) == 2  # 1,200 elements of the image
    assert pack_before_windows(module, LIMITS) == 0
    marks = [op.attributes[REGION].data for op in ir.entry_function(module).walk() if REGION in op.attributes]
    assert sorted(k for row in marks if "outputs" in row for k in row["outputs"].get_values()) == list(range(13))


def test_packs_with_two_exponents_stay_behind_the_windows(deployed):
    module = ir.parse(deployed[1])
    last = packs(module)[-1]
    Rewriter.replace_op(last, pack(last.inputs[0], 99))
    text = ir.print_generic(module)
    assert len(packs(module)) == 13 and pack_before_windows(module, LIMITS) == 0 and ir.print_generic(module) == text


def test_a_small_convolution_deploys_in_one_launch_with_its_windows_on_atlas(deployed):
    for root in (deployed[0], deployed[0] / "fixtures/1"):
        record, = exact(root)
        placed = record["placed"]
        assert record["positive"]["launch_count"] == 1 and not placed["host_ops"]
        assert {"im2col", "permute"} <= {op["site"] for op in placed["moves_on_atlas"]}
        assert placed["gathers"] == {"marked": 1, "placed": 1, "refused": []}
        # The host turns the output straight from the ports of the launch.
        driver = (root / "kit/application/handoff/capsule_combined.c").read_text()
        tiles = driver.split("atlas_turned_tile tiles[] = {{")[1].split("}};")[0].split("}, {")
        assert all(int(tile.split(", ")[0]) for tile in tiles)


@pytest.mark.parametrize("order", [(0, 1), (1, 0), (0, 0)])
def test_a_gather_takes_each_tile_from_the_port_of_its_place(deployed, tmp_path, order):
    context = json.loads((deployed[0] / "lowered/forward/context.json").read_text())
    source, = (path for path in (deployed[0] / "compiled").glob("*/slice.mlir")
               if native.checked_input(path, context)[-2] is not None)
    module = ir.parse(source.read_text())
    block = ir.entry_function(module).body.block
    calls = [next(iter(value.uses)).operation for value in block.args]
    for call, port in zip(calls, order, strict=True):
        call.operands = [block.args[port]]
    (tmp_path / "slice.mlir").write_text(ir.print_generic(module))
    if order == (0, 1):
        assert native.checked_input(tmp_path / "slice.mlir", context)[-2] is not None
        return
    with pytest.raises(ValueError, match="each on the port of its place"):
        native.checked_input(tmp_path / "slice.mlir", context)


def test_the_host_gathers_the_windows_if_the_placement_refuses_them(tmp_path):
    def spoil(marked):
        for op in marked:
            op.attributes[REGION] = DictionaryAttr(op.attributes[REGION].data | {"sha256": StringAttr("0" * 64)})

    root, program = _deploy(tmp_path, _Conv, [(1, 3, 12, 12)], spoil)
    assert (root / "fixtures/1/shared-lowered.json").is_file()  # The second fixture takes the program of the first one.
    for folder in (root, root / "fixtures/1"):
        record, = exact(folder)
        placed, model = record["placed"], (folder / "capture/bundle/forward/model.mlir").read_text()
        assert {"im2col", "permute"} <= {op["site"] for op in placed["host_ops"]} and not placed["moves_on_atlas"]
        assert (placed["gathers"]["marked"], placed["gathers"]["placed"]) == (1, 0)
        assert ["copy other elements" in reason for reason in placed["gathers"]["refused"]] == [True]
        assert len(packs(ir.parse(model))) == len(packs(ir.parse(program)))


class _Late(torch.nn.Module):
    """One tile of the image comes from a later device step than the other."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 8, 3, padding=1)

    def forward(self, x, y):
        relu = torch.nn.functional.relu
        return self.conv(torch.cat((relu(x), relu(torch.clamp(relu(y), max=1.5)))).reshape(1, 1, 64, 32))


class _Equal(torch.nn.Module):
    """Two images that are equal and not one value, which lowering makes one."""

    def __init__(self):
        super().__init__()
        self.first, self.second = (torch.nn.Conv2d(1, 8, 3, padding=1) for _ in range(2))

    def forward(self, x):
        return self.first(torch.nn.functional.relu(x)) + self.second(torch.nn.functional.relu(x))


@pytest.mark.parametrize("build, shapes, count", [(_Late, [(32, 32)] * 2, 1), (_Equal, [(1, 1, 32, 32)], 2)])
def test_the_host_gathers_the_windows_if_no_image_can_hold_their_packs(tmp_path, build, shapes, count):
    root, _ = _deploy(tmp_path, build, shapes)
    for record in exact(root, root / "fixtures/1"):
        gathers, reasons = record["placed"]["gathers"], record["placed"]["gathers"]["refused"]
        assert (gathers["marked"], gathers["placed"], len(reasons)) == (count, 0, count)
        assert {*reasons} == {"no image can hold a gather with all the PACKs of its codes"}
        assert not record["placed"]["moves_on_atlas"]


class _Chain(torch.nn.Module):
    """One host region makes an image, cuts it, and makes a second image from it."""

    def __init__(self):
        super().__init__()
        self.first, self.second = (torch.nn.Conv2d(3, 8, 3, padding=1) for _ in range(2))

    def forward(self, x):
        image = torch.clamp(x, max=1.5)
        return self.first(image) + self.second(torch.clamp(image, min=-1.0))


def test_an_image_that_its_own_host_region_reads_again_is_gathered(tmp_path):
    root, _ = _deploy(tmp_path, _Chain, [(1, 3, 12, 12)])
    for record in exact(root, root / "fixtures/1"):
        assert record["placed"]["gathers"] == {"marked": 2, "placed": 2, "refused": []}


class _BesideHeads(torch.nn.Module):
    """A convolution of an image of two tiles, and an attention whose exponents run on Atlas."""

    def __init__(self):
        super().__init__()
        self.conv, self.attn = torch.nn.Conv2d(1, 8, 3, padding=1), SmolVLMWithExpertModel()
        self.linears = torch.nn.ModuleList(torch.nn.Linear(32, 32, bias=False) for _ in range(3))

    def forward(self, x, y):
        image = torch.nn.functional.relu(x)
        heads = (linear(y).view(1, 32, 1, 32) for linear in self.linears)
        y = self.attn.eager_attention_forward(None, 1, 32, *heads)
        return self.conv(image.reshape(1, 1, 64, 32)), y


def test_a_gather_keeps_its_packs_when_a_power_of_two_stands_between_them(tmp_path):
    """The capture puts the PACKs side by side, so this test moves one. The planned order brings them together again."""
    def part(marked):
        join, = (op for op in marked if op.name == "tensor.concat")
        lane = join.operands[0].owner
        *_, power = (op for op in lane.parent.ops if any(str(v.type) == "tensor<1x1xi32>" for v in op.operands))
        for op in (*(v.owner for v in lane.operands[1:]), lane):
            op.detach()
            power.parent.insert_op_before(op, power)

    root, _ = _deploy(tmp_path, _BesideHeads, [(64, 32), (32, 32)], part)
    capacity = image_capacity(design)
    for order, packs in ((None, 1), (capacity, 2)):
        rows = dispatches(_to_plan(root / "lowered/forward/interface.mlir", order))
        (first, end), = (run for run in _runs(rows, capacity) if rows[run[1] - 1].is_move)
        assert end - first == packs + 1
    for record in exact(root, root / "fixtures/1"):
        assert record["placed"]["gathers"] == {"marked": 1, "placed": 1, "refused": []}


def test_a_gather_that_lost_its_marks_is_refused(tmp_path):
    def spoil(marked):
        for op in marked:
            del op.attributes[REGION]

    with pytest.raises(Refusal, match="the capture marks 1 gathers, 0 are placed"):
        _deploy(tmp_path, _Conv, [(1, 3, 12, 12)], spoil)


def test_a_gather_whose_packs_trade_places_is_refused(tmp_path):
    """The marks name what the moves copy, not the PACKs that they read, so only the values show this change."""
    def spoil(marked):
        join = next(op for op in marked if len({value.owner for value in op.operands}) == 2 and op.name == "tensor.concat")
        join.operands = join.operands[::-1]

    with pytest.raises(ValueError, match="differs from the prepared one: .*'cpu_golden_bit_exact': .False"):
        _deploy(tmp_path, _Conv, [(1, 3, 20, 20)], spoil)


class _Masked(_Conv):
    """No output shows which codes the windows hold."""

    def forward(self, x):
        return torch.clamp(super().forward(x), min=1e3), torch.clamp(x, max=1.5)


def test_packs_that_read_the_tiles_of_each_other_are_refused_without_an_output_that_shows_it(tmp_path):
    def spoil(marked):
        join = next(op for op in marked if len({value.owner for value in op.operands}) == 2 and op.name == "tensor.concat")
        first, last = (value.owner for value in join.operands)
        first.operands, last.operands = [last.operands[0], *first.operands[1:]], [first.operands[0], *last.operands[1:]]

    with pytest.raises(Refusal, match="linked host boundaries differ from the captured program in .*'atlas_image_0'"):
        _deploy(tmp_path, _Masked, [(1, 3, 20, 20)], spoil)


@pytest.mark.parametrize("planned", [True, False])
@pytest.mark.parametrize("reason, fallback", [
    ("timed out after 17s", True),
    ("exit 1: Atlas capacity error: no room (budget=imem, limit=1, used=2)", True),
    ("exit 1: error: no room (budget=imem, limit=1, used=2)", False),
    ("exit 1: error: bad operand | 1:1: error: no room (budget=imem, limit=1, used=2)", False),
    ("exit 1: error: timed out after 17s", False),
])
def test_only_a_packed_trial_may_time_out_or_run_out_of_room(deployed, tmp_path, monkeypatch, planned, reason, fallback):
    compiled = deployed[0] / "compiled"
    group, = (g for g in json.loads((compiled / "image-graph.json").read_text())["groups"] if g.get("moves"))
    source = compiled / group["symbol"] / "slice.mlir"
    selection = {tuple(range(len(group["indices"]))): "atlas_image_0"}
    attempts = []

    def compile_trial(root, path, out, *, context, **kwargs):
        packed = json.loads(context.read_text()).get("atlas_pack_gathers", False)
        attempts.append(packed)
        if packed:
            raise RuntimeError(reason)
        native.compile_image(path, context, out, bin_dir(ROOT))

    monkeypatch.setattr(image_graph, "can_pack", lambda tiles: True)
    monkeypatch.setattr(image_graph, "compile_oot", compile_trial)
    out = tmp_path / "linked"

    def link():
        image_graph.link(source, out, design=design, design_path=Path(os.environ["MERLIN_OOT_DESIGN"]),
                         context=deployed[0] / "lowered/forward/context.json", timeout=17,
                         selection=None if planned else selection)

    if fallback:
        link()
        program = "compiled/program.bin"
        assert (out / "atlas_image_0" / program).read_bytes() == (source.parent / program).read_bytes()
    else:
        with pytest.raises(RuntimeError) as error:
            link()
        assert str(error.value) == reason
    assert attempts == [False, True]


def test_the_compiler_runs_the_check_of_a_gather(deployed, tmp_path, monkeypatch):
    context = deployed[0] / "lowered/forward/context.json"
    source, = (path for path in (deployed[0] / "compiled").glob("*/slice.mlir")
               if native.checked_input(path, json.loads(context.read_text()))[-2] is not None)
    calls, check = [], native.check_gather
    monkeypatch.setattr(native, "check_gather", lambda *args: calls.append(args) or check(*args))
    native.compile_image(source, context, tmp_path / "image", bin_dir(ROOT))
    (_, image, _, window, _), = calls
    record = json.loads((tmp_path / "image/compile.json").read_text())
    assert sha256(image).hexdigest() == record["device_image"]["sha256"] and window.tiles == (2, 13, 1)


def test_a_launch_ends_before_its_gathers_reach_the_cycles_that_it_may_take(deployed, monkeypatch):
    context = json.loads((deployed[0] / "lowered/forward/context.json").read_text())
    source, = (path for path in (deployed[0] / "compiled").glob("*/slice.mlir")
               if native.checked_input(path, context)[-2] is not None)
    abi = json.loads((source.parent / "compiled/abi.json").read_text())
    images = {"gather": (SimpleNamespace(code=b"code", abi=abi), None)}
    entry = ir.entry_function(ir.parse(source.read_text()))
    ins, outs = (", ".join(map(str, kinds)) for kinds in (entry.function_type.inputs, entry.function_type.outputs))
    names = [f"%x{n}" for n in range(len(entry.function_type.inputs))]
    call = f"func.call @gather({', '.join(names)}) : ({ins}) -> ({outs})"
    count = len(entry.function_type.outputs)
    calls = list(ir.entry_function(ir.parse(f"""
func.func private @gather({ins}) -> ({outs})
func.func @forward({', '.join(f'{name}: {kind}' for name, kind in zip(names, entry.function_type.inputs))}) -> () {{
  %a:{count} = {call}
  %b:{count} = {call}
  func.return
}}""")).body.block.ops)[:-1]
    monkeypatch.setattr(launch_link, "_can_move", lambda *_: (set(), 0))
    for limit, sizes in ((2 * abi["loop"]["cycles"] + 1, [2]), (2 * abi["loop"]["cycles"], [1, 1])):
        monkeypatch.setattr(launch_link, "IMAGE_MAX_CYCLES", limit)
        assert [len(group) for group in launch_link.launch_groups(calls, images, 1 << 17, None)] == sizes


def test_the_comparison_of_a_gather_needs_no_host_call(tmp_path, monkeypatch):
    """The rows of the image are one tile, and no call folds away. The host still permutes the product of every
    convolution, so this deploy does not show its records of those calls to the check."""
    bind = PlacedStages._bind

    def without_hosts(self, *args):
        invoke = bind(self, *args)
        return lambda arguments, trace: invoke(arguments, (trace[0], []))
    monkeypatch.setattr(PlacedStages, "_bind", without_hosts)
    root, _ = _deploy(tmp_path, _Row, [(32, 32)])  # This asserts that the gather was compared.
    assert json.loads((root / "kit/qualification/check.json").read_text())["placed"]["gathers"]["placed"] == 1


def test_only_operations_with_captured_calls_are_taken_over():
    planned = [{"site": site} for site in ("im2col", "flatten", "both", "neg")]
    lineage = {"im2col": ["im2col"], "flatten": [], "both": ["im2col", "neg"], "neg": ["neg"]}
    assert taken_over(planned, lineage, {"im2col", "permute"}) == [{"site": "im2col"}]
    assert taken_over(planned, lineage, set()) == []


def test_nothing_is_gathered_on_chip(deployed, tmp_path):
    root = export_capture.capture(data_root(), design, deployed[0].parent / "source", tmp_path / "capture", panels=True,
                                  onchip=True)
    assert json.loads((tmp_path / "capture/source.json").read_text())["gathers"] == 0
    assert len(packs(ir.parse((root / "forward/model.mlir").read_text()))) == 13


def test_windows_of_a_shared_or_a_joined_image_stay_on_the_host(tmp_path):
    root, program = _deploy(tmp_path, _Shared, [(1, 2, 16, 16)] * 2)
    assert packs(ir.parse(program)) and pack_before_windows(ir.parse(program), LIMITS) == 0
    record, = exact(root)
    placed = record["placed"]
    assert not placed["moves_on_atlas"] and "flatten" in {op["site"] for op in placed["host_ops"]}


def test_an_image_that_an_addition_also_reads_is_gathered(tmp_path):
    root, _ = _deploy(tmp_path, _Residual, [(1, 4, 16, 16)])
    record, = exact(root)
    assert {"im2col", "permute"} <= {op["site"] for op in record["placed"]["moves_on_atlas"]}


def test_the_windows_before_a_maximum_are_gathered(tmp_path):
    root, program = _deploy(tmp_path, _Pooled, [(1, 1, 48, 48)])
    record, = exact(root)
    assert record["placed"]["gathers"] == {"marked": 1, "placed": 1, "refused": []}
    context = json.loads((root / "lowered/forward/context.json").read_text())
    (window, *_), = filter(None, (native.checked_input(path, context)[-2]
                                 for path in (root / "compiled").glob("*/slice.mlir")))
    assert window.spread.grid == (12, 2) and window.tiles == (3, 24, 1)


@pytest.mark.parametrize("shape, tiles", [((4, 13, 40), (4, 17, 2)), ((1, 32, 32), (1, 32, 1))], ids=["lines", "one"])
def test_the_windows_of_the_tiles_of_an_image_are_gathered(tmp_path, monkeypatch, shape, tiles):
    root, program = _deploy(tmp_path, lambda: _Lines(shape[0]), [(1, *shape)])
    record, = exact(root)
    assert record["placed"]["gathers"] == {"marked": 1, "placed": 1, "refused": []}
    context = json.loads((root / "lowered/forward/context.json").read_text())
    (window, _, dense, _), = filter(None, (native.checked_input(path, context)[-2]
                                           for path in (root / "compiled").glob("*/slice.mlir")))
    assert window.tiles == tiles and window.cut == (tiles[0] > 1) and not dense
    if tiles[0] > 1:  # The PACKs of the last two tiles of the ReLU take each other's tile.
        block, cut = ir.entry_function(ir.parse(program)).body.block, window_moves._cut
        first, last = list(dict.fromkeys(op for op in block.ops if any(
            ir.op_name(use.operation) == "tensor.concat" for value in op.results for use in value.uses)))[tiles[0] - 2:tiles[0]]
        trade = {first.results[0]: last.results[0], last.results[0]: first.results[0]}
        monkeypatch.setattr(window_moves, "_cut", lambda value, insert: cut(trade.get(value, value), insert))
        with pytest.raises(ValueError, match="the moves of the codes differ"):
            pack_before_windows(block.parent_op().parent_op(), LIMITS)


def test_the_deploy_compares_a_gather_and_its_cut_with_the_captured_program():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    image = graph.call_function(aten.neg.default, (x,))
    turned = graph.call_function(aten.permute.default, (image, [1, 0]))
    tiles = [graph.call_function(aten.slice.Tensor, (turned, 0, 20 * n, 20 * n + 20)) for n in range(2)]
    # These stand for the PACKs, which run in another order than the slices that they read.
    codes = [graph.call_function(aten.abs.default, (tile,)) for tile in reversed(tiles)]
    again = graph.call_function(aten.abs.default, (image,))
    graph.output((*codes, again))
    engine = torch.fx.Interpreter(torch.fx.GraphModule(torch.nn.Module(), graph), garbage_collect_values=False)
    engine.run(torch.arange(1.0, 1201, dtype=torch.bfloat16).reshape(30, 40))
    nodes, moves = list(graph.nodes), {"image": {turned.name, *(tile.name for tile in tiles)}}

    def raw(value):
        return value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    read, negated, twice, *packed = (raw(engine.env[n]) for n in (x, image, again, *codes))
    # A region that no call names, and two that compute the value which they cut. The first of these returns the value
    # too, for the call that reads it again, and the other one makes that call itself.
    for regions, args, more in (({"host": set()}, [negated], []), ({"host": {image.name}}, [read], [negated]),
                                ({"host": {image.name, again.name}}, [read], [twice])):
        ((value, cut, moved), returned), = gathered(nodes, engine.env, regions, moves, raw, 2048).values()
        assert value is image and moved == moves["image"] and returned == packed
        assert cut == [negated[:2048], negated[2048:].ljust(2048, b"\0")]

        def differ(results, args=args):
            return region_differences(nodes, engine.env, regions, [("host", args, [*results, *more])], raw,
                                      [(value, cut, moved, {("host", n): (n, True) for n in range(2)})])

        assert differ(cut) == []
        # The value itself only where a call outside reads it, once.
        assert differ([*cut, negated]) == ["host"] and (more != [negated] or differ([*cut, twice]) == ["host"])
        # Tiles in another order, a wrong, or one more tile, and a cut of another value are refused.
        for wrong in (cut[::-1], [cut[0], cut[0]], [*cut, cut[0]]):
            assert differ(wrong) == ["host"]
        assert differ(cut, packed[:1]) == ["host"]


def test_a_cut_belongs_to_the_region_whose_ports_the_gather_reads():
    """As in an identity convolution of ones with a single two, the last region returns the bytes of the image again."""
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    windows = graph.call_function(aten.permute.default, (x, [1, 0]))
    product = graph.call_function(aten.neg.default, (windows,))
    back = graph.call_function(aten.neg.default, (product,))
    joined = graph.call_function(aten.permute.default, (back, [1, 0]))
    graph.output((joined, graph.call_function(aten.abs.default, (x,))))
    image = torch.ones(32, 32, dtype=torch.bfloat16)
    image[0, 1] = 2
    engine = torch.fx.Interpreter(torch.fx.GraphModule(torch.nn.Module(), graph), garbage_collect_values=False)
    engine.run(image)
    cut, between = (engine.env[n].contiguous().view(torch.uint8).numpy().tobytes() for n in (x, product))

    def differ(first, last, alone=True):
        regions = {"cut": set(), "join": {back.name, joined.name}}
        return region_differences(list(graph.nodes), engine.env, regions, [("cut", [cut], first), ("join", [between], last)],
                                  lambda value: value.contiguous().view(torch.uint8).numpy().tobytes(),
                                  [(x, [cut], {windows.name}, {("cut", 0): (0, alone)})])

    assert differ([cut], [cut]) == []
    assert differ([between], [cut]) == ["cut"] and differ([cut], [between]) == ["join"] and differ([cut], []) == ["join"]
    assert differ([cut], [cut], alone=False) == ["cut"]  # Another image reads the port, and no captured call explains it.


def test_the_ports_of_a_gather_come_from_the_linked_program():
    tile = "tensor<32x32xbf16>"
    block = ir.entry_function(ir.parse(f"""module {{
        func.func private @host({tile}) -> ({tile}, {tile})
        func.func private @gather({tile}, {tile}, {tile}) -> {tile}
        func.func private @other({tile}) -> {tile}
        func.func @forward(%x: {tile}) -> ({tile}, {tile}) {{
          %a, %b = func.call @host(%x) : ({tile}) -> ({tile}, {tile})
          %c = func.call @gather(%b, %x, %a) : ({tile}, {tile}, {tile}) -> {tile}
          %d = func.call @other(%a) : ({tile}) -> {tile}
          return %c, %d : {tile}, {tile} }} }}""")).body.block
    assert gather_ports(block, {"gather": set()}) == {"gather": {("host", 1): (0, True), ("host", 0): (2, False)}}


@pytest.mark.parametrize("height,width", [(3, 5), (11, 37), (49, 128)])
def test_flatten_moves_codes_in_column_order(tmp_path, height, width):
    size = height, width
    form = Window(1, size, size, (1, 1), (0, 0), (1, 1), cut=True, column_major=True)
    shape = SimpleNamespace(get_shape=lambda: (32, 32))
    block = SimpleNamespace(args=[SimpleNamespace(type=shape)] * form.tiles[0], ops=())
    numbers = form.numbers()
    assert virtual_gather.flatten(block, numbers, LIMITS) == form
    for i in range(len(LIMITS)):
        assert virtual_gather.flatten(block, numbers, (*LIMITS[:i], 1, *LIMITS[i + 1:])) is None
    for at in [(0, 0, 0), (-1, 31, 31)]:
        wrong = numbers.copy()
        wrong[at] ^= 1
        assert virtual_gather.flatten(block, wrong, LIMITS) is None

    # Check every lane independently of the generator, including unused rows and the last partial row.
    order = [(y // 32 * form.across + x // 32) * 1024 + y % 32 * 32 + x % 32
             for x in range(width) for y in range(height)]
    runs = []
    for inputs, outputs in virtual_gather.numbered(form, None):
        source = b"".join(inputs)
        live = bytes(source[i] for i in order)
        assert outputs == [live[i:i + 32].ljust(1024, b'\0') for i in range(0, len(live), 32)]
        runs.append(live)
    lanes = set(zip(*runs))
    assert len(lanes) == height * width
    assert all(len(set(lane)) == 256 for lane in lanes)
    image, abi = gather(tmp_path, form)
    assert len(image) <= 4 * form.words
    native.check_gather(design, image, abi, form, None)


@pytest.mark.parametrize("fault", ["sign", "one", "pair"])
def test_a_byte_fault_in_just_one_row_is_refused(tmp_path, monkeypatch, fault):
    read, write = virtual_gather.Program.read, virtual_gather.Program.write

    def paired(b, slot, kind, index, offset):
        value = read(b, slot, kind, index, offset)
        if fault == "pair" and kind == "lbu" and offset == 0:
            other, one = read(b, slot, kind, index, 32), b.constant(1)
            both = b.binary("and", b.compare("eq", value, one), b.compare("eq", other, one))
            return b.binary("sub", value, both)
        return value

    def faulty(b, slot, kind, index, offset, value):
        if kind == 'sb' and offset == 0 and fault == "sign":
            value = b.mask(value, 127)
        if kind == 'sb' and offset == 1 and fault == "one":
            value = b.binary('sub', value, b.compare('eq', value, b.constant(1)))
        write(b, slot, kind, index, offset, value)

    monkeypatch.setattr(virtual_gather.Program, "read", paired)
    monkeypatch.setattr(virtual_gather.Program, "write", faulty)
    form = Window(1, (3, 5), (3, 5), (1, 1), (0, 0), (1, 1), cut=True, column_major=True)
    image, abi = gather(tmp_path, form)
    with pytest.raises(ValueError, match="uses gathered data outside a copy"):
        native.check_gather(design, image, abi, form, None)


class _Flattened(torch.nn.Module):
    """A product reads the sum of a convolution and an input after a flatten."""

    def __init__(self):
        super().__init__()
        self.conv, self.linear = torch.nn.Conv2d(3, 8, 3), torch.nn.Linear(200, 8)

    def forward(self, x, y):
        return self.linear(torch.relu((self.conv(x) + y).flatten(1)))


def test_the_codes_of_a_product_are_flattened_on_atlas(tmp_path):
    root, _ = _deploy(tmp_path, _Flattened, [(1, 3, 7, 7), (1, 8, 5, 5)])
    for record in exact(root, root / "fixtures/1"):
        placed = record["placed"]
        assert not placed["host_ops"] and [op["site"] for op in placed["folded_ops"]] == ["flatten"]
        assert placed["gathers"] == dict(marked=2, placed=2, refused=[]) and len(placed["launches"]) == 1


def test_an_ambiguous_trace_keeps_its_convolution_packs():
    from merlin.compiler.discovery.moves import computation, marked_outputs
    from merlin.compiler.interface.moves import trace

    module = windows((8, 1, 1), kernel=1)
    assert pack_before_windows(module, LIMITS) == 1
    members = [op for op in ir.entry_function(module).body.block.ops if REGION in op.attributes]
    block = computation(members, marked_outputs(members))[1].block
    maps = trace(block)
    assert virtual_gather.window(block, maps, LIMITS)
    assert virtual_gather.flatten(block, maps, LIMITS) is None
    assert virtual_gather.flatten(SimpleNamespace(args=block.args, ops=()), maps, LIMITS)


def test_one_window_keeps_its_packs(tmp_path):
    root, _ = _deploy(tmp_path, lambda: torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3)), [(1, 3, 3, 3)])
    for record in exact(root, root / "fixtures/1"):
        assert record["placed"]["gathers"]["placed"] == 1
