"""Bind a closed source row and consume its verified Merlin placement."""

import json

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from atlas_mlir.toolchain import data_root
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import verify
from merlin.compiler.interface.tiles import ROW, reduction_op, reference_recipe, source_tiles
from merlin.compiler.pipeline import lower_prepared
from merlin.oot.repository import hooks

from .device_image import load_policy
from .families import RMS_EPSILON, source_family
from .vpu_image import LANES


def _matches(design, mapping, row, dtype, width):
    spec = design.software["mappings"][mapping]
    if spec.get("operation") != "row_reduction" or not 0 < width <= spec["max_width"]:
        return False
    policy = design.reduction_policy(mapping)
    entry = {builtin.f32: "f32_rne", builtin.bf16: "bf16"}.get(dtype)
    sequence = [[name, kind, list(args)] for name, kind, args in row.sequence]
    return (policy["entry"] == entry and policy["sequence"] == sequence and policy["lanes"] == LANES
            and row.inputs == ("x",) and row.plan == "staged_row")


def mapping_for(design, target, dtype, width, epsilon=None):
    row = source_family(target)
    if row.name == "rms_norm" and epsilon != RMS_EPSILON:
        return None
    matches = [name for name in design.software["mappings"] if _matches(design, name, row, dtype, width)]
    return matches[0] if len(matches) == 1 else None


def bind(design, mapping, typ, sites):
    root = data_root()
    recipe = reference_recipe(design, mapping)
    policy = load_policy(root)
    if errors := hooks.admit_recipe(policy.schemes, recipe):
        raise ValueError(" ".join(errors))
    block = Block(arg_types=[typ])
    op = reduction_op(design, mapping, block.args[0])
    op.attributes["prov.original_sites"] = builtin.ArrayAttr([builtin.StringAttr(s) for s in sites])
    block.add_ops((op, func.ReturnOp(op.results[0])))
    module = builtin.ModuleOp([func.FuncOp("forward", ([typ], [op.results[0].type]), Region(block))])
    _, = source_tiles(module, [design], recipe, policy.manifest.tile_mappings)
    return {"recipe": recipe, "program": ir.print_generic(module)}


def implementation(design, mapping, x):
    for target in ("aten.rms_norm.default", "aten._softmax.default"):
        row = source_family(target)
        if _matches(design, mapping, row, x.type.element_type, x.type.get_shape()[-1]):
            return row
    raise ValueError("staged image differs from the selected reduction recipe")


def select(design, binding, match, terminal, sites):
    row, members, operands, width, stride = match
    x, = operands
    program = FrontendProgram.from_prepared_ir("forward", binding["program"])
    plan = json.loads((data_root() / "global-opt/plan.json").read_text())
    result = lower_prepared(program, [design], plan, tile_recipe=binding["recipe"])
    interface = ir.parse(result.text)
    verify(interface, [design])
    op, = (op for op in interface.walk() if ir.op_name(op) == ROW)
    mapping = op.attributes["mapping"].data
    selected = implementation(design, mapping, x)
    if (binding != bind(design, mapping, x.type, sites) or op.operands[0].type != x.type
            or op.results[0].type != terminal.results[0].type or selected != row
            or width != x.type.get_shape()[-1] or stride != 1):
        raise ValueError("placed row differs from the captured reduction")
    return (selected, members, operands, width, stride), result.text


def compile_tile(tile, design, binaries, out, *, onchip):
    """Lower a registered standalone row to the same phase and ABI as authored deployment."""
    from .authored_application import _staged_phase
    from .authored_images import ImageSelection

    module = ir.parse(tile.read_text())
    op, = (op for op in module.walk() if ir.op_name(op) == "atlas_tile.reduction")
    x, = op.operands
    mapping = op.properties["mapping"].data
    row = implementation(design, mapping, x)
    match = row, [op], [x], x.type.get_shape()[-1], 1
    tiles = ImageSelection(design, binaries, onchip=onchip).candidates
    source, launches, dma = _staged_phase(tiles, match, op, "atlas_row", mapping=mapping, image_dir=out)
    (out / "phase.c").write_text(source)
    report = json.loads((out / "compile.json").read_text())
    abi = {"inputs": report["inputs"], "outputs": report["outputs"], "launches": len(launches),
           "mapping": mapping, "shape": list(x.type.get_shape()), "entry": str(x.type.element_type),
           "dma_bytes": dma, "host_phase": "row/phase.c"}
    return report, abi
