"""Lower fixed-size host temporaries to static storage for the Atlas ELF."""

from m2m.ir.text import module_to_text, parse_module
from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.processes import run
from merlin.runtime.artifact import llvm_tool
from xdsl.dialects.builtin import NoneAttr, StringAttr, UnitAttr
from xdsl.dialects.func import FuncOp
from xdsl.dialects.linalg.ops import CopyOp as LinalgCopyOp
from xdsl.dialects.memref import AllocOp, CopyOp, GetGlobalOp, GlobalOp, MemRef
from xdsl.rewriter import Rewriter


def static_host_ir(ir, entry):
    """Bufferize a synchronous host phase for the allocator-free RV64 leaf ABI."""
    pipeline = tensor_to_llvm(bare_pointers=True).split(",buffer-deallocation-pipeline,", 1)[0]
    # The common LLVM lowering expands the resulting BF16 casts.
    pipeline += ",func.func(arith-emulate-unsupported-floats{source-types=bf16 target-type=f32}))"
    path = ir.with_name("host.buffers.mlir")
    run([llvm_tool("mlir-opt"), ir, f"--pass-pipeline={pipeline}", "--mlir-print-op-generic", "-o", path],
        timeout=120, log=ir.with_name("bufferize.log"))
    # Keep upstream dense initializers byte-for-byte. xDSL's dense BF16 parser
    # reads a hex infinity splat as an integer magnitude.
    lines = path.read_text().splitlines()
    globals_ = [line for line in lines if line.startswith('  "memref.global"()')]
    mod = parse_module("\n".join(line for line in lines if line not in globals_), dialects=(MemRef,))
    function, = (op for op in mod.body.block.ops if isinstance(op, FuncOp) and op.body.blocks)
    for index, op in enumerate(list(mod.walk())):
        if isinstance(op, AllocOp):
            typ = op.memref.type
            if (op.parent is not function.body.block or op.operands or not isinstance(typ.layout, NoneAttr)
                    or not isinstance(typ.memory_space, NoneAttr) or any(n < 0 for n in typ.get_shape())):
                raise ValueError("authored host temporary requires a static dense entry-block allocation")
            name = f"{entry}_temporary_{index}"
            mod.body.block.add_op(GlobalOp.get(StringAttr(name), typ, UnitAttr(), alignment=op.alignment))
            replacement = [GetGlobalOp(name, typ)]
        elif isinstance(op, CopyOp):
            replacement = [LinalgCopyOp([op.source], [op.destination], res=[])]
        else:
            continue
        Rewriter.replace_op(op, replacement)
    header, body = module_to_text(mod).split("\n", 1)
    path.write_text("\n".join([header, *globals_, body]))
    return path
