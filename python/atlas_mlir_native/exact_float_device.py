"""Exact source float operations through the common Atlas virtual pipeline.

Checked casts validate the entire input before storing results.
"""
from dataclasses import dataclass
from math import prod

from .families import INTEGER_CASTS, PYTORCH_RNE, RAW_BF16_WIDEN
from .memory_windows import dma_memory_windows, dma_span_in_window
from .native_support import DRAM_BASE, TILE_BYTES, _aligned, io_memory_base as selected_io_base

OPS = {"bf16_to_f32": (2,4,"bf16-to-f32-exact-v1"),
       "f32_to_bf16": (4,2,"f32-to-bf16-rne-v1"),
       "bf16_neg": (2,2,"bf16-sign-bit-flip-v1"),
       "f32_neg": (4,4,"f32-sign-bit-flip-v1"),
       "bf16_add": (2,2,"ieee754-bf16-add-rne-v1"),
       "bf16_sub": (2,2,"ieee754-bf16-sub-rne-v1")}
DTYPE_WIDTHS = {"bool": 1, "u8": 1, "bf16": 2, "f32": 4, "i32": 4, "i64": 8}
OPS.update({name: (DTYPE_WIDTHS[src], DTYPE_WIDTHS[dst], policy)
            for name, (src, dst, policy) in INTEGER_CASTS.items()})
FULL_DOMAIN_CASTS = {"f32_to_bf16": PYTORCH_RNE, "bf16_to_f32": RAW_BF16_WIDEN,
                     **{name: cast[2] for name, cast in INTEGER_CASTS.items()}}
MAX_SOURCE_ELEMENTS = 1 << 27

# Tile-aligned policies leave at least 3% of the unchanged instruction budget
# unused in the checked conversion and sign-flip bodies.
MAX_LEAF_ELEMENTS = {"bf16_to_f32": 20480, "f32_to_bf16": 18432,
                     "bf16_neg": 43008, "f32_neg": 43008,
                     "bf16_add": 1024, "bf16_sub": 1024,
                     **dict.fromkeys(INTEGER_CASTS, 1024)}

# The verified compact cast CFG charges each complete DMA tile (including its
# lane loop, DMA waits and branch delays). Reserve 128 words for entry, the
# final loop exit and status publication to allow for address materialization.
# These charges select a candidate; compilation proves each emitted leaf.
CAST_TILE_INSTRUCTIONS = {PYTORCH_RNE: 19_525, RAW_BF16_WIDEN: 9_810}
CAST_FIXED_INSTRUCTIONS = 128

def max_leaf_elements(plan):
    """Scale the conservative slice policy; prove the actual image separately."""
    from .limits import DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT, functional_instruction_limit
    from .options import current_codegen_options

    budget = functional_instruction_limit()
    tile_charge = CAST_TILE_INSTRUCTIONS.get(plan.numeric_semantics)
    options = current_codegen_options()
    if tile_charge is not None and options.native_pipeline == "mandatory" and not options.exact_float_unroll:
        tiles = max(1, (budget - CAST_FIXED_INSTRUCTIONS) // tile_charge)
        full_tile_lanes = TILE_BYTES // max(plan.width, plan.output_width)
        return tiles * full_tile_lanes
    factor = max(1, budget // DEFAULT_FUNCTIONAL_INSTRUCTION_LIMIT)
    maximum = MAX_LEAF_ELEMENTS[plan.op] * factor
    if plan.op in ('bf16_add', 'bf16_sub'):
        # One route word per tile in the private 2-KiB admission table.
        maximum = min(maximum, 512 * plan.tile_lanes)
    return maximum


def chunk_elements(plan):
    """Respect both the operation policy and the selected I/O window."""
    window_bytes = plan.descriptor()["io_memory_bytes"]
    if plan.numeric_semantics in CAST_TILE_INSTRUCTIONS:
        span_bytes = max((stop - plan.io_memory_base for start, stop in dma_memory_windows()
                          if start <= plan.io_memory_base < stop), default=0)
        window_bytes = min(window_bytes, span_bytes)
    available = window_bytes - 32
    per_element = len(plan.operands) * plan.width + plan.output_width
    capacity = available // per_element
    capacity -= capacity % plan.tile_lanes
    if capacity <= 0:
        raise ValueError("exact float cannot fit a tile in selected I/O window")
    return min(max_leaf_elements(plan), capacity)

@dataclass(frozen=True)
class FloatPlan:
    source: object
    node: object
    operands: tuple
    count: int
    width: int
    output_width: int
    io_memory_base: int = DRAM_BASE
    @property
    def op(self): return self.node.op
    @property
    def numeric_semantics(self): return dict(self.node.attrs)["numeric_semantics"]
    @property
    def requires_preflight(self):
        return not (self.op.endswith('_neg') or self.numeric_semantics in FULL_DOMAIN_CASTS.values())
    @property
    def tile_lanes(self): return min(1024,2048//max(self.width,self.output_width),_aligned(self.count,32))
    @property
    def input_bytes(self): return _aligned(self.count,self.tile_lanes)*self.width
    @property
    def input_payload_bytes(self):
        return (self.input_bytes,) * len(self.operands)
    @property
    def input_addresses(self):
        sizes = self.input_payload_bytes
        return tuple(self.io_memory_base+sum(sizes[:i]) for i in range(len(sizes)))
    @property
    def output_address(self): return self.io_memory_base+sum(self.input_payload_bytes)
    @property
    def output_bytes(self): return _aligned(self.count,self.tile_lanes)*self.output_width
    @property
    def status_address(self): return self.output_address+self.output_bytes
    @property
    def workspace_bytes(self): return self.status_address+32-self.io_memory_base
    def descriptor(self):
        from .native_support import TILE_BYTES,dram_slots
        return dict(operation=self.op,count=self.count,input_count=len(self.operands),right_input=[n.id for n in self.operands].index(self.node.inputs[-1]),source_request_digest=self.source.digest(),io_memory_bytes=dram_slots()*TILE_BYTES)
    def record(self):
        return dict(schema="atlas.exact_float.v1",
                    source_request_digest=self.source.digest(),operation=self.op,
                    input_node_ids=[n.id for n in self.operands],output_node_ids=[self.node.id],
                    input_addresses=list(self.input_addresses),
                    input_payload_bytes=list(self.input_payload_bytes),output_addresses=[self.output_address],
                    output_bytes=self.output_bytes+32,result_buffer_bytes=self.output_bytes,status_address=self.status_address,workspace_bytes=self.workspace_bytes,
                    logical_output_bytes=self.count*self.output_width,runtime_arithmetic="none",launches_per_invocation=1,
                    boundary_transport_layout="contiguous-full-tile-DMA-with-private-zero-padding",
                    arithmetic_routes=["qualified-residual-vector", "pair-row-sum-vector", "exceptional-scalar"] if self.op in ("bf16_add","bf16_sub") else ["scalar-bit-arithmetic"],
                    verification="common-virtual-scheduling-allocation-and-all-generated-contracts",
                    vector_admission={"qualified":"signed-zero or abs-code2f80..4f80",
                                      "pair":"normal-or-signed-zero inputs except both-negative-zero; private result must be normal or provably exact zero"} if self.op in ("bf16_add","bf16_sub") else None)

def prepare_source_plan(source, *, io_memory_base=None):
    """Validate logical source semantics before bounded physical slicing."""
    io_memory_base = selected_io_base() if io_memory_base is None else io_memory_base
    from .native_support import TARGET_IDENTITY
    from merlin.compiler.semantic.model import TensorType,pointwise_identity_maps
    pure=[n for n in source.nodes if n.effect=="pure"]
    if len(pure)!=1 or pure[0].op not in OPS: raise ValueError("exact float needs one supported operation")
    n=pure[0]; width,ow,policy=OPS[n.op]; keys=tuple(dict.fromkeys(n.inputs))
    binary=n.op in ("bf16_add","bf16_sub")
    input_dtype, output_dtype = n.op.split("_to_") if "_to_" in n.op else (n.op.split("_")[0],) * 2
    policies = (policy, FULL_DOMAIN_CASTS[n.op]) if n.op in FULL_DOMAIN_CASTS else (policy,)
    operands=tuple(source.node(k) for k in keys)
    if (source.target_identity!=TARGET_IDENTITY or source.lowering_policy!="diagnostic" or
        source.constants or source.physical_extents or source.boundary_layouts or source.output_layouts or
        not n.type.shape or not 0<prod(n.type.shape)<MAX_SOURCE_ELEMENTS or len(n.inputs)!=(2 if binary else 1) or
        source.outputs!=(n.id,) or source.output_storages!=("external",) or
        source.input_storages!=tuple((k,"external") for k in keys) or
        {v.id for v in source.nodes}!={*keys,n.id} or
        n.type.numerical_policy!="raw-bit-pattern" or len(n.attrs)!=1 or n.attrs[0][0]!="numeric_semantics" or
        n.attrs[0][1] not in policies or
        n.index_maps!=pointwise_identity_maps(len(n.type.shape),len(n.inputs)) or
        n.type.dtype!=output_dtype or
        any(v.op!="input" or v.effect!="input" or v.inputs or v.attrs or v.index_maps or
            v.type!=TensorType(n.type.shape,input_dtype,"raw-bit-pattern") for v in operands)):
        raise ValueError("exact float source types, maps, domain, or boundaries differ")
    plan=FloatPlan(source,n,operands,prod(n.type.shape),width,ow,io_memory_base)
    if type(io_memory_base) is not int or io_memory_base < 0 or io_memory_base % 32:
        raise ValueError("exact float buffers leave selected DMA memory windows")
    from .native_support import validate_explicit_io_base
    validate_explicit_io_base(io_memory_base)
    return plan


def prepare_plan(source, *, io_memory_base=None):
    """Admit a physical leaf only when its complete frame fits DMA memory."""
    from .native_support import dram_slots, TILE_BYTES

    plan = prepare_source_plan(source, io_memory_base=io_memory_base)
    if (plan.workspace_bytes > dram_slots() * TILE_BYTES
            or not dma_span_in_window(plan.io_memory_base, plan.workspace_bytes)):
        raise ValueError("exact float buffers leave selected DMA memory windows")
    return plan

def virtual_program(p):
    from .float_virtual import virtual_program
    return virtual_program(p)


def _compute(b,p,left,right=None):
    from .float_virtual import narrow_bf16, signed_integer_to_f32, widen_bf16

    c=b.constant; op=b.binary
    if p.op=='bf16_to_f32': return widen_bf16(b,left)
    if p.op=='f32_to_bf16':
        return narrow_bf16(b,left,canonical_nan=p.numeric_semantics == PYTORCH_RNE)
    if p.op == 'u8_to_i64':
        return left, c(0)
    if p.op == 'f32_to_bool':
        return b.compare('ne', op('and', left, c(0x7fffffff)), c(0))
    if p.op in ('i32_to_f32', 'i64_to_f32'):
        high = right if p.width == 8 else op('sub', c(0), op('shr', left, c(31)))
        return signed_integer_to_f32(b, left, high)
    if p.op.endswith('_neg'): return op('xor',left,c(1<<(8*p.width-1)))
    raise ValueError(f"unsupported cast: {p.op}")

def _valid(b,p,left,right=None):
    c=b.constant; op=b.binary; cmp=b.compare
    mask=c(32767 if p.width==2 else 0x7fffffff)
    infinity=c(32640 if p.width==2 else 0x7f800000)
    a=op('and',left,mask); bad=cmp('ult',infinity,a)
    return bad


def machine_program(p, *, binaries=None):
    """Compile the SSA program through the standard target pipeline."""
    import os
    from pathlib import Path
    from .native_support import _scheduled_virtual_pipeline, _run
    from atlas_mlir.toolchain import data_root
    tools=Path(binaries) if binaries is not None else Path(os.environ.get("ATLAS_OOT_BIN_DIR",data_root()/"build/bin"))
    return _run([str(tools/"atlas-opt"),*_scheduled_virtual_pipeline(),"-"],input_text=virtual_program(p))


def compile_source(snapshot,region,*,target_source,destination,limits,io_memory_base=None,binaries=None):
    io_memory_base = selected_io_base() if io_memory_base is None else io_memory_base
    import hashlib,json,os
    from pathlib import Path
    from atlas_mlir_native.options import current_codegen_options
    from merlin.compiler.semantic.target_binding import verify_native_publication
    from .native_support import NATIVE_CHECKS,RTL_REVISION,_run
    p=prepare_plan(region, io_memory_base=io_memory_base)
    maximum=max_leaf_elements(p)
    if p.count>maximum: raise ValueError(f"exact float leaf requires at most {maximum} elements")
    if p.workspace_bytes>p.descriptor()["io_memory_bytes"]: raise ValueError("exact float exceeds selected I/O window")
    tools=Path(binaries) if binaries is not None else Path(os.environ.get("ATLAS_OOT_BIN_DIR",Path(target_source)/"build/bin"))
    virtual=virtual_program(p)
    machine=machine_program(p,binaries=binaries)
    _run([str(tools/"atlas-opt"),*NATIVE_CHECKS,"--verify-atlas-timing","-"],input_text=machine)
    program=json.loads(_run([str(tools/"atlas-emit"),"--program-json","-"],input_text=machine))
    if program.get("selected_rtl_revision")!=RTL_REVISION: raise ValueError("exact float emitter RTL differs")
    from .restoration_budget import instruction_bound
    from .limits import functional_instruction_limit
    from merlin.compiler.semantic.target_binding import NativeCompilationError
    try:
        bound=instruction_bound(virtual,machine,program,max_instructions=functional_instruction_limit(limits))
    except (ValueError,KeyError,IndexError) as error:
        raise NativeCompilationError("resource_limit","exact float instruction bound is unproved: "+str(error)) from error
    if not bound["admitted"]:
        raise NativeCompilationError("resource_limit",f"exact float worst-case instruction bound exceeds {bound['max_instructions']}: "+str(bound["instruction_bound"]))
    binary=b"".join(r["word_u32"].to_bytes(4,"little") for r in program["instructions"])
    budget=current_codegen_options().program_size_limit_bytes
    if budget is not None and len(binary)>budget: raise ValueError("exact float exceeds selected program budget")
    encoded=lambda r:(json.dumps(r,sort_keys=True,indent=2)+"\n").encode()
    files={"source-request.json":encoded(region.record()),"float-plan.json":encoded(p.record()),
           "execution_plan.json":encoded(p.record()),"atlas-virtual.mlir":virtual.encode(),
           "atlas-machine.mlir":machine.encode(),"physical-program.json":encoded(program),"program.bin":binary,
           "float-instruction-bound.json":encoded(bound)}
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    for filename,data in files.items():(destination/filename).write_bytes(data)
    artifacts={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    manifest=dict(schema="atlas.exact_float_compilation.v1",engine="merlin_native",artifact_kind="program",
                  request_digest=region.digest(),target_identity=region.target_identity,compile_mode="diagnostic",
                  qualification_scope="diagnostic_only",binary_sha256=artifacts["program.bin"],
                  execution_plan_sha256=artifacts["execution_plan.json"],stage_artifacts=artifacts,
                  program_bytes=len(binary),launches_per_invocation=1,io_memory_bytes=p.descriptor()["io_memory_bytes"])
    (destination/"manifest.json").write_bytes(encoded(manifest))
    verify_native_publication(destination,manifest,engine="merlin_native",request_digest=region.digest(),target_identity=region.target_identity)
    return manifest
