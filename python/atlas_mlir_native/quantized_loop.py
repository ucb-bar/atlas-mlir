"""Target-owned counted tile loops for unchanged quantized operands."""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path

from merlin.semantic_compiler.target_binding import NativeCompilationError
from .already_quantized import prepare_source
from .binding import (DRAM_BASE, TILE_BYTES, MXU1_CAP448_POLICY, NATIVE_CHECKS,
                      RTL_REVISION, _native_pipeline, dram_slots, _run)
from .looped_tiling import _virtual
from .exponent_restoration import exponent_geometry, Restoration, fast_factor_range
from .restoration_budget import fallback_tiles, instruction_bound
from .blocked_reuse import blocked_a_rows, virtual_blocked, weight_stream_enabled


def _resident_a_policy(plan):
    """Keep one complete K panel in FP8 registers across output columns.

    The pinned target has 32 FP8 registers. A panel of at most 24 tiles leaves
    eight registers for streamed weights and lowering temporaries. This route
    never allocates another VMEM frame or changes the source K order.
    """
    return (prod(plan.batch_shape) == 1 and plan.n > 32 and
            1 <= (plan.k + 31)//32 <= 24 and
            not plan.source.node(plan.operand_ids[1]).type.shape[:-2] and
            getattr(plan, 'epilogue_precision', None) is None and
            all(geometry['mode'] == 'scalar' for geometry in exponent_geometry(plan)))


def operand_reuse(plan):
    """Select the operand-reuse schedule for one counted MXU1 loop.

    ``blocked-a-vmem`` keeps a block of activation K panels in VMEM slots and
    streams each weight column once per block; it is chosen whenever it is
    resource-eligible because it never adds DRAM bytes over ``resident-a``.
    ATLAS_QLOOP_REUSE=resident-a|ordered selects a narrower legal route for
    paired comparisons; it cannot force an ineligible route.
    """
    forced = os.environ.get('ATLAS_QLOOP_REUSE')
    rows = blocked_a_rows(plan)
    resident = _resident_a_policy(plan)
    if forced not in (None, '', 'auto', 'blocked-a-vmem', 'resident-a', 'ordered'):
        raise ValueError('ATLAS_QLOOP_REUSE must be auto, blocked-a-vmem, resident-a or ordered')
    if forced == 'ordered':
        return 'ordered', None
    if forced == 'resident-a':
        return ('resident-a', None) if resident else ('ordered', None)
    if rows:
        return 'blocked-a-vmem', rows
    return ('resident-a', None) if resident else ('ordered', None)


def uses_tiled_fallback(plan):
    """Choose from selected DRAM and checked per-launch instruction bounds."""
    from .quantized_loop_sizing import size_counted
    if size_counted(plan).record()['route'] != 'k32_tiles':
        return False
    if plan.epilogue_precision is not None:
        return True
    from .quantized_row_blocks import NoFittingRowBlock, prepare_schedule
    try:
        prepare_schedule(plan.source)
    except NoFittingRowBlock:
        return True
    return False


# Device-resident right operand (``device_parameters`` policy): call-site
# arena addresses of the packed RHS FP8 tiles and its exponent pages. They are
# placed once at parameter binding and leave the region's I/O window.
_RESIDENT_RHS = contextvars.ContextVar("atlas_quantized_resident_rhs", default=None)


@contextmanager
def resident_rhs(placement):
    """Compile/export one call site with ``placement = {rhs, rhs_exponent}`` addresses."""
    token = _RESIDENT_RHS.set(None if placement is None else (int(placement['rhs']), int(placement['rhs_exponent']),
                                                               placement.get('binding', 'parameters')))
    try:
        yield
    finally:
        _RESIDENT_RHS.reset(token)


def rhs_device_bytes(plan):
    """Packed RHS tile and exponent-page bytes of the counted frame."""
    nc, kc = ((value + 31)//32 for value in (plan.n, plan.k))
    rhs = plan.source.node(plan.operand_ids[1])
    batches = prod(plan.batch_shape) if rhs.type.shape[:-2] else 1
    return batches*nc*kc*1024, exponent_geometry(plan)[1]['bytes']


def _execution_geometry(plan):
    """Derive the single counted frame used by selection and publication."""
    batch = prod(plan.batch_shape)
    mc, nc, kc = ((value + 31)//32 for value in (plan.m, plan.n, plan.k))
    rhs = plan.source.node(plan.operand_ids[1])
    sizes = [batch*mc*kc*1024, (batch if rhs.type.shape[:-2] else 1)*nc*kc*1024]
    output_bytes = batch*mc*nc*2048
    exponents = exponent_geometry(plan)
    exponent_bytes = [geometry['bytes'] for geometry in exponents]
    resident = _RESIDENT_RHS.get()
    if resident is None:
        addresses = [DRAM_BASE, DRAM_BASE + ((sizes[0]+2047)//2048)*2048]
        cursor = addresses[1] + ((sizes[1]+2047)//2048)*2048
        exponent_addresses = [cursor, cursor+exponent_bytes[0]]
        output = exponent_addresses[1]+exponent_bytes[1]
    else:
        # The window keeps LHS, its exponent pages, output and status.
        addresses = [DRAM_BASE, resident[0]]
        cursor = DRAM_BASE + ((sizes[0]+2047)//2048)*2048
        exponent_addresses = [cursor, resident[1]]
        output = cursor+exponent_bytes[0]
    status = output+output_bytes
    end = status+2048
    epilogue = getattr(plan, 'epilogue_precision', None)
    extra = {}
    if epilogue is not None:
        addresses.append(end)
        sizes.append(output_bytes)
        extra = dict(epilogue=dict(other_id=plan.epilogue_other_id,
                     contract_operand=plan.epilogue_contract_operand,
                     offset_from_output=output_bytes+2048,
                     input_conversion=epilogue.operand_specs[1-plan.epilogue_contract_operand].record(),
                     contraction_conversion=epilogue.operand_specs[plan.epilogue_contract_operand].record()))
        end += output_bytes
    if resident is not None:
        extra['resident_rhs'] = dict(rhs_address=resident[0], rhs_bytes=sizes[1],
                                     rhs_exponent_address=resident[1], rhs_exponent_bytes=exponent_bytes[1],
                                     binding=resident[2],
                                     placement='device parameter arena; written once at '
                                               + ('parameter binding' if resident[2] == 'parameters' else 'session binding'))
    return dict(input_addresses=addresses, input_buffer_bytes=sizes,
                exponent_addresses=exponent_addresses, exponent_buffer_bytes=exponent_bytes,
                exponent_layouts=exponents, output_addresses=[output], output_bytes=output_bytes,
                status_address=status, status_bytes=2048, **extra), end


def execution_layout(plan):
    geometry, end = _execution_geometry(plan)
    if end > DRAM_BASE + dram_slots()*TILE_BYTES:
        raise NativeCompilationError("resource_limit", "quantized loop buffers exceed selected DRAM window")
    return dict(schema="atlas.quantized_loop_execution.v1", operation="mxu1_cap448_looped_ordered",
                operand_reuse=operand_reuse(plan)[0],
                **({'operand_reuse_rows': operand_reuse(plan)[1]} if operand_reuse(plan)[1] else {}),
                **({'operand_reuse_schedule': 'weight-stream-v1'}
                   if operand_reuse(plan)[0] == 'blocked-a-vmem' and weight_stream_enabled() else {}),
                **geometry,
                status_encoding='little-endian u32: 0=admitted; 1=exponent, readout, or fallback resource/domain refusal',
                restoration_admission=dict(scalar_fallback_tile_budget=fallback_tiles(plan),
                    successful_exponent_domain=('full_scalar_admission' if fallback_tiles(plan) else 'vector_domain_only'),
                    vector_per_operand_range=list(fast_factor_range(plan)),
                    out_of_domain='sticky_status_1_and_atomic_host_output_refusal'),
                )


def virtual_source(plan, layout):
    # The existing emitter consumes only counts/tile_bytes/buffer_bytes here.
    class Geometry:
        counts = tuple((v+31)//32 for v in (plan.m, plan.n, plan.k))
        tile_bytes = (1024, 1024, 2048)
        buffer_bytes = (layout['input_buffer_bytes'][0], layout['input_buffer_bytes'][1], layout['output_bytes'])
    from .region_composition import rematerialize_scalar_constants

    route, rows = operand_reuse(plan)
    restoration = Restoration(plan, layout, scalar_fallback=bool(fallback_tiles(plan)),
                              hoist_factors=route == 'blocked-a-vmem')
    if route == 'blocked-a-vmem':
        virtual = virtual_blocked(Geometry.counts, tuple(layout['input_addresses'][:2]), layout['output_addresses'][0],
                                  rows=rows, restoration=restoration,
                                  output_window_bytes=layout['output_bytes']+layout['status_bytes'],
                                  batch_count=prod(plan.batch_shape),
                                  shared_weight=not plan.source.node(plan.operand_ids[1]).type.shape[:-2])
        return rematerialize_scalar_constants(virtual)
    resident_a = route == 'resident-a'
    kc = Geometry.counts[2]
    virtual = _virtual(Geometry(), tuple(layout['input_addresses'][:2]), layout['output_addresses'][0],
                       unit=1, k_unroll=max(1,kc-1) if resident_a else 8 if prod(plan.batch_shape) == 1 else 1,
                       batch_count=prod(plan.batch_shape),
                       shared_weight=not plan.source.node(plan.operand_ids[1]).type.shape[:-2],
                       exponent_pages=restoration.pages(), restoration=restoration,
                       output_window_bytes=layout['output_bytes']+layout['status_bytes'],
                       resident_a=resident_a)
    return rematerialize_scalar_constants(virtual)


def compile_source(snapshot, source, *, target_source, destination, limits):
    from .quantized_loop_sizing import size_counted, publish_route

    plan = prepare_source(source)
    sizing = size_counted(plan,target_source=target_source,limits=limits)
    if sizing.record()['route'] == 'k32_tiles':
        if getattr(plan, 'epilogue_precision', None) is not None:
            raise NativeCompilationError('resource_limit', 'overlarge contraction must retain its separate epilogue')
        from .quantized_row_blocks import NoFittingRowBlock, prepare_schedule, compile_source as compile_rows
        try:
            schedule = prepare_schedule(source, target_source=target_source, limits=limits)
        except NoFittingRowBlock as error:
            row_refusals = error.record()
        else:
            if schedule is None:
                raise ValueError('row planning changed the complete counted decision')
            compile_rows(snapshot, source, schedule, target_source=target_source,
                         destination=destination, limits=limits)
            return plan
        from .already_quantized import compile_source as compile_tiles
        result = compile_tiles(snapshot, source, target_source=target_source, destination=destination, limits=limits)
        publish_route(plan,Path(destination),sizing,target_source=target_source)
        (Path(destination)/'row-block-refusals.json').write_text(json.dumps(row_refusals,sort_keys=True,indent=2)+'\n')
        return result
    layout = execution_layout(plan)
    selections = {}
    for role, body in (("reset", plan.reset), ("continue", plan.continuation)):
        selected = snapshot.select(body, limits=limits)
        if selected.status != "selected" or not selected.graph or not selected.rules or not selected.allocation:
            raise NativeCompilationError(selected.status, "quantized loop tile selection: " + selected.reason)
        names = [selected.rules.symbols[v.symbol].get('descriptor', {}).get('name')
                 for v in selected.graph.values if v.kind == 'instruction']
        required = 'atlas.mxu1_cap448_reset_tile' if role == 'reset' else 'atlas.mxu1_cap448_accumulate_tile'
        if required not in names:
            raise NativeCompilationError('unqualified_target', 'quantized loop has no admitted MXU1 body')
        selections[role] = dict(request_digest=body.digest(), check_fingerprint=selected.check_fingerprint,
                                instructions=names, allocation=asdict(selected.allocation))
    epilogue = getattr(plan, 'epilogue_precision', None)
    if epilogue is not None:
        from .pointwise import prepare_plan
        from .binding import AtlasNativeBinding, BF16_BINARY_MODES
        epilogue_plan = prepare_plan(epilogue.request)
        body = epilogue_plan.body_request()
        selected = snapshot.select(body, limits=limits)
        if selected.status != 'selected' or not selected.graph or not selected.rules or not selected.allocation:
            raise NativeCompilationError(selected.status, 'quantized epilogue tile selection: '+selected.reason)
        names = [selected.rules.symbols[value.symbol].get('descriptor',{}).get('name')
                 for value in selected.graph.values if value.kind == 'instruction']
        expected = next(descriptor.name for descriptor in AtlasNativeBinding.profile().descriptors
                        if descriptor.computation == body.nodes[-1].op and descriptor.name in BF16_BINARY_MODES)
        if names.count(expected) != 1 or BF16_BINARY_MODES[expected] != 'mul':
            raise NativeCompilationError('unqualified_target','quantized epilogue has no identical admitted pointwise product body')
        selections['epilogue'] = dict(request_digest=body.digest(),check_fingerprint=selected.check_fingerprint,
                                     instructions=names,descriptor=expected,allocation=asdict(selected.allocation))
    virtual = virtual_source(plan, layout)
    tools = Path(os.environ.get('ATLAS_OOT_BIN_DIR', Path(target_source)/'build/bin'))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    # Sizing is not native publication: semantic body selection above and
    # source attestation below still run for this exact request and snapshot.
    sizing = size_counted(plan,target_source=target_source,limits=limits)
    if sizing.record()['route'] != 'counted':
        raise NativeCompilationError('resource_limit','counted sizing changed during semantic selection')
    machine = sizing.read('checked/atlas-machine.mlir').decode()
    (destination/'compilation-pipeline.json').write_bytes(sizing.read('checked/compilation-pipeline.json'))
    if 'checked/mandatory-spilled-virtual.mlir' in dict(sizing.files):
        (destination/'mandatory-spilled-virtual.mlir').write_bytes(sizing.read('checked/mandatory-spilled-virtual.mlir'))
    coverage = sizing.record()
    if not (coverage.get('checks_covered_by_immutable_mandatory_result') is True
            and coverage['identity']['pipeline'] == 'mandatory'
            and coverage['identity']['pipeline_arguments'] == ['--atlas-compile-unscheduled']):
        _run([str(tools/'atlas-opt'), *NATIVE_CHECKS, '--verify-atlas-timing', '-'], input_text=machine)
    program = json.loads(sizing.read('checked/physical-program.json'))
    if program.get('selected_rtl_revision') != RTL_REVISION:
        raise NativeCompilationError('unqualified_target', 'quantized loop emitter revision differs')
    binary = b''.join(row['word_u32'].to_bytes(4,'little') for row in program['instructions'])
    if len(binary) > 32768*4:
        raise NativeCompilationError('resource_limit', 'quantized loop exceeds instruction memory')
    try:
        bound = instruction_bound(virtual, machine, program)
    except (ValueError, KeyError, IndexError) as error:
        raise NativeCompilationError('resource_limit', 'quantized loop instruction bound is unproved: '+str(error)) from error
    if not bound['admitted']:
        raise NativeCompilationError('resource_limit', 'quantized loop worst-case instruction bound exceeds 1000000: '+str(bound['instruction_bound']))
    bound['scalar_fallback_tile_budget'] = fallback_tiles(plan)
    bound['restoration_admission'] = layout['restoration_admission']
    def encoded(value):
        return (json.dumps(value, sort_keys=True, indent=2)+'\n').encode()
    artifacts = {'source-request.json': encoded(source.record()),
                 'already-quantized-plan.json': encoded(plan.record()),
                 'execution_plan.json': encoded(layout), 'tile-body-selection.json': encoded(selections),
                 'compilation-pipeline.json': (destination/'compilation-pipeline.json').read_bytes(),
                 'restoration-instruction-bound.json': encoded(bound),
                 'restoration-guard.json': encoded(dict(schema='atlas.exponent_restoration_guard.v1',
                     guard_block='restore_factor_done', vector_block='restore_vector', scalar_block='restore_scalar',
                     factor_body='restore_factor_body', factor_done='restore_factor_done',
                     exponent_modes=[geometry['mode'] for geometry in exponent_geometry(plan)],
                     exponent_roles=['lhs','rhs'],
                     scalar_factor_broadcast='sparse_pow2_s_minus_1_col_sum_then_row_sum',
                     join_block='restore_join', factor_header='restore_factor_header', factor_bound=8,
                     lhs_index_coefficient=4, lhs_index_offsets=[0,1,2,3],
                     rhs_index_coefficient=2, rhs_index_offsets=[0,1,16,17],
                     per_operand_range=list(fast_factor_range(plan)),
                     raw_nonzero_abs_exp2_bounds=[-26,32], exponent_pages=layout['exponent_addresses'])),
                 'atlas-virtual.mlir': virtual.encode(), 'atlas-machine.mlir': machine.encode(),
                 'physical-program.json': encoded(program)}
    if (destination/'mandatory-spilled-virtual.mlir').is_file():
        artifacts['mandatory-spilled-virtual.mlir'] = (destination/'mandatory-spilled-virtual.mlir').read_bytes()
    manifest = dict(schema='atlas.quantized_loop_compilation.v1', artifact_kind='program', engine='merlin_native',
                    request_digest=source.digest(), target_identity=source.target_identity,
                    binary_sha256=sha256(binary).hexdigest(),
                    execution_plan_sha256=sha256(artifacts['execution_plan.json']).hexdigest(),
                    stage_artifacts={key:sha256(data).hexdigest() for key,data in artifacts.items()},
                    target_inventory_sha256=sha256((Path(target_source)/'docs/selected-variant-inventory.json').read_bytes()).hexdigest(),
                    io_memory_bytes=dram_slots()*TILE_BYTES,
                    atlas_opt_sha256=sha256((tools/'atlas-opt').read_bytes()).hexdigest(),
                    atlas_emit_sha256=sha256((tools/'atlas-emit').read_bytes()).hexdigest())
    for name, data in {**artifacts, 'program.bin':binary, 'manifest.json':encoded(manifest)}.items():
        (destination/name).write_bytes(data)
    publish_route(plan,destination,sizing,target_source=target_source)
    return plan
