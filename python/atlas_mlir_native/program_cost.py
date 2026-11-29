"""Estimate emitted device work by executing the selected timing model.

This is the device term of a complete plan, not a host or board-link estimate.
No peak-throughput floors or input/output tensor sizes stand in for execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from fractions import Fraction
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ProgramEstimate:
    program_sha256: str
    inventory_sha256: str
    memory_model_sha256: str
    input_pages_sha256: str
    device_clock_hz: int
    model_source_sha256: tuple[tuple[str, str], ...]
    device_cycles: int
    retired_instructions: int
    imem_words: int
    unit_busy_cycles: tuple[tuple[str, int], ...]
    dma_load_bytes: int
    dma_store_bytes: int
    dma_commands: int
    link_service: tuple[tuple[str, str], ...] = ()

    def to_record(self):
        return {"schema": "atlas.program_estimate.v1", "numerics": "rtl", **asdict(self)}


def estimate_program(program, inventory, *, memory_model, trace_path, pages, max_cycles,
                     link_service=None, max_instructions=None):
    """Time an emitted binary using RTL numerics and an explicit memory curve.

    ``pages`` contains physical address / byte payload pairs from the candidate's
    bound input snapshot. Runtime loops and DMA commands execute in full. The
    caller owns multiplicity across launches, IMEM loading, host work, and the
    board link; this function deliberately returns no complete-plan cost.
    ``memory_model`` is a loaded npu_model curve document, including its clock.
    It may instead describe a fixed on-chip latency scenario. Changing legacy link-width
    fields in HardwareConfig does not change a curve backend.
    """
    if type(max_cycles) is not int or max_cycles <= 0:
        raise ValueError("max_cycles must be a positive integer")
    if max_instructions is not None and (type(max_instructions) is not int or max_instructions <= 0):
        raise ValueError("max_instructions must be a positive integer")
    if not isinstance(memory_model, dict):
        raise ValueError("an explicit memory model is required")
    fixed = memory_model.get("fixed_latency_cycles")
    if fixed is not None:
        if type(fixed) is not int or fixed <= 0 or "curves" in memory_model or link_service is not None:
            raise ValueError("fixed on-chip timing requires positive latency and no serial link or DDR curve")
    elif not memory_model.get("curves"):
        raise ValueError("an explicit measured memory curve is required")
    frequency = memory_model.get("frequencyGHz")
    if isinstance(frequency, bool) or not isinstance(frequency, (float, int)) or not math.isfinite(frequency) or frequency <= 0:
        raise ValueError("memory curve must declare a positive frequencyGHz")
    device_hz = Fraction(str(frequency)) * 1_000_000_000
    if device_hz.denominator != 1:
        raise ValueError("memory curve frequency must describe whole Hz")
    # Reuse the same independently checked decoder used by the composed model.
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware.core import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    import torch
    import npu_model.hardware.core as model_core
    import npu_model.hardware.dma as model_dma
    import npu_model.hardware.memory_backend as model_memory
    import npu_model.configs.hardware.default as model_config

    binary = Path(program).read_bytes()
    inventory_bytes = Path(inventory).read_bytes()
    decoder = json.loads(inventory_bytes)
    decoded = decode_binary(decoder, binary)
    instructions = [model_instruction(row, decoder, isa) for row in decoded["instructions"]]
    if not instructions:
        raise ValueError("device program is empty")
    pages = tuple(pages)
    if any(type(address) is not int or not isinstance(payload, bytes) or not payload for address, payload in pages):
        raise ValueError("input pages require an integer address and nonempty bytes")
    config = DefaultHardwareConfig()
    config.arch_state_config = replace(config.arch_state_config, numerics="rtl")
    if fixed is None:
        config.dma_memory_backend = "curve"
        config.dma_memory_params = {"curves": memory_model}
    else:
        if len(pages) != 1:
            raise ValueError("fixed on-chip timing requires one bound window prefix")
        (address, payload), = pages
        # npu_model's DMA backing represents the external address space of a launch.
        # The bound on-chip window is below the model's default DDR mapping.
        config.arch_state_config = replace(config.arch_state_config, dram_base=address, dram_size=len(payload))
        config.dma_memory_backend = "fixed"
        config.dma_memory_params = {"latency": fixed, "cycles_per_beat": 1}
    logger = Logger(LoggerConfig(filename=str(trace_path)))
    core = None
    model_modules = (model_core, model_dma, model_memory, model_config, isa)
    try:
        core = Core(config, logger)
        if link_service is not None:
            from . import link_cost
            from .link_cost import PayloadLinkBackend
            model_modules = (*model_modules, link_cost)
            if link_service.get("placement") != "dma-ddr-serial-tandem":
                raise ValueError("link service requires explicit DMA path placement")
            for unit in core.exus:
                if isinstance(unit, model_dma.DmaExecutionUnit):
                    unit.backend = PayloadLinkBackend(
                        unit.backend, device_hz=int(device_hz),
                        link_hz=link_service["clock_hz"], width_bits=link_service["width_bits"],
                        efficiency=link_service["protocol_efficiency"], beat_bytes=unit.beat_bytes)
        core.load_program(InstantiableProgram(instructions))
        if fixed is not None:
            from npu_model.hardware import sparse_memory
            # The sparse store indexes absolute addresses. The architecture's
            # checked logical window is still only the bound prefix.
            base, data = pages[0]
            core.arch_state.dram = sparse_memory.SparseMemory(base + len(data))
            model_modules = (*model_modules, sparse_memory)
        page_digest = sha256()
        for address, payload in pages:
            page_digest.update(address.to_bytes(8, "little", signed=False))
            page_digest.update(len(payload).to_bytes(8, "little"))
            page_digest.update(payload)
            core.arch_state.write_dram(address, torch.frombuffer(bytearray(payload), dtype=torch.uint8))
        dma_load = dma_store = dma_commands = 0
        cycles = issued = 0
        while not core.is_finished() and cycles < max_cycles:
            # DMA samples operands before same-edge LSU writeback. Keep the
            # pre-edge registers rather than reading a changed size after tick.
            issue_xrf = tuple(core.arch_state.xrf)
            core.tick()
            cycles += 1
            # Inspect the command that S1 actually issued, including loop trips.
            uop = core.issued_uop
            if uop is not None:
                issued += 1
                if max_instructions is not None and issued > max_instructions:
                    raise TimeoutError("device estimate exceeded replayed instruction count")
            if uop is not None and uop.insn.mnemonic in {"dma.load", "dma.store"}:
                size = int(issue_xrf[uop.insn.rs2])
                if uop.insn.mnemonic == "dma.load":
                    dma_load += size
                else:
                    dma_store += size
                dma_commands += 1
        if not core.is_finished():
            raise TimeoutError("device estimate exceeded max_cycles")
        if not core.arch_state.halted or core.arch_state.halt_reason not in {"ecall", "ebreak"}:
            raise ValueError("device program did not signal a legal completion trap")
        if any(unit.has_in_flight for unit in core.exus):
            raise ValueError("device program halted with work in flight")
        core.stop()
        return ProgramEstimate(
            sha256(binary).hexdigest(), sha256(inventory_bytes).hexdigest(),
            sha256(json.dumps(memory_model, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
            page_digest.hexdigest(), int(device_hz),
            tuple((module.__name__, sha256(Path(module.__file__).read_bytes()).hexdigest())
                  for module in model_modules),
            cycles, core.total_completed, len(binary) // 4,
            tuple((unit.name, unit.busy_cycles) for unit in core.exus),
            dma_load, dma_store, dma_commands,
            tuple(sorted((key, str(value)) for key, value in (link_service or {}).items())),
        )
    finally:
        if core is not None:
            core.close()
        logger.close()


def launch_cycle_bound(instructions, memory_model, link_service=None):
    """Conservative serialized budget for the work in a completed replay.

    Charge every replayed instruction for the longest engine operation AND a
    maximum-size DMA, without overlap. Serializing every beat also bounds DMA
    arbitration, VMEM reads, command handling, and pipeline drain. This is a
    watchdog bound only, never a price. Actual elapsed cycles are still measured.
    """
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware.mxu import MXU_OP_LATENCIES
    from npu_model.hardware.vpu import VPU_OP_LATENCIES
    from npu_model.hardware.lsu import LSU_OP_LATENCIES
    from npu_model.hardware.xlu import TRANSPOSE_CYCLES

    if type(instructions) is not int or instructions <= 0:
        raise ValueError("completed replay instruction count is required")
    config = DefaultHardwareConfig()
    # DELAY's architectural immediate is 12 bits. Two pipeline stages surround
    # execution; the other engine latencies come from the pinned model itself.
    step = 2 + max((1 << 12), TRANSPOSE_CYCLES, config.arch_state_config.mrf_depth + 3,
                   *MXU_OP_LATENCIES.values(), *VPU_OP_LATENCIES.values(), *LSU_OP_LATENCIES.values())
    beats = math.ceil(config.dma_max_transfer_bytes / config.dma_beat_bytes)
    frequency = Fraction(str(memory_model['frequencyGHz']))
    if 'fixed_latency_cycles' in memory_model:
        latency, spacing = memory_model['fixed_latency_cycles'], 1
    else:
        curves = list(memory_model['curves'].values())
        latency = max(Fraction(str(lat)) * frequency for points in curves for _, lat in points)
        # Curve pacing uses the peak of the current read/write mix. Charge the
        # slowest mix, rather than the fastest point in the entire document.
        peak = min(max(Fraction(str(bw)) for bw, _ in points) for points in curves)
        spacing = config.dma_beat_bytes * frequency * 1000 / peak
        if memory_model.get('latencyMode') == 'mess':
            # Mess overflow grows by .02 at most once per issued beat window.
            latency *= 1 + Fraction(1, 50) * instructions * beats
    link = 0
    if link_service is not None:
        link = (Fraction(config.dma_beat_bytes * 8) * frequency * 1_000_000_000
                / link_service['clock_hz'] / link_service['width_bits']
                / Fraction(str(link_service['protocol_efficiency'])))
    return instructions * (step + beats * (step + math.ceil(latency) + math.ceil(spacing) + math.ceil(link)))
