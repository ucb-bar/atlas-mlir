"""Realize a checked, static MemRef transfer region as an Atlas machine stream."""

from dataclasses import dataclass
from math import prod

from merlin.compiler.schedule.dma import Scalar, execution_plan

from .soc import SOC


@dataclass(frozen=True)
class _Buffer:
    base: int
    size: int

    @property
    def end(self):
        return self.base + self.size


class _Machine:
    def __init__(self):
        self.lines = ['module {', '  %s0 = "atlas.start"() : () -> !atlas.state']
        self.values = {0: 0}

    def emit(self, op, **fields):
        index = len(self.lines) - 1
        attrs = ", ".join(f'{key} = "{value}"' if isinstance(value, str)
                          else f"{key} = {value} : i32" for key, value in fields.items())
        self.lines.append(f'  %s{index} = "atlas.{op}"(%s{index - 1}) '
                          f'{{{attrs}}} : (!atlas.state) -> !atlas.state')

    def constant(self, register, value):
        if self.values.get(register) == value:
            return
        lower = ((value + 2048) % 4096) - 2048
        upper = ((value - lower) >> 12) & 0xfffff
        if upper:
            self.emit("upper", kind="lui", dst=register, immediate=upper)
        if lower or not upper:
            self.emit("alu_imm", kind="addi", dst=register, src=register if upper else 0,
                      immediate=lower)
        self.values[register] = value

    def scalar(self, operation, local, registers, last_uses, index):
        """Bind dynamic i32 values to temporary scalar registers."""
        op, result, operands = operation.operation, operation.result, operation.operands
        source = tuple(registers[value] for value in operands)
        for value in set(operands):
            if last_uses[value] == index:
                del registers[value]
                del last_uses[value]
        if result is not None:
            destination = next((reg for reg in range(5, 32) if reg not in registers.values()), None)
            if destination is None:
                raise ValueError("Atlas DMA scalar region exceeds the temporary register budget")
            registers[result] = destination
            if result in last_uses:
                raise ValueError("Atlas DMA scalar execution has a redefined live value")
        span = operation.span
        address = None
        if span is not None:
            if span.buffer not in local:
                raise ValueError("Atlas DMA scalar memory requires private VMEM")
            address = local[span.buffer].base + span.first_byte
            self.constant(4, address)
        if op == "constant":
            constant = operation.literal & 0xffffffff
            self.constant(destination, constant)
            return None
        if op == "load":
            self.values.pop(destination, None)
            self.emit("scalar_load", kind="lw", dst=destination, base=4, offset=0)
            return {"op": "scalar_load", "vmem_byte": address, "dst": destination}
        if op == "store":
            self.emit("scalar_store", kind="sw", src=source[0], base=4, offset=0)
            return {"op": "scalar_store", "vmem_byte": address, "src": source[0],
                    "known_src": self.values.get(source[0])}
        lhs, rhs = source
        known = {"known_lhs": self.values.get(lhs), "known_rhs": self.values.get(rhs)}
        self.values.pop(destination, None)
        self.emit("alu_reg", kind=op, dst=destination, lhs=lhs, rhs=rhs)
        return {"op": op, "dst": destination, "lhs": lhs, "rhs": rhs, **known}

    def finish(self):
        self.emit("trap", kind="ecall")
        return "\n".join((*self.lines, "}", ""))


def _definitions(steps):
    """Associate each dynamic definition with its last use in the checked stream."""
    pending = {}
    lifetimes = {}
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        if not isinstance(step, Scalar):
            continue
        if step.result is not None:
            lifetimes[index] = pending.pop(step.result, index)
        for value in step.operands:
            pending.setdefault(value, index)
    if pending:
        raise ValueError("Atlas DMA scalar operands require a preceding dynamic definition")
    return lifetimes

def lower(module, design, *, dram_bindings, launch_window):
    """Allocate private VMEM and lower each verified tag to a physical channel.

    A caller owns the provided, pairwise disjoint DRAM bindings for the
    duration of the image. Bounded i32 arithmetic uses the scalar VMEM path.
    """
    if design.name != "atlas":
        raise ValueError("Atlas DMA lowering requires the selected Atlas design")
    execution = execution_plan(module, external_buffers_disjoint=True)
    proof = execution.proof
    if not proof["events"]:
        raise ValueError("Atlas DMA requires at least one executed transfer")
    if proof["peak_pending"] > launch_window:
        raise ValueError("Atlas DMA schedule exceeds the native command ring window")
    config = design.software["configuration"]
    memory = design.memory("vmem")
    word = memory["address_unit"]["bytes"]
    row, beat = memory["row_bytes"], config["system_bytes"]
    if memory["address_unit"]["kind"] != "word" or row != beat or row % word:
        raise ValueError("Atlas DMA requires matching VMEM row, beat and word geometry")
    if type(dram_bindings) is not dict or any(type(key) is not int or type(value) is not int
                                             for key, value in dram_bindings.items()):
        raise ValueError("Atlas DMA needs a caller buffer ordinal to physical DRAM base map")
    callers = {item["buffer"] for item in proof["buffers"] if item["caller"]}
    if callers != dram_bindings.keys():
        raise ValueError("Atlas DMA requires a binding for each caller buffer")
    ddr = SOC.memory_region("ddr")
    dram, local, cursor = {}, {}, 0
    tag_buffers = {event["tag"]["buffer"] for event in proof["events"]}
    transferred = {event[key]["buffer"] for event in proof["events"] for key in ("source", "destination")}
    for item in proof["buffers"]:
        identity, space = item["buffer"], item["memory_space"]
        if identity in tag_buffers:
            continue
        size = item["element_bytes"] * prod(item["shape"])
        if item["caller"]:
            base = dram_bindings[identity]
            if space != 0 or base % beat or not ddr.base <= base < base + size <= min(ddr.end, 1 << 32):
                raise ValueError("Atlas caller DMA buffer must fit an aligned selected DDR range")
            dram[identity] = _Buffer(base, size)
        elif space == 1:
            cursor = (cursor + row - 1) // row * row
            if cursor + size > memory["bytes"]:
                raise ValueError("Atlas static DMA allocations exceed VMEM")
            local[identity] = _Buffer(cursor, size)
            cursor += size
        elif identity in transferred:
            raise ValueError("Atlas DMA requires caller DDR and private VMEM data buffers")

    ordered = sorted(dram.values(), key=lambda value: value.base)
    if any(left.end > right.base for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Atlas DDR bindings violate the verified disjoint caller buffers")

    machine = _Machine()
    machine.emit("dma_config", channel=0, base_reg=0)
    events, channels = [], {}
    steps = execution.steps
    lifetimes = _definitions(steps)
    registers = {}
    last_uses = {}
    for index, event in enumerate(steps):
        if isinstance(event, Scalar):
            effect = machine.scalar(event, local, registers, last_uses, index)
            if effect is not None:
                events.append(effect)
            if event.result is not None:
                if lifetimes[index] == index:
                    del registers[event.result]
                else:
                    last_uses[event.result] = lifetimes[index]
            continue
        tag = (event["tag"]["buffer"], event["tag"]["first_byte"])
        if event["op"] == "wait":
            channel = channels.pop(tag)
            machine.emit("dma_wait", channel=channel)
            events.append({"op": "wait", "channel": channel})
            continue

        src, dst = event["source"], event["destination"]
        if src["buffer"] in dram and dst["buffer"] in local:
            host, device, direction = src, dst, "load"
        elif dst["buffer"] in dram and src["buffer"] in local:
            host, device, direction = dst, src, "store"
        else:
            raise ValueError("Atlas DMA requires one DDR buffer and one VMEM buffer")
        host_base = dram[host["buffer"]].base + host["first_byte"]
        local_base = local[device["buffer"]].base + device["first_byte"]
        size = host["end_byte"] - host["first_byte"]
        if host_base % beat or local_base % row or size % beat or size > config["system_max_transfer_bytes"]:
            raise ValueError("Atlas DMA span violates alignment, size or beat constraints")
        channel = next((candidate for candidate in range(config["dma_channels"])
                        if candidate not in channels.values()), None)
        if channel is None:
            raise ValueError("Atlas DMA has too many live completion tags for the available channels")
        channels[tag] = channel
        machine.constant(1, local_base // word)
        machine.constant(2, host_base)
        machine.constant(3, size)
        machine.emit("dma", direction=direction, channel=channel, reg=1, dram=2, size=3)
        events.append({"op": direction, "channel": channel, "dram_byte": host_base,
                       "vmem_byte": local_base, "bytes": size})

    return machine.finish(), {
        "schema": "atlas.memref_dma.v1", "design_sha256": design.sha256,
        "source_sha256": proof["generic_mlir_sha256"], "peak_pending": proof["peak_pending"],
        "scalar_loads": proof["scalar_loads"], "scalar_stores": proof["scalar_stores"],
        "events": events, "bindings": {key: {"base": value.base, "size": value.size}
                                     for key, value in dram.items()},
    }
