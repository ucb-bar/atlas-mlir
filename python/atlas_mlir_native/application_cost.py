"""Time launches encountered by replaying the emitted host publication.

The replay driver owns input binding and native host-library execution. It must
use the supplied runtime class, then return its instance after finish(). No
static image inventory is treated as an execution schedule.
"""
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .program_cost import estimate_program


def estimate_compiled_application(directory, *, replay, runtime_type, memory_model,
                                  max_cycles, link_service=None):
    """Retain each launched binary, its actual input snapshot and device cost.

    This returns device and publication accounting, not a complete elapsed time:
    actual emitted host instructions must separately be counted on Spike. IMEM
    writes and starts are recorded rather than assigned an invented cycle cost.
    Each launch assumes reset VMEM/registers and timing state, matching the
    functional checker. Persistent device state across launches is unsupported.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    instances = []

    class TimedRuntime(runtime_type):
        def __init__(self, atlas_root, *args, **kwargs):
            super().__init__(atlas_root, *args, **kwargs)
            self.cost_launches = []
            self.cost_imem_writes = 0
            self.cost_inventory = Path(atlas_root) / "docs/selected-variant-inventory.json"
            instances.append(self)

        def write(self, context, address, word):
            if 0x20000 <= address < 0x40000:
                self.cost_imem_writes += 1
            if address == 0x40018 and word == 1 and not self.running:
                residency = getattr(self, "residency", None)
                if residency is not None:
                    # A resident start runs its published image at its entry word (IMEM words 0 and 1 hold the jump
                    # there and its delay slot); time that image's body, which the runtime revalidates word for word.
                    if self.starts >= len(residency["starts"]):
                        raise ValueError("costed start beyond the published resident schedule")
                    digest = residency["starts"][self.starts][0]
                    raw = self.images[digest][0]
                else:
                    raw = b"".join(self.imem[index].to_bytes(4, "little") for index in range(len(self.imem)))
                    digest = sha256(raw).hexdigest()
                if digest not in self.images or self.images[digest][0] != raw:
                    raise ValueError("costed launch differs from compiled publication")
                prefix = getattr(self, "active_bytes", {}).get(digest, len(self.memory))
                launch = directory / f"launch-{len(self.cost_launches):05d}"
                launch.mkdir()
                binary, snapshot = launch / "program.bin", launch / "input.bin"
                binary.write_bytes(raw)
                payload = bytes(memoryview(self.memory)[:prefix])
                snapshot.write_bytes(payload)
                estimate = estimate_program(binary, self.cost_inventory, memory_model=memory_model,
                    trace_path=launch / "trace.json", pages=((self.base, payload),),
                    max_cycles=max_cycles, link_service=link_service)
                self.cost_launches.append(estimate)
                import json
                (launch / "estimate.json").write_text(json.dumps(estimate.to_record(), indent=2) + "\n")
            return super().write(context, address, word)

    runtime = replay(TimedRuntime)
    if len(instances) != 1 or runtime is not instances[0]:
        raise ValueError("replay must return its single bound runtime")
    if runtime.errors or len(runtime.cost_launches) != runtime.starts:
        raise ValueError("replay did not successfully cost every executed launch")
    if not runtime.cost_launches:
        raise ValueError("replay contains no device launches")
    clocks = {row.device_clock_hz for row in runtime.cost_launches}
    if len(clocks) != 1:
        raise ValueError("launches have inconsistent device clocks")
    return dict(schema="atlas.application_device_cost.v1",
        scope="device execution only; host and publication timing required separately",
        launches=[row.to_record() for row in runtime.cost_launches],
        device_cycles=sum(row.device_cycles for row in runtime.cost_launches),
        device_clock_hz=clocks.pop(), starts=runtime.starts,
        imem_words_written=runtime.cost_imem_writes,
        host_transfer_bytes=sum(row["bytes"] for row in runtime.transfers),
        dma_load_bytes=sum(row.dma_load_bytes for row in runtime.cost_launches),
        dma_store_bytes=sum(row.dma_store_bytes for row in runtime.cost_launches))


def complete_seconds(device_record, *, host_instructions, host_cpi, host_clock_hz):
    """Add authenticated generated host work to device time, in exact seconds.

    host_instructions must exclude device waiting already included in the device
    term and include IMEM publication and launch instructions. Unknown terms
    refuse comparison; neither IMEM word counts nor starts imply fixed timing.
    """
    if type(host_instructions) is not int or host_instructions < 0:
        raise ValueError("generated host instruction count is required")
    if host_cpi is None or Fraction(str(host_cpi)) <= 0:
        raise ValueError("target host CPI calibration is required")
    if type(host_clock_hz) is not int or host_clock_hz <= 0:
        raise ValueError("target host clock is required")
    return (Fraction(device_record["device_cycles"], device_record["device_clock_hz"])
            + host_instructions * Fraction(str(host_cpi)) / host_clock_hz)
