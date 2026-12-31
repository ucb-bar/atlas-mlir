"""The generated host callbacks over penguin-perfmodel, the functional reference the exactness gate checks against.

PenguinFunctionalRuntime serves the generated host's callback ABI, checks each launch, writes the runtime.json record,
and executes every launch in the pinned penguin-perfmodel binary (penguin_model.py). The model stalls on hazards
(--interlocked), as the RTL does when it arbitrates VMEM banks and backpressures DMA. Each launch
gets the host's device memory as its DRAM (or as VMEM, when the device window is the VMEM bus window
[0x2000_0000, 0x2018_0000)), VMEM filled with 0xCD, and the launched IMEM image; afterwards the device memory is read
back with --dump-dram or --dump-vmem and checked against the image's declared outputs. With the device memory in DRAM, VMEM
keeps what the launch before left there.

Each DMA transfer must stay inside the declared bus window and VMEM, with DDR loads also allowed in the resident
arena, and with DDR also transfers to and from VMEM. A violation fails the launch before its memory is taken back.

What penguin-perfmodel computes is what the gate checks.
"""
from __future__ import annotations

import ctypes as ct
from collections import Counter
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re

from model_runtime import READ, WRITE, MEMORY, output_ranges, active_dram_prefix, check_immutable_memory, constant_spans
import penguin_model

# Executed DMA commands, read from the Kanata trace's instruction labels to cross-check the JSON transfer list.
# The model's DMA0 counter also counts dma.config, so the split keeps it to check the total.
_DMA = re.compile(r"^L\t\d+\t0\t\s*\d+: dma\.(load|store|config)\b", re.MULTILINE)
_PC = re.compile(r"^L\t\d+\t0\t\s*(\d+):", re.M)
_NOP = 0x00000013  # addi x0, x0, 0


def dma_window(base, load_bytes, store_bytes, *, memory=None):
    kind, _ = penguin_model.bus_target(base, load_bytes)
    if (memory is not None and kind != memory) or not 0 < store_bytes <= load_bytes:
        raise ValueError("DMA window does not match the declared memory placement")
    if kind == "vmem" and load_bytes != store_bytes:
        raise ValueError("only DDR supports a resident DMA arena")
    return dict(base=base, load=load_bytes, store=store_bytes, mem=kind)


def check_dma_bounds(rows, window, launch):
    base = window["base"]
    for row in rows:
        operation, address, length, vmem = row["op"], row["addr"], row["bytes"], row["vmem"]
        location = f"(launch {launch}, cycle {row['cycle']})"
        kept = window["mem"] == "dram" and (penguin_model.VMEM_BUS_BASE <= address < address + length
                                            <= penguin_model.VMEM_BUS_BASE + penguin_model.VMEM_BYTES)
        if row["mem"] != ("vmem" if kept else window["mem"]):
            raise AssertionError(f"DMA {operation} reaches {row['mem']} through the bus, not the published window: "
                                 f"{address:#x}+{length} {location}")
        if not kept and not base <= address < address + length <= base + window[operation]:
            raise AssertionError(f"DMA {operation} leaves published window: {address:#x}+{length} {location}")
        if not 0 <= vmem < vmem + length <= penguin_model.VMEM_BYTES:
            raise AssertionError(f"DMA {operation} leaves VMEM: offset {vmem:#x}+{length} {location}")


def check_dma_evidence(run):
    if not run.trace:
        raise AssertionError("penguin-perfmodel did not provide the requested Kanata trace")
    if not run.trace.startswith("Kanata\t0004\n") or not _PC.search(run.trace):
        raise AssertionError("penguin-perfmodel provided an invalid Kanata trace")
    traced = Counter(_DMA.findall(run.trace))
    if sum(traced.values()) != run.units["DMA0"]["instructions"]:
        raise AssertionError("traced DMA commands differ from the model's DMA0 instruction count")
    listed = Counter(row["op"] for row in run.dma)
    if any(traced[key] != listed[key] for key in ("load", "store")):
        raise AssertionError("penguin-perfmodel's DMA transfer list differs from its trace")
    return listed


def _jal_x0(imm: int) -> int:
    """jal x0, imm in the Atlas encoding (RV32 J-type; the immediate counts 2 per instruction, as the compiler emits)."""
    return ((imm >> 20 & 1) << 31 | (imm >> 1 & 0x3FF) << 21 | (imm >> 11 & 1) << 20 | (imm >> 12 & 0xFF) << 12
            | 0x6F)


def resident_schedule(deployment):
    """The deployment's resident start schedule, or None for the word-0 rule."""
    provider = deployment["provider"]
    record = provider.get("imem_residency")
    if not record:
        return None
    images, starts, calls = record.get("images"), record.get("starts"), record.get("calls")
    imem_words = provider["host_map"]["imem_bytes"] // 4
    paths = {row["path"]: row["sha256"] for row in provider["images"]}
    if (record.get("schema") != "atlas.imem_residency.v1" or record.get("runtime") != "atlas_host_keep_images"
            or record.get("copy_words") != imem_words or type(images) is not list
            or not set(images) <= set(paths.values())
            or type(starts) is not list or len(starts) != record.get("launches")
            or any(type(row) is not list or len(row) != 2 or type(row[0]) is not int
                   or not 0 <= row[0] < len(images) for row in starts)):
        raise AssertionError("resident IMEM record differs from the deployment")
    launching = [call for call in provider["regions"] if call["launches_per_invocation"]]
    if type(calls) is not list or len(calls) != len(launching):
        raise AssertionError("resident IMEM record lacks a launching call's program identity")
    expected = []
    for call, row in zip(launching, calls):
        if (type(row) is not list or len(row) != 2 or row[0] != call["context_index"] or type(row[1]) is not list
                or len(row[1]) != call["launches_per_invocation"] or any(path not in paths for path in row[1])):
            raise AssertionError("resident IMEM record lacks a launching call's program identity")
        digests = [paths[path] for path in row[1]]
        launch = call.get("device_launch_schedule")
        if launch and digests != [launch["images"][run["image"]] for group in launch["groups"]
                                  for _ in range(group["repeat"]) for run in group["runs"] for _ in range(run["count"])]:
            raise AssertionError("resident call programs differ from the call's compiled launch schedule")
        expected += digests
    schedule = [(images[image], entry) for image, entry in starts]
    if [digest for digest, _ in schedule] != expected:
        raise AssertionError("resident start schedule differs from the compiled calls' programs")
    return dict(starts=schedule, imem_words=imem_words)


# Large in BF16, since an addition would hide a small number.
GARBAGE = 0x7F
LIBC = ct.CDLL(None, use_errno=True)


class PenguinFunctionalRuntime:
    """The generated host's callback ABI, with every launch executed by penguin-perfmodel."""

    def __init__(self, atlas_root: Path, model_root: Path | None, images: list[bytes], output: Path,
                 *, memory_bytes=262144, memory_base=None, image_plans=None, max_instructions=1_000_000,
                 immutable_loads=(), capacity_base=None,
                 capacity_bytes=None, resident_images=None, max_cycles=None, dma_memory=None, dma_limits=None,
                 direct=False):
        from tools.check_program_decode import decode_binary

        if type(memory_bytes) is not int or memory_bytes <= 0:
            raise ValueError("memory_bytes must be a positive integer")
        if type(max_instructions) is not int or max_instructions <= 0:
            raise ValueError("max_instructions must be a positive integer")
        self.model_root = Path(model_root) if model_root else penguin_model.penguin_root()
        self.identity = penguin_model.penguin_identity(self.model_root)
        self.binary = Path(self.identity["binary"])
        # A bound always applies, so a body that loops cannot hang the gate: 100 cycles per budgeted instruction.
        self.max_cycles = 100 * max_instructions if max_cycles is None else max_cycles
        self.inventory = json.loads((Path(atlas_root) / "docs/selected-variant-inventory.json").read_text())
        self.images = {sha256(raw).hexdigest(): (raw, decode_binary(self.inventory, raw)) for raw in images}
        for raw, decoded in self.images.values():
            for row in decoded["instructions"]:
                if row["operation"].startswith("atlas.csr") and row["fields"].get("rd", 0) != 0:
                    raise AssertionError("functional backend refuses CSR counters or timing observations")
        self.image_plans = json.loads(json.dumps(image_plans or {}))
        if set(self.image_plans) != set(self.images):
            raise AssertionError("functional execution requires every compiled image's output footprint")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.base = 0x90000000 if memory_base is None else memory_base
        self.staging_bytes = memory_bytes
        self.immutable_loads = []
        for address, data in immutable_loads:
            end = address + len(data)
            if (capacity_base is None or capacity_bytes is None or not data
                    or not capacity_base <= self.base <= address < end <= capacity_base + capacity_bytes
                    or address < self.base + self.staging_bytes
                    or any(address < row["address"] + row["bytes"] and row["address"] < end
                           for row in self.immutable_loads)):
                raise ValueError("immutable initial load exceeds capacity or overlaps another range")
            self.immutable_loads.append(dict(address=address, bytes=len(data), sha256=sha256(data).hexdigest()))
            memory_bytes = max(memory_bytes, end - self.base)
        load, store = (memory_bytes, self.staging_bytes) if dma_limits is None else dma_limits
        if load > memory_bytes or store > self.staging_bytes:
            raise ValueError("DMA bounds exceed mapped device memory")
        self.dma_window = dma_window(self.base, load, store, memory=dma_memory)
        # With DIRECT access the host copies to and from its own memory at these addresses, and no callback sees it. That
        # memory is locked while a launch runs.
        self.direct = direct
        self.memory = (memoryview((ct.c_ubyte * memory_bytes).from_address(self.base)).cast("B") if direct
                       else bytearray([0xa5]) * memory_bytes)
        for address, data in immutable_loads:
            self.memory[address - self.base:address - self.base + len(data)] = data
        self.ranges = {d: output_ranges(plan, self.base, len(self.memory)) for d, plan in self.image_plans.items()}
        # A launch sees the memory up to its last live port, and each run of its constants, which no launch can write.
        self.active_bytes = {d: active_dram_prefix(plan, self.base, len(self.memory), store)
                             for d, plan in self.image_plans.items()}
        self.constants = {d: constant_spans(plan, self.base + store, self.base + len(self.memory))
                          for d, plan in self.image_plans.items()}
        self.max_instructions = max_instructions
        self.kept = bytes([penguin_model.VMEM_FILL]) * penguin_model.VMEM_BYTES
        self.imem = {}
        self.starts, self.polls, self.running = 0, 0, False
        self.errors, self.launches, self.transfers = [], [], []
        self.dma = dict(load=0, store=0)
        self.dma_bytes, self.dma_spans, self.dma_sequence = Counter(), {}, sha256()
        self.dma_transfers, self.dma_beyond_active = 0, 0
        self._instructions, self._current_image = 0, None
        self.residency = None
        if resident_images is not None:
            starts, capacity = resident_images["starts"], resident_images["imem_words"]
            if type(capacity) is not int or not 3 <= capacity <= 0x8000 or not starts:
                raise ValueError("resident images require a positive IMEM size and a published start schedule")
            for digest, entry in starts:
                if digest not in self.images or type(entry) is not int:
                    raise ValueError("resident start names an unpublished image or a non-integer entry")
            self.residency = dict(starts=[tuple(row) for row in starts], imem_words=capacity, imem=[None] * capacity,
                                  imem_words_written=0,
                                  words={digest: [int.from_bytes(raw[i:i+4], "little") for i in range(0, len(raw), 4)]
                                         for digest, (raw, _) in self.images.items()})
        access = (MEMORY(), MEMORY()) if direct else (MEMORY(self.put), MEMORY(self.get))
        self.callbacks = READ(self.read), WRITE(self.write), *access
        self._refresh_progress("ready")

    def _refresh_progress(self, status):
        record = dict(starts=self.starts, instructions=self._instructions, transfercount=len(self.transfers),
                      errors=list(self.errors), currentimage=self._current_image, status=status)
        temporary = self.output / ".progress.json.tmp"
        temporary.write_text(json.dumps(record, sort_keys=True) + "\n")
        temporary.replace(self.output / "progress.json")

    def read(self, _, address):
        if address == 0x40004:
            return self.starts
        if address != 0x40008:
            self.errors.append(f"unexpected CSR read {address:#x}")
            return 3
        if not self.running:
            return 5
        self.polls += 1
        if self.polls == 1:
            return 0
        self._protect(mmap.PROT_READ | mmap.PROT_WRITE)
        self.running = False
        return 3 if self.errors else 5

    def _protect(self, access):
        """Set the host's ACCESS to the memory that it shares with the device. With 0, PROT_NONE, a host that touches it faults."""
        if self.direct and LIBC.mprotect(ct.c_void_p(self.base), ct.c_size_t(len(self.memory)), access):
            raise OSError(ct.get_errno(), "mprotect of the shared window failed")

    def write(self, _, address, word):
        if 0x20000 <= address < 0x40000:
            if (address - 0x20000) % 4:
                self.errors.append("unaligned instruction memory write")
                return
            index = (address - 0x20000) // 4
            if self.running:
                self.errors.append("instruction memory write while the device runs")
                return
            if self.residency is not None:
                resident = self.residency
                if index >= resident["imem_words"]:
                    self.errors.append("instruction memory write beyond the declared IMEM")
                else:
                    resident["imem"][index] = word
                    resident["imem_words_written"] += 1
                return
            if address == 0x20000:
                self.imem.clear()
            self.imem[index] = word
            return
        if address != 0x40018 or word != 1 or self.running:
            self.errors.append(f"unexpected launch CSR {address:#x}:{word}")
            return
        self.starts += 1
        self.polls, self.running = 0, True
        try:
            self._launch()
            self._protect(0)
        except Exception as error:
            self.errors.append(repr(error))
            try:
                self._refresh_progress("failed")
            except Exception as progress_error:
                self.errors.append("progress update failed: " + repr(progress_error))

    def _program(self):
        """The IMEM words this start executes from word 0, its published image digest, and its resident entry."""
        if self.residency is None:
            raw = b"".join(self.imem[index].to_bytes(4, "little") for index in range(len(self.imem)))
            digest = sha256(raw).hexdigest()
            self._current_image = digest
            if digest not in self.images or self.images[digest][0] != raw:
                raise AssertionError("launched image differs from compiled publication")
            return raw, digest, None
        resident = self.residency
        if self.starts > len(resident["starts"]):
            raise AssertionError("start beyond the published resident schedule")
        digest, entry = resident["starts"][self.starts - 1]
        self._current_image = digest
        words, imem = resident["words"][digest], resident["imem"]
        if not 2 <= entry <= resident["imem_words"] - len(words):
            raise AssertionError("published resident entry or image lies outside IMEM")
        # Word 0 must be exactly the jump to this start's entry and word 1 a NOP.
        if imem[0] != _jal_x0(2 * entry):
            raise AssertionError("IMEM word 0 is not the jump to this start's published entry")
        if imem[1] != _NOP:
            raise AssertionError("IMEM word 1, the entry jump's delay slot, is not a NOP")
        if imem[entry:entry + len(words)] != words:
            raise AssertionError("IMEM at the published entry differs from this start's compiled image")
        # The model executes the real IMEM from word 0, so the entry jump is executed, not only compared. Words that
        # were never written are zero, which the model decodes as illegal and halts on; that refuses the start.
        end = entry + len(words)
        raw = b"".join((imem[i] or 0).to_bytes(4, "little") for i in range(end))
        return raw, digest, entry

    def _diagnose_resident_exit(self, raw, entry, memory):
        """Name a resident start that left its body: the words between the entry sequence and the body are zero and
        halt as illegal, and a re-entry into words 0 and 1 shows in the trace (a short traced rerun)."""
        run = penguin_model.run_program(raw, max_cycles=min(self.max_cycles, 100_000),
                                        interlocked=True, trace=True, binary=self.binary,
                                        scratch=self.output, **memory)
        pcs = [int(pc) for pc in _PC.findall(run.trace or "")]
        if pcs.count(0) > 1 or pcs.count(1) > 1:
            raise AssertionError("execution re-entered the IMEM entry sequence")
        if any(2 <= pc < entry for pc in pcs[2:]) or (run.halt == "illegal" and 2 <= run.pc < entry):
            raise AssertionError("execution left the launched image backward")

    def _launch(self):
        raw, digest, entry = self._program()
        active = self.active_bytes[digest]
        initial = bytes(memoryview(self.memory)[:active])
        kind, at = penguin_model.bus_target(self.base, active)
        preload, constants = [(at, initial)], self.constants[digest]
        if constants and kind != "dram":
            raise AssertionError("constants of their own need DRAM")
        preload += [(first, bytes(memoryview(self.memory)[first - self.base:end - self.base])) for first, end in constants]
        memory = ({"dram": preload, "dump_dram": [(at, active)], "vmem": [(0, self.kept)],
                   "dump_vmem": [(0, len(self.kept))]} if kind == "dram"
                  else {"vmem": preload, "dump_vmem": [(at, active)]})
        run = penguin_model.run_program(raw, max_cycles=self.max_cycles, interlocked=True,
                                        trace=True, binary=self.binary, scratch=self.output,
                                        **memory)
        if not run.halted or run.halt not in ("ebreak", "ecall"):
            if entry is not None:
                self._diagnose_resident_exit(raw, entry, memory)
            raise AssertionError(f"generated image failed to halt normally: stop={run.stop} halt={run.halt} "
                                 f"error={run.error}")
        if run.instructions > self.max_instructions:
            raise AssertionError("launch exceeded the instruction budget")
        listed = check_dma_evidence(run)
        self.check_dma(run.dma, active, constants)
        actual = (run.dram if kind == "dram" else run.vmem)[0]
        if kind == "dram":
            self.kept, = run.vmem
        check_immutable_memory(initial, actual, self.ranges[digest])
        for first, last in self.ranges[digest]:
            self.memory[first:last] = actual[first:last]
        for key in ("load", "store"):
            self.dma[key] += listed[key]
        self.launches.append(dict(index=self.starts, image_sha256=digest,
                                  **({} if entry is None else {"imem_entry": entry}),
                                  instructions=run.instructions, cycles=run.cycles, final_pc=run.pc,
                                  halt_reason=run.halt, busy_cycles=run.busy_cycles(),
                                  dma_transfers=len(run.dma), active_window_base=self.base, active_window_bytes=active,
                                  active_memory_before_sha256=sha256(initial).hexdigest(),
                                  active_memory_after_sha256=sha256(actual).hexdigest()))
        plan = self.image_plans[digest]
        if packed := plan.get("packed_inputs"):
            self.launches[-1]["packed_sha256"] = {
                str(address): sha256(initial[address - self.base:address - self.base + plan["input_payload_bytes"][i]]).hexdigest()
                for i in packed for address in [plan["input_addresses"][i]]}
        self._instructions += run.instructions
        if self.starts % 128 == 0:
            self._refresh_progress("running")

    def check_dma(self, rows, active, constants=()):
        """Refuse the launch if any executed transfer left the device window or VMEM; record what it moved.

        The memory of a launch ends with its live ports and its CONSTANTS. A store past the ports would vanish, and a
        launch with constants reads nothing between the two.
        """
        check_dma_bounds(rows, self.dma_window, self.starts)
        base = self.dma_window["base"]
        for row in rows:
            operation, address, length = row["op"], row["addr"], row["bytes"]
            if (constants or operation == "store") and address + length > base + active and not any(
                    first <= address and address + length <= end for first, end in constants):
                raise AssertionError(f"a DMA {operation} at {address:#x} reaches neither a live port nor a constant")
            if address + length > base + active:
                self.dma_beyond_active += 1
            self.dma_transfers += 1
            self.dma_bytes[operation] += length
            low, high = self.dma_spans.get(operation, (address, address + length))
            self.dma_spans[operation] = min(low, address), max(high, address + length)
            self.dma_sequence.update(json.dumps((operation, address, length), separators=(",", ":")).encode() + b"\n")

    def dma_record(self):
        """The per-transfer bounds audit."""
        return dict(transfers=self.dma_transfers, commands=dict(self.dma), bytes=dict(self.dma_bytes),
                    spans={key: dict(first=low, end=high) for key, (low, high) in self.dma_spans.items()},
                    window=dict(self.dma_window), vmem_bytes=penguin_model.VMEM_BYTES,
                    transfers_beyond_active_prefix=self.dma_beyond_active,
                    ordered_events_sha256=self.dma_sequence.hexdigest())

    def _transfer(self, operation, address, value, count):
        if self.running:
            raise AssertionError("host memory transfer precedes device completion")
        if (operation == "write" and self.immutable_loads
                and not self.base <= address <= address + count <= self.base + self.staging_bytes):
            raise AssertionError("per-call host write leaves regional staging")
        offset = address - self.base
        if offset < 0 or count < 0 or offset + count > len(self.memory):
            raise AssertionError("host transfer exceeds declared memory")
        if operation == "write":
            payload = ct.string_at(value, count)
            self.memory[offset:offset + count] = payload
        else:
            payload = bytes(self.memory[offset:offset + count])
            ct.memmove(value, payload, count)
        self.transfers.append(dict(index=len(self.transfers), operation=operation, address=address, bytes=count,
                                   after_launch=self.starts, sha256=sha256(payload).hexdigest(), path=None))

    def put(self, _, address, value, count):
        try:
            self._transfer("write", address, value, count)
            return 0
        except Exception as error:
            self.errors.append(repr(error))
            return 1

    def get(self, _, address, value, count):
        try:
            self._transfer("read", address, value, count)
            return 0
        except Exception as error:
            self.errors.append(repr(error))
            return 1

    def finish(self):
        after = penguin_model.penguin_identity(self.model_root)
        if self.running:
            self.errors.append("the host did not wait for the last launch")
        if self.residency is not None and self.starts != len(self.residency["starts"]):
            self.errors.append(f"{self.starts} starts differ from the published resident schedule's "
                               f"{len(self.residency['starts'])}")
        if after["binary_sha256"] != self.identity["binary_sha256"] or after["revision"] != self.identity["revision"]:
            self.errors.append("reference model changed during execution")
        record = dict(backend="penguin-perfmodel", numerics="rtl", model_revision=after["revision"],
            model_identity=after, interlocked=True,
            arithmetic="penguin-perfmodel rtl-numerics executing the published IMEM words",
            timing="penguin-perfmodel cycles per launch (reported; not part of the exactness verdict)",
            errors=self.errors, launches=self.launches, transfers=self.transfers, trace_payloads=False,
            compact_dram_prefix=True, host_memory_bytes=len(self.memory),
            memory_audit="per-image active device prefix with hard model bounds",
            active_window_bytes=self.active_bytes,
            dma_bounds=self.dma_record(), register_seed=penguin_model.REGISTER_SEED,
            total_instructions=sum(item["instructions"] for item in self.launches),
            total_cycles=sum(item["cycles"] for item in self.launches),
            image_plan_sha256={digest: sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                               for digest, plan in self.image_plans.items()})
        if self.residency is not None:
            record.update(imem_residency=dict(imem_words=self.residency["imem_words"],
                                              imem_words_written=self.residency["imem_words_written"],
                                              published_starts=len(self.residency["starts"])))
        if self.immutable_loads:
            record.update(immutable_initial_loads=self.immutable_loads, staging_bytes=self.staging_bytes)
        self._refresh_progress("failed" if self.errors else "finished")
        (self.output / "runtime.json").write_text(json.dumps(record, indent=2) + "\n")
        if self.errors:
            raise AssertionError(self.errors)
        return record
