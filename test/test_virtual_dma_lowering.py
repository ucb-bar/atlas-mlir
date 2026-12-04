"""Atomic tile DMA lowers to launches; insert-atlas-dma-waits completes them."""

from __future__ import annotations

from itertools import product
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

import atlas_assembler as assembler
from check_dma_ring import check_binary
from test_virtual_dma import (
    STATE, constants, copy, dma_load, dma_store, tile, wrap,
)
from test_virtual_lowering import BIN, ROOT, emitted, lower, object_words, run
from test_virtual_mxu_handles import program, load, reset, readout
from test_virtual_mxu_lowering import instructions


MARKER = "atlas.virtual_dma_transfer"
WINDOW = json.loads((ROOT / "runtime/selected-host-map.json").read_text())["dma_command_slots"] - 1
STAGING_WORD = 131072
MXU_EXAMPLES = {
    "fp8": ROOT / "test/examples/virtual_dma_mxu.mlir",
    "bf16": ROOT / "test/examples/virtual_dma_mxu_bf16.mlir",
}


def observed(entries: list[dict]) -> list[tuple[dict, dict[int, int]]]:
    registers = {index: 0 for index in range(32)}
    result = []
    for entry in entries:
        result.append((entry, registers.copy()))
        fields = entry["fields"]
        operation = entry["operation"]
        if operation == "atlas.upper" and fields["kind"] == "lui":
            registers[fields["dst"]] = fields["immediate"] << 12
        elif operation == "atlas.alu_imm" and fields["kind"] == "addi":
            registers[fields["dst"]] = registers[fields["src"]] + fields["immediate"]
        elif operation == "atlas.alu_reg" and fields["kind"] == "add":
            registers[fields["dst"]] = registers[fields["lhs"]] + registers[fields["rhs"]]
        registers = {key: value & 0xffffffff for key, value in registers.items()}
        registers[0] = 0
    return result


def independent_work() -> str:
    # The MXU chain runs while the load is in flight; the store of its tile
    # is the tile's first use, and independent VPU work follows the store.
    pure = (f'    %independent = "atlas.virtual_vpu_unary"(%seed) '
            f'{{kind = "relu"}} : ({tile("bf16")}) -> {tile("bf16")}')
    source = program(
        *constants("bf16"), load("io2", "s0", "weight"),
        dma_load("bf16", before="s0", after="s1"),
        "    %later_addr = arith.constant -2147481600 : i32",
        "    %later_size = arith.constant 2048 : i32",
        reset("s1", "s2", "acc0"),
        readout("s2", "s3", "product", "acc0"),
        dma_store("bf16", before="s3", after="s4").replace(
            "%addr, %size", "%later_addr, %later_size"),
        pure, final_state="s4",
    )
    return source.replace("atlas.output_dram_base = 2415923200",
                          "atlas.output_dram_base = 2415927296")


def replace_operation(line: str, name: str, fields: str) -> str:
    return re.sub(r'"atlas\.[^"]+"(\([^)]*\)) .*? : \(',
                  lambda match: f'"atlas.{name}"{match[1]} {{{fields}}} : (', line)


def queued_transfers(loads: int = 1, stores: int | None = None, *, shared_output: bool = False) -> str:
    # Distinct load spans keep memory hazards separate from window pressure.
    if stores is None:
        stores = loads
    body = [f'    %io0 = "atlas.virtual_start"() : () -> {STATE}', "    %size = arith.constant 1024 : i32"]
    if shared_output:
        body.append("    %out = arith.constant -2146435072 : i32")
    elif loads == stores:
        body.append("    %delta = arith.constant 1048576 : i32")
    for index in range(loads):
        body.append(f"    %in{index} = arith.constant {0x80000000 + index * 1024} : i32")
    before = "io0"
    for index in range(loads):
        after = f"load{index}"
        body.append(dma_load("fp8", before, after, f"t{index}", f"in{index}"))
        before = after
    for index in range(stores):
        after = f"store{index}"
        output = "out" if shared_output else f"out{index}"
        if not shared_output:
            if loads == stores:
                body.append(f"    %out{index} = arith.addi %in{index}, %delta : i32")
            else:
                body.append(f"    %out{index} = arith.constant {0x80100000 + index * 1024} : i32")
        body.append(dma_store("fp8", before, after, f"t{index % loads}").replace("%addr, %size", f"%{output}, %size"))
        before = after
    return wrap(body, final=before)


def pack_beside_load() -> str:
    """A BF16 load, then a PACK of an unrelated tile, then the load's use."""
    return wrap([
        f'    %io0 = "atlas.virtual_start"() : () -> {STATE}', *constants("bf16"),
        "    %size8 = arith.constant 1024 : i32",
        "    %out = arith.constant -2146435072 : i32",
        f'    %input, %seed = "atlas.virtual_input_bf16"(%io0) {{index = 0 : i32}} '
        f': ({STATE}) -> ({STATE}, {tile("bf16")})',
        dma_load("bf16", "input", "loaded"),
        f'    %packed = "atlas.virtual_pack_fp8"(%seed) {{scale_code = 127 : i32}} '
        f': ({tile("bf16")}) -> {tile("fp8")}',
        dma_store("fp8", "loaded", "stored", "packed").replace("%addr, %size", "%out, %size8"),
        dma_store("bf16", "stored", "done"),
    ], final="done")


class VirtualDMALoweringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue((BIN / "atlas-opt").is_file(), "build atlas-opt first")
        self.assertTrue((BIN / "atlas-emit").is_file(), "build atlas-emit first")

    def checked(self, source: str) -> tuple[str, list[dict]]:
        machine = lower(source)
        self.assertIn("atlas.generated_from_virtual", machine)
        self.assertNotRegex(machine, r'(?m)^\s*%[^\n=]+\s*=\s*"atlas\.virtual_')
        for option in ("--verify-atlas-machine-stream", "--verify-atlas-generated-schedule", "--verify-atlas-timing"):
            result = run("atlas-opt", machine, option)
            self.assertEqual(result.returncode, 0, result.stderr)
        entries = instructions(machine)
        words = emitted(machine)
        self.assertEqual(tuple(entry["word_u32"] for entry in entries), words)
        self.assertEqual(check_binary(b"".join(word.to_bytes(4, "little") for word in words))["status"], "PASS")
        return machine, entries

    def wait_checked(self, source: str, *schedule: str) -> tuple[str, list[dict]]:
        result = run("atlas-opt", source, "--verify-atlas-virtual-stream", *schedule,
                     "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("atlas.dma_waits_pending", result.stdout)
        machine = result.stdout
        timed = run("atlas-opt", machine, "--insert-atlas-delays", "--verify-atlas-generated-schedule")
        self.assertEqual(timed.returncode, 0, timed.stderr)
        return machine, instructions(machine, allow_untimed=True)

    def assert_wait_before(self, entries: list[dict], index: int, transfer: int) -> None:
        self.assertGreater(index, 0)
        wait = entries[index - 1]
        self.assertEqual(wait["operation"], "atlas.dma_wait")
        launch = next(entry for entry in entries if entry["operation"] == "atlas.dma"
                      and entry["fields"].get(MARKER) == transfer)
        self.assertEqual((wait["fields"][MARKER], wait["fields"]["channel"]), (transfer, launch["fields"]["channel"]))

    def assert_distinct_dma_resources(self, entries: list[dict], first: int, second: int) -> None:
        resources = {}
        for entry, registers in observed(entries):
            fields = entry["fields"]
            if entry["operation"] == "atlas.dma" and MARKER in fields:
                resources[fields[MARKER]] = (fields["channel"], registers[fields["reg"]])
        # These tests must need a DRAM wait even without channel/window reuse.
        for lhs, rhs in zip(resources[first], resources[second]):
            self.assertNotEqual(lhs, rhs)

    def test_trimmed_bf16_prefills_cover_only_the_unwritten_halves(self) -> None:
        for size, expected in ((32, 2), (992, 2), (1024, 1), (1056, 1), (2016, 1), (2048, 0)):
            for trim in (False, True):
                with self.subTest(size=size, trim=trim):
                    source = copy("bf16", size=size)
                    output = run("atlas-opt", source, f"--atlas-compile-deployment=schedule=true trim-dma-prefills={str(trim).lower()}")
                    self.assertEqual(output.returncode, 0, output.stderr)
                    # Each final DMA store also stages one or two halves.
                    stores = [entry for entry in instructions(output.stdout) if entry["operation"] == "atlas.vstore"]
                    self.assertEqual(len(stores) - (size + 1023) // 1024,
                                     expected if trim else (2 if size < 2048 else 0))

    def test_staging_displacements_preserve_effective_vector_addresses(self) -> None:
        for size in (32, 1056, 2048):
            with self.subTest(size=size):
                addresses = []
                offsets = []
                for enabled in ("false", "true"):
                    result = run("atlas-opt", copy("bf16", size=size),
                                 f"--atlas-compile-deployment=schedule=true vmem-offsets={enabled}")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    transfers = []
                    immediates = []
                    for row, regs in observed(instructions(result.stdout)):
                        if row["operation"] in ("atlas.vload", "atlas.vstore"):
                            fields = row["fields"]
                            offset = fields["offset"]
                            address = regs[fields["base"]] + 32 * offset
                            transfers.append((fields["atlas.virtual_tile_command"], row["operation"], address))
                            immediates.append(offset)
                    addresses.append(sorted(transfers))
                    offsets.append(immediates)
                self.assertEqual(addresses[0], addresses[1])
                self.assertFalse(any(offsets[0]))
                self.assertTrue(any(offsets[1]))

    def test_banked_staging_preserves_dram_operands_and_reserves_pack_scratch(self) -> None:
        for source, eligible in ((MXU_EXAMPLES["bf16"].read_text(), True), (pack_beside_load(), False)):
            captures, windows = [], []
            for option in ("false", "true"):
                result = run("atlas-opt", source, f"--atlas-compile-deployment=schedule=true banked-dma-staging={option}")
                self.assertEqual(result.returncode, 0, result.stderr)
                commands, banks = [], set()
                for row, regs in observed(instructions(result.stdout)):
                    if row["operation"] == "atlas.dma" and MARKER in row["fields"]:
                        f = row["fields"]
                        commands.append((f[MARKER], f["direction"], regs[f["dram"]], regs[f["size"]]))
                        banks.add(regs[f["reg"]] // 65536)
                captures.append(sorted(commands))
                windows.append(banks)
            self.assertTrue(captures[0])
            self.assertEqual(captures[0], captures[1])
            self.assertEqual(windows, [{2}, {0, 1, 2} if eligible else {2}])

    def test_relative_helper_immediates_preserve_every_captured_dma_command(self) -> None:
        source = queued_transfers(8)
        captures, upper_counts = [], []
        for enabled in ("false", "true"):
            result = run("atlas-opt", source, f"--atlas-compile-deployment=schedule=true relative-scalar-literals={enabled}")
            self.assertEqual(result.returncode, 0, result.stderr)
            entries = instructions(result.stdout)
            upper_counts.append(sum(row["operation"] == "atlas.upper" for row in entries))
            commands = []
            for row, regs in observed(entries):
                if row["operation"] == "atlas.dma":
                    fields = row["fields"]
                    commands.append((fields[MARKER], fields["direction"], regs[fields["dram"]],
                                     regs[fields["reg"]], regs[fields["size"]]))
            captures.append(sorted(commands))
        self.assertEqual(len(captures[0]), 16)
        self.assertEqual(*captures)
        self.assertLess(upper_counts[1], upper_counts[0])

    def test_wait_immediately_precedes_the_loads_first_staging_read(self) -> None:
        _, entries = self.wait_checked(independent_work())
        launch = next(i for i, entry in enumerate(entries)
                      if entry["operation"] == "atlas.dma" and MARKER in entry["fields"])
        first_read = next(i for i in range(launch + 1, len(entries)) if entries[i]["operation"] == "atlas.vload")
        self.assertTrue(any(entry["operation"] == "atlas.mxu_matmul" for entry in entries[launch + 1:first_read]))
        self.assert_wait_before(entries, first_read, entries[launch]["fields"][MARKER])

    def test_wait_before_a_dram_read_after_write(self) -> None:
        source = wrap([
            f'    %io0 = "atlas.virtual_start"() : () -> {STATE}', *constants("bf16"),
            "    %out = arith.constant -2147479552 : i32",
            "    %other_out = arith.constant -2147475456 : i32",
            f'    %input, %seed = "atlas.virtual_input_bf16"(%io0) {{index = 0 : i32}} '
            f': ({STATE}) -> ({STATE}, {tile("bf16")})',
            dma_load("bf16", "input", "loaded"),
            dma_store("bf16", "loaded", "stored", "seed").replace("%addr, %size", "%out, %size"),
            # Reading the first load frees window 0; the pending store uses 1.
            f'    %used = "atlas.virtual_vpu_unary"(%tile) {{kind = "relu"}} '
            f': ({tile("bf16")}) -> {tile("bf16")}',
            dma_load("bf16", "stored", "reloaded", "again", "out"),
            dma_store("bf16", "reloaded", "saved", "used").replace(
                "%addr, %size", "%other_out, %size"),
            dma_store("bf16", "saved", "done", "again"),
        ], final="done")
        _, entries = self.wait_checked(source)
        reload = next(i for i, entry in enumerate(entries)
                      if entry["operation"] == "atlas.dma" and entry["fields"].get(MARKER) == 2)
        self.assert_distinct_dma_resources(entries, 1, 2)
        self.assert_wait_before(entries, reload, 1)

    def test_wait_before_a_dram_write_after_read(self) -> None:
        source = wrap([
            f'    %io0 = "atlas.virtual_start"() : () -> {STATE}', *constants("bf16"),
            "    %other = arith.constant -2147479552 : i32",
            "    %blocked = arith.constant -2147475456 : i32",
            dma_load("bf16", "io0", "seed_loaded"),
            # Keep the preferred store channel busy with a disjoint load.
            dma_load("bf16", "seed_loaded", "blocked_loaded", "blocker", "blocked"),
            dma_load("bf16", "blocked_loaded", "loaded", "other_tile", "other"),
            dma_store("bf16", "loaded", "stored").replace("%addr, %size", "%other, %size"),
            dma_store("bf16", "stored", "saved", "other_tile"),
            dma_store("bf16", "saved", "done", "blocker"),
        ], final="done")
        _, entries = self.wait_checked(source)
        store = next(i for i, entry in enumerate(entries)
                     if entry["operation"] == "atlas.dma" and entry["fields"].get(MARKER) == 3)
        self.assert_distinct_dma_resources(entries, 2, 3)
        self.assert_wait_before(entries, store, 2)

    def test_nine_stores_keep_seven_in_flight_and_wait_before_reusing_a_pending_window(self) -> None:
        _, entries = self.wait_checked(queued_transfers(stores=9))
        snapshots = observed(entries)
        launches = [(i, entry["fields"], registers[entry["fields"]["reg"]])
                    for i, (entry, registers) in enumerate(snapshots)
                    if entry["operation"] == "atlas.dma"]
        first, ninth = launches[1], launches[9]
        self.assertEqual((first[1]["channel"], first[2]), (ninth[1]["channel"], ninth[2]))
        self.assertFalse(any(entry["operation"] == "atlas.dma_wait"
                             for entry in entries[first[0] + 1:launches[WINDOW][0]]))
        self.assert_wait_before(entries, launches[WINDOW + 1][0], first[1][MARKER])
        write = max(i for i in range(ninth[0]) if entries[i]["operation"] == "atlas.vstore")
        self.assertLess(launches[WINDOW + 1][0], write)
        fields = entries[write]["fields"]
        self.assertEqual(snapshots[write][1][fields["base"]] + fields["offset"] * 8, first[2])

    def test_pack_leaves_an_independent_load_in_flight(self) -> None:
        # The PACK's relayout loop touches only its own scratch, so the load
        # stays pending through all of the PACK and completes just before the
        # first staging VLOAD of its tile.
        _, entries = self.wait_checked(pack_beside_load())
        launch = next(i for i, entry in enumerate(entries)
                      if entry["operation"] == "atlas.dma" and entry["fields"].get(MARKER) == 0)
        [wait] = [i for i, entry in enumerate(entries)
                  if entry["operation"] == "atlas.dma_wait" and entry["fields"].get(MARKER) == 0]
        pack = [i for i, entry in enumerate(entries) if entry["fields"].get("atlas.virtual_cfg_helper") == "pack"]
        self.assertLess(launch, pack[0])
        self.assertLess(pack[-1], wait)
        self.assertEqual(entries[wait + 1]["operation"], "atlas.vload")
        self.assert_wait_before(entries, wait + 1, 0)

    def test_boundary_tiles_drain_pending_transfers(self) -> None:
        for kind in ("input_fp8", "input_bf16", "output_bf16"):
            with self.subTest(kind=kind):
                if kind.startswith("input"):
                    fmt = kind.removeprefix("input_")
                    boundary = (f'    %boundary, %hidden = "atlas.virtual_{kind}"(%io2) '
                                f'{{index = 0 : i32}} : ({STATE}) -> ({STATE}, {tile(fmt)})')
                    source = copy().replace(dma_store("bf16"), boundary + "\n" + dma_store("bf16", before="boundary"))
                else:
                    source = copy().replace("return %io4",
                        f'    %boundary = "atlas.virtual_output_bf16"(%io4, %tile) '
                        f'{{index = 0 : i32}} : ({STATE}, {tile("bf16")}) -> {STATE}\n'
                        "    return %boundary")
                _, entries = self.wait_checked(source)
                helper = next(i for i, entry in enumerate(entries)
                              if entry["operation"] == "atlas.dma" and MARKER not in entry["fields"])
                self.assert_wait_before(entries, helper, 0 if kind.startswith("input") else 1)

    def test_halt_drains_the_final_store(self) -> None:
        _, entries = self.wait_checked(copy())
        halt = next(i for i, entry in enumerate(entries) if entry["fields"].get("atlas.complete"))
        self.assert_wait_before(entries, halt, 1)

    def test_nine_unread_loads_flush_the_oldest_window_before_reuse(self) -> None:
        _, entries = self.wait_checked(queued_transfers(9))
        snapshots = observed(entries)
        launches = [(i, entry["fields"], registers[entry["fields"]["reg"]])
                    for i, (entry, registers) in enumerate(snapshots)
                    if entry["operation"] == "atlas.dma" and entry["fields"]["direction"] == "load"]
        self.assertEqual(len(launches), 9)
        first, ninth = launches[0], launches[8]
        self.assertEqual(first[2], ninth[2])
        self.assertEqual(first[1]["channel"], ninth[1]["channel"])
        read = next(i for i, entry in enumerate(entries) if entry["operation"] == "atlas.vload")
        self.assertLess(launches[7][0], read)
        self.assertLess(read, ninth[0])
        self.assert_wait_before(entries, launches[WINDOW][0], first[1][MARKER])
        fields = entries[read]["fields"]
        self.assertEqual(snapshots[read][1][fields["base"]] + fields["offset"] * 8, first[2])

    def test_random_schedules_lower_twelve_loads_without_window_exhaustion(self) -> None:
        # Share the output address so random scalar hoisting cannot exhaust
        # the scalar register file before the DMA-window case is exercised.
        for seed in range(5):
            with self.subTest(seed=seed):
                self.wait_checked(queued_transfers(12, shared_output=True),
                                  f"--schedule-atlas-virtual=random-seed={seed}")

    def test_ring_wrap_waits_for_the_slot_owner_after_out_of_order_completions(self) -> None:
        _, entries = self.wait_checked(queued_transfers(9))
        # Wait for launch four even though launch ten has already completed.
        waited = next(i for i, entry in enumerate(entries)
                      if entry["operation"] == "atlas.dma_wait" and entry["fields"].get(MARKER) == 9)
        boundary = next(i for i, entry in enumerate(entries)
                        if entry["operation"] == "atlas.dma" and entry["fields"].get(MARKER) == 3 + WINDOW)
        self.assertLess(waited, boundary)
        self.assert_wait_before(entries, boundary, 3)
        self.wait_checked(queued_transfers(9), "--schedule-atlas-virtual=random-seed=3")

    def test_pending_stream_is_rejected_by_physical_consumers(self) -> None:
        lowered = run("atlas-opt", copy(), "--lower-atlas-virtual-to-machine")
        self.assertEqual(lowered.returncode, 0, lowered.stderr)
        self.assertIn("atlas.dma_waits_pending", lowered.stdout)
        for tool, options in (("atlas-opt", ("--insert-atlas-delays",)),
                              ("atlas-opt", ("--schedule-atlas-stream",)),
                              ("atlas-emit", ("--allow-untimed",))):
            with self.subTest(tool=tool, options=options):
                result = run(tool, lowered.stdout, *options)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertEqual(result.stdout, "")
                self.assertIn("still needs its DMA waits", result.stderr)

    def test_wait_insertion_requires_each_transfers_owned_wait_record(self) -> None:
        lowered = run("atlas-opt", copy(), "--lower-atlas-virtual-to-machine")
        self.assertEqual(lowered.returncode, 0, lowered.stderr)
        # Change only the first wait record's kind, leaving the lowered stream intact.
        changed, removed = re.subn(r'kind = "dma_wait"', 'kind = "vload"', lowered.stdout, count=1)
        self.assertEqual(removed, 1)
        result = run("atlas-opt", changed, "--insert-atlas-dma-waits")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout, "")
        self.assertIn("explicit DMA transfer 0 has no owned DMA.WAIT command", result.stderr)

    def test_full_tiles_use_private_staging_and_matching_channels(self) -> None:
        for fmt, halves, size in (("fp8", 1, 1024), ("bf16", 2, 2048)):
            with self.subTest(fmt=fmt):
                machine, entries = self.checked(copy(fmt))
                launches = []
                vector_addresses = {"atlas.vload": [], "atlas.vstore": []}
                for index, (entry, registers) in enumerate(observed(entries)):
                    fields = entry["fields"]
                    operation = entry["operation"]
                    if operation == "atlas.dma":
                        launches.append((fields["direction"], fields["channel"],
                                         registers[fields["reg"]], registers[fields["dram"]],
                                         registers[fields["size"]], fields[MARKER]))
                        self.assertEqual((fields["reg"], fields["dram"], fields["size"]), (4, 7, 9))
                    elif operation in vector_addresses:
                        vector_addresses[operation].append(registers[fields["base"]] + fields["offset"] * 32)
                self.assertEqual([launch[:5] for launch in launches],
                                 [("load", 0, STAGING_WORD, 0x80000000, size),
                                  ("store", 1, STAGING_WORD, 0x80000000, size)])
                self.assertNotEqual(launches[0][5], launches[1][5])
                waits = [entry["fields"] for entry in entries if entry["operation"] == "atlas.dma_wait"]
                self.assertEqual([(wait["channel"], wait[MARKER]) for wait in waits],
                                 [(launch[1], launch[5]) for launch in launches])
                expected = [STAGING_WORD + 256 * half for half in range(halves)]
                self.assertEqual(vector_addresses["atlas.vload"], expected)
                self.assertEqual(vector_addresses["atlas.vstore"], expected)
                reparsed = run("atlas-opt", machine)
                self.assertEqual(reparsed.returncode, 0, reparsed.stderr)
                self.assertEqual(reparsed.stdout, machine)

    def test_pending_transfers_share_registers_and_take_separate_channels_and_staging(self) -> None:
        # The DMA latches its registers at launch, so the second launch reuses
        # x4/x7/x9 while the first is in flight. Each tile's VLOADs read its own
        # staging window, in the order its consumer reads them.
        first = ("a", 0, STAGING_WORD)
        second = ("b", 1, STAGING_WORD + 512)
        for completions in ((first, second), (second, first)):
            with self.subTest(first_used=completions[0][0]):
                (lhs, _, _), (rhs, _, _) = completions
                source = wrap([
                    f'    %io0 = "atlas.virtual_start"() : () -> {STATE}',
                    "    %addr = arith.constant -2147483648 : i32",
                    "    %other = arith.constant -2147481600 : i32",
                    "    %out = arith.constant -2147479552 : i32",
                    "    %size = arith.constant 2048 : i32",
                    dma_load("bf16", "io0", "io1", "a"),
                    dma_load("bf16", "io1", "io2", "b", "other"),
                    f'    %sum = "atlas.virtual_vpu_binary"(%{lhs}, %{rhs}) {{kind = "add"}} '
                    f': ({tile("bf16")}, {tile("bf16")}) -> {tile("bf16")}',
                    dma_store("bf16", "io2", "io3", "sum").replace("%addr", "%out"),
                ], final="io3")
                _, entries = self.checked(source)
                configs = [entry["fields"]["base_reg"] for entry in entries
                           if entry["operation"] == "atlas.dma_config"]
                # One configuration sets the shared DRAM upper word from x0.
                self.assertEqual(configs, [0])
                launches, waits, loads = [], [], []
                for entry, registers in observed(entries):
                    fields = entry["fields"]
                    if entry["operation"] == "atlas.dma":
                        launches.append((fields["channel"],
                                         (fields["reg"], fields["dram"], fields["size"]),
                                         registers[fields["reg"]], registers[fields["dram"]]))
                    elif entry["operation"] == "atlas.dma_wait":
                        waits.append(fields["channel"])
                    elif entry["operation"] == "atlas.vload":
                        loads.append(registers[fields["base"]] + fields["offset"] * 8)
                self.assertEqual(launches, [
                    (0, (4, 7, 9), STAGING_WORD, 0x80000000),
                    (1, (4, 7, 9), STAGING_WORD + 512, 0x80000800),
                    (1, (4, 7, 9), STAGING_WORD, 0x80001000),
                ])
                self.assertEqual(waits, [completions[0][1], completions[1][1], 1])
                self.assertEqual(loads, [window + half * 256
                                         for _, _, window in completions for half in (0, 1)])

    def test_a_loaded_tile_takes_registers_at_its_first_use(self) -> None:
        # With an FP8 value present the registers hold 15 BF16 pairs. `a` and
        # the 14 tiles derived from it fill them while `b`, launched beside
        # `a`, waits in its staging window until its tiles are staged at its
        # first use, after the 14 are stored.
        from test_virtual_scheduling import S, const, dma_load as launch, dma_store as store, function, start, unary
        lines = [start(), const("a_addr", -1879048192), const("b_addr", -1879046144),
                 const("f_addr", -1879044096), const("size", 2048), const("half", 1024),
                 launch("io0", "io1", "a", "a_addr", "size", "bf16"),
                 launch("io1", "io2", "b", "b_addr", "size", "bf16"),
                 launch("io2", "io3", "f", "f_addr", "half", "fp8")]
        lines += [unary(f"u{i}", "a", "exp") for i in range(14)]
        state = "io3"
        for i, value in enumerate([f"u{i}" for i in range(14)] + ["y"]):
            if value == "y":
                lines.append(unary("y", "b"))
            lines += [const(f"o{i}", -1878982656 + 2048 * i), store(state, f"s{i}", value, f"o{i}")]
            state = f"s{i}"
        lines.append(f"return %{state} : {S}")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "allocation.json"
            result = run("atlas-opt", function("prefetch", lines),
                         f"--lower-atlas-virtual-to-machine=allocation-report={path}",
                         "--insert-atlas-dma-waits", "--verify-atlas-generated-schedule")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(path.read_text())["registers"]["bf16"]["peak_live"], 15)

    def test_launch_completion_separation_preserves_mxu_work_and_builds_constant_commands(self) -> None:
        _, entries = self.checked(independent_work())
        launch = next(i for i, entry in enumerate(entries)
                      if entry["operation"] == "atlas.dma" and MARKER in entry["fields"])
        wait = next(i for i in range(launch + 1, len(entries))
                    if entries[i]["operation"] == "atlas.dma_wait")
        interval = entries[launch + 1:wait]
        self.assertTrue(any(entry["operation"] == "atlas.mxu_matmul" for entry in interval))
        # The constant address and size are built in x7 and x9 at the launch, so
        # no scalar register holds them.
        captures = [entry["fields"] for entry in entries[max(0, launch - 5):launch]
                    if entry["fields"].get("dst") in (7, 9)]
        self.assertEqual({fields["dst"] for fields in captures}, {7, 9})
        self.assertTrue(all(fields.get("src", fields["dst"]) == fields["dst"] for fields in captures))
        store = next(i for i, entry in enumerate(entries)
                     if entry["operation"] == "atlas.dma"
                     and MARKER in entry["fields"] and entry["fields"]["direction"] == "store")
        store_wait = next(i for i in range(store + 1, len(entries))
                          if entries[i]["operation"] == "atlas.dma_wait")
        self.assertTrue(any(entry["operation"] == "atlas.vpu_unary"
                            for entry in entries[store + 1:store_wait]))
        snapshots = observed(entries)
        self.assertEqual(snapshots[launch][1][7], 0x80000000)
        self.assertEqual(snapshots[wait][1][7], 0x80000000)
        self.assertEqual(snapshots[store][1][7], 0x80000800)

    def test_explicit_dma_mxu_chain_preserves_dataflow_on_both_units(self) -> None:
        for fmt, unit in product(MXU_EXAMPLES, (0, 1)):
            with self.subTest(fmt=fmt, unit=unit):
                source = MXU_EXAMPLES[fmt].read_text()
                halves = 1 if fmt == "fp8" else 2
                virtual = source.replace("unit = 0 : i32", f"unit = {unit} : i32")
                for handle in ("weight", "acc"):
                    virtual = virtual.replace(f"virtual_mxu_{handle}<0>",
                                              f"virtual_mxu_{handle}<{unit}>")
                _, entries = self.checked(virtual)
                snapshots = observed(entries)
                dma = [(entry["fields"], registers)
                       for entry, registers in snapshots
                       if entry["operation"] == "atlas.dma"]
                self.assertEqual([(fields["direction"], fields["channel"],
                                   registers[fields["reg"]], registers[fields["dram"]],
                                   registers[fields["size"]])
                                  for fields, registers in dma],
                                 [("load", 0, STAGING_WORD, 0x90000000, 1024),
                                  ("load", 1, STAGING_WORD + 512, 0x90000400, 1024),
                                  ("store", 1, STAGING_WORD, 0x90001000, 1024 * halves)])
                # Both loads are in flight together; the weight, used first,
                # completes first.
                waits = [entry["fields"] for entry in entries
                         if entry["operation"] == "atlas.dma_wait"]
                self.assertEqual([(fields["channel"], fields[MARKER]) for fields in waits],
                                 [(dma[i][0]["channel"], dma[i][0][MARKER]) for i in (1, 0, 2)])
                self.assertEqual(len({fields[MARKER] for fields, _ in dma}), 3)
                flow = [entry["operation"] for entry in entries
                        if entry["operation"] in ("atlas.dma", "atlas.dma_wait", "atlas.vload", "atlas.vstore")
                        or entry["operation"].startswith("atlas.mxu_")]
                self.assertEqual(flow, ["atlas.dma", "atlas.dma", "atlas.dma_wait", "atlas.vload",
                                        "atlas.mxu_push", "atlas.dma_wait", "atlas.vload",
                                        "atlas.mxu_matmul", "atlas.mxu_matmul",
                                        "atlas.mxu_pop"] + ["atlas.vstore"] * halves
                                 + ["atlas.dma", "atlas.dma_wait"])
                # The weight's register is free once it is pushed, before the
                # activation is staged, so the two may share it.
                loads = [entry["fields"] for entry in entries
                         if entry["operation"] == "atlas.vload"]
                mxu = [entry["fields"] for entry in entries
                       if entry["operation"].startswith("atlas.mxu_")]
                self.assertTrue(all(fields["unit"] == unit for fields in mxu))
                self.assertEqual(mxu[0]["kind"], "weight_fp8")
                self.assertEqual(mxu[0]["src"], loads[0]["dst"])
                self.assertEqual([fields["src"] for fields in mxu[1:3]], [loads[1]["dst"]] * 2)
                self.assertEqual([fields["accumulate"] for fields in mxu[1:3]],
                                 [False, True])
                pop = mxu[-1]
                self.assertEqual(pop["format"], fmt)
                if fmt == "bf16":
                    self.assertGreaterEqual(pop["dst"], 32)
                    self.assertEqual(pop["dst"] % 2, 0)
                    self.assertEqual(pop["scale_reg"], 0)
                pop_index = next(index for index, entry in enumerate(entries)
                                 if entry["operation"] == "atlas.mxu_pop")
                scale = [(index, entry["fields"]) for index, entry in enumerate(entries)
                         if entry["operation"] == "atlas.scalar_load"
                         and entry["fields"]["kind"] == "seli"]
                self.assertEqual([(fields["dst"], fields["offset"]) for _, fields in scale],
                                 [(pop["scale_reg"], 129)] if fmt == "fp8" else [])
                self.assertTrue(all(index < pop_index for index, _ in scale))
                stores = [entry["fields"] for entry in entries
                          if entry["operation"] == "atlas.vstore"]
                self.assertEqual([fields["src"] for fields in stores],
                                 [pop["dst"] + half for half in range(halves)])
                addresses = {"atlas.vload": [], "atlas.vstore": []}
                for entry, registers in snapshots:
                    if entry["operation"] in addresses:
                        fields = entry["fields"]
                        addresses[entry["operation"]].append(registers[fields["base"]] + fields["offset"] * 32)
                self.assertEqual(addresses["atlas.vload"], [STAGING_WORD + 512, STAGING_WORD])
                self.assertEqual(addresses["atlas.vstore"],
                                 [STAGING_WORD + 256 * half for half in range(halves)])

    def test_later_implicit_boundary_transfers_keep_their_half_tile_size(self) -> None:
        source = copy().replace(dma_store("bf16"),
            f'    %hidden_io, %hidden = "atlas.virtual_input_fp8"(%io2) '
            f'{{index = 0 : i32}} : ({STATE}) -> ({STATE}, {tile("fp8")})\n'
            + dma_store("bf16", before="hidden_io"))
        _, entries = self.checked(source)
        legacy = [(entry, registers) for entry, registers in observed(entries)
                  if entry["operation"] == "atlas.dma" and MARKER not in entry["fields"]]
        self.assertEqual(len(legacy), 1)
        self.assertEqual(legacy[0][0]["fields"]["size"], 2)
        self.assertEqual(legacy[0][1][2], 1024)

    def test_channel_and_staging_reuse_follows_the_earlier_wait(self) -> None:
        source = copy("fp8").replace("return %io4", "\n".join([
            dma_load("fp8", before="io4", after="io5", result="next_tile"),
            dma_store("fp8", before="io5", after="io6", value="next_tile"),
            "    return %io6"]))
        _, entries = self.checked(source)
        transfers = {}
        pending = {}
        for entry, registers in observed(entries):
            fields = entry["fields"]
            if entry["operation"] == "atlas.dma":
                window = registers[fields["reg"]]
                for earlier, (channel, staging) in pending.items():
                    self.assertNotEqual(channel, fields["channel"], (earlier, fields))
                    self.assertNotEqual(staging, window, (earlier, fields))
                pending[fields[MARKER]] = (fields["channel"], window)
                transfers[fields[MARKER]] = fields["direction"]
            elif entry["operation"] == "atlas.dma_wait":
                pending.pop(fields[MARKER])
        self.assertEqual(sorted(transfers.values()), ["load", "load", "store", "store"])
        self.assertEqual(pending, {})

    def test_explicit_loads_and_stores_cannot_overlap_the_control_mailbox(self) -> None:
        for fmt in ("fp8", "bf16"):
            source = copy(fmt, address=0x80000800).replace("@dma()", "@dma(%unused: i1)")
            source = source.replace("atlas.output_dram_base = 2415923200 : i64",
                                    "atlas.output_dram_base = 2415923200 : i64, "
                                    "atlas.control_dram_base = 2147483648 : i64")
            self.checked(source)
            load_overlap = source.replace("arith.constant 2147485696 : i32",
                                          "arith.constant -2147483648 : i32")
            store_overlap = source.replace(dma_store(fmt),
                "    %mailbox_addr = arith.constant -2147483648 : i32\n"
                + dma_store(fmt).replace("%addr, %size", "%mailbox_addr, %size"))
            for changed in (load_overlap, store_overlap):
                with self.subTest(fmt=fmt, store=changed == store_overlap):
                    result = run("atlas-opt", changed, "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits")
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("explicit DMA span overlaps the control mailbox", result.stderr)

    def test_branch_and_loop_complete_dma_before_cfg_edges(self) -> None:
        branch = wrap([
            f'    %io0 = "atlas.virtual_start"() : () -> {STATE}', *constants("bf16"),
            "    %choose = arith.constant true",
            f"    cf.cond_br %choose, ^left(%io0 : {STATE}), ^right(%io0 : {STATE})",
            f"  ^left(%left_io: {STATE}):",
            dma_load("bf16", before="left_io", after="left_ready", result="left_tile"),
            f"    cf.br ^join(%left_ready, %left_tile : {STATE}, {tile('bf16')})",
            f"  ^right(%right_io: {STATE}):",
            dma_load("bf16", before="right_io", after="right_ready", result="right_tile"),
            f"    cf.br ^join(%right_ready, %right_tile : {STATE}, {tile('bf16')})",
            f"  ^join(%joined_io: {STATE}, %joined_tile: {tile('bf16')}):",
            dma_store("bf16", before="joined_io", value="joined_tile"),
        ])
        loop = wrap([
            f'    %io0 = "atlas.virtual_start"() : () -> {STATE}', *constants("bf16"),
            "    %zero = arith.constant 0 : i32", "    %one = arith.constant 1 : i32",
            f"    cf.br ^loop(%io0, %zero : {STATE}, i32)",
            f"  ^loop(%loop_io: {STATE}, %n: i32):",
            dma_load("bf16", before="loop_io"),
            "    %next = arith.addi %n, %one : i32",
            "    %again = arith.cmpi slt, %next, %one : i32",
            f"    cf.cond_br %again, ^loop(%io2, %next : {STATE}, i32), "
            f"^exit(%io2, %tile : {STATE}, {tile('bf16')})",
            f"  ^exit(%ready: {STATE}, %value: {tile('bf16')}):",
            dma_store("bf16", before="ready", value="value"),
        ])
        for source in (branch, loop):
            with self.subTest(loop=source == loop):
                machine, entries = self.wait_checked(source)
                self.assertTrue(any(entry["operation"] == "atlas.branch" for entry in entries))
                self.assertTrue(any(entry["operation"] == "atlas.jump" for entry in entries))
                self.assertIn(MARKER, machine)
                targets = set()
                for index, entry in enumerate(entries):
                    fields = entry["fields"]
                    if entry["operation"] == "atlas.branch":
                        targets.add(index + fields["offset_bytes"] // 2)
                    elif entry["operation"] == "atlas.jump" and fields["kind"] == "jal":
                        targets.add(index + fields["offset"] // 2)
                self.assertTrue(targets)
                if source == loop:
                    self.assertTrue(any(entry["operation"] == "atlas.jump"
                                        and entry["fields"]["offset"] < 0 for entry in entries))
                pending = set()
                for index, entry in enumerate(entries):
                    operation, fields = entry["operation"], entry["fields"]
                    if index in targets or operation in ("atlas.branch", "atlas.jump"):
                        self.assertFalse(pending, (index, pending))
                        # Taken edges skip waits, which belong to fall-through.
                        self.assertNotEqual(operation, "atlas.dma_wait")
                    if operation == "atlas.dma" and MARKER in fields:
                        pending.add(fields[MARKER])
                        if fields["direction"] == "load":
                            read = next(i for i in range(index + 1, len(entries))
                                        if entries[i]["operation"] == "atlas.vload")
                            self.assert_wait_before(entries, read, fields[MARKER])
                            self.assertNotIn(read - 1, targets)
                    elif operation == "atlas.dma_wait" and MARKER in fields:
                        pending.remove(fields[MARKER])
                self.assertFalse(pending)

    def test_generated_pending_intervals_reject_missing_wrong_wait_and_unsafe_work(self) -> None:
        from verification_support import insert_after

        machine, _ = self.checked(independent_work())
        lines = machine.splitlines()
        launch = next(i for i, line in enumerate(lines) if '"atlas.dma"' in line and MARKER in line)
        # Supply an inert mutation site explicitly: lowering may reuse captured
        # scalar literals and need no setup instruction inside this interval.
        machine = insert_after(machine,launch,[('alu_imm',
            'dst = 0 : i32, src = 0 : i32, immediate = 0 : i32, kind = "addi"')])
        accepted = run('atlas-opt',machine,'--verify-atlas-generated-schedule','--verify-atlas-timing')
        self.assertEqual(accepted.returncode,0,accepted.stderr)
        lines = machine.splitlines()
        launch = next(i for i, line in enumerate(lines) if '"atlas.dma"' in line and MARKER in line)
        wait = next(i for i in range(launch + 1, len(lines)) if '"atlas.dma_wait"' in lines[i])
        scalar = next(i for i in range(launch + 1, wait)
                      if '"atlas.alu_imm"' in lines[i] or '"atlas.upper"' in lines[i])
        mxu = next(i for i in range(launch + 1, wait) if '"atlas.mxu_matmul"' in lines[i])
        replacements = [
            ("missing wait", wait, replace_operation(lines[wait], "alu_imm", 'dst = 0 : i32, src = 0 : i32, immediate = 0 : i32, kind = "addi"')),
            ("wrong channel", wait, lines[wait].replace("channel = 0 : i32", "channel = 1 : i32")),
            ("wrong identity", wait, re.sub(rf"{MARKER} = \d+ : i32", f"{MARKER} = 999 : i32", lines[wait])),
            ("VMEM access", mxu, replace_operation(lines[mxu], "vload", 'dst = 0 : i32, base = 4 : i32, offset = 0 : i32, format = "raw"')),
            ("extra DMA", scalar, replace_operation(lines[scalar], "dma", 'direction = "load", channel = 0 : i32, reg = 4 : i32, dram = 7 : i32, size = 9 : i32')),
            ("DMA configuration", scalar, replace_operation(lines[scalar], "dma_config", 'channel = 0 : i32, base_reg = 5 : i32')),
        ]
        for index in (launch, wait):
            replacement, removed = re.subn(
                rf"{re.escape(MARKER)} = \d+ : i32, ", "", lines[index], count=1)
            self.assertEqual(removed, 1)
            self.assertNotIn(MARKER, replacement)
            self.assertIn("atlas.virtual_tile_command =", replacement)
            replacements.append((f"missing marker at {index}", index, replacement))
        for marker in ('-1 : i32', '0 : i64', '"bad"'):
            replacements.append((f"malformed marker {marker}", launch,
                                 re.sub(rf"{MARKER} = \d+ : i32", f"{MARKER} = {marker}", lines[launch])))
        orphan = next(i for i in range(launch) if '"atlas.dma_wait"' in lines[i])
        replacements.append(("orphan marker", orphan,
                             lines[orphan].replace("atlas.virtual_tile_command =",
                                                   f"{MARKER} = 999 : i32, atlas.virtual_tile_command =", 1)))
        changes = []
        for name, index, replacement in replacements:
            changed = lines.copy()
            changed[index] = replacement
            self.assertNotEqual(changed, lines)
            changes.append((name, "\n".join(changed)))
        changes.append(("duplicate transfer identity", machine.replace(
            f"{MARKER} = 1 : i32", f"{MARKER} = 0 : i32")))
        first = next(i for i, line in enumerate(lines) if '"atlas.alu_imm"' in line)
        redirect = lines.copy()
        redirect[first] = replace_operation(lines[first], "branch",
            f'kind = "beq", lhs = 0 : i32, rhs = 0 : i32, offset_bytes = {(scalar - first) * 2} : i32')
        redirect[first + 1] = replace_operation(lines[first + 1], "alu_imm",
            'kind = "addi", dst = 0 : i32, src = 0 : i32, immediate = 0 : i32')
        changes.append(("redirect into pending interval", "\n".join(redirect)))
        for name, changed in changes:
            self.assertNotEqual(changed, machine)
            for tool, options in (("atlas-emit", ()),
                                  ("atlas-opt", ("--verify-atlas-generated-schedule",)),
                                  ("atlas-opt", ("--convert-atlas-to-llvm",))):
                with self.subTest(case=name, tool=tool):
                    result = run(tool, changed, *options)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertTrue(result.stderr)
                    self.assertEqual(result.stdout, "")
                    if name == "orphan marker":
                        self.assertIn("DMA.WAIT must match the pending DMA channel and transfer ID", result.stderr)

    def test_pending_seli_writes_use_the_separate_extended_register_file(self) -> None:
        machine, _ = self.checked(independent_work())
        lines = machine.splitlines()
        launch = next(i for i, line in enumerate(lines) if '"atlas.dma"' in line and MARKER in line)
        scalar = next(i for i in range(launch + 1, len(lines)) if '"atlas.alu_imm"' in lines[i])
        for reg in (4, 7, 9):
            changed = lines.copy()
            state = re.search(r'"atlas.alu_imm"\((%\w+)\)', lines[scalar])[1]
            changed[scalar] = lines[scalar].replace(f"({state})", "(%seli_probe)", 1)
            owner = re.search(r"atlas.virtual_cfg_block = \d+ : i32", lines[scalar])[0]
            changed.insert(scalar,
                f'  %seli_probe = "atlas.scalar_load"({state}) '
                f'{{kind = "seli", dst = {reg} : i32, base = 0 : i32, offset = 1 : i32, {owner}}} '
                ': (!atlas.state) -> !atlas.state')
            self.assertNotEqual(changed[scalar], lines[scalar])
            for tool, options in (("atlas-emit", ()),
                                  ("atlas-opt", ("--verify-atlas-generated-schedule",))):
                with self.subTest(reg=reg, tool=tool):
                    result = run(tool, "\n".join(changed), *options)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_structured_llvm_preserves_both_formats(self) -> None:
        for fmt in ("fp8", "bf16"):
            with self.subTest(fmt=fmt):
                machine, _ = self.checked(copy(fmt))
                structured = run("atlas-opt", machine, "--convert-atlas-to-llvm-calls")
                self.assertEqual(structured.returncode, 0, structured.stderr)
                self.assertIn(MARKER, structured.stdout)
                finalized = run("atlas-opt", structured.stdout, "--finalize-atlas-llvm-calls")
                self.assertEqual(finalized.returncode, 0, finalized.stderr)
                direct = run("atlas-opt", machine, "--convert-atlas-to-llvm")
                self.assertEqual(direct.returncode, 0, direct.stderr)
                self.assertEqual(finalized.stdout, direct.stdout)

    def test_llvm_objects_preserve_both_formats(self) -> None:
        for fmt in ("fp8", "bf16"):
            with self.subTest(fmt=fmt):
                machine = lower(copy(fmt))
                self.assertEqual(object_words(machine), emitted(machine))

    def test_selected_assembler_matches_dma_and_vector_words(self) -> None:
        root = os.environ.get("ATLAS_ASSEMBLER_ROOT")
        if not root:
            self.skipTest("set ATLAS_ASSEMBLER_ROOT for selected assembler")
        for fmt in ("fp8", "bf16"):
            for entry in instructions(lower(copy(fmt))):
                operation, fields = entry["operation"], entry["fields"]
                if operation == "atlas.dma":
                    if fields["direction"] == "load":
                        text = (f'dma.load x{fields["reg"]}, x{fields["dram"]}, '
                                f'x{fields["size"]}, ch{fields["channel"]}')
                    else:
                        text = (f'dma.store x{fields["dram"]}, x{fields["reg"]}, '
                                f'x{fields["size"]}, ch{fields["channel"]}')
                elif operation == "atlas.dma_wait":
                    text = f'dma.wait ch{fields["channel"]}'
                elif operation == "atlas.dma_config":
                    text = f'dma.config x{fields["base_reg"]}, ch{fields["channel"]}'
                elif operation in ("atlas.vload", "atlas.vstore"):
                    register = fields["dst" if operation == "atlas.vload" else "src"]
                    mnemonic = "vload" if operation == "atlas.vload" else "vstore"
                    text = f'{mnemonic} m{register}, {fields["offset"]}(x{fields["base"]})'
                else:
                    continue
                with self.subTest(fmt=fmt, operation=operation):
                    self.assertEqual(entry["word_u32"], assembler.word(text))


if __name__ == "__main__":
    unittest.main()
