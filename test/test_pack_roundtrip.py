"""Exact PACK relayout through quantized BF16 strips and an MXU copy/pop."""

from __future__ import annotations

import re
import unittest

from test_dialect import EMIT, OPT
from test_virtual_lowering import run
from verification_support import UNTIMED, assert_boundaries, insert_after, line_index, moved, rewrite_line

PACK = '"atlas.virtual_pack_fp8"'
ROUNDTRIP = '"atlas.virtual_pack_roundtrip_bf16"'
STATIC_RAW = '"atlas.virtual_static_raw_pack_fp8"'
COPY = '"atlas.virtual_mxu_load_acc_bf16"'
POP = '"atlas.virtual_mxu_readout_fp8"'
LATE = "--lower-atlas-pack-relayout"
MACHINE = ("--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits")


def source(scale: int = 127, *, explicit: bool = False, live_units: tuple[int, ...] = ()) -> str:
    """Keep each requested accumulator live across the conversion in source order."""
    lines = ['module {', '  func.func @pack() -> !atlas.virtual_state attributes {'
        'atlas.input_dram_base = 2415919104 : i64, ' 'atlas.output_dram_base = 2415984640 : i64} {',
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
        '    %s1, %x = "atlas.virtual_input_bf16"(%s0) {index = 0 : i32}'
        ' : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_bf16)',]
    state = "%s1"
    for index, unit in enumerate(live_units):
        following = f"%load{index}"
        lines.append(f'    {following}, %acc{index} = {COPY}({state}, %x) '
            f'{{unit = {unit} : i32}} : (!atlas.virtual_state, !atlas.virtual_bf16) '
            f'-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>)')
        state = following
    operation, result_type = ((ROUNDTRIP, "bf16") if explicit else (PACK, "fp8"))
    lines.append(f'    %p = {operation}(%x) {{scale_code = {scale} : i32}} '
        f': (!atlas.virtual_bf16) -> !atlas.virtual_{result_type}')
    for index, unit in enumerate(live_units):
        following = f"%read{index}"
        lines.append(f'    {following}, %unused{index} = "atlas.virtual_mxu_readout_bf16"'
            f'({state}, %acc{index}) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>) '
            '-> (!atlas.virtual_state, !atlas.virtual_bf16)')
        state = following
    if explicit:
        lines.append(f'    %done = "atlas.virtual_output_bf16"({state}, %p) {{index = 0 : i32}} '
            ': (!atlas.virtual_state, !atlas.virtual_bf16) -> !atlas.virtual_state')
    else:
        lines.extend(['    %out = arith.constant -1878982656 : i32', '    %bytes = arith.constant 1024 : i32',
            f'    %done = "atlas.virtual_dma_store_fp8"({state}, %p, %out, %bytes) '
            ': (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state',])
    lines.extend(['    return %done : !atlas.virtual_state', '  }', '}'])
    return "\n".join(lines) + "\n"


def increment_field(line: str, field: str, step: int = 1) -> str:
    return re.sub(rf"\b{field} = (\d+) : i32", lambda match: f"{field} = {int(match[1]) + step} : i32", line, count=1)


@unittest.skipUnless(OPT.is_file() and EMIT.is_file(), "build atlas-opt and atlas-emit")
class PackRoundTripTests(unittest.TestCase):
    def checked(self, text: str, *passes: str) -> str:
        result = run("atlas-opt", text, *passes)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_explicit_operation_compiles_all_admitted_scales(self) -> None:
        for scale in range(256):
            with self.subTest(scale=scale):
                machine = self.checked(source(scale, explicit=True), "--atlas-compile")
                packs = [line for line in machine.splitlines() if '"atlas.vpu_pack"' in line]
                self.assertEqual(len(packs), 2)
                self.assertIn('direction = "bf16_to_fp8"', packs[0])
                self.assertIn('dst = 62 : i32', packs[0])
                self.assertIn('direction = "fp8_to_bf16"', packs[1])
                self.assertIn('src = 62 : i32', packs[1])
                self.assertNotIn('"atlas.scalar_store"', machine)
                assert_boundaries(self, machine)

    def test_static_raw_pack_loads_each_scale_without_memory(self) -> None:
        for scale in range(256):
            with self.subTest(scale=scale):
                machine = self.checked(source(scale).replace(PACK, STATIC_RAW), "--atlas-compile")
                self.assertEqual(machine.count('"atlas.vpu_pack"'), 1)
                self.assertRegex(machine, f'kind = "seli", offset = {scale} : i32')
                self.assertNotIn('"atlas.scalar_store"', machine)
                assert_boundaries(self, machine)
        for scale in (-1, 256):
            self.assertIn("scale_code must be in [0, 255]", run("atlas-opt", source(scale).replace(PACK, STATIC_RAW)).stderr)

    def test_static_raw_pack_is_bound_to_its_scale_by_each_contract(self) -> None:
        load, convert = (lambda line: 'kind = "seli"' in line), (lambda line: '"atlas.vpu_pack"' in line)
        fields = "CFG contract static raw PACK fields differ from source conversion"
        for timing in ((), ("--insert-atlas-delays",)):
            machine = self.checked(source(121).replace(PACK, STATIC_RAW), *MACHINE, *timing)
            assert_boundaries(self, machine)
            stray = ("scalar_load", 'kind = "seli", dst = 3 : i32, base = 0 : i32, offset = 122 : i32')
            owner = re.compile(r"atlas\.virtual_cfg_source = \d+ : i32")
            for name, changed, diagnostic in (
                    ("scale", rewrite_line(machine, load, lambda line: increment_field(line, "offset")), fields),
                    ("scale register", rewrite_line(machine, load, lambda line: increment_field(line, "dst")), fields),
                    ("source", rewrite_line(machine, convert, lambda line: increment_field(line, "src", 2)), fields),
                    ("order", moved(machine, convert, load), fields),
                    # No source operation owns this load, so only the walk over the scale registers sees it.
                    ("stray load", insert_after(machine, line_index(machine, 'kind = "seli"'), [stray]),
                     "buffer contract: register-only PACK conversion scale differs"),
                    ("tile command", rewrite_line(machine, load, lambda line: owner.sub(
                        lambda tag: f"{tag[0]}, atlas.virtual_tile_command = 0 : i32", line)),
                     "tile contract has duplicate command id 0")):
                with self.subTest(change=name, timed=bool(timing)):
                    assert_boundaries(self, changed, rejects=diagnostic)

    def test_two_live_raw_packs_of_one_tile_each_load_their_scratch_address(self) -> None:
        dma = '"atlas.virtual_dma_store_fp8"'
        types = ": (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state"
        lines = source().splitlines()
        first = next(i for i, line in enumerate(lines) if PACK in line)
        lines[first:first + 1] = [line for name, scale in (("p", 121), ("q", 127)) for line in (
            f"    %{name}_scale = arith.constant {scale} : i32",
            f'    %{name} = "atlas.virtual_raw_pack_fp8"(%x, %{name}_scale) '
            ": (!atlas.virtual_bf16, i32) -> !atlas.virtual_fp8")]
        last = next(i for i, line in enumerate(lines) if dma in line)
        lines[last] = lines[last].replace("%done", "%stored")
        lines[last + 1:last + 1] = ["    %next = arith.constant -1878981632 : i32",
                                    f"    %done = {dma}(%stored, %q, %next, %bytes) {types}"]
        machine = self.checked("\n".join(lines) + "\n", "--atlas-compile")
        self.assertEqual(machine.count('kind = "seld"'), 2)
        assert_boundaries(self, machine)

    def test_automatic_pipeline_removes_scalar_relayout_for_unknown_bf16(self) -> None:
        # Input BF16 carries no finiteness assumption, including at nonunit scale.
        for scale in (0, 119, 122, 127, 128, 246, 247, 254, 255):
            with self.subTest(scale=scale):
                virtual = self.checked(source(scale), LATE)
                self.assertNotIn(PACK, virtual)
                for operation in (ROUNDTRIP, COPY, POP):
                    self.assertEqual(virtual.count(operation), 1)
                self.assertIn('code = 127 : i32', virtual)
                self.assertEqual(self.checked(virtual, LATE), virtual)
                machine = self.checked(source(scale), "--atlas-compile-unscheduled")
                self.assertNotIn('"atlas.scalar_store"', machine)
                self.assertNotIn('"atlas.branch"', machine)
                self.assertEqual(machine.count('"atlas.vpu_pack"'), 2)
                self.assertIn('kind = "acc_bf16"', machine)
                self.assertIn('format = "fp8"', machine)
                assert_boundaries(self, machine)

    def test_second_unit_is_used_when_first_has_two_live_accumulators(self) -> None:
        virtual = self.checked(source(live_units=(0, 0)), LATE)
        self.assertNotIn(PACK, virtual)
        self.assertIn(ROUNDTRIP, virtual)
        copied = next(line for line in virtual.splitlines() if COPY in line and 'unit = 1 : i32' in line)
        self.assertIn('virtual_mxu_acc<1>', copied)
        machine = self.checked(virtual, *MACHINE, "--insert-atlas-delays")
        self.assertNotIn('"atlas.scalar_store"', machine)
        assert_boundaries(self, machine)

    def test_all_accumulators_live_preserves_scalar_fallback(self) -> None:
        original = source(live_units=(0, 0, 1, 1))
        virtual = self.checked(original, LATE)
        self.assertIn(PACK, virtual)
        self.assertNotIn(ROUNDTRIP, virtual)
        self.assertEqual(virtual.count(COPY), 4)
        machine = self.checked(virtual, *MACHINE, "--insert-atlas-delays")
        self.assertIn('"atlas.scalar_store"', machine)
        self.assertIn('"atlas.branch"', machine)
        assert_boundaries(self, machine)

    def test_scale_types_and_out_of_byte_range_codes_are_rejected(self) -> None:
        cases = []
        for explicit in (False, True):
            for attribute in ('scale_code = 127 : i64', 'scale_code = "127"'):
                cases.append((source(explicit=explicit).replace(
                    'scale_code = 127 : i32', attribute), ()))
            for scale in (-2147483648, -1, 256, 2147483647):
                cases.append((source(scale, explicit=explicit), ()))
                # Both direct lowering and automatic rewriting preserve the
                # signed i32 attribute check before using generated accessors.
                cases.append((source(scale, explicit=explicit), MACHINE))
                cases.append((source(scale, explicit=explicit), (LATE, *MACHINE)))
        for index, (text, passes) in enumerate(cases):
            with self.subTest(case=index):
                result = run("atlas-opt", text, *passes)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertTrue(result.stderr)

    def test_generated_cfg_checks_bind_both_conversion_beats(self) -> None:
        machine = self.checked(source(122, explicit=True), *MACHINE)
        assert_boundaries(self, machine, UNTIMED)
        conversion = lambda direction: lambda line: ('"atlas.vpu_pack"' in line and
                                                     f'direction = "{direction}"' in line)
        scale_load = lambda code: lambda line: ('"atlas.scalar_load"' in line and 'kind = "seli"' in line
            and f'offset = {code} : i32' in line)
        mutations = [(scale_load(122), lambda line: increment_field(line, "offset")), (scale_load(127),
            lambda line: increment_field(line, "offset", -1)),]
        for direction in ("bf16_to_fp8", "fp8_to_bf16"):
            for field in ("src", "dst", "scale_reg"):
                # Keep tensor registers even and in range so source correspondence,
                # rather than the physical instruction's field schema, is checked.
                step = 2 if field in ("src", "dst") else 1
                mutations.append((conversion(direction), lambda line, field=field, step=step: increment_field(line,
                    field, -step if f'{field} = 62 : i32' in line else step)))
            other = "fp8_to_bf16" if direction == "bf16_to_fp8" else "bf16_to_fp8"
            mutations.append((conversion(direction), lambda line, direction=direction,
                other=other: line.replace(f'direction = "{direction}"', f'direction = "{other}"')))
        for index, (where, change) in enumerate(mutations):
            with self.subTest(mutation=index):
                changed = rewrite_line(machine, where, change)
                assert_boundaries(self, changed, UNTIMED, rejects="CFG contract")


if __name__ == "__main__":
    unittest.main()
