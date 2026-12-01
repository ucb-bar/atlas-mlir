"""MXU FP8 pop checks at authenticated final-image and packaging boundaries."""
import hashlib
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

from atlas_mlir import deployment_link as d, deployment_kit as packaging
from atlas_mlir.deploy import Refusal


class DeviceErrataTests(unittest.TestCase):
    def test_both_units_and_all_register_values_refuse(self):
        for unit in (0, 1):
            for shift in (7, 13, 19):
                for register in range(64):
                    word = ((6 + unit) << 25) | (register << shift) | 0x77
                    with self.subTest(unit=unit, shift=shift, register=register):
                        with self.assertRaisesRegex(Refusal, 'can emit NaN near the saturation limit'):
                            d._device_errata_check(struct.pack('<I', word))

    def test_other_selected_modes_still_pass(self):
        inventory = json.loads((Path(__file__).parents[1] / 'docs/selected-variant-inventory.json').read_text())
        for mode in inventory['variants']:
            if mode['id'] in ('VMATPOP_FP8_MXU0', 'VMATPOP_FP8_MXU1'):
                continue
            for fill in ('0', '1'):
                word = int(mode['rtl_bitpat'].replace('?', fill), 2)
                with self.subTest(mode=mode['id'], fill=fill):
                    d._device_errata_check(struct.pack('<I', word))

    def test_partial_words_refuse(self):
        with self.assertRaisesRegex(Refusal, 'partial instruction word'):
            d._device_errata_check(b'\0')

    def test_package_rechecks_stale_record_before_publication(self):
        from test_deployment_kit import KitTests
        fixture = KitTests()
        fixture.setUp()
        try:
            with patch.object(d, '_elf_record', side_effect=Refusal('can emit NaN near the saturation limit')):
                with self.assertRaisesRegex(Refusal, 'can emit NaN near the saturation limit'):
                    packaging.package(fixture.context)
                self.assertFalse((fixture.out / 'kit').exists())
        finally:
            fixture.doCleanups()

    def test_staged_package_rechecks_stale_elf_before_publication(self):
        from test_deployment_staged import StagedDeployTests, elf
        fixture = StagedDeployTests()
        fixture.setUp()
        try:
            from atlas_mlir import deployment_gate
            deployment_gate.bind_staged(fixture.context)
            path = fixture.out / 'step.elf'
            path.write_bytes(elf())
            (fixture.out / 'steps/region_000').mkdir(parents=True)
            (fixture.out / 'steps/region_000/link.json').write_text('{}')
            fixture.context.update(gate=fixture.exact(), steps={'region_000': dict(elf=path,
                record=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), clock_hz=100000000, entry=0x08000000))})
            with patch.object(d, '_elf_record', side_effect=Refusal('can emit NaN near the saturation limit')):
                with self.assertRaisesRegex(Refusal, 'can emit NaN near the saturation limit'):
                    packaging.package_staged(fixture.context)
                self.assertFalse((fixture.out / 'kit').exists())
        finally:
            fixture.doCleanups()

    def test_staged_application_images_refuse_even_without_linked_elf(self):
        from test_deployment_staged import StagedDeployTests
        from atlas_mlir import deployment_gate
        fixture = StagedDeployTests()
        fixture.setUp()
        try:
            deployment_gate.bind_staged(fixture.context)
            gate = fixture.exact()
            bundle = fixture.context['bundle']
            manifest_path = bundle / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            program, plan = bundle / 'unsafe.bin', bundle / 'plan.json'
            program.write_bytes(struct.pack('<I', 0x0e000077))
            plan.write_text('{}')
            manifest['composed']['regions'][0]['images'] = [dict(program='unsafe.bin', plan='plan.json')]
            manifest_path.write_text(json.dumps(manifest))
            for path in (program, plan, manifest_path):
                gate.hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            fixture.context.update(gate=gate, steps={'region_000': dict(blocked='host fit')})
            with self.assertRaisesRegex(Refusal, 'can emit NaN near the saturation limit'):
                packaging.package_staged(fixture.context)
            self.assertFalse((fixture.out / 'kit').exists())
        finally:
            fixture.doCleanups()
