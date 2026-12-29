"""MXU FP8 pop checks at authenticated final-image and packaging boundaries."""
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
