"""One native counted image, checked address bindings, and original-model replay.

This suite deliberately has no environment skips: run with the selected native
tools and the Python 3.14 model environment. The 2/22-trip cases are synthetic
quantized contractions, not a complete model or a timing measurement.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from atlas_mlir_native.options import codegen_options
from atlas_mlir_native import quantized_loop
from atlas_mlir_native.resident_loop_image import ResidentLoopImage, _checked_constant_sites
from merlin.compiler.semantic.search.exploration import SearchLimits
from test_vmem_window import source_request
from test_looped_mnk import build_snapshot
from test_quantized_resident import options


ROOT = Path(__file__).resolve().parents[1]
SOPHIALAKE_BASE = 0x80000000
SOPHIALAKE_BYTES = 0x40000000


def moved_options(source, selected, trip):
    bindings = deepcopy(selected.resident_bindings)
    for row in bindings[source.digest()].values():
        row['address'] += (trip + 1) * 8192
    return replace(selected, resident_bindings=bindings)


class ResidentLoopImageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='atlas-resident-image-')
        cls.root = Path(os.environ.get('ATLAS_RESIDENT_IMAGE_RECEIPTS', cls.temporary.name))
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.source = source_request(3, 5, 33, batch=())
        cls.selected = replace(options(cls.source, ('w', 'sw')),
                               io_memory_capacity_base=SOPHIALAKE_BASE,
                               io_memory_capacity_bytes=SOPHIALAKE_BYTES)
        cls.compiled = cls.root / 'compiled'
        with codegen_options(cls.selected):
            cls.snapshot = build_snapshot(cls.root / 'native')
            with patch.object(quantized_loop, 'compile_source', wraps=quantized_loop.compile_source) as compile_once:
                quantized_loop.compile_source(cls.snapshot, cls.source, target_source=ROOT,
                    destination=cls.compiled, limits=SearchLimits())
                if compile_once.call_count != 1:
                    raise AssertionError('fixture must compile exactly one native counted image')
            cls.image = ResidentLoopImage(cls.source, cls.compiled)
        cls.template = (cls.compiled / 'program.bin').read_bytes()
        cls.program = json.loads((cls.compiled / 'physical-program.json').read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def bind(self, trip):
        selected = moved_options(self.source, self.selected, trip)
        with codegen_options(selected), \
             patch.object(type(self.snapshot), 'select', side_effect=AssertionError('binding repeated selection')), \
             patch.object(quantized_loop, 'compile_source', side_effect=AssertionError('binding repeated compilation')), \
             patch.object(quantized_loop, '_run', side_effect=AssertionError('binding ran native tools')):
            bound = self.image.bind(self.source)
        self.assertNotEqual(bound.binary, self.template)
        self.assertEqual(bound.execution_plan['input_addresses'][1],
                         selected.resident_bindings[self.source.digest()]['w']['address'])
        self.assertEqual(bound.execution_plan['exponent_addresses'][1],
                         selected.resident_bindings[self.source.digest()]['sw']['address'])
        self.assertEqual(bound.receipt['binary_sha256'], sha256(bound.binary).hexdigest())
        self.assertEqual(bound.receipt['template_sha256'], sha256(self.template).hexdigest())
        self.assertEqual(bound.receipt['source_digest'], self.source.digest())
        relocated = {i for row in bound.receipt['relocations'] for i in row['word_indices']}
        changed = set()
        self.assertEqual(len(bound.binary), len(self.template))
        self.assertEqual(len(bound.physical_program['instructions']), len(self.program['instructions']))
        for index, (original, current) in enumerate(zip(self.program['instructions'],
                                                      bound.physical_program['instructions'], strict=True)):
            old, new = deepcopy(original), deepcopy(current)
            delta = old['word_u32'] ^ new['word_u32']
            if delta:
                changed.add(index)
                self.assertIn(index, relocated)
                self.assertIn(old['operation'], ('atlas.upper', 'atlas.alu_imm'))
                mask = 0xfffff000 if old['operation'] == 'atlas.upper' else 0xfff00000
                self.assertEqual(delta & ~mask, 0, 'binding changed a non-immediate instruction bit')
                for row in (old, new):
                    row.pop('word_u32'); row.pop('word_hex')
                    row['fields'].pop('immediate')
            self.assertEqual(old, new)
        self.assertTrue(changed)
        self.assertEqual(b''.join(row['word_u32'].to_bytes(4, 'little')
                                 for row in bound.physical_program['instructions']), bound.binary)
        return bound

    def test_template_and_binding_refuse_changed_source_options_and_publication(self):
        with codegen_options(self.selected):
            self.assertEqual(self.image.bind(self.source).binary, self.template)
            with self.assertRaises(Exception):
                self.image.bind(source_request(3, 6, 33, batch=()))
        for field, value in (('native_pipeline', 'optimized'), ('quantized_operand_reuse', 'row-cache')):
            with self.subTest(field=field), codegen_options(replace(self.selected, **{field: value})):
                with self.assertRaises(Exception):
                    self.image.bind(self.source)
        with codegen_options(replace(self.selected, native_pipeline='optimized')):
            with self.assertRaisesRegex(ValueError, 'compilation pipeline differs'):
                ResidentLoopImage(self.source, self.compiled)
        for field, limit in (('execution_instruction_limit', 1), ('program_size_limit_bytes', 4)):
            with self.subTest(constructor_budget=field), codegen_options(replace(self.selected, **{field: limit})):
                with self.assertRaises(Exception):
                    ResidentLoopImage(self.source, self.compiled)
        malformed = deepcopy(self.selected.resident_bindings)
        malformed[self.source.digest()]['w']['address'] += 1
        with codegen_options(replace(self.selected, resident_bindings=malformed)):
            with self.assertRaises(Exception):
                self.image.bind(self.source)
        with tempfile.TemporaryDirectory(prefix='atlas-resident-tamper-') as temporary:
            damaged = Path(temporary) / 'compiled'
            shutil.copytree(self.compiled, damaged)
            payload = bytearray((damaged / 'program.bin').read_bytes())
            payload[0] ^= 1
            (damaged / 'program.bin').write_bytes(payload)
            with codegen_options(self.selected), self.assertRaises(Exception):
                ResidentLoopImage(self.source, damaged)

    def test_partial_address_recognition_refuses_an_independent_scalar_reordering(self):
        layout = json.loads((self.compiled / 'execution_plan.json').read_text())
        addresses = {row['node_id']: row['address']
                     for row in layout['resident_bindings']}
        sites = _checked_constant_sites(self.program, addresses)
        self.assertGreaterEqual(len(sites['sw']), 2)
        upper, lower = sites['sw'][0]
        self.assertEqual(lower, upper + 1)
        following = self.program['instructions'][lower + 1]
        self.assertEqual(following['operation'], 'atlas.upper')
        self.assertNotEqual(following['fields']['dst'], self.program['instructions'][lower]['fields']['dst'])
        reordered = deepcopy(self.program)
        reordered['instructions'][lower], reordered['instructions'][lower + 1] = (
            reordered['instructions'][lower + 1], reordered['instructions'][lower])
        # The independent size LUI can execute between an address LUI/ADDI.
        # Another complete sw pair remains, so an any-match check is unsafe.
        with self.assertRaisesRegex(ValueError, 'unaccounted resident LUI'):
            _checked_constant_sites(reordered, addresses)
        # A second resident base equal to sw's rounded high must not disguise
        # that separated sw LUI as a complete upper-only materialization.
        collision = dict(addresses, high_aligned=(addresses['sw'] + 0x800) & ~0xfff)
        with self.assertRaisesRegex(ValueError, 'nonadjacent resident LUI/ADDI'):
            _checked_constant_sites(reordered, collision)
        missing_provenance = deepcopy(self.program)
        missing_provenance['instructions'][sites['w'][0][0]]['fields'].pop('atlas.virtual_cfg_source')
        with self.assertRaisesRegex(ValueError, 'resident LUI lacks virtual source provenance'):
            _checked_constant_sites(missing_provenance, addresses)

if __name__ == '__main__':
    unittest.main()
