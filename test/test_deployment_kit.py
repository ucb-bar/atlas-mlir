"""Packaging contract tests with synthetic tools; never silicon evidence."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from atlas_mlir.deploy import Gate, Refusal, board_settings, digest
from atlas_mlir import deployment_kit
from atlas_mlir.chiprunner.composed_sim import step_runtime
from atlas_mlir.chiprunner import kit_manifest
from atlas_mlir.chiprunner.kit_manifest import load
from atlas_mlir.deployment_kit import package
from atlas_mlir.deployment_link import _HARNESS, RECORD_TAG


class KitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / 'bundle'
        (self.bundle / 'application').mkdir(parents=True)
        (self.bundle / 'reference').mkdir()
        data = np.array([7, 2], dtype=np.uint8)
        np.savez(self.bundle / 'reference/expected.npz', output_0=data)
        ranges = [dict(id='output', index=0, role='public_output', address=0x200c0004, bytes=2)]
        self.dep = dict(window=dict(address=0x200c0000, bytes=64), outputs=ranges, hash_ranges=ranges,
                        inputs=[dict(id='input', index=0, address=0x200c0000, bytes=2,
                                     type=dict(dtype='u8', shape=[2]))])
        (self.bundle / 'application/deployment.json').write_text(json.dumps(self.dep))
        (self.bundle / 'window.bin').write_bytes(b'\0' * 16)
        manifest = dict(deployment=self.dep, expected_hashes=[dict(name='output', role='public_output',
            sha256=hashlib.sha256(data.tobytes()).hexdigest(), bytes=2)])
        (self.bundle / 'manifest.json').write_text(json.dumps(manifest))
        self.receipt = self.root / 'gate.json'
        negative = self.root / 'exact/negative/output-0.bin'
        negative.parent.mkdir(parents=True)
        negative.write_bytes(b'\x08\x02')
        window = b'\0' * 16
        changed = b'\x80' + window[1:]
        sha = lambda data: hashlib.sha256(data).hexdigest()
        self.receipt.write_text(json.dumps(dict(schema='atlas.model_check.v1', status='PASS',
            reference_model='penguin-perfmodel',
            positive=dict(result='EXACT'), negative=dict(result='MISMATCH', first_mismatch={},
                outputs=[dict(index=0, name='output', path='output-0.bin', bytes=2,
                              address=0x200c0004, sha256=sha(negative.read_bytes()))]),
            byte_flip=dict(changed_byte_count=1, window_byte_offset=0, xor_mask=128,
                input_index=0, input_name='input', input_byte_offset=0, address=0x200c0000,
                before_byte=0, after_byte=128, window_before_sha256=sha(window),
                window_after_sha256=sha(changed), input_before_sha256=sha(window[:2]),
                input_after_sha256=sha(changed[:2])), same_application_library=True,
            same_instruction_images=True, independent_expected_unchanged=True)))
        names = ('manifest.json', 'window.bin', 'application/deployment.json', 'reference/expected.npz')
        hashes = {str(self.bundle / name): digest(self.bundle / name) for name in names}
        hashes[str(self.receipt)] = digest(self.receipt)
        hashes[str(negative)] = digest(negative)
        self.gate = Gate(self.receipt, hashes)
        self.elf = self.root / 'model.elf'
        raw = bytearray(512)
        raw[:6] = b'\x7fELF\x02\x01'
        struct.pack_into('<H', raw, 18, 243)
        struct.pack_into('<Q', raw, 24, 0x08000000)
        struct.pack_into('<Q', raw, 32, 64)
        struct.pack_into('<HH', raw, 54, 56, 2)
        struct.pack_into('<IIQQQQQQ', raw, 64, 1, 7, 120, 0x08000000, 0x08000000, 64, 64, 8)
        struct.pack_into('<IIQQQQQQ', raw, 120, 1, 6, 224, 0x200c0000, 0x200c0000, 16, 16, 8)
        struct.pack_into('<Q', raw, 40, 256)
        struct.pack_into('<HHH', raw, 58, 64, 3, 1)
        names = b'\0.shstrtab\0.window\0'
        raw[184:184 + len(names)] = names
        struct.pack_into('<IIQQQQIIQQ', raw, 320, 1, 3, 0, 0, 184, len(names), 0, 0, 1, 0)
        struct.pack_into('<IIQQQQIIQQ', raw, 384, 11, 1, 3, 0x200c0000, 224, 16, 0, 0, 8, 0)
        self.elf.write_bytes(raw)
        self.tool_root = self.root / 'tools'
        self.tools = self.tool_root / 'scripts'
        self.tools.mkdir(parents=True)
        self.tool_hashes = {}
        for name in deployment_kit.owned_tools():
            destination = self.tools / name
            destination.write_text("raise AssertionError('dependency must not execute')\n")
            self.tool_hashes[name] = digest(destination)
        self.runners = {}
        for name in ('capture_run.py', 'run_kit.py', 'check_rung.py', 'atlas-soc.cfg', 'openocd-builds.json', 'preflight.py', 'tcl_rpc.py', 'transport_log.py'):
            path = self.tools / name
            path.write_text('# synthetic runner tool\n')
            self.runners[name] = path
        self.out = self.root / 'out'
        self.out.mkdir()
        self.settings = board_settings('onchip')
        self.context = dict(out=self.out, bundle=self.bundle, elf=self.elf, gate=self.gate, transport='jtag',
            settings=self.settings, elf_record=dict(sha256=digest(self.elf), entry=0x08000000,
            loads=[dict(address=0x08000000, file_bytes=64, memory_bytes=64, flags=7),
                   dict(address=0x200c0000, file_bytes=16, memory_bytes=16, flags=6)],
            **{key: self.settings[key] for key in ('clock_hz', 'uart_divisor', 'receiver_baud')}))
        self.env = dict(ATLAS_KIT_RUNNER=str(self.tools / 'run_kit.py'),
                        ATLAS_KIT_CHECKER=str(self.tools / 'check_rung.py'))
        self.pins = patch.object(deployment_kit, 'owned_tools', return_value={
            name: self.tools / name for name in self.tool_hashes})
        self.pins.start()
        self.addCleanup(self.pins.stop)
        def negative_record(path, deployment, settings):
            return dict(self.context['elf_record'], sha256=digest(path))
        self.measure = patch('atlas_mlir.deployment_link._elf_record', side_effect=negative_record)
        self.measure.start()
        self.addCleanup(self.measure.stop)

    def stage(self):
        with patch.dict(os.environ, self.env, clear=True):
            package(self.context, runner_tools=self.runners)
        return self.out / 'kit'

    def test_jtag_requires_complete_runner_tools(self):
        with self.assertRaisesRegex(Refusal, 'JTAG requires runner tools'):
            package(self.context)
        self.assertFalse((self.out / 'kit').exists())
        for missing in self.runners:
            with self.subTest(missing=missing), self.assertRaisesRegex(Refusal, 'JTAG requires runner tools'):
                package(self.context, runner_tools={name: path for name, path in self.runners.items() if name != missing})
            self.assertFalse((self.out / 'kit').exists())

    def test_step_runtime_binds_the_verified_manifest(self):
        """composed_sim.step_runtime refuses a kit manifest changed after verification and passes the runtime only the
        model root, images, and plans."""
        manifest = self.root / 'manifest.json'
        program = self.root / 'image.bin'
        plan = self.root / 'plan.json'
        program.write_bytes(b'image')
        plan.write_text('{}')
        request = dict(manifest=str(manifest), atlas_root=str(self.root), model_root=str(self.root),
                       images=[dict(program=program, plan=plan)])
        runtime = Mock()
        with patch.dict(sys.modules, penguin_runtime=runtime):
            manifest.write_text('{}')
            step_runtime(request, self.out, 0, 0)
            step_runtime(dict(request, manifest_sha256=digest(manifest)), self.out, 0, 0)
            self.assertEqual(runtime.PenguinFunctionalRuntime.call_count, 2)
            manifest.write_text(json.dumps(dict(changed=True)))
            with self.assertRaisesRegex(ValueError, 'kit manifest changed after verification'):
                step_runtime(dict(request, manifest_sha256=hashlib.sha256(b'{}').hexdigest()), self.out, 0, 0)
            step_runtime(dict(request, manifest_sha256=digest(manifest)), self.out, 0, 0)
            self.assertEqual(runtime.PenguinFunctionalRuntime.call_count, 3)
            args, kwargs = runtime.PenguinFunctionalRuntime.call_args
            self.assertEqual(args[1], self.root)
            self.assertEqual(args[2], [b'image'])
            self.assertNotIn('math_proxy', kwargs)
    def test_inventory_tool_names_refuse_line_separators(self):
        for separator in ('\n', '\r', '\v', '\f', '\x85', '\u2028', '\u2029'):
            with self.subTest(separator=repr(separator)), self.assertRaises(Refusal):
                deployment_kit._package_tools({}, {'bad' + separator + 'name': self.elf})

    def test_host_vector_opt_in_labels_the_kit_receipts(self):
        self.settings['allow_host_vector'] = True
        kit = self.stage()
        for path in (self.out / 'kit-preflight.json', kit / 'result.json'):
            receipt = json.loads(path.read_text())
            self.assertEqual(receipt['host_vector_qualification'], 'host vector unchecked against Saturn errata')
        self.assertIn(f"{digest(kit / 'result.json')}  result.json", (kit / 'SHA256SUMS').read_text())

    def test_package_rechecks_stale_record_before_creating_kit(self):
        with patch('atlas_mlir.deployment_link._elf_record', side_effect=Refusal('sp26-fp-units PR 19')) as inspect:
            with self.assertRaisesRegex(Refusal, 'sp26-fp-units PR 19'):
                self.stage()
        inspect.assert_called_once()
        self.assertFalse((self.out / 'kit').exists())

    def test_simulator_negative_mutates_only_the_packaged_input(self):
        simulator = self.root / 'simulation.elf'
        original = bytearray(self.elf.read_bytes())
        struct.pack_into('<Q', original, 72, 160)  # host segment backing includes byte 208
        original[208] = 0x13
        simulator.write_bytes(original)
        settings = board_settings('ddr')
        self.context.update(transport='spi', settings=settings)
        record = self.context['elf_record']
        record.update({name: settings[name] for name in ('clock_hz', 'receiver_baud')})
        self.context['simulation_elf'] = simulator, dict(record, sha256=digest(simulator))
        copyfile = deployment_kit.shutil.copyfile

        def replace_build_output(source, destination):
            copyfile(source, destination)
            if source == simulator:
                changed = bytearray(simulator.read_bytes())
                changed[208] ^= 1  # a host load byte, outside the input window
                simulator.write_bytes(changed)

        def describe(path, deployment, link):
            self.assertEqual(digest(path), link['sha256'])
            return {}, {}

        with patch('atlas_mlir_native.soc.DECLARATION_SHA256', self.tool_hashes['soc.json']), \
             patch('atlas_mlir.deployment_loader.describe', side_effect=describe), \
             patch.object(deployment_kit.shutil, 'copyfile', side_effect=replace_build_output):
            staged = self.stage()
        positive = bytearray((staged / 'simulation/chip.elf').read_bytes())
        positive[224] ^= 128
        self.assertEqual((staged / 'simulation/negative/chip.elf').read_bytes(), positive)

    def test_board_ddr_kit_keeps_only_the_soc_declaration_and_makes_no_dry_claims(self):
        self.context['transport'] = 'spi'
        self.context['settings'] = settings = board_settings('ddr')
        self.context['elf_record'].update({key: settings[key] for key in ('clock_hz', 'uart_divisor', 'receiver_baud')})
        declared = patch('atlas_mlir_native.soc.DECLARATION_SHA256', self.tool_hashes['soc.json'])
        with declared, patch('atlas_mlir.deployment_loader.describe',
                             return_value=({'plan': True}, {'loader': True})) as describe:
            kit = self.stage()
        deployment = json.loads((kit / 'application/deployment.json').read_text())
        describe.assert_called_once_with(kit / 'chip.elf', deployment, self.context['elf_record'])
        self.assertEqual(json.loads((kit / 'memory-plan.json').read_text()), {'plan': True})
        self.assertIn('loader-manifest.json', (kit / 'SHA256SUMS').read_text())
        manifest = json.loads((kit / 'manifest.json').read_text())
        self.assertNotIn('simulation_qualification', manifest)
        self.assertEqual(sorted(path.name for path in (kit / 'qualification').iterdir()), ['check.json'])
        self.assertFalse((kit / 'run.sh').exists())
        self.assertEqual(sorted(path.name for path in (kit / 'bench').iterdir()), ['soc.json'])
        self.assertIn("refuses until the board's SPI loader exists", (kit / 'README.md').read_text())
        self.assertIn('writes `(code << 1) | 1` to `tohost`', (kit / 'README.md').read_text())
        result = json.loads((kit / 'result.json').read_text())
        self.assertEqual([result[key] for key in ('dry_inventory', 'dry_static_preflight', 'checker_dry_run')], [False] * 3)
        listed = {line.split('  ', 1)[1] for line in (kit / 'SHA256SUMS').read_text().splitlines()}
        self.assertEqual(listed, {str(path.relative_to(kit)) for path in kit.rglob('*')
                                  if path.is_file() and path.name != 'SHA256SUMS'})
        self.assertTrue({'chip.elf', 'negative/chip.elf', 'reference/output_000.bin', 'bench/soc.json'} <= listed)
        self.assertFalse(list(self.out.glob('kit-*-dry.log')))
        # Both DDR boards supply 500 MHz, so the same cycle budget is 24 s there.
        manifest = json.loads((kit / 'manifest.json').read_text())
        self.assertEqual((manifest['bench_facts']['carriers'], manifest['bench_facts']['uart_divisor']),
                         (['firesim-tethered', 'puffin'], 4339))
        self.assertEqual(manifest['platform_assumptions'], dict(timeout_cycles=12000000000, timeout_seconds=24.0))
        # The kit's declaration must be the one the deployment was placed against.
        self.out = self.root / 'other'
        self.out.mkdir()
        self.context['out'] = self.out
        with self.assertRaisesRegex(Refusal, 'kit SoC declaration differs'):
            self.stage()

    def test_manifest_declares_the_tag_the_harness_emits(self):
        # The runner refuses a bundle without runner.record_tag and parses UART records by it.
        config = self.root / 'target.cfg'
        config.write_text('# fixture\n')
        package(self.context, runner_tools={**self.runners, 'atlas-soc.cfg': config})
        runner = json.loads((self.context['kit'] / 'manifest.json').read_text())['runner']
        self.assertEqual(runner, dict(schema='atlas.kit.v1', record_tag=RECORD_TAG))
        self.assertTrue(_HARNESS.startswith('#define RECORD_TAG "%s"\n' % RECORD_TAG))
        for record in ('STATUS ', 'TICKS LOAD ', 'HASH ', 'COMPLETE\\n'):
            self.assertEqual(_HARNESS.count('emit(RECORD_TAG " ' + record + '")'), 1)
        self.assertNotIn(RECORD_TAG + ' ', _HARNESS)

    def test_both_console_parsers_refuse_a_missing_or_malformed_ticks_record(self):
        digest = 'a' * 64
        status, ticks = 'ATLAS STATUS 0 CYCLES 9', 'ATLAS TICKS LOAD 1 START 2 WAIT 3 CALLS 7'
        manifest = dict(expected_hashes=[dict(name='y', role='public_output', sha256=digest)])
        def accepted(*head):
            text = '\n'.join([*head, 'ATLAS HASH y public_output ' + digest, 'ATLAS COMPLETE', ''])
            try:
                hashes = kit_manifest.step_hashes([dict(id='y', role='public_output')], text, 'ATLAS')
            except kit_manifest.NumericalError:
                hashes = None
            return kit_manifest.console_errors(manifest, text.encode(), 'ATLAS') == [], hashes == dict(y=digest)
        self.assertEqual(accepted(status, ticks), (True, True))
        for head in ([status], [status, ticks, ticks], [ticks, status], [status, ticks[:-1]], [status, ticks + ' '],
                     [status, ticks.replace('3', '-3')], [status, ticks.replace(' WAIT 3', '')], [status, ticks[6:]]):
            with self.subTest(head=head):
                self.assertEqual(accepted(*head), (False, False))

    def test_multiple_outputs_preserve_every_reference_byte(self):
        second = np.array([11, 17, 19], dtype=np.uint8)
        np.savez(self.bundle / 'reference/expected.npz',
                 output_0=np.array([7, 2], dtype=np.uint8), output_1=second)
        row = dict(id='second', index=1, role='public_output', address=0x200c0010, bytes=3)
        self.dep['hash_ranges'].append(row)
        (self.bundle / 'application/deployment.json').write_text(json.dumps(self.dep))
        manifest = json.loads((self.bundle / 'manifest.json').read_text())
        manifest['deployment'] = self.dep
        manifest['expected_hashes'].append(dict(name='second', role='public_output', bytes=3,
                                                sha256=hashlib.sha256(second.tobytes()).hexdigest()))
        (self.bundle / 'manifest.json').write_text(json.dumps(manifest))
        for name in ('reference/expected.npz', 'application/deployment.json', 'manifest.json'):
            self.gate.hashes[str(self.bundle / name)] = digest(self.bundle / name)
        path = self.root / 'exact/negative/output-1.bin'
        path.write_bytes(second.tobytes())
        receipt = json.loads(self.receipt.read_text())
        receipt['negative']['outputs'].append(dict(index=1, name='second', path=path.name,
            address=row['address'], bytes=3, sha256=digest(path)))
        self.receipt.write_text(json.dumps(receipt))
        for source in (path, self.receipt):
            self.gate.hashes[str(source)] = digest(source)
        kit = self.stage()
        self.assertEqual((kit / 'reference/output_001.bin').read_bytes(), second.tobytes())

    def test_all_zero_references_refuse(self):
        np.savez(self.bundle / 'reference/expected.npz', output_0=np.zeros(2, dtype=np.uint8))
        manifest = json.loads((self.bundle / 'manifest.json').read_text())
        manifest['expected_hashes'][0]['sha256'] = hashlib.sha256(b'\0\0').hexdigest()
        (self.bundle / 'manifest.json').write_text(json.dumps(manifest))
        for name in ('reference/expected.npz', 'manifest.json'):
            self.gate.hashes[str(self.bundle / name)] = digest(self.bundle / name)
        with patch.dict(os.environ, self.env, clear=True):
            with self.assertRaisesRegex(Refusal, 'all-zero'):
                package(self.context, runner_tools=self.runners)

    def test_environment_cannot_supply_packaging_tools(self):
        supplied = self.root / 'untrusted.py'
        supplied.write_text('raise RuntimeError("must not execute")\n')
        self.env = dict(ATLAS_KIT_RUNNER=str(supplied), ATLAS_KIT_CHECKER=str(supplied))
        kit = self.stage()
        self.assertEqual((kit / 'bench/run_kit.py').read_bytes(), self.runners['run_kit.py'].read_bytes())
        self.assertIsNotNone(load(kit)['config'])

    def test_explicit_runner_tools_are_copied_and_inventoried(self):
        supplied = self.root / 'source.py'
        supplied.write_text('raise AssertionError("must not execute")\n')
        package(self.context, runner_tools={**self.runners, 'run_kit.py': supplied})
        bundle = self.context['kit']
        self.assertEqual((bundle / 'bench/run_kit.py').read_bytes(), supplied.read_bytes())
        self.assertIn(digest(supplied) + '  bench/run_kit.py\n', (bundle / 'SHA256SUMS').read_text())

    def test_changed_elf_refuses_before_staging(self):
        self.elf.write_bytes(b'changed')
        with self.assertRaisesRegex(Refusal, 'ELF identity'):
            package(self.context, runner_tools=self.runners)
        self.assertFalse((self.out / 'kit').exists())

    def test_clock_drift_refuses_before_staging(self):
        self.context['elf_record']['clock_hz'] = 0
        with self.assertRaisesRegex(Refusal, 'clock settings drift'):
            package(self.context, runner_tools=self.runners)

    def test_gate_drift_blocks_packaging(self):
        (self.bundle / 'window.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(Refusal, 'hash drift'):
            package(self.context, runner_tools=self.runners)

    def test_output_hash_mismatch_refuses(self):
        np.savez(self.bundle / 'reference/expected.npz', output_0=np.array([9, 2], dtype=np.uint8))
        self.gate.hashes[str(self.bundle / 'reference/expected.npz')] = digest(self.bundle / 'reference/expected.npz')
        with patch.dict(os.environ, self.env, clear=True):
            with self.assertRaisesRegex(Refusal, 'output bytes differ'):
                package(self.context, runner_tools=self.runners)

    def test_missing_executed_mutation_refuses_before_staging(self):
        receipt = json.loads(self.receipt.read_text())
        receipt['negative']['result'] = 'SKIPPED'
        self.receipt.write_text(json.dumps(receipt))
        self.gate.hashes[str(self.receipt)] = digest(self.receipt)
        with self.assertRaisesRegex(Refusal, 'executed output-changing mutation'):
            package(self.context, runner_tools=self.runners)
        self.assertFalse((self.out / 'kit').exists())

    def test_negative_prediction_gate_authentication_required(self):
        self.gate.hashes.pop(str(self.root / 'exact/negative/output-0.bin'))
        with patch.dict(os.environ, self.env, clear=True):
            with self.assertRaisesRegex(Refusal, 'not authenticated'):
                package(self.context, runner_tools=self.runners)

    def test_negative_requires_executed_changed_output(self):
        path = self.root / 'exact/negative/output-0.bin'
        path.write_bytes(b'\x07\x02')
        receipt = json.loads(self.receipt.read_text())
        receipt['negative']['outputs'][0]['sha256'] = digest(path)
        self.receipt.write_text(json.dumps(receipt))
        for source in (path, self.receipt):
            self.gate.hashes[str(source)] = digest(source)
        with patch.dict(os.environ, self.env, clear=True):
            with self.assertRaisesRegex(Refusal, 'do not change'):
                package(self.context, runner_tools=self.runners)

    def test_mutation_identity_must_match_bound_window(self):
        receipt = json.loads(self.receipt.read_text())
        receipt['byte_flip']['after_byte'] = 7
        self.receipt.write_text(json.dumps(receipt))
        self.gate.hashes[str(self.receipt)] = digest(self.receipt)
        with patch.dict(os.environ, self.env, clear=True):
            with self.assertRaisesRegex(Refusal, 'window authentication'):
                package(self.context, runner_tools=self.runners)

    def test_packaged_patch_authentication(self):
        kit = self.stage()
        manifest_path = kit / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['runner']['negative_patch'] = dict(address=0x200c0000, before_byte=0, after_byte=128)
        manifest_path.write_text(json.dumps(manifest))
        original = manifest_path.read_text()
        def inventory():
            names = [line.split('  ', 1)[1] for line in (kit / 'SHA256SUMS').read_text().splitlines()]
            (kit / 'SHA256SUMS').write_text(''.join(digest(kit / name) + '  ' + name + '\n' for name in names))
        inventory()
        self.assertIsNone(load(kit)['negative_patch'])
        self.assertEqual(load(kit, 'negative/chip.elf')['negative_patch']['after_byte'], 128)
        for change in (dict(address=0x200c0010), dict(before_byte=2)):
            manifest = json.loads(original)
            manifest['runner']['negative_patch'].update(change)
            manifest_path.write_text(json.dumps(manifest))
            (kit / 'qualification/check.json').write_text(json.dumps(dict(byte_flip=manifest['runner']['negative_patch'])))
            inventory()
            with self.assertRaises(ValueError):
                load(kit, 'negative/chip.elf')
        manifest_path.write_text(original)
        (kit / 'qualification/check.json').write_text(json.dumps(dict(byte_flip={})))
        inventory()
        with self.assertRaisesRegex(ValueError, 'qualification'):
            load(kit)

if __name__ == '__main__':
    unittest.main()
