"""Synthetic control-flow evidence only, never numerical qualification."""
import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from atlas_mlir import deploy as b
from atlas_mlir import cli
from atlas_mlir.deployment_gate import ComposedGate
from atlas_mlir import plan_selection as ps
from atlas_mlir.plan_selection import BASELINE, ROLLED
from atlas_mlir_native.onchip_profile import EVIDENCE
from atlas_mlir.chiprunner import composed, kit_manifest
from staged_kit_fixture import OUTPUT, step_elf, write_bench_rungs, write_board_kit, write_single_kit, write_staged_kit


class RetentionTests(unittest.TestCase):
    def test_unlisted_directory_symlink_is_unlinked_without_touching_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outside = root / 'outside'
            outside.mkdir()
            payload = outside / 'payload.bin'
            payload.write_bytes(b'unchanged')
            candidate = root / 'candidate'
            candidate.mkdir()
            link = candidate / 'build'
            link.symlink_to(outside, target_is_directory=True)
            ps._prune(candidate)
            self.assertFalse(link.is_symlink())
            self.assertEqual(payload.read_bytes(), b'unchanged')

    def test_receipt_and_payload_symlinks_are_removed_before_reading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outside = root / 'outside'
            outside.mkdir()
            payload = outside / 'payload.bin'
            payload.write_bytes(b'not JSON')
            candidate = root / 'candidate'
            candidate.mkdir()
            (candidate / 'check.json').symlink_to(payload)
            (candidate / 'bundle').symlink_to(outside, target_is_directory=True)
            (candidate / 'deploy-status.json').symlink_to(root / 'missing')
            ps._prune(candidate)
            for name in ('check.json', 'bundle', 'deploy-status.json'):
                self.assertFalse((candidate / name).is_symlink())
            self.assertEqual(payload.read_bytes(), b'not JSON')

    def test_malformed_receipt_metadata_keeps_the_static_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / 'candidate'
            records = {'deploy-status.json': '{"status": "PACKAGED"}', 'check.json': '{"positive": {"outp',
                       'cost/dump-check.json': '{"positive": "x", "negative": {"outputs": [1, {"path": 2}]}}',
                       'cost/dump/application-launches.json': '{"starts": "many"}',
                       'bundle/manifest.json': '[]', 'cost/dump.log': 'interrupted', 'scratch.bin': 'x'}
            for name, text in records.items():
                (candidate / name).parent.mkdir(parents=True, exist_ok=True)
                (candidate / name).write_text(text)
            ps._prune(candidate)
            kept = {path.relative_to(candidate).as_posix() for path in candidate.rglob('*') if path.is_file()}
            self.assertEqual(kept, set(records) - {'scratch.bin'})

    def test_onchip_candidates_keep_only_the_decision_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / 'candidate'
            # The EXACT receipt records stay, damaged or not, so a refused recheck can be diagnosed.
            receipts = ('composed-check.json', 'kit/SHA256SUMS', 'kit/result.json', 'kit/manifest.json',
                        'kit/qualification/check.json', 'kit/qualification/composed-check.json')
            names = ('deploy-status.json', 'check.json', 'cost/staged/steps.json', 'cost/spike.log',
                     'cost/spike/host-counts.json', *receipts, 'kit/chip.elf', 'bundle/manifest.json',
                     'cost/dump-check.json')
            for name in names:
                (candidate / name).parent.mkdir(parents=True, exist_ok=True)
                (candidate / name).write_text('{"positive": {"outp')
            ps._prune_onchip(candidate)
            kept = {path.relative_to(candidate).as_posix() for path in candidate.rglob('*') if path.is_file()}
            self.assertEqual(kept, set(names[:11]))


class Stub(b.Stages):
    def __init__(self, fail=None, mutate=False):
        self.calls = []
        self.fail = fail
        self.mutate = mutate

    def hit(self, name):
        self.calls.append(name)
        if name == self.fail:
            raise b.Refusal(name + ' unavailable')

    def select(self, context):
        # Selection by complete-plan cost has its own tests (PlanSelectionTests).
        return dict(selected=BASELINE, reason='stub')

    def admit(self, export, out):
        self.hit('admit')
        return ['--capture', export, '--export', export, '-o', out / 'compile',
                '--application-memory-bytes', '1', '--application-deployment', 'onchip']

    def build(self, arguments):
        self.hit('build')
        self.arguments = arguments

    def measure(self, context, arguments):
        # A board host binds a second compile; an on-chip host that fits needs none.
        self.hit('measure')
        return arguments if context['transport'] == 'spi' else None

    def reference(self, context): self.hit('reference')
    def objects(self, context): self.hit('objects')
    def bind(self, context): self.hit('bind')

    def exact(self, context):
        self.hit('exact')
        receipt = context['out'] / 'check.json'
        record = dict(schema='atlas.model_check.v1', status='PASS', positive=dict(result='EXACT'),
                      negative=dict(result='MISMATCH', first_mismatch=0),
                      byte_flip=dict(changed_byte_count=1), same_application_library=True,
                      same_instruction_images=True, independent_expected_unchanged=True)
        if self.mutate:
            record['negative']['result'] = 'EXACT'
        receipt.write_text(json.dumps(record))
        return b.Gate(receipt, {str(receipt): b.digest(receipt)})

    def link(self, context):
        self.hit('link')
        if self.fail == 'drift':
            context['gate'].receipt.write_text('{}')

    def package(self, context): self.hit('package')


class DeployTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.export = self.root / 'export'
        self.export.mkdir()
        self.out = self.root / 'out'

    def test_full_stub_sequence_and_transport_refusal(self):
        for jtag in (False, True):
            out = self.root / str(jtag)
            stub = Stub()
            b.deploy(self.export, out=out, jtag=jtag, stages=stub)
            self.assertEqual(stub.calls, ['admit', 'build', 'measure', *([] if jtag else ['build']), 'reference', 'objects',
                                          'bind', 'exact', 'link', 'package'])
            self.assertIn('--capture', stub.arguments)
            # SPI refuses; a live JTAG run refuses on the stub's missing staged tools. Neither starts a process.
            refusal = (FileNotFoundError, 'kit/bench') if jtag else (b.Refusal, 'no SPI loader')
            with patch('subprocess.run') as transport, patch('subprocess.Popen') as process:
                with self.assertRaisesRegex(*refusal):
                    b.run(out)
                transport.assert_not_called()
                process.assert_not_called()
            status = json.loads((out / 'deploy-status.json').read_text())
            # The on-chip bench board supplies 100 MHz; both DDR boards supply 500 MHz.
            self.assertEqual((status['settings']['uart_divisor'], status['settings']['mtime_hz']),
                             (867, 100000) if jtag else (4339, 500000))

    def test_an_onchip_host_that_does_not_fit_compiles_again_with_its_measured_size(self):
        class Over(Stub):
            def measure(self, context, arguments):
                self.hit('measure')
                return [*map(str, arguments), '--measured-host-bytes', '113552']
        stub = Over()
        b.deploy(self.export, out=self.out, jtag=True, stages=stub)
        self.assertEqual(stub.calls, ['admit', 'build', 'measure', 'build', 'reference', 'objects', 'bind', 'exact',
                                      'link', 'package'])
        self.assertEqual(stub.arguments[-2:], ['--measured-host-bytes', '113552'])

    def test_blocked_steps_package_with_their_own_status(self):
        class Blocked(Stub):
            def objects(self, context):
                self.hit('objects')
                context['blocked'] = {'region_083': 'host window exceeded'}
        b.deploy(self.export, out=self.out, jtag=True, stages=Blocked())
        status = json.loads((self.out / 'deploy-status.json').read_text())
        self.assertEqual((status['status'], status['blocked']), ('PACKAGED_BLOCKED', {'region_083': 'host window exceeded'}))

    def test_every_missing_handoff_stops(self):
        stages = ['admit', 'build', 'measure', 'build', 'reference', 'objects', 'bind', 'exact', 'link', 'package']
        for stage in dict.fromkeys(stages):
            stub = Stub(fail=stage)
            with self.assertRaises(b.Refusal):
                b.deploy(self.export, out=self.root / stage, stages=stub)
            self.assertEqual(stub.calls, stages[:stages.index(stage) + 1])

    def test_plain_deploy_takes_the_clock_of_its_declared_carriers(self):
        for jtag, hz, divisor, carriers in ((True, 100000000, 867, ['albatross']),
                                            (False, 500000000, 4339, ['firesim-tethered', 'puffin'])):
            stub = Stub()
            out = self.root / str(jtag)
            b.deploy(self.export, out=out, jtag=jtag, stages=stub)
            # The compile's provider takes the same declared clock; the gate refuses a deployment that disagrees.
            self.assertNotIn('--host-clock-hz', stub.arguments)
            settings = json.loads((out / 'deploy-status.json').read_text())['settings']
            self.assertEqual((settings['clock_hz'], settings['uart_divisor'], settings['carriers']), (hz, divisor, carriers))
            self.assertEqual(settings['clock_basis'],
                             f'declared by penguin_sophialake carriers {", ".join(carriers)}, unmeasured')

    def test_an_unknown_missing_or_conflicting_carrier_refuses_before_output(self):
        from atlas_mlir_native import soc

        row = lambda name, placement, hz: dict(id=name, placement=placement, clock_hz=hz, evidence='e')
        for rows, message in (([row('a', 'onchip', 100000000), row('p', 'ddr', None)],
                               'carrier p declares no chip clock'),
                              ([row('a', 'onchip', 100000000)], 'no carrier in the SoC declaration runs ddr'),
                              ([row('t', 'ddr', 500000000), row('p', 'ddr', 400000000)],
                               'ddr carriers supply different chip clocks: t 500000000 Hz, p 400000000 Hz'),
                              ([row('p', 'ddr', 500000001)], 'declared clock 500000001 Hz must be integral kHz'),
                              ([row('p', 'ddr', 115000)], 'integral kHz from 116 to 4294967 kHz')):
            with self.subTest(message=message), patch.object(soc, 'CARRIERS', tuple(rows)):
                with self.assertRaisesRegex(b.Refusal, message):
                    b.deploy(self.export, out=self.out, stages=Stub())
                self.assertFalse(self.out.exists())

    def test_declared_carriers_are_validated_and_carry_no_link_clock(self):
        from atlas_mlir_native import soc

        self.assertEqual([(row['id'], row['placement'], row['clock_hz']) for row in soc.CARRIERS],
                         [('albatross', 'onchip', 100000000), ('firesim-tethered', 'ddr', 500000000),
                          ('puffin', 'ddr', 500000000)])
        # The chip declares no host clock of its own, so no chip fact restates one board's clock.
        self.assertIsNone(next(clock.frequency_hz for clock in soc.SOC.clocks if clock.id == 'host'))
        good = dict(id='p', placement='ddr', clock_hz=None, evidence='e')
        self.assertEqual(soc.carriers({'carriers': [good]}), (good,))
        for rows, message in (([{**good, 'link_clock_hz': 50000000}], 'link clock belongs to the bitstream'),
                              ([{**good, 'placement': 'spi'}], 'placement'), ([{**good, 'clock_hz': 0}], 'clock_hz'),
                              ([{**good, 'clock_hz': True}], 'clock_hz'), ([good, good], 'unique'), ([], 'carriers')):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, message):
                soc.carriers({'carriers': rows})

    def test_the_developer_object_compile_defaults_to_the_onchip_carriers_clock(self):
        from atlas_mlir_native.elf_build import __main__ as elf_build

        source = self.root / 'a.c'
        source.write_text('int a;\n')
        with patch('sys.argv', ['elf_build', 'compile', str(source), '--cc', str(source), '-o', str(self.out / 'objects')]), \
                patch.object(elf_build.subprocess, 'run') as run, patch.object(elf_build, 'measure', return_value={}):
            elf_build.main()
        self.assertIn('-DSYS_CLK_FREQ=100000000', run.call_args.args[0])
        self.assertEqual(json.loads((self.out / 'objects' / 'sections.json').read_text())['clock_mhz'], 100)
        with patch.object(elf_build, 'carrier_clock', side_effect=ValueError('carrier albatross declares no chip clock')), \
                patch('sys.argv', ['elf_build', 'compile', str(source), '--cc', str(source), '-o', str(self.out / 'o2')]), \
                self.assertRaisesRegex(ValueError, 'declares no chip clock'):
            elf_build.main()

    def test_board_deploy_refuses_a_bench_staged_plan(self):
        application = self.out / 'compiled' / 'application'
        application.mkdir(parents=True)
        (application / 'deployment.json').write_text(json.dumps(dict(mode='bench_staged')))
        with patch('atlas_mlir.deployment_link.measure_host') as measure:
            with self.assertRaisesRegex(b.Refusal, 'bench-staged plan has no board DDR deployment'):
                b.Stages().measure(dict(out=self.out), [])
        measure.assert_not_called()

    def test_mutation_must_change_output_before_link(self):
        stub = Stub(mutate=True)
        with self.assertRaisesRegex(b.Refusal, 'mutation'):
            b.deploy(self.export, out=self.out, stages=stub)
        self.assertNotIn('link', stub.calls)

    def test_drift_blocks_package(self):
        stub = Stub(fail='drift')
        with self.assertRaisesRegex(b.Refusal, 'hash drift'):
            b.deploy(self.export, out=self.out, stages=stub)
        self.assertNotIn('package', stub.calls)

    def test_real_admission_refuses(self):
        with self.assertRaisesRegex(b.Refusal, 'missing inventory member'):
            b.deploy(self.export, out=self.out)
        with self.assertRaisesRegex(b.Refusal, 'incomplete'):
            b.run(self.out)

    def test_cli_real_refusals_return_failure(self):
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['deploy', str(self.export), '-o', str(self.out)]), 1)
            self.assertIn('missing inventory member', error.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['run', str(self.out)]), 1)
            self.assertIn('incomplete', error.getvalue())

    def test_fresh_output(self):
        self.out.mkdir()
        with self.assertRaisesRegex(b.Refusal, 'fresh'):
            b.deploy(self.export, out=self.out)

    def test_uart_baud_is_the_declared_soc_fact(self):
        from atlas_mlir_native import soc

        declared = soc.SOC
        self.assertEqual(b.board_settings('onchip')['receiver_baud'], declared.resource('penguin.uart0').baud)
        uart = replace(declared.resource('penguin.uart0'), baud=57600)
        other = replace(declared, resources=tuple(uart if r.id == uart.id else r for r in declared.resources))
        with patch.object(soc, 'SOC', other):
            settings = b.board_settings('onchip')
        self.assertEqual((settings['receiver_baud'], settings['uart_divisor']), (57600, 1735))

    def test_console_entrypoint(self):
        metadata = tomllib.loads((Path(__file__).parents[1] / 'pyproject.toml').read_text())
        scripts = metadata['project']['scripts']
        self.assertEqual(scripts['atlascc'], 'atlas_mlir.cli:main')
        self.assertNotIn('atlas-button', scripts)
        self.assertFalse(hasattr(b, 'main'))

    def test_cli_flags(self):
        args = ['deploy', str(self.export), '--jtag', '-o', str(self.out)]
        with patch.object(b, 'deploy') as deploy, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args), 0)
        self.assertEqual(deploy.call_args.kwargs, dict(export=str(self.export), jtag=True, out=str(self.out)))
        for option in ('--precision-policy', '--clock-mhz'):
            with patch.object(b, 'deploy') as deploy, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                cli.main([*args, option, '500'])
            self.assertEqual(result.exception.code, 2)
            deploy.assert_not_called()

    def test_public_cli_help(self):
        for args, expected in ((['--help'], ('deploy', 'run')),
                               (['deploy', '--help'], ('--jtag',)),
                               (['run', '--help'], ('run',))):
            with self.subTest(args=args), contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as result:
                    cli.main(args)
                self.assertEqual(result.exception.code, 0)
                for option in expected:
                    self.assertIn(option, output.getvalue())

    def test_cli_run_flags(self):
        with patch.object(b, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['run', str(self.out)]), 0)
            self.assertEqual(run.call_args.kwargs, dict(out=str(self.out)))
            self.assertEqual(cli.main(['run', str(self.out), '--dry-run']), 0)
            self.assertEqual(run.call_args.kwargs, dict(out=str(self.out), dry_run=True))
            self.assertEqual(cli.main(['run', str(self.out), '--inputs', 'a.npz', 'b.npz', '--reference', 'r']), 0)
            self.assertEqual(run.call_args.kwargs, dict(out=str(self.out), inputs=['a.npz', 'b.npz'], references=['r']))
            self.assertEqual(cli.main(['run', str(self.out), '--serial', '/dev/cu.usbserial-1']), 0)
            self.assertEqual(run.call_args.kwargs, dict(out=str(self.out), serial='/dev/cu.usbserial-1'))
        # The live run is `atlascc run OUT`; the removed authorization flag has no alias.
        with patch.object(b, 'run') as run, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            cli.main(['run', str(self.out), '--allow-transport'])
        self.assertEqual(result.exception.code, 2)
        run.assert_not_called()

    def test_public_cli_stub_deploy_and_run_refusal(self):
        stub = Stub()
        with patch.object(b, 'Stages', return_value=stub), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['deploy', str(self.export), '-o', str(self.out)]), 0)
        self.assertEqual(stub.calls, ['admit', 'build', 'measure', 'build', 'reference', 'objects', 'bind', 'exact',
                                      'link', 'package'])
        with patch('subprocess.run') as transport, contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['run', str(self.out)]), 1)
            self.assertIn('no SPI loader', error.getvalue())
            transport.assert_not_called()

    def test_cli_reference_needs_a_packaged_deployment_and_a_fresh_outside_directory(self):
        self.out.mkdir()
        for status, destination, message in (('INCOMPLETE', self.root / 'ref', 'deployment incomplete'),
                                             ('PACKAGED', self.out / 'ref', 'fresh and outside OUT'),
                                             ('PACKAGED', self.export, 'fresh and outside OUT')):
            (self.out / 'deploy-status.json').write_text(json.dumps(dict(status=status)))
            with self.subTest(message=message), contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(cli.main(['reference', str(self.out), '--inputs', 'x.npz', '-o', str(destination)]), 1)
                self.assertIn(message, error.getvalue())

    def test_symlinks_refuse_without_following_targets(self):
        target = self.root / 'missing'
        self.out.symlink_to(target)
        with self.assertRaisesRegex(b.Refusal, 'symlink'):
            b.deploy(self.export, out=self.out)
        self.assertFalse(target.exists())
        parent = self.root / 'parent'
        parent.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(b.Refusal, 'symlink'):
            b.safe_path(parent / 'child')

    def test_symlink_before_parent_component_refuses(self):
        link = self.root / 'link'
        link.symlink_to(self.root, target_is_directory=True)
        lexical_out = link / '..' / 'out'
        with self.assertRaisesRegex(b.Refusal, 'parent path components'):
            b.safe_path(lexical_out)
        with self.assertRaisesRegex(b.Refusal, 'parent path components'):
            b.deploy(self.export, out=lexical_out, stages=Stub())
        self.assertFalse(self.out.exists())

    def test_status_symlink_refuses(self):
        self.out.mkdir()
        (self.out / 'deploy-status.json').symlink_to(self.root / 'missing')
        with self.assertRaisesRegex(b.Refusal, 'symlink'):
            b.run(self.out)

    def test_build_uses_atlascc(self):
        with patch('subprocess.run') as invoke:
            b.Stages().build(['--capture', self.export])
        self.assertEqual(invoke.call_args.args[0][1:4], ['-m', 'atlas_mlir.cli', 'build'])
        self.assertTrue(invoke.call_args.kwargs['check'])

    def test_gate_requires_authenticated_receipt(self):
        with self.assertRaisesRegex(b.Refusal, 'hashes'):
            b.Gate(self.out, {}).verify()



class Measured(Stub):
    """Stub stages whose DDR packages carry a program per schedule and synthetic measured costs."""
    select = b.Stages.select
    measuring = b.Stages.measuring

    def __init__(self, rolled_seconds, fail_cost=False, same_program=False, mixed_qualification=False):
        super().__init__()
        self.rolled_seconds, self.fail_cost, self.same_program = rolled_seconds, fail_cost, same_program
        self.mixed_qualification = mixed_qualification
        self.builds = []
        self.transports = []

    def jtag_geometry(self, directory):
        return ((1, 10), 3, ((1, 3, 4, 6),), ((7, 1),), (), (('poison', 7, 1),))

    def build(self, arguments):
        super().build(arguments)
        self.builds.append((tuple(map(str, arguments)), os.environ.get('ATLAS_HOST_PHASES')))

    def package(self, context):
        self.hit('package')
        self.transports.append(context['transport'])
        out, rolled = context['out'], ROLLED in map(str, self.arguments)
        kit = context.get('kit_root', out) / 'kit'
        kit.mkdir()
        (out / 'compiled/application').mkdir(parents=True)
        program = 'grouped' if self.same_program or not rolled else 'rolled'
        (out / 'compiled/application/manifest.json').write_text(json.dumps(dict(segments=[dict(binary_sha256=program)])))
        self.kit(context, kit, rolled)

    def kit(self, context, kit, rolled):
        # The packaged single-ELF layout its runner loads: the gate receipt's copy and digest (result.json), listed.
        if context['transport'] == 'jtag':
            write_single_kit(kit, self.elf(rolled))
            write_bench_rungs(kit)
        else:
            write_board_kit(kit, self.elf(rolled))
        receipt = context['gate'].receipt
        (kit / 'qualification').mkdir()
        (kit / 'qualification/check.json').write_bytes(receipt.read_bytes())
        (kit / 'result.json').write_text(json.dumps(dict(exact_receipt_sha256=b.digest(receipt))))
        _list(kit, ('qualification/check.json', 'result.json'))

    def elf(self, rolled):
        return b'elf'

    def cost(self, directory):
        if self.fail_cost:
            raise ValueError('npu_model unavailable')
        host = dict(host_instructions_excluding_wait=100, phase_instructions=[['load', 20]], clear_instructions=3,
                    bind_instructions=4, imem_words_written=10)
        qualification = 'r' * 64 if self.mixed_qualification and directory.name == ROLLED else 'q' * 64
        return dict(host=host, device={s: dict(device_cycles=1, host_transfer_bytes=8) for s in ps.SCENARIOS},
                    qualification_sha256=qualification)

    def price(self, directory, measured):
        from merlin.compiler.planning.complete_plan_cost import CompletePlanCost, CompletePlanCostRange
        seconds = self.rolled_seconds if directory.name == ROLLED else 10
        def cost(scenario):
            rates = (1, 2, 4) if scenario == 'device' else (2, 2, 2)
            # The rolled plan moves 4 extra link bytes: 4 s at the lowest rate, 1 s at the highest.
            extra = 4 if directory.name == ROLLED else 0
            return CompletePlanCostRange(CompletePlanCost(seconds, 0, 1, 1, 'target', 'model', ('stub',)),
                                         extra, rates, 'link', ('stub',))
        return {cpi: {s: cost(s) for s in ps.SCENARIOS} for cpi in ps.CPI}


def _list(kit, names):
    # Replace these members' SHA256SUMS lines with their current digests.
    path = kit / 'SHA256SUMS'
    rows = dict(reversed(line.split('  ', 1)) for line in path.read_text().splitlines()) if path.exists() else {}
    rows.update({name: b.digest(kit / name) for name in names})
    path.write_text(''.join(f'{rows[name]}  {name}\n' for name in sorted(rows)))


class PlanSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.export = self.root / 'export'
        self.export.mkdir()

    def deploy(self, name, stages, jtag=False):
        out = self.root / name
        b.deploy(self.export, out=out, jtag=jtag, stages=stages)
        return out, json.loads((out / 'plan-selection.json').read_text())

    def test_only_grouped_and_rolled_identities_are_admitted(self):
        from types import SimpleNamespace
        from atlas_mlir_native.options import candidate_codegen_options, expand_codegen_arguments, CodegenOptions

        self.assertEqual(candidate_codegen_options(BASELINE), {})
        self.assertEqual(candidate_codegen_options(ROLLED), {"ordered_k_launch": "rolled"})
        for identity, launch in ((None, "grouped"), (BASELINE, "grouped"), (ROLLED, "rolled")):
            args = SimpleNamespace(application=True, application_cost_candidate=identity)
            expand_codegen_arguments(args)
            self.assertEqual(args.ordered_k_launch, launch)
        with self.assertRaisesRegex(ValueError, "unknown application cost candidate"):
            candidate_codegen_options("unknown")
        with self.assertRaisesRegex(ValueError, "conflicts with explicit"):
            expand_codegen_arguments(SimpleNamespace(application=True, application_cost_candidate=ROLLED,
                                                     ordered_k_launch="grouped"))
        self.assertNotIn("ordered_k_launch", CodegenOptions().identity_record())
        self.assertEqual(CodegenOptions(ordered_k_launch="rolled").identity_record()["ordered_k_launch"], "rolled")

    def test_plain_deploy_keeps_grouped_while_the_tandem_link_range_is_only_sampled(self):
        # 5 s fixed plus 4 extra link bytes beats 10 s at every declared rate and every sampled link point, but the
        # tandem points prove nothing between them, so grouped ships and the record keeps the sampled choice.
        stages = Measured(rolled_seconds=5)
        out, selection = self.deploy('rolled', stages)
        self.assertEqual((selection['selected'], selection['sampled_selection']), (BASELINE, ROLLED))
        self.assertEqual(selection['reason'], 'required service cells do not prove modeled complete-plan dominance '
                         'at 100 and 200 MHz serial-link clocks and declared efficiency corners; '
                         'no claim at other clocks or for physical performance')
        self.assertTrue(all(row == dict(status='dominant', selected=ROLLED) for row in selection['comparisons'].values()))
        self.assertEqual(json.loads((out / 'deploy-status.json').read_text())['selection']['selected'], BASELINE)
        # Two measurement builds per schedule (measure, then bind) with phases on, then the shipped build without.
        measured, shipped = stages.builds[:4], stages.builds[4:]
        self.assertTrue(all(phases == '1' for _, phases in measured))
        self.assertEqual([ROLLED in arguments for arguments, _ in measured], [False, False, True, True])
        self.assertTrue(shipped and all(phases is None and ROLLED not in arguments for arguments, phases in shipped))
        # Keep the checker receipts and candidate program metadata for independent DDR receipt validation.
        kept = sorted(f'{identity}/{path.name}' for identity in (BASELINE, ROLLED)
                      for path in (out / 'plan-selection' / identity).iterdir())
        self.assertEqual(kept, sorted(f'{i}/{n}' for i in (BASELINE, ROLLED) for n in ('check.json', 'compiled', 'deploy-status.json', 'kit')))

    def test_plain_deploy_keeps_grouped_without_a_proven_saving(self):
        # 7 s plus 4 extra bytes wins at 4 B/s (8 s) but loses at 1 B/s (11 s): not dominant over the range.
        stages = Measured(rolled_seconds=7)
        _, selection = self.deploy('crossing', stages)
        self.assertEqual((selection['selected'], selection['comparisons']['lower/device']['status']),
                         (BASELINE, 'nominal_only'))
        self.assertTrue(all(ROLLED not in arguments for arguments, phases in stages.builds if phases is None))
        for name, stages, reason in (('refused', Measured(5, fail_cost=True), 'measurement refused: ValueError'),
                                     ('same', Measured(5, same_program=True), 'same device programs'),
                                     ('mixed', Measured(5, mixed_qualification=True),
                                      'different native qualifications')):
            _, selection = self.deploy(name, stages)
            self.assertEqual(selection['selected'], BASELINE)
            self.assertIn(reason, selection['reason'])

    def test_plain_deploy_packages_the_gated_baseline_after_a_truncated_candidate_receipt(self):
        class Interrupted(Measured):
            def cost(self, directory):
                if directory.name == ROLLED:
                    (directory / 'check.json').write_text('{"positive": {"outp')
                    raise b.Refusal('interrupted candidate receipt write')
                return super().cost(directory)

        for jtag in (False, True):
            with self.subTest(jtag=jtag):
                out, selection = self.deploy(f'interrupted-{jtag}', Interrupted(5), jtag=jtag)
                status = json.loads((out / 'deploy-status.json').read_text())
                self.assertEqual((status['status'], status['selection']['selected']), ('PACKAGED', BASELINE))
                self.assertIn('interrupted candidate receipt write', selection['reason'])
                self.assertEqual(json.loads((out / 'check.json').read_text())['status'], 'PASS')
                self.assertIn('exact', status['completed'])
                candidate = out / 'plan-selection' / ROLLED
                self.assertEqual((candidate / 'check.json').read_text(), '{"positive": {"outp')
                self.assertTrue((candidate / 'deploy-status.json').is_file())
    def test_plain_deploy_rechecks_a_dominant_winner_with_the_board_runner_inventory(self):
        # A board DDR kit ships bench/soc.json and no OpenOCD configuration; its receipt recheck loads it as the board
        # runner does (chiprunner/ddr.plan), so a dominant winner is adopted, and a drifted kit still refuses.
        decide = ps.decide

        def dominant(prices, roster, *, onchip=False):
            return dict(decide(prices, roster, onchip=onchip), selected=ROLLED, reason='stub dominance')

        class Drifted(Measured):
            def kit(self, context, kit, rolled):
                super().kit(context, kit, rolled)
                if rolled:
                    (kit / 'negative/chip.elf').write_bytes(b'drift')

        for name, stages, selected in (('board', Measured(5), ROLLED), ('drifted', Drifted(5), BASELINE)):
            with self.subTest(name), patch.object(ps, 'decide', dominant):
                out, selection = self.deploy(name, stages)
                self.assertEqual(selection['selected'], selected, selection['reason'])
                self.assertNotIn('bench/atlas-soc.cfg', (out / 'kit/SHA256SUMS').read_text())
                if selected == BASELINE:
                    self.assertIn('refused on recheck: kit integrity mismatch: negative/chip.elf', selection['reason'])

    def test_onchip_deploy_adopts_a_proven_winner_with_matching_jtag_transfers(self):
        stages = Measured(5)
        with patch.dict(os.environ, ATLAS_HOST_PHASES='1'):
            out, selection = self.deploy('onchip', stages, jtag=True)
            self.assertEqual(os.environ['ATLAS_HOST_PHASES'], '1')
        self.assertEqual(selection['selected'], ROLLED)
        self.assertEqual(set(selection['release_jtag_geometry']), {BASELINE, ROLLED})
        self.assertEqual(json.loads((out / 'deploy-status.json').read_text())['selection']['selected'], ROLLED)
        self.assertTrue(all(item == 'jtag' for item in stages.transports))
        self.assertEqual([(ROLLED in arguments, phases) for arguments, phases in stages.builds],
                         [(False, '1'), (True, '1'), (False, None), (True, None)])

    def test_onchip_deploy_keeps_grouped_for_changed_jtag_transfers(self):
        stages = Measured(5)
        geometry = stages.jtag_geometry
        stages.jtag_geometry = lambda directory: (((2, 10), *geometry(directory)[1:]) if directory.name == ROLLED
                                                   else geometry(directory))
        _, selection = self.deploy('onchip-drift', stages, jtag=True)
        self.assertEqual(selection['selected'], BASELINE)
        self.assertIn('JTAG transfer geometry', selection['reason'])

    def test_onchip_deploy_checks_uninstrumented_packages_before_publishing(self):
        class ReleaseDrift(Measured):
            def package(self, context):
                super().package(context)
                kit = context.get('kit_root', context['out']) / 'kit'
                rolled = ROLLED in self.arguments
                phases = os.environ.get('ATLAS_HOST_PHASES') == '1'
                geometry = self.jtag_geometry(kit.parent)
                if rolled and not phases:
                    if self.drift == 'fit':
                        (kit / 'chip.elf').unlink()
                        return
                    fields = list(geometry)
                    fields[self.drift] = {0: (2, 10), 1: 4, 2: ((2, 4, 5, 6),), 3: ((8, 1),),
                                          4: ((9, 1),), 5: (('poison', 8, 1),)}[self.drift]
                    geometry = tuple(fields)
                (kit / 'geometry.json').write_text(json.dumps(geometry))
                (kit / 'schedule').write_text(ROLLED if rolled else BASELINE)

            def jtag_geometry(self, directory):
                path = directory / 'kit/geometry.json'
                if not path.exists():
                    return super().jtag_geometry(directory)
                window, size, *rows = json.loads(path.read_text())
                return tuple(window), size, *(tuple(map(tuple, group)) for group in rows)

        for drift in (0, 1, 2, 3, 4, 5, 'fit'):
            with self.subTest(drift=drift):
                stages = ReleaseDrift(5)
                stages.drift = drift
                out, selection = self.deploy(f'release-drift-{drift}', stages, jtag=True)
                self.assertEqual(selection['comparisons']['lower/device']['selected'], ROLLED)
                self.assertEqual(selection['selected'], BASELINE)
                self.assertIn('release', selection['reason'])
                self.assertEqual((out / 'kit/schedule').read_text(), BASELINE)
                self.assertEqual(json.loads((out / 'deploy-status.json').read_text())['selection']['selected'],
                                 BASELINE)

    def test_onchip_deploy_keeps_grouped_for_unknown_price_or_range_crossing(self):
        for name, stages in (('unknown', Measured(5, fail_cost=True)), ('crossing', Measured(7))):
            _, selection = self.deploy(name, stages, jtag=True)
            self.assertEqual(selection['selected'], BASELINE)
            self.assertNotIn(ROLLED, stages.builds[-1][0])

    def test_decision_needs_the_range_and_every_point_at_both_cpi_observations(self):
        from merlin.compiler.planning.complete_plan_cost import CompletePlanCost
        def cost(seconds):
            return CompletePlanCost(seconds, 0, 1, 1, 'target', 'model', ('stub',))
        win = {s: {BASELINE: cost(2), ROLLED: cost(1)} for s in ps.SCENARIOS}
        # Every sample selects rolled; the unproven tandem interval still keeps the baseline.
        record = ps.decide({cpi: win for cpi in ps.CPI})
        self.assertEqual((record['selected'], record['sampled_selection']), (BASELINE, ROLLED))
        self.assertEqual(ps.decide({cpi: {'device': win['device']} for cpi in ps.CPI}, onchip=True)['selected'], ROLLED)
        one_point = dict(win, **{'link-200': {BASELINE: cost(1), ROLLED: cost(2)}})
        self.assertEqual(ps.decide(dict(lower=win, upper=one_point))['selected'], BASELINE)
        unknown = dict(win, device={BASELINE: cost(2), ROLLED: None})
        self.assertEqual(ps.decide(dict(lower=unknown, upper=win))['selected'], BASELINE)

    def test_each_declared_ddr_carrier_and_cpi_is_its_own_observation(self):
        # Real prices name their carrier in the model identity, so prices of two carriers never compare in one roster.
        from merlin.compiler.planning.complete_plan_cost import CompletePlanCost, CompletePlanCostRange
        def priced(directory, *, device, host, carrier, dma_placement, allow_target_extrapolation, cpi):
            base = CompletePlanCost(device['device_cycles'], 0, 1, 1, 'target', f'model/{carrier}/{cpi}', ('stub',))
            return CompletePlanCostRange(base, 0, (1, 2, 4), 'link', ('stub',))
        measured = {identity: dict(host={}, device={s: dict(device_cycles=cycles) for s in ps.SCENARIOS})
                    for identity, cycles in ((BASELINE, 2), (ROLLED, 1))}
        with patch('atlas_mlir_native.retained_plan_cost.price_deployment', priced):
            prices = {}
            for identity, row in measured.items():
                for observation, scenarios in ps.price(Path(identity), row).items():
                    for scenario, value in scenarios.items():
                        prices.setdefault(observation, {}).setdefault(scenario, {})[identity] = value
        self.assertEqual(sorted(prices), [f'{c}/{cpi}' for c in ('firesim-tethered', 'puffin') for cpi in ps.CPI])
        self.assertEqual(ps.decide(prices).get('sampled_selection'), ROLLED)
        self.assertEqual(ps.decide({})['selected'], BASELINE)


class HostOnly(Measured):
    """The alternative keeps the baseline's device images and changes only the host program."""
    def __init__(self, rolled_seconds, unpriced=None):
        super().__init__(rolled_seconds, same_program=True)
        self.unpriced = unpriced

    def elf(self, rolled):
        return b'host-' + (b'rolled' if rolled else b'grouped')

    def price(self, directory, measured):
        prices = super().price(directory, measured)
        if directory.name == ROLLED and self.unpriced is not None:
            prices[self.unpriced]['device'] = None
        return prices


class Staged(Measured):
    """A bench-staged on-chip package: an authenticated kit with one linked ELF per step and no single kit ELF.

    Its JTAG geometry is read by the production adapter (Stages.jtag_geometry), never by a stub.
    """
    jtag_geometry = b.Stages.jtag_geometry

    def __init__(self, rolled_seconds, grow=False):
        super().__init__(rolled_seconds)
        self.grow = grow

    def exact(self, context):
        # The composed EXACT receipt of a staged plan, bound to its bundle inventory.
        self.hit('exact')
        out = context['out']
        inventory = out / 'inventory'
        inventory.write_text('synthetic')
        receipt = out / 'composed-check.json'
        receipt.write_text(json.dumps(dict(
            schema='atlas.composed_check.v1', status='PASS', bundle_inventory=str(inventory),
            bundle_inventory_sha256=b.digest(inventory),
            positive=dict(result='EXACT', regions=2, completed=2, referenced_values=1),
            negative=dict(result='MISMATCH', errors=['boundary mismatch: fixture']))))
        return ComposedGate(receipt, {str(p): b.digest(p) for p in (inventory, receipt)})

    def kit(self, context, kit, rolled):
        # Host-only plans: the same (no) device images, different step host code; growth is one more code byte.
        self.staged_kit(context, kit, rolled, (b'rolled!!' + (b'!' if self.grow else b'')) if rolled else b'grouped!')

    def staged_kit(self, context, kit, rolled, code):
        # The packaged staged layout: the composed receipt's copy, its digest in manifest.json, listed in SHA256SUMS.
        write_staged_kit(kit, [b'\x13\0\0\0' * 4, code])
        (kit / 'schedule').write_text(ROLLED if rolled else BASELINE)
        name = 'qualification/composed-check.json'
        (kit / name).parent.mkdir()
        (kit / name).write_bytes(context['gate'].receipt.read_bytes())
        manifest = json.loads((kit / 'manifest.json').read_text())
        manifest['staged']['gate'] = dict(receipt=name, receipt_sha256=b.digest(kit / name))
        (kit / 'manifest.json').write_text(json.dumps(manifest))
        _list(kit, (name, 'manifest.json'))

    def cost(self, directory):
        super().cost(directory)
        steps = [dict(id=f'step_{i:03d}_region_{i:03d}', host={}, evidence=[dict.fromkeys(EVIDENCE, 'same')])
                 for i in range(2)]
        return dict(steps=steps, clock_hz=1, target_identity='target')


class PricedStaged(Staged):
    """Staged kits through the production geometry and the production price (plan_selection.price, price_staged).

    The alternative runs `extra_instructions` more host instructions in each of its 2 steps and, in its instrumented
    measurement build, a step ELF 48 bytes shorter; `released` is its step code in the uninstrumented release.
    """
    price = b.Stages.price

    def __init__(self, extra_instructions, released):
        super().__init__(5)
        self.extra, self.released = extra_instructions, released

    def kit(self, context, kit, rolled):
        measuring = os.environ.get('ATLAS_HOST_PHASES') == '1'
        code = (b'rolled!!' * 2 if measuring else self.released) if rolled else b'grouped!' * 8
        self.staged_kit(context, kit, rolled, code)

    def cost(self, directory):
        n = 100 + (self.extra if directory.name == ROLLED else 0)
        host = dict(schema='atlas.host_program_count.v1', elf_sha256='e' * 64, uart_sha256='u' * 64, instructions=n,
                    device_launches=0, phase_instructions=[[name, 0] for name in ('load', 'start', 'wait', 'in', 'out')],
                    host_instructions_excluding_wait=n, clear_instructions=0, bind_instructions=0,
                    imem_words_written=0, input_transfer_bytes=0, output_transfer_bytes=0)
        steps = [dict(id=f'step_{i:03d}_region_{i:03d}', host=host, evidence=[dict.fromkeys(EVIDENCE, 'same')])
                 for i in range(2)]
        return dict(steps=steps, clock_hz=100_000_000, target_identity='target')


class OnchipReleaseTests(unittest.TestCase):
    """A release keeps the measured price; a tie with the baseline at any corner keeps the baseline."""
    setUp, deploy = PlanSelectionTests.setUp, PlanSelectionTests.deploy

    def test_the_release_ships_the_production_price_winner_without_repricing(self):
        # No JTAG upload rate is declared, so the price has 8 corners and the release is not repriced.
        out, selection = self.deploy('release-priced', PricedStaged(-10, b'rolled!!' * 8), jtag=True)
        self.assertEqual(len(selection['comparisons']), 8, selection['reason'])
        self.assertEqual(selection['selected'], ROLLED, selection['reason'])
        self.assertNotIn('release_comparisons', selection)
        self.assertEqual((out / 'kit/schedule').read_text(), ROLLED)

    def test_a_tie_with_the_baseline_never_selects_the_alternative(self):
        from merlin.compiler.planning.complete_plan_cost import CompletePlanCost
        cost = CompletePlanCost(1, 1, 1, 1, 'target', 'model', ('stub',))
        # 'a' sorts before the baseline, so the comparison's name order alone would pick it on a tie.
        record = ps.decide({'c': {'device': {BASELINE: cost, 'a': cost}}}, (BASELINE, 'a'), onchip=True)
        self.assertEqual(record['selected'], BASELINE)
        cheaper = replace(cost, host_cycles=0)
        record = ps.decide({'c': {'device': {BASELINE: cost, 'a': cheaper}},
                            'd': {'device': {BASELINE: cost, 'a': cost}}}, (BASELINE, 'a'), onchip=True)
        self.assertEqual(record['selected'], BASELINE)


class OnchipAndStagedPricingTests(unittest.TestCase):
    """On-chip kits price host-only plans, and staged kits price the sum of their steps."""
    setUp, deploy = PlanSelectionTests.setUp, PlanSelectionTests.deploy

    def test_onchip_deploy_selects_a_priced_dominating_host_only_candidate(self):
        stages = HostOnly(5)
        out, selection = self.deploy('host-only', stages, jtag=True)
        self.assertEqual(selection['selected'], ROLLED)
        self.assertEqual(selection['device_images'][BASELINE], selection['device_images'][ROLLED])
        self.assertTrue(all(row == dict(status='dominant', selected=ROLLED) for row in selection['comparisons'].values()))
        self.assertEqual((out / 'kit/chip.elf').read_bytes(), step_elf(b'host-rolled'))
        self.assertEqual(json.loads((out / 'deploy-status.json').read_text())['selection']['selected'], ROLLED)

    def test_onchip_deploy_keeps_the_baseline_when_any_term_is_unpriced(self):
        for observation in ps.CPI:
            with self.subTest(observation=observation):
                stages = HostOnly(5, unpriced=observation)
                out, selection = self.deploy('unpriced-' + observation, stages, jtag=True)
                self.assertEqual(selection['selected'], BASELINE)
                self.assertEqual(selection['comparisons'][f'{observation}/device']['status'], 'unknown')
                self.assertEqual((out / 'kit/chip.elf').read_bytes(), step_elf(b'host-grouped'))

    def test_identical_device_images_and_host_program_are_still_dropped(self):
        _, selection = self.deploy('identical', Measured(5, same_program=True), jtag=True)
        self.assertEqual(selection['selected'], BASELINE)
        self.assertIn('same device programs and host program', selection['reason'])

    def test_staged_onchip_deploy_ships_a_winner_priced_over_its_steps(self):
        stages = Staged(5)
        out, selection = self.deploy('staged', stages, jtag=True)
        self.assertEqual(selection['selected'], ROLLED, selection['reason'])
        self.assertEqual(set(selection['release_jtag_geometry']), {BASELINE, ROLLED})
        self.assertEqual((out / 'kit/schedule').read_text(), ROLLED)
        # The production geometry: per step, the runner's step_loads pieces (the output, input, and weight ranges
        # left out of the data load), then weights, output poison, and inputs uploaded, and the hash range dumped.
        kind, steps = selection['jtag_geometry'][ROLLED]
        self.assertEqual((kind, len(steps)), ('staged', 2))
        _, loads, uploads, dumps, clears = steps[1]
        self.assertEqual([row[1] for row in loads], [8, 16, 32, 56, 120])
        self.assertEqual([row[0] for row in uploads], ['weights', 'poison', 'inputs'])
        self.assertEqual((dumps, clears), ([[OUTPUT[0], OUTPUT[1]]], []))
        (summary,) = [row for row in selection['measured'] if row['identity'] == ROLLED]
        self.assertEqual(summary['jtag_dump_bytes'], 2 * OUTPUT[1])

    def test_staged_onchip_measurement_refuses_a_tampered_kit(self):
        class Tampered(Staged):
            def package(self, context):
                super().package(context)
                if context['out'].name == ROLLED:  # the rolled measurement build
                    (context['out'] / 'kit/steps/region_001/chip.elf').write_bytes(b'tampered')

        out, selection = self.deploy('staged-tampered', Tampered(5), jtag=True)
        self.assertEqual(selection['selected'], BASELINE)
        self.assertIn('inventory drift', selection['reason'])

    def test_staged_onchip_deploy_keeps_the_baseline_for_a_longer_step_load_or_a_loss(self):
        for name, stages, reason in (('staged-grow', Staged(5, grow=True), 'JTAG transfer geometry'),
                                     ('staged-loss', Staged(11), 'complete-plan comparison')):
            with self.subTest(name=name):
                out, selection = self.deploy(name, stages, jtag=True)
                self.assertEqual(selection['selected'], BASELINE)
                self.assertIn(reason, selection['reason'])
                self.assertEqual((out / 'kit/schedule').read_text(), BASELINE)

    def test_staged_prices_cover_every_corner_and_need_cancelled_device_terms(self):
        from merlin.compiler.planning.complete_plan_cost import CompletePlanCost

        calls = []

        def priced(steps, **observation):
            calls.append(observation)
            return CompletePlanCost(0, len(steps), 1, 1, 't', repr(sorted(observation.items())), ('stub',))

        steps = [dict(id='s0', host={}, evidence=[])]
        measured = dict(steps=steps, device_cancelled=True, clock_hz=100_000_000, target_identity='t',
                        jtag_upload_bytes=7, jtag_dump_bytes=5)
        with patch('atlas_mlir_native.retained_plan_cost.price_staged', priced):
            prices = ps.price(Path(BASELINE), measured)
            self.assertEqual(len(prices), 8)
            self.assertTrue(all(set(row) == {'device'} and row['device'] is not None for row in prices.values()))
            self.assertTrue(all(call['device_cycles'] == 0 and set(call) == {'carrier', 'cpi', 'copy_rates',
                                                                            'clock_hz', 'target_identity',
                                                                            'device_cycles'} for call in calls))
            unknown = ps.price(Path(BASELINE), dict(measured, device_cancelled=False))
            self.assertEqual(len(unknown), 8)
            self.assertTrue(all(row == {'device': None} for row in unknown.values()))


TRUNCATED = '{"positive": {"outp'


INVENTORY = ('duplicate-receipt', 'duplicate-elf', 'extra', 'missing-elf', 'wrong-hash')
# One ELF only: the negative rung's ELF, unlisted (review16), which the runner loads but its own positive load ignores.
SINGLE_INVENTORY = ('missing-negative',)


def _damage(out, kit, staged, kind):
    """Damage a packaged kit's EXACT receipt. The consistent kinds also re-sign the kit's digest and SHA256SUMS."""
    name = 'composed-check.json' if staged else 'check.json'
    if kind in (*INVENTORY, *SINGLE_INVENTORY, 'reordered'):
        # Damage SHA256SUMS itself as the runner reads it; reordering its lines is not damage.
        path, elf = kit / 'SHA256SUMS', 'steps/region_001/chip.elf' if staged else 'chip.elf'
        if kind == 'missing-negative':
            elf = 'negative/chip.elf'
        lines = path.read_text().splitlines()
        line = next(row for row in lines if row.endswith('  ' + ('qualification/' + name if kind == 'duplicate-receipt' else elf)))
        if kind.startswith('duplicate'):
            lines.insert(0, line)
        elif kind == 'extra':
            lines.append('0' * 64 + '  qualification/absent.json')
        elif kind in ('missing-elf', 'missing-negative'):
            lines.remove(line)
        elif kind == 'wrong-hash':
            lines[lines.index(line)] = '0' * 64 + line[64:]
        else:
            lines.reverse()
        path.write_text('\n'.join(lines) + '\n')
        return
    receipt, copy = out / name, kit / 'qualification' / name
    if kind in ('truncated', 'kit-copy'):
        (receipt if kind == 'truncated' else copy).write_text(TRUNCATED)
        return
    holder = 'manifest.json' if staged else 'result.json'
    record = json.loads((kit / holder).read_text())
    if kind == 'kit-hash':
        value = '0' * 64
    else:
        body = json.loads(receipt.read_text())
        del body['positive' if kind == 'no-positive' else 'negative']
        for path in (receipt, copy):
            path.write_text(json.dumps(body))
        value = b.digest(receipt)
    if staged:
        record['staged']['gate']['receipt_sha256'] = value
    else:
        record['exact_receipt_sha256'] = value
    (kit / holder).write_text(json.dumps(record))
    _list(kit, (holder, 'qualification/' + name))


def _damaging(base, stage, kind):
    """`base` stages that damage the alternative's receipt before or after its costing, or after its release."""
    class Damaging(base):
        def __init__(self, *args):
            super().__init__(*args)
            self.releases = []  # shared with the release deploy's stage copy (Stages.measuring)
            self.inventories = []  # each damaged SHA256SUMS, as written

        def damage(self, out, kit):
            if kind is not None:
                _damage(out, kit, isinstance(self, Staged), kind)
                self.inventories.append((kit / 'SHA256SUMS').read_text())

        def cost(self, directory):
            if stage == 'before-cost' and directory.name == ROLLED:
                self.damage(directory, directory / 'kit')
            measured = super().cost(directory)
            if stage == 'after-cost' and directory.name == ROLLED:
                self.damage(directory, directory / 'kit')
            return measured

        def package(self, context):
            super().package(context)
            if ROLLED in map(str, self.arguments) and os.environ.get('ATLAS_HOST_PHASES') != '1':
                self.releases.append((context['out'], context['kit_root'] / 'kit'))

        def jtag_geometry(self, directory):
            # The release's last read of its packaged kit, after its deploy's final gate check. 'both-releases'
            # also damages the grouped release, at its own geometry read.
            geometry = super().jtag_geometry(directory)
            if stage == 'release' and self.releases and directory == self.releases[-1][1].parent:
                self.damage(*self.releases[-1])
            if stage == 'both-releases' and directory.name in ('grouped', 'candidate'):
                self.damage(directory, directory / 'kit')
            return geometry

    return Damaging(5)


class CandidateReceiptTests(unittest.TestCase):
    """Costing reads the packaged kits, so each is gated after it, and the shipped kit is gated in its final place."""
    setUp, deploy = PlanSelectionTests.setUp, PlanSelectionTests.deploy

    def shipped(self, out, staged):
        # The shipped kit's host program and the receipt digest it records, once the production runner loads it and
        # its dry runs pass on every rung: positive and negative ELF, or the composed plan of a staged kit.
        from atlas_mlir.chiprunner import run_kit
        kit = out / 'kit'
        composed.load_plan(kit) if staged else kit_manifest.load(kit)
        rungs = [['--composed']] if staged else [['--elf', 'chip.elf'], ['--elf', 'negative/chip.elf']]
        for rung in rungs:
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                code = run_kit.main([str(kit), '--dry-run', *rung])
            self.assertEqual(code, 0, printed.getvalue())
        if staged:
            return (kit / 'steps/region_001/chip.elf').read_bytes(), (kit / 'schedule').read_text()
        return (kit / 'chip.elf').read_bytes(), json.loads((kit / 'result.json').read_text())['exact_receipt_sha256']

    def test_a_receipt_damaged_after_packaging_ships_the_gated_grouped_kit(self):
        forms = {False: (HostOnly, (step_elf(b'host-grouped'), None), (step_elf(b'host-rolled'), None)),
                 True: (Staged, (step_elf(b'grouped!'), BASELINE), (step_elf(b'rolled!!'), ROLLED))}
        for staged, (base, grouped, rolled) in forms.items():
            name = 'composed-check.json' if staged else 'check.json'
            with self.subTest(staged=staged, damage=None):
                out, selection = self.deploy(f'control-{staged}', _damaging(base, 'after-cost', None), jtag=True)
                self.assertEqual(selection['selected'], ROLLED, selection['reason'])
                self.assertEqual(self.shipped(out, staged)[0], rolled[0])
            for stage in ('before-cost', 'after-cost', 'release'):
                for kind in ('truncated', 'kit-copy', 'no-positive', 'no-negative', 'kit-hash'):
                    with self.subTest(staged=staged, stage=stage, damage=kind):
                        out, selection = self.deploy(f'{staged}-{stage}-{kind}', _damaging(base, stage, kind), jtag=True)
                        status = json.loads((out / 'deploy-status.json').read_text())
                        self.assertEqual((status['status'], status['selection']['selected'], selection['selected']),
                                         ('PACKAGED', BASELINE, BASELINE))
                        self.assertIn('refused at the adoption gate', selection['reason'])
                        program, record = self.shipped(out, staged)
                        self.assertEqual(program, grouped[0])
                        if staged:
                            self.assertEqual(record, grouped[1])
                        else:
                            self.assertEqual(record, b.digest(out / name))
                        self.assertEqual(json.loads((out / name).read_text())['status'], 'PASS')
                        if stage != 'release':
                            # The damaged producer receipt and kit copy survive pruning for diagnosis.
                            candidate = out / 'plan-selection' / ROLLED
                            damaged = candidate / ('kit/qualification/' + name if kind == 'kit-copy' else name)
                            if kind in ('truncated', 'kit-copy'):
                                self.assertEqual(damaged.read_text(), TRUNCATED)
                            else:
                                self.assertTrue(damaged.is_file())

    def test_a_damaged_inventory_after_costing_or_release_ships_the_runner_readable_grouped_kit(self):
        # The recheck reads SHA256SUMS with the runner's own loader, so a kit the runner refuses never ships.
        forms = {False: (HostOnly, step_elf(b'host-grouped'), step_elf(b'host-rolled')),
                 True: (Staged, step_elf(b'grouped!'), step_elf(b'rolled!!'))}
        for staged, (base, grouped, rolled) in forms.items():
            for stage in ('after-cost', 'release'):
                with self.subTest(staged=staged, stage=stage, damage='reordered'):
                    out, selection = self.deploy(f'{staged}-{stage}-reordered', _damaging(base, stage, 'reordered'),
                                                 jtag=True)
                    self.assertEqual(selection['selected'], ROLLED, selection['reason'])
                    self.assertEqual(self.shipped(out, staged)[0], rolled)
                for kind in (*INVENTORY, *(() if staged else SINGLE_INVENTORY)):
                    with self.subTest(staged=staged, stage=stage, damage=kind):
                        stages = _damaging(base, stage, kind)
                        out, selection = self.deploy(f'{staged}-{stage}-{kind}', stages, jtag=True)
                        status = json.loads((out / 'deploy-status.json').read_text())
                        self.assertEqual((status['status'], status['selection']['selected'], selection['selected']),
                                         ('PACKAGED', BASELINE, BASELINE))
                        self.assertIn('refused at the adoption gate', selection['reason'])
                        self.assertEqual(self.shipped(out, staged)[0], grouped)
                        self.assertEqual(len(stages.inventories), 1)
                        if stage == 'after-cost':
                            # The damaged measurement inventory survives pruning for diagnosis.
                            kept = out / 'plan-selection' / ROLLED / 'kit/SHA256SUMS'
                            self.assertEqual(kept.read_text(), stages.inventories[0])


    def test_the_gate_is_the_last_operation_on_the_shipped_kit(self):
        # The last gate runs on OUT/kit after its final move and before deploy-status.json, and nothing changes the
        # kit after it, whether the candidate or (after a refusal) the grouped kit ships.
        def tree(kit):
            return {path.relative_to(kit).as_posix(): b.digest(path) for path in kit.rglob('*') if path.is_file()}

        gate = ps.adoption_gate
        for staged, base in ((False, HostOnly), (True, Staged)):
            for kind, expected in ((None, ROLLED), ('missing-negative' if not staged else 'missing-elf', BASELINE)):
                with self.subTest(staged=staged, damage=kind):
                    calls = []
                    def recording(out, kit, *rest):
                        gate(out, kit, *rest)
                        calls.append((out, kit, (out / 'deploy-status.json').exists(), tree(kit)))
                    with patch.object(ps, 'adoption_gate', recording):
                        out, selection = self.deploy(f'last-{staged}-{kind}', _damaging(base, 'release', kind),
                                                     jtag=True)
                    self.assertEqual(selection['selected'], expected, selection['reason'])
                    last = calls[-1]
                    self.assertEqual(last[:3], (out, out / 'kit', False))
                    self.assertEqual(last[3], tree(out / 'kit'))
                    self.shipped(out, staged)

    def test_a_refused_release_and_a_refused_grouped_kit_package_nothing(self):
        for staged, base in ((False, HostOnly), (True, Staged)):
            with self.subTest(staged=staged):
                out = self.root / f'both-{staged}'
                with self.assertRaisesRegex(b.Refusal, 'refused at the adoption gate'):
                    b.deploy(self.export, out=out, jtag=True, stages=_damaging(base, 'both-releases', 'missing-elf'))
                status = json.loads((out / 'deploy-status.json').read_text())
                self.assertNotIn(status['status'], ('PACKAGED', 'PACKAGED_BLOCKED'))
                self.assertIn('refused at the adoption gate', status['error'])


if __name__ == '__main__':
    unittest.main()
