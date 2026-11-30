"""Deploy's EXACT gate runs the checker atlas-mlir ships and refuses a missing, retired, broken, or changed one."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from atlas_mlir import deployment_gate as gate
from atlas_mlir.chiprunner import composed_sim
from atlas_mlir.deploy import Refusal
from atlas_mlir.toolchain import data_root

QUALIFICATION = ('qualification.json', 'memory-qualification.json')
GROUPS = ('product_table', 'all_seed_codes', 'directed', 'random_matrices', 'continuation', 'non_model_shapes')


# A small stand-in for the versioned suite (deployment_gate.NATIVE_QUALIFICATION_SUITE), which tests patch: one case in
# every group but the product table, which reports one entry.
SUITE_CASES = [[name, [1, 32, 1], 1] for name in GROUPS[1:]]
SUITE = dict(groups=dict(product_table=dict(entries=1), all_seed_codes=dict(codes=1, vectors=1), directed=dict(cases=1),
                         random_matrices=dict(cases=1), continuation=dict(cases=1), non_model_shapes=dict(cases=1)),
             cases_sha256=hashlib.sha256(json.dumps(SUITE_CASES, separators=(',', ':')).encode()).hexdigest())


def qualification_record(compiler, **changes):
    """A passing record of SUITE naming compiler, with its SHA-256 recorded; changes override top-level fields.

    A gate accepts it only once its SHA-256 is reviewed (deployment_gate.REVIEWED_NATIVE_QUALIFICATIONS) and SUITE is
    the suite (deployment_gate.NATIVE_QUALIFICATION_SUITE), both of which tests patch."""
    recorded = hashlib.sha256(Path(compiler).read_bytes()).hexdigest()
    groups = {name: dict(status='PASS', mismatches=0, **counts) for name, counts in SUITE['groups'].items()}
    record = dict(schema='merlin.qualified_native_dot.v1', status='PASS', mismatches=0, original_python_comparison=True,
                  compiler_path=str(compiler),
                  backend_identity=dict(build=dict(compiler_sha256=recorded, library_sha256='1' * 64)),
                  case_groups=groups,
                  cases=[dict(case=c, shape=s, elements=e, mismatches=0) for c, s, e in SUITE_CASES])
    return json.dumps({**record, **changes})


def _unrelated(record, other):
    """The fourth review's record: one unrelated case, groups that report nothing, and no product-table count."""
    groups = {name: dict(status='PASS', mismatches=0) for name in GROUPS}
    groups['directed']['cases'] = 1
    return dict(record, case_groups=groups, cases=[dict(case='unrelated', shape=[1, 32, 1], elements=1, mismatches=0)])


def _replaced(record, other):
    build = dict(record['backend_identity']['build'], compiler_sha256=hashlib.sha256(other.read_bytes()).hexdigest())
    return dict(record, compiler_path=str(other), backend_identity=dict(build=build))


# Edits of a passing record that a gate must refuse: (edit(record, other executable), reviewed, refusal). The first
# three are the third review's, never reviewed, so each record vouches for itself. The fourth is reviewed, so the
# suite check is what refuses it.
PROBES = {
    'cases deleted': (lambda record, other: {k: v for k, v in record.items() if k != 'cases'}, False, 'not a reviewed'),
    'library hash changed': (lambda record, other: dict(record, backend_identity=dict(build=dict(
        record['backend_identity']['build'], library_sha256='2' * 64))), False, 'not a reviewed'),
    'replacement executable': (_replaced, False, 'not a reviewed'),
    'unrelated case and empty groups': (_unrelated, True, 'not a passing, complete'),
    'extra failing group': (lambda record, other: dict(record, case_groups=dict(
        record['case_groups'], extra=dict(status='FAIL', mismatches=1))), True, 'not a passing, complete'),
}


def other_executable(folder, compiler):
    """An executable that is not the qualified compiler: its bytes plus one."""
    other = Path(folder) / 'other-cc'
    other.write_bytes(Path(compiler).read_bytes() + b'\0')
    other.chmod(0o755)
    return other


class ExactnessGateTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.qualification = self.root / 'qualification'
        self.qualification.mkdir()
        for name in QUALIFICATION:
            (self.qualification / name).write_text('{}\n')
        self.compiler = Path(shutil.which('cc')).resolve()
        self.reviewed = set()
        for patcher in (patch.object(gate, 'REVIEWED_NATIVE_QUALIFICATIONS', self.reviewed, create=True),
                        patch.object(gate, 'NATIVE_QUALIFICATION_SUITE', SUITE, create=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.record()
        environment = patch.dict(os.environ, {'ATLAS_CHECKER_QUALIFICATION': str(self.qualification),
                                              'ATLAS_MODEL_CHECKER_PYTHON': sys.executable})
        environment.start()
        self.addCleanup(environment.stop)
        for name in ('ATLAS_MODEL_CHECKER', 'COMPOSED_RUNTIME_PATH'):
            os.environ.pop(name, None)
        bundle = self.root / 'bundle'
        bundle.mkdir()
        row = dict(index=0, address=0x80000010, bytes=4, type=dict(dtype='bf16', shape=[2]))
        (bundle / 'manifest.json').write_text(json.dumps(dict(deployment=dict(window=dict(address=0x80000000),
                                                                              inputs=[row]))))
        (bundle / 'window.bin').write_bytes(b'\0' * 16 + b'\x7a\x3e\0\0')
        out = self.root / 'out'
        out.mkdir()
        window = bundle / 'window.bin'
        self.context = dict(out=out, bundle=bundle,
                            bound_hashes={str(window): hashlib.sha256(window.read_bytes()).hexdigest()})

    def record(self, reviewed=True, **changes):
        """Write the qualification, and add its SHA-256 to the reviewed records unless reviewed is False."""
        text = qualification_record(self.compiler, **changes)
        (self.qualification / 'qualification.json').write_text(text)
        if reviewed:
            self.reviewed.add(hashlib.sha256(text.encode()).hexdigest())
        return text

    def copy(self):
        """A copy of the shipped checker that the gate runs instead, for the broken and changed cases."""
        copy = self.root / 'exactness'
        shutil.copytree(gate.CHECKER, copy)
        replaced = patch.object(gate, 'CHECKER', copy)
        replaced.start()
        self.addCleanup(replaced.stop)
        return copy

    def test_inputs_are_the_shipped_checker_and_its_declared_interfaces(self):
        checker, atlas, qualification, hashes = gate.checker_inputs()
        shipped = Path(gate.__file__).resolve().parent / 'exactness'
        self.assertEqual(checker, shipped / 'check_model.py')
        self.assertEqual((atlas, qualification), (data_root(), self.qualification))
        files = ([shipped / name for name in gate.CHECKER_FILES] + [atlas / name for name in gate.CHECKER_INTERFACES]
                 + [self.qualification / name for name in QUALIFICATION])
        self.assertEqual(hashes, {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})

    def test_step_runtime_is_the_shipped_runtime(self):
        runtime, hashes = composed_sim._application_runtime()
        self.assertEqual(runtime, gate.CHECKER)
        self.assertEqual(set(hashes), {'functional_runtime.py', 'model_runtime.py', 'sources.py'})
        for value in (str(self.root), ''):
            os.environ['COMPOSED_RUNTIME_PATH'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'COMPOSED_RUNTIME_PATH is retired'):
                composed_sim._application_runtime()

    def test_retired_external_checker_refuses_even_when_empty(self):
        for value in (str(self.root / 'check-model.py'), ''):
            os.environ['ATLAS_MODEL_CHECKER'] = value
            with self.subTest(value=value), self.assertRaisesRegex(Refusal, 'ATLAS_MODEL_CHECKER is retired'):
                gate.exact(self.context)

    def test_missing_qualification_or_checker_file_refuses(self):
        del os.environ['ATLAS_CHECKER_QUALIFICATION']
        with self.assertRaisesRegex(Refusal, 'set ATLAS_CHECKER_QUALIFICATION'):
            gate.checker_inputs()
        os.environ['ATLAS_CHECKER_QUALIFICATION'] = str(self.qualification)
        (self.qualification / 'memory-qualification.json').unlink()
        with self.assertRaisesRegex(Refusal, 'input missing: .*memory-qualification.json'):
            gate.checker_inputs()
        (self.qualification / 'memory-qualification.json').write_text('{}\n')
        (self.copy() / 'qualified_native_dot.c').unlink()
        with self.assertRaisesRegex(Refusal, 'input missing: .*qualified_native_dot.c'):
            gate.checker_inputs()

    def test_exact_runs_the_shipped_checker_with_its_inputs(self):
        commands = []

        def run(command, **unused):
            commands.append(command)
            return subprocess.CompletedProcess(command, 1)
        with patch.object(gate.subprocess, 'run', run), self.assertRaisesRegex(Refusal, 'bound model execution refused'):
            gate.exact(self.context)
        command = commands[0]
        self.assertEqual(command[:2], [sys.executable, str(Path(gate.__file__).resolve().parent / 'exactness/check_model.py')])
        options = dict(zip(command[2::2], command[3::2]))
        self.assertEqual((options['--atlas-root'], options['--qualification'], options['--compiler']),
                         (str(data_root()), str(self.qualification), str(self.compiler)))

    def test_the_compiler_comes_from_the_qualification_and_must_match_its_record(self):
        record = hashlib.sha256((self.qualification / 'qualification.json').read_bytes()).hexdigest()
        self.assertEqual(gate.checker_compiler(self.qualification),
                         (self.compiler, hashlib.sha256(self.compiler.read_bytes()).hexdigest(), record))
        groups = {name: dict(status='PASS', mismatches=0) for name in GROUPS[:-1]}
        unqualified, incomplete = 'is not the one it was recorded with', 'not a passing, complete'
        cases = {'no compiler': (dict(compiler_path=''), 'names no compiler_path'),
                 'missing compiler': (dict(compiler_path=str(self.root / 'no-cc')), 'compiler is missing'),
                 'another compiler': (dict(compiler_path=sys.executable), unqualified),
                 'tampered hash': (dict(backend_identity=dict(build=dict(compiler_sha256='0' * 64,
                                                                         library_sha256='1' * 64))), unqualified),
                 'FAIL record': (dict(status='FAIL', mismatches=1), incomplete),
                 'incomplete record': (dict(case_groups=groups), incomplete),
                 'failing case group': (dict(case_groups={**groups, GROUPS[-1]: dict(status='FAIL', mismatches=1)}),
                                        incomplete),
                 'cases deleted': (dict(cases=[]), incomplete),
                 'failing case': (dict(cases=[dict(case=name, mismatches=1) for name in GROUPS[1:]]), incomplete)}
        for case, (changes, message) in cases.items():
            self.record(**changes)
            with self.subTest(case=case):
                self.assertRaisesRegex(Refusal, message, gate.checker_compiler, self.qualification)
                self.assertRaisesRegex(Refusal, message, gate.exact, self.context)

    def test_the_review_probes_do_not_qualify_a_compiler(self):
        other = other_executable(self.root, self.compiler)
        for probe, (edit, reviewed, message) in PROBES.items():
            text = json.dumps(edit(json.loads(qualification_record(self.compiler)), other))
            (self.qualification / 'qualification.json').write_text(text)
            if reviewed:
                self.reviewed.add(hashlib.sha256(text.encode()).hexdigest())
            with self.subTest(probe=probe):
                self.assertRaisesRegex(Refusal, message, gate.checker_compiler, self.qualification)
                self.assertRaisesRegex(Refusal, message, gate.exact, self.context)

    def measure(self, check=True, swap=False, timing=None):
        """One comparator measurement with the checker and timing runs stubbed. With check, the checker run asserts
        that it gets a private copy of the reviewed record; with swap, the source is swapped for a failing record
        while the checker runs and restored before it returns; timing runs inside a timing run."""
        from types import SimpleNamespace
        from atlas_mlir import plan_selection
        from atlas_mlir_native.plan_cost import cost_resources
        source = self.qualification / 'qualification.json'
        reviewed = source.read_bytes()
        model = self.root / 'model'
        model.mkdir(exist_ok=True)
        (model / 'curve.bin').write_bytes(b'curve')
        curve = dict(curve='curve.bin', sha256=hashlib.sha256(b'curve').hexdigest())
        link = dict(link=dict(cost_resources()['link'], clock_hz=dict(nominal=1),
                              protocol_efficiency=dict(lower=1, nominal=1, upper=1)))
        directory = self.root / 'measured'
        directory.mkdir()
        (directory / 'check.json').write_text(json.dumps(dict(byte_flip=dict(input_byte_offset=0))))
        # A board DDR measurement build; measure reads its transport to choose the DDR or on-chip route.
        (directory / 'deploy-status.json').write_text(json.dumps(dict(transport='spi')))

        def run(command, log, environment):
            if command[4] == 'dump':
                options = dict(zip(command[8::2], command[9::2]))
                self.assertEqual(options['--compiler'], str(self.compiler))
                if check:
                    snapshot = Path(options['--qualification'])
                    self.assertNotEqual(snapshot, self.qualification)
                    if swap:
                        source.write_text(qualification_record(self.compiler, status='FAIL'))
                    self.assertEqual((snapshot / 'qualification.json').read_bytes(), reviewed)
                    source.write_bytes(reviewed)
            else:
                Path(command[8]).mkdir()
                # DDR timing authenticates and records this geometry for service-cell coverage.
                device = dict(dma_beat_bytes=8, device_clock_hz=1_000_000_000)
                (Path(command[8]) / 'application-device-cost.json').write_text(json.dumps(device))
                if timing:
                    timing()
        host = SimpleNamespace(to_record=dict)
        with patch('atlas_mlir_native.plan_cost.profile_ddr_program', return_value=host), \
                patch('atlas_mlir_native.plan_cost.cost_resources', return_value=link), \
                patch.object(plan_selection, 'device_curve', return_value=curve), \
                patch.object(plan_selection, '_run_logged', run), \
                patch.dict(os.environ, ATLAS_NPU_MODEL_ROOT=str(model)):
            return plan_selection.measure(directory)

    def reviewed_digest(self):
        return hashlib.sha256((self.qualification / 'qualification.json').read_bytes()).hexdigest()

    def test_comparator_checker_runs_on_a_private_copy_of_the_reviewed_record(self):
        self.assertEqual(self.measure()['qualification_sha256'], self.reviewed_digest())

    def test_comparator_checker_never_sees_a_record_swapped_and_restored_during_its_run(self):
        self.assertEqual(self.measure(swap=True)['qualification_sha256'], self.reviewed_digest())

    def test_comparator_refuses_a_record_changed_during_timing(self):
        source = self.qualification / 'qualification.json'
        failing = qualification_record(self.compiler, status='FAIL')
        with self.assertRaisesRegex(ValueError, 'changed during measurement'):
            self.measure(check=False, timing=lambda: source.write_text(failing))

    def test_broken_checker_refuses(self):
        (self.copy() / 'check_model.py').write_text('raise SystemExit("broken checker")\n')
        with self.assertRaisesRegex(Refusal, 'bound model execution refused'):
            gate.exact(self.context)
        self.assertIn('broken checker', (self.context['out'] / 'exact.log').read_text())

    def test_checker_changed_during_the_run_refuses(self):
        copy = self.copy()

        def run(command, **unused):
            (copy / 'functional_runtime.py').write_text('# changed\n')
            return subprocess.CompletedProcess(command, 0)
        with patch.object(gate.subprocess, 'run', run), self.assertRaisesRegex(Refusal, 'hash drift: .*functional_runtime.py'):
            gate.exact(self.context)


if __name__ == '__main__':
    unittest.main()
