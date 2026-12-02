"""Adapters for authenticated deployment stages, without transport access."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .deploy import Refusal, digest


def _host_math(out):
    """Build the x86 evaluator of the supplier that host regions embed, for the reference."""
    from merlin.runtime import host_math_supplier as host_math

    root = Path(host_math.__file__).resolve().parent
    with (out / 'host-math.log').open('w') as log:
        result = subprocess.run([sys.executable, str(root / 'build.py'), '--target', 'x86',
                                 '--out', str(out / 'host-math')], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise Refusal('host-math evaluator build failed; see ' + str(out / 'host-math.log'))
    return dict(binding_path=str(root / '__init__.py'), build_dir=str(out / 'host-math' / 'x86'))


_QUALIFIED_POLICY = 'e44cf94a3f8683d98645db1c7990afedb8b05b4fee6c5d5950150bf0c5674b8f'
_QUALIFIED_ARCHIVES = {
    'rv64': '073f9f92e99ab7c9b2258796be4c17ad9cd9e89ab47400b61b61485c16511e45',
    'x86': '798bbdb4309e2a4a1c12c2c033454e3500f7dd993783adb1b93e00dd7fc96be1',
}


def authored_host_math(out, application):
    from merlin.runtime.host_math_supplier import POLICY_PATH, ROOT
    from merlin.runtime.host_math_supplier.qualification import qualify_supplier
    from .deploy import safe_path

    handoff = application / 'handoff'
    phases = json.loads(safe_path(handoff / 'abi.json').read_text())['host_phases']
    objects = []
    for row in phases:
        for target in ('rv64', 'native'):
            name = row[target]
            if name != f"{row['entry']}.{target}.o" or Path(name).name != name:
                raise Refusal('invalid authored host phase member')
            objects.append(safe_path(handoff / name))
    try:
        functions, archives = qualify_supplier(objects, out / 'host-math', out / 'host-math.log',
                                               policy_sha256=_QUALIFIED_POLICY,
                                               archive_sha256=_QUALIFIED_ARCHIVES)
    except ValueError as error:
        raise Refusal(str(error)) from error
    if not functions:
        return None
    x86 = out / 'host-math/x86'
    library = x86 / 'libmerlin-host-math.so'
    binding = ROOT / '__init__.py'
    reference = dict(binding_path=str(binding), build_dir=str(x86))
    reference_hashes = {str(path): digest(path) for path in (
        binding, POLICY_PATH, x86 / 'build-receipt.json', library)}
    return dict(functions=functions, reference=reference, reference_hashes=reference_hashes,
                policy_sha256=_QUALIFIED_POLICY, archives=archives)


def _evaluate(out, destination, log, inputs=None):
    """Run the source evaluator on the deployment's capture and selected placement; refuse unless EXPECTED and nonzero."""
    capture = out / 'capture'
    application = out / 'compiled' / 'application'
    command = [sys.executable, '-m', 'atlas_mlir_native.reference_eval', str(capture),
               '--capture', '--receipt-sha256', digest(capture / 'capture_receipt.json'),
               '--selected-application', str(application),
               '--application-manifest-sha256', digest(application / 'manifest.json'),
               '--target-rules', str(out / 'target-rules.json'), '--out', str(destination)]
    if inputs is not None:
        command += ['--inputs', str(inputs)]
    with log.open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        receipt = destination / 'reference.json'
        record = json.loads(receipt.read_text()) if receipt.is_file() else {}
        raise Refusal('independent reference refused: ' + str(record.get('reason', 'evaluator failed'))
                      + '; see ' + str(log))
    record = json.loads((destination / 'reference.json').read_text())
    if (record.get('status') != 'EXPECTED' or record.get('ordinary_framework_kernels_called') is not False
            or record.get('compiler_arithmetic_or_emitted_program_inputs') is not False
            or not any(row.get('nonzero', 0) for row in record.get('outputs', {}).values())
            or digest(destination / 'expected.npz') != record.get('expected_sha256')):
        raise Refusal('independent reference identity or nonzero coverage missing')


def reference(context):
    """Execute the source evaluator using authenticated placement metadata only."""
    out = context['out']
    selected = dict(npu_model_revision='b97b2f5a97e432141c4ef8504bec396651d77a8f',
                    numerics='rtl', k_order='ascending-k32',
                    host_order={'default': 'lexicographic-f32', 'aten.mean.dim': 'torch-2.11-cpu-f32-sum-v1',
                                'aten.conv2d.default': 'lexicographic-f32', 'aten.conv2d.padding': 'lexicographic-f32'})
    regions = json.loads((out / 'compiled' / 'application' / 'compiled-regions.json').read_text())
    if any(region.get('description', {}).get('host_math_symbols') for region in regions):
        selected['host_math'] = _host_math(out)
    (out / 'target-rules.json').write_text(json.dumps(selected, indent=2) + '\n')
    _evaluate(out, out / 'reference', out / 'reference.log')
    context['reference'] = out / 'reference'


def evaluate_authored(source, rules, destination, log, binding, binding_sha256):
    from .deployment_gate import checker_environment

    interpreter = os.environ.get('ATLAS_MODEL_CHECKER_PYTHON', sys.executable)
    command = [interpreter, '-m', 'atlas_mlir_native.reference_eval', str(source), '--evaluate-export',
               '--target-rules', str(rules), '--out', str(destination),
               '--export-capture-binding', str(binding), '--receipt-sha256', binding_sha256]
    with log.open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                env=checker_environment(os.environ))
    if result.returncode:
        raise Refusal(f'independent source reference failed; see {log}')
