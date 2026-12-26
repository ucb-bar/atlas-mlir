"""Adapters for authenticated deployment stages, without transport access."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .deploy import Refusal, digest


_QUALIFIED_POLICY = 'e44cf94a3f8683d98645db1c7990afedb8b05b4fee6c5d5950150bf0c5674b8f'
_QUALIFIED_VECTORS = '9206a4920fa34d8ef3c0f358abe5774e5d33e5af85560cdd6ea63ee63b798815'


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
                                               vectors_sha256=_QUALIFIED_VECTORS)
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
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
