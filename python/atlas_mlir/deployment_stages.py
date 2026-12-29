"""Adapters for authenticated deployment stages, without transport access."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .deploy import Refusal


def evaluate_authored(source, rules, destination, log, binding, binding_sha256):
    interpreter = os.environ.get('ATLAS_MODEL_CHECKER_PYTHON', sys.executable)
    command = [interpreter, '-m', 'atlas_mlir_native.reference_eval', str(source), '--evaluate-export',
               '--target-rules', str(rules), '--out', str(destination),
               '--export-capture-binding', str(binding), '--receipt-sha256', binding_sha256]
    with log.open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise Refusal(f'independent source reference failed; see {log}')
