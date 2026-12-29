"""Lower, verify and emit a complete virtual program for execution tests."""
import json
import subprocess

from atlas_mlir.toolchain import bin_dir
from atlas_test_fixtures.native_support import NATIVE_CHECKS, NATIVE_PIPELINES


def compile_fixture(source, *, pipeline='mandatory'):
    binaries = bin_dir()
    result = subprocess.run([str(binaries / 'atlas-opt'),*NATIVE_PIPELINES[pipeline],'-'],input=source,
                            capture_output=True,text=True,timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr)
    checked = subprocess.run([str(binaries / 'atlas-opt'),*NATIVE_CHECKS,'--verify-atlas-timing','-'],input=result.stdout,
                             capture_output=True,text=True,timeout=30)
    if checked.returncode:
        raise AssertionError(checked.stderr)
    emitted = subprocess.run([str(binaries / 'atlas-emit'),'--program-json','-'],input=result.stdout,
                             capture_output=True,text=True,timeout=30)
    if emitted.returncode:
        raise AssertionError(emitted.stderr)
    return result.stdout,json.loads(emitted.stdout)
