"""qualify.py records the native dot qualification the checker accepts, and refuses a routine that differs.

Each run uses the pinned npu_model (ATLAS_NPU_MODEL_ROOT) and the host `cc`, in a fresh interpreter, as the
install runs it. The tampered routine is a copy of this directory whose C rounds ties up instead of to even.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from atlas_mlir.deployment_gate import CHECKER
from atlas_mlir.provenance import PINS

MODEL = Path(os.environ['ATLAS_NPU_MODEL_ROOT'])
PIN = PINS['npu-model']
TIE_TO_EVEN = 'if (residue>half || (residue==half && (significand&1u))) ++significand;'


def qualify(exactness, out, cache):
    return subprocess.run([sys.executable, str(exactness / 'qualify.py'), '--model-root', str(MODEL),
                           '--model-pin', PIN, '--out', str(out), '--cache', str(cache)],
                          capture_output=True, text=True, timeout=1800)


@pytest.fixture(scope='module')
def recorded(tmp_path_factory):
    root = tmp_path_factory.mktemp('qualify')
    done = qualify(CHECKER, root / 'qualification', root / 'cache')
    assert done.returncode == 0, done.stderr[-4000:]
    return root


def test_the_recorded_qualification_is_accepted_by_the_checker(recorded):
    from npu_model.configs import numerics, rtl_math
    import qualified_native_dot as native
    path = recorded / 'qualification' / 'qualification.json'
    record = json.loads(path.read_text())
    assert record['status'] == 'PASS' and record['mismatches'] == 0 and record['original_model_pin'] == PIN
    assert record['qualification_script_sha256'] == sha256((CHECKER / 'qualify.py').read_bytes()).hexdigest()
    assert all(record['proxy_checks'].values()) and len(record['proxy_checks']) == 5
    # The arguments check_model.qualified_execution_options passes, with a cache the command did not build.
    proxy = native.load_qualified_math(numerics.NUMERICS['rtl'], rtl_math.product,
                                       {'numerics': numerics.__file__, 'rtl_math': rtl_math.__file__},
                                       path, recorded / 'checker-cache')
    assert proxy.qualification_sha256 == sha256(path.read_bytes()).hexdigest()


def test_a_tampered_routine_is_refused(recorded, tmp_path):
    exactness = tmp_path / 'exactness'
    shutil.copytree(CHECKER, exactness)
    source = exactness / 'qualified_native_dot.c'
    original = source.read_text()
    assert original.count(TIE_TO_EVEN) == 1
    source.write_text(original.replace(TIE_TO_EVEN, 'if (residue>=half) ++significand;'))
    done = qualify(exactness, tmp_path / 'qualification', tmp_path / 'cache')
    assert done.returncode != 0
    assert 'alternate execution differs from original Python: ' in done.stderr
    assert (tmp_path / 'qualification' / 'failure.npz').is_file()
    assert not (tmp_path / 'qualification' / 'qualification.json').exists()
    # The untampered record does not admit the tampered routine either.
    check = ('import sys; sys.path.insert(0, sys.argv[1]); import qualified_native_dot as native\n'
             'from npu_model.configs import numerics, rtl_math\n'
             'native.load_qualified_math(numerics.NUMERICS["rtl"], rtl_math.product, {"numerics": numerics.__file__,'
             ' "rtl_math": rtl_math.__file__}, sys.argv[2], sys.argv[3])\n')
    done = subprocess.run([sys.executable, '-c', check, str(exactness),
                           str(recorded / 'qualification' / 'qualification.json'), str(tmp_path / 'checker-cache')],
                          capture_output=True, text=True, timeout=600)
    assert done.returncode != 0 and 'does not match adapter, library' in done.stderr
