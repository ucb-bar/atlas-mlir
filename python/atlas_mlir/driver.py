"""Run authenticated model capture through Merlin."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import toolchain


def _activity(paths):
    """A value that changes whenever a file or directory under paths is created, removed, or modified."""
    count = newest = 0
    pending = [str(p) for p in paths]
    while pending:
        path = pending.pop()
        try:
            stat = os.stat(path, follow_symlinks=False)
        except FileNotFoundError:
            continue
        count, newest = count + 1, max(newest, stat.st_mtime_ns)
        if os.path.isdir(path) and not os.path.islink(path):
            with os.scandir(path) as entries:
                pending.extend(entry.path for entry in entries)
    return count, newest


def _run(command, *, log: Path, timeout: float, env=None, watch=()):
    """Abort the process tree after timeout seconds in which neither its log nor a watched path changed.

    A step that keeps writing its outputs is making progress, however long it runs; never retry a different
    numerical path.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        process = subprocess.Popen(list(map(str, command)), stdout=stream,
                                   stderr=subprocess.STDOUT, env=env, start_new_session=True)
        last, quiet_since = None, time.monotonic()
        try:
            while True:
                try:
                    status = process.wait(timeout=min(30.0, timeout / 4))
                    break
                except subprocess.TimeoutExpired as error:
                    seen, now = _activity([log, *watch]), time.monotonic()
                    if seen != last:
                        last, quiet_since = seen, now
                    elif now - quiet_since >= timeout:
                        raise error
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if isinstance(error, KeyboardInterrupt):
                raise
            raise toolchain.ToolFailure(f"{log.stem} made no progress for {timeout:g} s; build aborted. See {log}") from error
    if status:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-12:])
        raise toolchain.ToolFailure(f"{log.stem} failed ({status}); see {log}\n{tail}")


def _authenticated(path, expected, label):
    if path is None or expected is None:
        raise ValueError(f"{label} requires a file and its independently selected expected SHA-256")
    path = Path(path).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{label} SHA-256 differs from the selected export")
    return path


def _require_user_name(env):
    """PyTorch export calls getpass.getuser(), which needs a name in the environment or a passwd entry."""
    if any((os.environ if env is None else env).get(name) for name in ("LOGNAME", "USER", "LNAME", "USERNAME")):
        return
    import pwd
    try:
        pwd.getpwuid(os.getuid())
    except KeyError:
        raise ValueError(f"user id {os.getuid()} has no passwd entry and USER is unset, so PyTorch capture cannot "
                         "name the user; add a passwd entry for this user (for example with useradd) or set USER") from None


def capture(source: Path, *, out: Path, dtype: str = "bf16", contract=None,
            quant_policy=None, expected_contract_sha256=None, expected_policy_sha256=None,
            capture_python=None, timeout=1800, env=None):
    _require_user_name(env)
    source = Path(source).resolve(strict=True)
    if source.suffix != ".py":
        raise ValueError("Merlin intake requires a live .py loader exposing get_model_and_inputs(); saved .pt2 intake is not qualified")
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"capture output must be fresh: {out}")
    quantized = any(x is not None for x in (contract, quant_policy,
                    expected_contract_sha256, expected_policy_sha256))
    args = []
    if quantized:
        contract = _authenticated(contract, expected_contract_sha256, "contract")
        quant_policy = _authenticated(quant_policy, expected_policy_sha256, "quantization policy")
        args = ["--already-quantized", "--quant-adapter", "atlas_fp8", "--contract", contract,
                "--policy", quant_policy, "--expected-contract-sha256", expected_contract_sha256,
                "--expected-policy-sha256", expected_policy_sha256]
    _run([capture_python or sys.executable, "-m", "atlas_mlir._capture_worker",
          "--loader", source, "--dtype", dtype, "--out", out, "--materialize-bundle", *args],
         log=out.parent / (out.name + ".log"), timeout=timeout, env=env, watch=(out,))
    return out
