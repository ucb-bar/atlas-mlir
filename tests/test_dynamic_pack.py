"""Run the emitted host pack against the independent TorchAO reference."""

import ctypes
import shutil
import subprocess

import pytest

from atlas_mlir_native.static_quantize import emit_pack


def test_live_head_exponents_and_e4m3_bits(tmp_path):
    torch = pytest.importorskip("torch")
    from atlas_mlir.torchao import activate

    activate()
    from reference import ref_numerics as reference
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("host C compiler is unavailable")
    # Include separate all-zero, subnormal, Inf/NaN, and high-amplitude heads.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(512, 8, 16)
    values = values.view(torch.bfloat16)
    expected, exponents = reference.quantize(values, (-2, -1))
    codes = torch.empty_like(expected)
    scales = torch.empty_like(exponents)
    source = tmp_path / "pack.c"
    library = tmp_path / "pack.so"
    source.write_text(emit_pack("pack", count=values.numel(), groups=512, fixed=None, dtype="bf16"))
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    callback = ctypes.CDLL(str(library)).pack
    pointers = ctypes.c_void_p
    callback.argtypes = [pointers, ctypes.POINTER(pointers), ctypes.POINTER(pointers)]
    callback.restype = ctypes.c_int
    assert callback(None, (pointers * 1)(values.data_ptr()), (pointers * 2)(codes.data_ptr(), scales.data_ptr())) == 0
    assert torch.equal(scales, exponents)
    assert torch.equal(codes, expected)
