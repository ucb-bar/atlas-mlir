"""Capture an authenticated export using the installed wheel."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

from atlas_mlir import toolchain
from atlas_mlir.driver import capture


def main():
    assert not os.environ.get('ATLAS_OOT_BIN_DIR')
    assert not os.environ.get('PYTHONPATH')
    assert 'site-packages' in str(toolchain.bin_dir())
    assert 'site-packages' in str(toolchain.data_root())
    with tempfile.TemporaryDirectory() as tmp:
        check_compilation(Path(tmp))
        check_quantized(Path(tmp))


def check_compilation(root):
    machine = root / 'machine.mlir'
    fixture = toolchain.data_root() / 'test/examples/virtual_fp8_two_layer_mlp.mlir'
    toolchain.run([toolchain.bin_dir() / 'atlas-opt', fixture,
                   '--atlas-compile', '-o', machine], 'installed compiler')
    emitted = toolchain.run([toolchain.bin_dir() / 'atlas-emit', machine], 'installed emitter')
    words = emitted.splitlines()
    assert words and all(len(word) == 8 for word in words)
    assert all(0 <= int(word, 16) <= 0xffffffff for word in words)
    assert any(int(word, 16) for word in words)


def check_quantized(root):
    from atlas_mlir.torchao import activate
    activate()
    import torch
    import algos
    import quant_export
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        def forward(self, value):
            return self.proj(value)
    model = Fixture().eval()
    algo = algos.make('granularity:w=channel,a=token,rule=nc')
    options = {'crosscheck': 'off', 'mxu': 'ipt', 'mxu_impl': 'torch'}
    report = algos.quantize(model, 'ref_conv', [], options, algo=algo)
    export = root / 'export'
    quant_export.export(model, export, mode='ref_conv', report=report, algo=algo,
                        algo_spec='granularity:w=channel,a=token,rule=nc', options=options, skip=[])
    # Only this test's own in-memory model is pickled. The loader returns a live
    # module, not an ExportedProgram. No conversion is allowed during capture.
    model._atlas_export_dir = export
    model.proj.weight = torch.nn.Parameter(
        torch.empty((32, 32), dtype=torch.bfloat16, device="meta"), requires_grad=False)
    torch.save(model.proj, root / 'fixture.pt')
    loader = root / 'quantized.py'
    loader.write_text('import torch\nfrom atlas_mlir_native.capture import normalize_capture, prepare_model\nfrom pathlib import Path\nfrom unittest.mock import patch\n'
        'class Model(torch.nn.Module):\n'
        '    def __init__(self, proj):\n'
        '        super().__init__(); self.proj = proj\n'
        '    def forward(self, value): return self.proj(value)\n'
        'def get_model_and_inputs():\n'
        '    for name in ("load_quantized.apply_export", "algos.base.weight_cast", "quant_modes.quantize"):\n'
        '        patch(name, side_effect=AssertionError("weight conversion during capture")).start()\n'
        '    model = Model(torch.load(Path(__file__).with_name("fixture.pt"), weights_only=False)).eval()\n'
        '    model._atlas_export_dir = Path(__file__).with_name("export")\n'
        '    return prepare_model(model, (torch.ones(32,32,dtype=torch.bfloat16),),\n'
        '        model._atlas_export_dir / "manifest.json", model._atlas_export_dir / "policy.json",\n'
        f'        expected_contract_sha256={hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()!r},\n'
        f'        expected_policy_sha256={hashlib.sha256((export / "policy.json").read_bytes()).hexdigest()!r})\n')
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in export.iterdir() if p.is_file()}
    out = capture(loader, out=root / 'capture', dtype='bf16', contract=export / 'manifest.json',
                  quant_policy=export / 'policy.json', expected_contract_sha256=hashes['manifest.json'],
                  expected_policy_sha256=hashes['policy.json'])
    assert (out / 'capture_receipt.json').is_file()
    assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in export.iterdir() if p.is_file()}


if __name__ == '__main__':
    main()
