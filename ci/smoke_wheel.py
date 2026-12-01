"""Exercise the installed compiler and an authenticated export."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from atlas_mlir import toolchain
from atlas_mlir.driver import capture


def run(*args):
    result = subprocess.run(list(map(str, args)), text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args}: {result.stdout}\n{result.stderr}")


def program_images(directory):
    images = []
    for root, dirs, files in os.walk(directory, followlinks=False):
        dirs[:] = [d for d in dirs if not any(word in d.lower() for word in
                    ('hammer', 'vlsi', 'tstech16c', 'tstech16i')) and not (Path(root) / d).is_symlink()]
        if 'program.bin' in files:
            images.append(Path(root) / 'program.bin')
    return images


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', action='store_true', help='qualify the retained CLI in the capture environment')
    args = parser.parse_args(argv)
    assert not os.environ.get('ATLAS_OOT_BIN_DIR')
    assert not os.environ.get('PYTHONPATH')
    assert 'site-packages' in str(toolchain.bin_dir())
    assert 'site-packages' in str(toolchain.data_root())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check_compilation(root)
        if args.legacy:
            run('atlascc', 'doctor', '--capture')
        check_quantized(root, legacy=args.legacy)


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


def check_quantized(root, *, legacy=False):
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
    torch.manual_seed(0)
    model = Fixture().eval()
    algo = algos.make('granularity:w=channel,a=token,rule=nc')
    options = {'crosscheck': 'off', 'mxu': 'ipt', 'mxu_impl': 'torch'}
    report = algos.quantize(model, 'ref_conv', [], options, algo=algo)
    export = root / 'export'
    quant_export.export(model, export, mode='ref_conv', report=report, algo=algo,
                        algo_spec='granularity:w=channel,a=token,rule=nc', options=options, skip=[])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in export.iterdir() if p.is_file()}
    if legacy:
        check_legacy_build(root, model, export, hashes)
        assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in export.iterdir() if p.is_file()}
        return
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
    out = capture(loader, out=root / 'capture', dtype='bf16', contract=export / 'manifest.json',
                  quant_policy=export / 'policy.json', expected_contract_sha256=hashes['manifest.json'],
                  expected_policy_sha256=hashes['policy.json'])
    assert (out / 'capture_receipt.json').is_file()
    assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in export.iterdir() if p.is_file()}


def check_legacy_build(root, model, export, hashes):
    import torch
    from exporter.fx_export import capture_fx

    sample = torch.ones(32, 32, dtype=torch.bfloat16)
    report = capture_fx(model, [(sample,), (-sample,)], root / 'fx',
                        policy=json.loads((export / 'policy.json').read_text()), native_fp8='uint8',
                        provenance={'export_manifest_sha256': hashes['manifest.json']})
    verified = report['status'] == 'passed'
    assert verified
    (root / 'verify_bundle.json').write_text(json.dumps(
        dict(ok=verified, failed=[], checks={'fx_replay': {'ok': verified}})))
    loader = root / 'quantized.py'
    loader.write_text('import os\nfrom pathlib import Path\n'
                      'from atlas_mlir.export_intake import get_model_and_inputs\n'
                      'from atlas_mlir_native.capture import normalize_capture\n'
                      'os.environ["ATLAS_DEPLOY_EXPORT"] = str(Path(__file__).parent)\n')
    out = root / 'quantized-build'
    run('atlascc', 'build', loader, '--dtype', 'bf16', '--contract', export / 'manifest.json',
        '--quant-policy', export / 'policy.json', '--expected-contract-sha256', hashes['manifest.json'],
        '--expected-policy-sha256', hashes['policy.json'],
        '--application-memory-bytes', '1048576', '--application-deployment', 'onchip', '-o', out)
    report = json.loads((out / 'report.json').read_text())
    assert report['status'] == 'verified'
    assert report['route'] == 'merlin-model2mlir-application'
    manifest = json.loads((out / 'application/manifest.json').read_text())
    assert (out / 'application/c-package' / manifest['application_interface']['source']).is_file()
    assert not (out / 'compile-inputs/inputs.npz').exists()
    assert program_images(out / 'application')


if __name__ == '__main__':
    main()
