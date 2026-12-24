"""Admit an authored FX export using the installed wheel."""
from __future__ import annotations

import importlib.metadata as metadata
import json
import os
from pathlib import Path
import tempfile

from atlas_mlir import toolchain
from atlas_mlir.deploy_authored import AuthoredStages
from atlas_mlir.provenance import unique_plugins


def main():
    assert not os.environ.get('ATLAS_OOT_BIN_DIR')
    assert 'site-packages' in str(toolchain.PACKAGE)
    assert 'site-packages' in str(toolchain.bin_dir())
    assert 'site-packages' in str(toolchain.data_root())
    with tempfile.TemporaryDirectory() as tmp:
        check_compilation(Path(tmp))
        check_pipeline()
        check_quantized(Path(tmp))


def check_pipeline():
    from merlin.oot.repository import hooks, manifest
    from runpy import run_path

    root = toolchain.data_root()
    policy = hooks.load(root, manifest.load(root))
    assert not policy.problems, policy.problems
    run_path(str(root / "tools/atlas_issue_rules_table.py"))["read_table"]()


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
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest
    from atlas_m2m_adapter import atlas_fp8_adapter

    unique_plugins()
    entry, = metadata.entry_points(group="m2m.quantization_adapters", name="atlas_fp8")
    assert entry.load() is atlas_fp8_adapter
    assert not metadata.entry_points(group="merlin.native_target_compilers", name="atlas")

    def build():
        return torch.nn.Sequential(torch.nn.Linear(32, 32)).bfloat16()

    torch.manual_seed(17)
    samples = [(torch.randn(32, 32, dtype=torch.bfloat16),) for _ in range(2)]
    export = root / "source"
    result = export_module(build, samples, samples, algo="atlas_v1_awq_tile_static", out_dir=export)
    assert result["ok"]
    make_bundle_manifest(export)
    source, bundle, _ = AuthoredStages(jtag=True).admit(export, root)
    source.verify_unchanged()
    binding = json.loads((root / "capture/source.json").read_text())
    assert binding["source_files"] == source.inventory
    assert binding["adapter"]["atlas"]["weight_conversion_performed"] is False
    model = (bundle / "programs/forward/model.mlir").read_text()
    assert "func.call" not in model
    assert "atlas.quantize_act" in model and "atlas.qlinear" in model


if __name__ == '__main__':
    main()
