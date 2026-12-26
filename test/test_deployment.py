"""Check dependency provenance and tool discovery."""
import os
from pathlib import Path
import tomllib
import unittest
from unittest.mock import patch

import pytest

from atlas_mlir import provenance, toolchain


class DeploymentTest(unittest.TestCase):
    def test_build_environment_records_the_placement_solver(self):
        def record(name):
            return {"version": "0.68.0" if name == "xdsl" else name + " version"}

        with patch.object(provenance, "unique_plugins"), patch.object(provenance, "build_record", return_value={}), \
                patch.object(provenance, "dependency_record", side_effect=record):
            dependencies = provenance.environment_record()["dependencies"]
        self.assertEqual(dependencies["z3-solver"], {"version": "z3-solver version"})

    def test_install_pins_match_provenance(self):
        project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
        extras = project["optional-dependencies"]
        requirements = [*project["dependencies"], *extras["capture"]]
        urls = provenance.install_urls(requirements)
        self.assertEqual(set(urls), {"merlin", "m2m"})
        self.assertIn("xdsl==0.68.0", requirements)
        self.assertIn(provenance.PINS["merlin"], urls["merlin"])
        self.assertEqual(provenance.PINS["merlin"], "99066dad4d1a70d3df28721e37f6b897a848bbd9")
        self.assertTrue(urls["m2m"].endswith(provenance.PINS["m2m"]))

    def test_install_pins_parse_wheel_requirements(self):
        merlin = "https://example.invalid/merlin/archive/" + "a" * 40 + ".zip"
        m2m = "git+https://example.invalid/model2MLIR.git@" + "b" * 40
        wheel = ["numpy", f"merlin[semantic-search]@ {merlin}", f'm2m@ {m2m} ; extra == "capture"']
        self.assertEqual(provenance.install_urls(wheel), {"merlin": merlin, "m2m": m2m})
        for broken in (wheel[:2], [*wheel, wheel[1]], ["merlin @ https://example.invalid/merlin.zip", wheel[2]]):
            with self.assertRaises(toolchain.ToolchainError):
                provenance.install_urls(broken)


def test_explicit_target_never_borrows_other_installation(tmp_path):
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(toolchain.ToolchainError, match="not found"):
            toolchain.bin_dir(tmp_path)


def test_wheel_share_resolves_sibling_binaries(tmp_path):
    package = tmp_path / "atlas_mlir"
    (package / "bin").mkdir(parents=True)
    (package / "share").mkdir()
    for name in ("atlas-opt", "atlas-emit"):
        (package / "bin" / name).touch()
    with patch.dict(os.environ, {}, clear=True), patch.object(toolchain, "PACKAGE", package):
        assert toolchain.bin_dir(package / "share") == package / "bin"


def test_build_record_detects_changed_packaged_runtime(tmp_path):
    import hashlib
    import json
    from atlas_mlir.provenance import build_record
    runtime = tmp_path / 'share/runtime/atlas_host.h'
    runtime.parent.mkdir(parents=True)
    runtime.write_text('original')
    (tmp_path / 'build-record.json').write_text(json.dumps({'files': {
        'share/runtime/atlas_host.h': hashlib.sha256(runtime.read_bytes()).hexdigest()}}))
    with patch.object(toolchain, 'PACKAGE', tmp_path):
        assert build_record()['files']
        runtime.write_text('altered')
        with pytest.raises(toolchain.ToolchainError, match='hash mismatch'):
            build_record()


def test_retired_per_call_reference_api_is_absent():
    import importlib.util
    import inspect
    from atlas_mlir import deployment_stages
    from atlas_mlir.chiprunner import composed, step_inputs
    assert importlib.util.find_spec('atlas_mlir.deployment_view') is None
    assert not hasattr(deployment_stages, 'new_inputs')
    assert 'inputs' not in inspect.signature(deployment_stages.evaluate_authored).parameters
    assert 'inputs' not in inspect.signature(composed.execute).parameters
    assert 'inputs' not in inspect.signature(composed.Session.call).parameters
    assert not hasattr(step_inputs, 'load_inputs')

def test_capture_provenance_records_the_selected_exporter_pin():
    for xdsl, torch, pin in (
        (provenance.CAPTURE_XDSL, "2.11.0+cpu", provenance.PINS["atlas-torchao"]),
        (provenance.OOT_XDSL, "2.11.0+cpu", provenance.OOT_EXPORTER),
    ):
        versions = {"xdsl": xdsl, "torch": torch}
        with patch.object(provenance.metadata, "version", side_effect=versions.__getitem__), \
             patch.object(provenance, "unique_plugins"), patch.object(provenance, "build_record", return_value={}), \
             patch.object(provenance, "dependency_record",
                          side_effect=lambda name: {"version": versions.get(name, "pinned")}):
            assert provenance.environment_record(capture=True)["atlas-torchao"] == {"revision": pin}
