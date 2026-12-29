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
            return {"version": "0.80.0" if name == "xdsl" else name + " version"}

        with patch.object(provenance, "unique_plugins"), patch.object(provenance, "build_record", return_value={}), \
                patch.object(provenance, "dependency_record", side_effect=record):
            dependencies = provenance.environment_record()["dependencies"]
        self.assertEqual(dependencies["z3-solver"], {"version": "z3-solver version"})

    def test_install_pins_match_provenance(self):
        project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
        extras = project["optional-dependencies"]
        requirements = [*project["dependencies"], *extras["oot"]]
        urls = provenance.install_urls(requirements)
        self.assertEqual(set(urls), {"merlin", "m2m"})
        self.assertIn("xdsl==0.80.0", requirements)
        self.assertIn(provenance.PINS["merlin"], urls["merlin"])
        self.assertIn(provenance.PINS["m2m"], urls["m2m"])

    def test_install_pins_parse_wheel_requirements(self):
        merlin = "https://example.invalid/merlin/archive/" + "a" * 40 + ".zip"
        m2m = "git+https://example.invalid/model2MLIR.git@" + "b" * 40
        wheel = ["numpy", f"merlin@ {merlin}", f'm2m@ {m2m} ; extra == "oot"']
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
    versions = {"xdsl": "0.80.0", "torch": "2.10.0+cpu", "torchao": "0.17.0"}
    with patch.object(provenance, "unique_plugins"), patch.object(provenance, "build_record", return_value={}), \
         patch.object(provenance, "dependency_record",
                      side_effect=lambda name: {"version": versions.get(name, "pinned")}):
        assert provenance.environment_record(capture=True)["atlas-torchao"] == {"revision": provenance.OOT_EXPORTER}
        versions["xdsl"] = "0.68.0"
        with pytest.raises(toolchain.ToolchainError, match="pinned xDSL"):
            provenance.environment_record(capture=True)


def test_penguin_requires_a_matching_build_receipt(tmp_path):
    from atlas_mlir.exactness import penguin_model as penguin

    runner = tmp_path / penguin.RUNNER
    runner.parent.mkdir(parents=True)
    runner.write_bytes(b"original")
    with pytest.raises(ValueError, match="Missing recorded"):
        penguin.verify_runner(runner)
    runner.with_suffix(".build.json").write_text("{}")
    with patch.object(penguin, "_check_source"), pytest.raises(ValueError, match="differs from the recorded"):
        penguin.verify_runner(runner)


def test_provenance_refuses_another_merlin():
    with patch.object(provenance.metadata, "distribution") as distribution:
        distribution.return_value.read_text.return_value = '{"vcs_info": {"commit_id": "other"}}'
        with pytest.raises(toolchain.ToolchainError, match="merlin must be installed from commit"):
            provenance.dependency_record("merlin")
