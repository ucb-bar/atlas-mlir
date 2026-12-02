"""Capture an authenticated native Atlas export as a model2MLIR bundle."""

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import tomllib

from m2m.workload import Program, Workload

from atlas_mlir.export_intake import load_saved_program
from atlas_m2m_adapter import atlas_fp8_adapter
from .export_loader import ExportBundle, load_export
from .mixed import digest
from .model_import import decompositions
from .source_ops import Atlas


@dataclass(frozen=True)
class _SavedWorkload(Workload):
    programs: tuple[Program, ...] = ()

    def build(self, *, seed=None):
        return list(self.programs)


def capture_authored(source, output):
    """Publish the typed capture and its source binding together in a fresh directory."""
    from m2m.capture import capture

    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not isinstance(source, ExportBundle):
        source = load_export(source)
    saved, inputs = load_saved_program(source)
    saved, receipt = atlas_fp8_adapter(
        saved, inputs, contract_bytes=(source.export_dir / "manifest.json").read_bytes(),
        policy_bytes=(source.export_dir / "policy.json").read_bytes(), authored=True,
    )
    calls = receipt["atlas"]["calls"]
    native_sites = {call["node_id"] for call in calls}
    source_results = sorted({(value["node_id"], value["result_index"])
                             for call in calls for value in call["operands"]
                             if value["input_index"] is None and value["node_id"] not in native_sites})
    unused_meta = [name for name, value in saved.state_dict.items() if value.is_meta]
    arguments = {spec.target for spec in saved.graph_signature.input_specs}
    if arguments.intersection(unused_meta):
        raise ValueError("authored capture cannot discard an input bound to meta state")
    for name in unused_meta:
        del saved.state_dict[name]
    saved.validate()
    config = ('schema = "m2m.workload"\nname = "atlas_authored"\n'
              'entry = "saved:forward"\n[environment]\ncpu_capability = "default"\n')
    with tempfile.TemporaryDirectory(prefix=".atlas-capture-", dir=output.parent) as temp:
        work = Path(temp)
        (work / "workload.toml").write_text(config)
        workload = _SavedWorkload("atlas_authored", work, "saved:forward", 0, {},
                                  config=tomllib.loads(config),
                                  programs=(Program("forward", saved, inputs, source_results=tuple(source_results)),))
        stage = work / "published"
        stage.mkdir()
        bundle = capture(workload, format="as_authored", out=stage / "bundle",
                         decompositions=decompositions(), dialects=(Atlas,))
        source.verify_unchanged()
        binding = {"schema": "atlas.authored_capture.v1",
                   "bundle_sha256": digest(bundle / "bundle.json"),
                   "source_files": source.inventory, "adapter": receipt}
        (stage / "source.json").write_text(json.dumps(binding, sort_keys=True, indent=2) + "\n")
        stage.rename(output)
    return output / "bundle"
