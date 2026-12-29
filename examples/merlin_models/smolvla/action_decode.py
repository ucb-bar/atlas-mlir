"""Export the host action readout and check its model2MLIR lowering against the original policy."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from m2m import convert
from run_smolvla import digest, tensor_digest, write


class ActionReadout(torch.nn.Module):
    """SmolVLAPolicy unpadding followed by LeRobot's inverse MEAN_STD operation."""
    def __init__(self, action_stats):
        super().__init__()
        self.register_buffer("mean", torch.tensor(action_stats["mean"], dtype=torch.float32))
        self.register_buffer("std", torch.tensor(action_stats["std"], dtype=torch.float32))
        if self.mean.ndim != 1 or self.mean.shape != self.std.shape or not (self.std > 0).all():
            raise ValueError("expected one positive standard deviation per action coordinate")

    def forward(self, flow):
        normalized = flow[:, :, :self.mean.shape[0]]
        return normalized, normalized * self.std + self.mean


def capture(stats_path, input_provenance, eager_dir, out):
    stats_bytes = digest(stats_path)
    provenance = json.loads(input_provenance.read_text())
    recorded = {row["path"]: row["sha256"] for row in provenance["provenance"]["dataset"]["source_files"]}
    if recorded["meta/stats.json"] != stats_bytes:
        raise ValueError("action statistics differ from the observation provenance")
    receipt = json.loads((eager_dir / "result.json").read_text())
    payload = eager_dir / "actions.safetensors"
    if digest(payload) != receipt["artifact_sha256"]:
        raise ValueError("eager policy action artifact differs from its receipt")
    values = load_file(str(payload))
    readout = ActionReadout(json.loads(stats_path.read_text())["action"]).eval()
    args = (values["flow"],)
    program = torch.export.export(readout, args)
    out.mkdir(parents=True, exist_ok=False)
    torch.export.save(program, out / "model.pt2")
    result = convert(program, args)
    if result.opaque_calls:
        raise ValueError(f"opaque host action decode calls {result.opaque_calls}")
    result.module.verify()
    (out / "model.mlir").write_text(result.mlir_text)
    normalized, unnormalized = torch.export.load(out / "model.pt2").module()(*args)
    if not torch.equal(normalized, values["policy_actions"]) or not torch.equal(unnormalized, values["dataset_actions"]):
        raise ValueError("captured readout differs from original LeRobot outputs")
    write(out / "receipt.json", {"shape": list(unnormalized.shape), "source_stats_sha256": stats_bytes,
                                 "flow_sha256": tensor_digest(args[0]), "eager_sha256": digest(payload),
                                 "output_sha256": tensor_digest(unnormalized), "pt2_sha256": digest(out / "model.pt2"),
                                 "mlir_sha256": digest(out / "model.mlir"), "opaque_calls": []})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("stats", "input-provenance", "eager", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    opts = parser.parse_args()
    capture(opts.stats, opts.input_provenance, opts.eager, opts.out)
