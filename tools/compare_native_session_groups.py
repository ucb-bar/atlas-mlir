"""Compare authenticated four- and eight-output full TinyLlama replays on Penguin."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from atlas_mlir.deploy import digest
from report_native_session_phases import report


def comparison(before, after):
    records = []
    identities = []
    evidence = {}
    for limit, root in [(4, before), (8, after)]:
        root = root.resolve()
        phases = report(root)
        evidence.update(phases["evidence"])
        paths = [root / name for name in ("prepared.json", "application/deployment.json", "replay/replay.json")]
        prepared, deployment, replay = [json.loads(path.read_text()) for path in paths]
        evidence.update({str(path): digest(path) for path in paths})
        policy = deployment["native_optimization_policy"]
        if policy != dict(grouping="bounded", max_output_groups=limit, instruction_residency="auto"):
            raise ValueError(f"unexpected policy for {root}")
        calls = [row for row in deployment["calls"] if row["placement"] == "accelerator"]
        groups = Counter(row["tile_grouping"]["groups"] for row in calls)
        if max(groups) != limit:
            raise ValueError(f"no selected {limit}-output call")
        identity = dict(
            sources=prepared["sources"], compiler=prepared["compiler_inputs"],
            inputs=digest(root / "inputs.npz"), expected=digest(root / "expected.npz"),
            parameters=deployment["parameters"]["sha256"], mutation=replay["mutation"],
            contractions=[c["source_contraction"] for c in calls],
            checker=replay["implementation_sha256"],
        )
        cases = {}
        for name in ("original", "mutated"):
            result = replay["cases"][name]
            execution = result["execution"]
            identity[name] = [result["outputs"], execution["runner"]]
            cases[name] = dict(
                exact_outputs=sum(o["exact"] for o in result["outputs"]),
                outputs_checked=len(result["outputs"]), launches=execution["launches"],
                **execution["totals"], host_transfers=execution["host_transfers"],
                instruction_upload_bytes=execution["observed_imem_write_bytes"],
            )
            log = root / f"replay/{name}/execution/launches.jsonl"
            evidence[str(log)] = digest(log)
        records.append(dict(policy=policy, selected_calls_by_width=dict(groups), cases=cases,
                            phases=phases["phases"]))
        identities.append(identity)
    for key in identities[0]:
        if identities[0][key] != identities[1][key]:
            raise ValueError(f"four- and eight-output replays differ in {key}")
    evidence[str(Path(__file__).resolve())] = digest(Path(__file__))
    return dict(schema="atlas.penguin-tinyllama-output-groups.v1", status="PASS",
                scope="Penguin development replay. Device intervals exclude host execution, uploads and launch gaps.",
                four=records[0], eight=records[1], evidence=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = comparison(args.before, args.after)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
