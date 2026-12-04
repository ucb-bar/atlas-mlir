"""Compare host read coalescing on two qualified compact BF16 publications."""

import argparse
import json
from pathlib import Path

from atlas_mlir.deploy import digest
from report_native_session_phases import report


def comparison(before, after):
    records, identities = [], []
    for root in (before.resolve(), after.resolve()):
        phases = report(root)  # Authenticate source, preparation, both replay gates and phase totals.
        prepared = json.loads((root / "prepared.json").read_text())
        deployment = json.loads((root / "application/deployment.json").read_text())
        replay = json.loads((root / "replay/replay.json").read_text())
        policy = deployment["native_optimization_policy"]
        if policy.get("activation_dma") != "live-rows-and-results":
            raise ValueError("host read comparison requires compact results")
        identity = dict(policy=policy, source=prepared["sources"], compiler_inputs=prepared["compiler_inputs"],
                        inputs=digest(root / "inputs.npz"), expected=digest(root / "expected.npz"),
                        parameters=deployment["parameters"]["sha256"], mutation=replay["mutation"],
                        checker=replay["implementation_sha256"], phases=phases["phases"],
                        deployment=digest(root / "application/deployment.json"))
        cases = {}
        for name in ("original", "mutated"):
            case = replay["cases"][name]
            execution = case["execution"]
            transfers = execution["host_transfers"]
            log_hash = digest(root / f"replay/{name}/execution/launches.jsonl")
            # The launch log covers every image, device-memory hash, protected-memory
            # check and device counter. Host read calls are counted outside that interval.
            identity[name] = dict(log=log_hash, outputs=case["outputs"], runner=execution["runner"],
                                  uploads=execution["observed_imem_write_bytes"], totals=execution["totals"],
                                  transfers={k: v for k, v in transfers.items() if k != "read_calls"})
            cases[name] = dict(launches=execution["launches"], launch_log_sha256=log_hash,
                               host_read_calls=transfers["read_calls"], host_read_bytes=transfers["read_bytes"])
        records.append(dict(compiler_commit=prepared["atlas_commit"], tracked_diff_sha256=prepared["tracked_diff_sha256"],
                            qualified_session_sha256=digest(root / "session-replay.json"),
                            replay_sha256=digest(root / "replay/replay.json"), cases=cases))
        identities.append(identity)
    for key in identities[0]:
        if identities[0][key] != identities[1][key]:
            raise ValueError(f"host read coalescing changed {key}")
    for name in ("original", "mutated"):
        if records[1]["cases"][name]["host_read_calls"] >= records[0]["cases"][name]["host_read_calls"]:
            raise ValueError(f"no host read call reduction on {name}")
    return dict(schema="atlas.penguin-tinyllama-packed-host-reads.v1", status="PASS",
                scope="Penguin development replay. Host callback counts exclude elapsed host time.",
                policy=identities[0]["policy"], penguin_commit=identities[0]["original"]["runner"]["simulator_commit"],
                separate_reads=records[0], packed_reads=records[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    data = comparison(args.before, args.after)
    with args.out.open("x") as output:
        output.write(json.dumps(data, indent=2) + "\n")
