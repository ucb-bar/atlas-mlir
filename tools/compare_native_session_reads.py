"""Compare host transfer coalescing on two qualified compact BF16 publications."""

import argparse
import json
from pathlib import Path

from atlas_mlir.deploy import digest
from report_native_session_phases import report


def comparison(before, after, *, compare_writes=False, adjacent_reads=False):
    direction = "write" if compare_writes else "read"
    counter = f"{direction}_calls"
    records, identities = [], []
    for index, root in enumerate((before.resolve(), after.resolve())):
        phases = report(root)  # Authenticate source, preparation, both replay gates and phase totals.
        prepared = json.loads((root / "prepared.json").read_text())
        deployment = json.loads((root / "application/deployment.json").read_text())
        replay = json.loads((root / "replay/replay.json").read_text())
        policy = deployment["native_optimization_policy"]
        if policy.get("activation_dma") != "live-rows-and-results":
            raise ValueError("host transfer comparison requires compact results")
        if compare_writes:
            if policy.get("input_slots") != "packed-fp8" or policy.get("host_writes", "per-port") != ("per-port", "adjacent")[index]:
                raise ValueError("host write comparison requires packed FP8 with per-port then adjacent writes")
            policy = {k: v for k, v in policy.items() if k != "host_writes"}
            deployment["native_optimization_policy"] = policy
        if adjacent_reads:
            if policy.get("host_reads", "per-port") != ("per-port", "adjacent")[index]:
                raise ValueError("host read comparison requires per-port then adjacent reads")
            policy = {k: v for k, v in policy.items() if k != "host_reads"}
            deployment["native_optimization_policy"] = policy
        identity = dict(policy=policy, source=prepared["sources"], compiler_inputs=prepared["compiler_inputs"],
                        inputs=digest(root / "inputs.npz"), expected=digest(root / "expected.npz"),
                        parameters=deployment["parameters"]["sha256"], mutation=replay["mutation"],
                        checker=replay["implementation_sha256"], phases=phases["phases"],
                        deployment=deployment)
        cases = {}
        for name in ("original", "mutated"):
            case = replay["cases"][name]
            execution = case["execution"]
            transfers = execution["host_transfers"]
            log_hash = digest(root / f"replay/{name}/execution/launches.jsonl")
            # The launch log covers every image, device-memory hash, protected-memory
            # check and device counter. Host transfers are counted outside that interval.
            identity[name] = dict(log=log_hash, outputs=case["outputs"], runner=execution["runner"],
                                  uploads=execution["observed_imem_write_bytes"], totals=execution["totals"],
                                  transfers={k: v for k, v in transfers.items() if k != counter})
            cases[name] = dict(launches=execution["launches"], launch_log_sha256=log_hash,
                               **{f"host_{counter}": transfers[counter],
                                  f"host_{direction}_bytes": transfers[f"{direction}_bytes"]})
        records.append(dict(compiler_commit=prepared["atlas_commit"], tracked_diff_sha256=prepared["tracked_diff_sha256"],
                            qualified_session_sha256=digest(root / "session-replay.json"),
                            replay_sha256=digest(root / "replay/replay.json"), cases=cases))
        identities.append(identity)
    for key in identities[0]:
        if identities[0][key] != identities[1][key]:
            raise ValueError(f"host {direction} coalescing changed {key}")
    for name in ("original", "mutated"):
        if records[1]["cases"][name][f"host_{counter}"] >= records[0]["cases"][name][f"host_{counter}"]:
            raise ValueError(f"no host {direction} call reduction on {name}")
    return dict(schema=f"atlas.penguin-tinyllama-packed-host-{direction}s.v1", status="PASS",
                scope="Penguin development replay. Host callback counts exclude elapsed host time.",
                policy=identities[0]["policy"], penguin_commit=identities[0]["original"]["runner"]["simulator_commit"],
                **{f"separate_{direction}s": records[0], f"packed_{direction}s": records[1]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "out"):
        parser.add_argument(arg, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adjacent-reads", action="store_true",
                      help="verify coalesced reads of consecutive full BF16 output ports")
    mode.add_argument("--compare-writes", action="store_true",
                        help="verify the same launch logs and host bytes under adjacent input writes")
    args = parser.parse_args()
    data = comparison(args.before, args.after, compare_writes=args.compare_writes, adjacent_reads=args.adjacent_reads)
    with args.out.open("x") as output:
        output.write(json.dumps(data, indent=2) + "\n")
