"""Qualify private BF16 continuation chains against the forward-reset preset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from atlas_mlir.deploy import digest
from report_native_session_phases import report


def read(path):
    return json.loads(path.read_text())


def forwarding(root, app):
    geometry = read(root / "oot/tile-0/compiled/abi.json")["geometry"]
    tile_bytes = geometry["register_bytes"] * geometry["result_registers"]
    edge_count = byte_count = 0
    schedules = []
    for call in app["calls"]:
        if "tile_grouping" not in call:
            schedules.append(call)
            continue
        plan = dict(call["tile_grouping"])
        segments = plan["segments"]
        reset = plan.pop("forward_first_seed", False)
        edges = plan.pop("forwarded_seed_edges", [0] if reset else [])
        expected = [0] if reset else []
        if (reset and app["native_optimization_policy"]["continuation_io"] == "forward-chain"
                and len({s["panels"] for s in segments[1:]}) == 1):
            expected = list(range(len(segments) - 1))
        if edges != expected:
            raise ValueError("published chain differs from the reduction schedule")
        chains, remainder = divmod(call["launches_per_invocation"], len(segments))
        if remainder:
            raise ValueError("incomplete reduction chain")
        edge_count += chains * len(edges)
        byte_count += chains * len(edges) * plan["groups"] * tile_bytes
        schedules.append(dict(call, tile_grouping=plan, forward_reset=reset))
    return schedules, edge_count, byte_count


def comparison(before, after):
    records, identities = [], []
    for policy, root in (("forward-reset", before), ("forward-chain", after)):
        root = root.resolve()
        phases = report(root)
        prepared = read(root / "prepared.json")
        app = read(root / "application/deployment.json")
        replay = read(root / "replay/replay.json")
        settings = dict(app["native_optimization_policy"])
        if settings.pop("continuation_io") != policy:
            raise ValueError(f"expected {policy} publication")
        schedules, edges, saved = forwarding(root, app)
        identity = [settings, prepared["sources"], prepared["checkpoint"], digest(root / "inputs.npz"),
                    digest(root / "expected.npz"), app["parameters"]["sha256"], schedules,
                    replay["mutation"], replay["implementation_sha256"]]
        cases = {}
        for name in ("original", "mutated"):
            case = replay["cases"][name]
            ex = case["execution"]
            rows = case["outputs"]
            if (not case["immutable_buffers_unchanged"] or ex["errors"]
                    or [r["index"] for r in rows] != list(range(90))
                    or any(r["exact"] != (name == "original") for r in rows)):
                raise ValueError(f"incomplete or incorrect {name} replay")
            identity.extend([rows, ex["runner"], ex["launches"], ex["totals"]["dram_read_bytes"],
                             ex["totals"]["dram_write_bytes"], ex["utilization"]["mxu"]["mxu1"]["issued_macs"]])
            cases[name] = dict(outputs=len(rows), exact_against_original=sum(r["exact"] for r in rows),
                               output_hash_list_sha256=sha256("".join(r["sha256"] for r in rows).encode()).hexdigest(),
                               launches=ex["launches"], **ex["totals"], host_transfers=ex["host_transfers"],
                               instruction_upload_bytes=ex["observed_imem_write_bytes"],
                               trace_sha256=digest(root / f"replay/{name}/execution/launches.jsonl"))
        identities.append(identity)
        records.append(dict(policy=policy, atlas_revision=prepared["atlas_commit"], forwarded_edges=edges,
                            forwarded_bytes_per_direction=saved, window_bytes=app["window_required_bytes"],
                            images=len(app["provider"]["images"]), cases=cases,
                            imem_runtime=app["provider"]["imem_residency"]["runtime"],
                            image_loads=app["provider"]["imem_residency"]["image_loads"],
                            imem_shadow_bytes=app["provider"]["imem_residency"]["host_shadow_bytes"],
                            phase_cycles={k: v["interval"]["cycles"] for k, v in phases["phases"].items()},
                            penguin_revision=ex["runner"]["simulator_commit"], runner_sha256=ex["runner"]["binary_sha256"],
                            checkpoint_sha256=prepared["checkpoint"]["checkpoint_sha256"],
                            preparation_sha256=digest(root / "prepared.json"), replay_sha256=digest(root / "replay/replay.json")))
    if identities[0] != identities[1]:
        raise ValueError("model, schedule, runner, outputs or device work differs")
    base, chain = records
    edges = chain["forwarded_edges"] - base["forwarded_edges"]
    saved = chain["forwarded_bytes_per_direction"] - base["forwarded_bytes_per_direction"]
    if edges <= 0 or saved <= 0:
        raise ValueError("no additional eligible continuation")
    for name in chain["cases"]:
        x, y = [entry["cases"][name]["host_transfers"] for entry in records]
        for direction in ("read", "write"):
            if x[f"{direction}_bytes"] - y[f"{direction}_bytes"] != saved:
                raise ValueError(f"observed {direction} bytes differ from the private partials")
            if x[f"{direction}_calls"] - y[f"{direction}_calls"] != edges:
                raise ValueError(f"observed {direction} calls differ from the adjacent full-tile transfers")
    return dict(schema="atlas.tl100-forward-chain.v1", status="PASS",
                scope="Full TinyLlama prefill and one decode. Penguin device intervals and observed host I/O callbacks.",
                additional_private_edges=edges, saved_host_bytes_per_direction=saved, publications=records)


def compare_imem_control(before, after):
    """Check every device-memory snapshot when only resident IMEM placement changed."""
    result = {}
    for name in ("original", "mutated"):
        paths = [root / f"replay/{name}/execution/launches.jsonl" for root in (before, after)]
        counts = []
        for root in (before, after):
            ex = read(root / f"replay/{name}/result.json")["execution"]
            counts.append(ex)
        if (counts[0]["totals"] != counts[1]["totals"] or counts[0]["host_transfers"] != counts[1]["host_transfers"]
                or counts[0]["runner"] != counts[1]["runner"] or counts[0]["errors"] or counts[1]["errors"]
                or counts[0]["observed_imem_write_bytes"] <= counts[1]["observed_imem_write_bytes"]):
            raise ValueError("resident loader failed to reduce uploads at equivalent work")
        keys = ("index", "image_sha256", "input_sha256", "output_sha256")
        launches = 0
        with paths[0].open() as left, paths[1].open() as right:
            for launches, pair in enumerate(zip(left, right, strict=True), 1):
                x, y = map(json.loads, pair)
                if (x["index"] != launches or not x["protected_memory_unchanged"] or not y["protected_memory_unchanged"]
                        or any(x[k] != y[k] for k in keys)):
                    raise ValueError(f"different {name} device memory or program at launch {launches}")
        if any(row["launches"] != launches for row in counts):
            raise ValueError("incomplete launch memory trace")
        result[name] = dict(identical_device_memory_transitions=launches, control_trace_sha256=digest(paths[0]),
                            control_image_loads=counts[0]["host_counters"]["image_loads"],
                            control_instruction_upload_bytes=counts[0]["observed_imem_write_bytes"])
    return result


def identical_rebuild(qualified, rebuilt):
    """Bind another compiler revision to every byte of a qualified publication."""
    manifests = []
    source = read(qualified / "prepared.json")
    candidate = read(rebuilt / "prepared.json")
    if any(source[k] != candidate[k] for k in ("sources", "checkpoint", "grouping")):
        raise ValueError("checkpoint input or grouping changed")
    for path in ("inputs.npz", "expected.npz"):
        if digest(qualified / path) != digest(rebuilt / path):
            raise ValueError(f"rebuilt session archive differs: {path}")
    for root in (qualified, rebuilt):
        manifest = read(root / "application/manifest.json")
        for path, expected in manifest["stage_artifacts"].items():
            if digest(root / "application" / path) != expected:
                raise ValueError(f"published artifact hash mismatch: {path}")
        manifests.append(manifest)
    if manifests[0] != manifests[1]:
        raise ValueError("rebuilt publication differs from the replayed bytes")
    return dict(atlas_revision=candidate["atlas_commit"], preparation_sha256=digest(rebuilt / "prepared.json"),
                stage_artifacts=len(manifests[0]["stage_artifacts"]),
                manifest_sha256=digest(rebuilt / "application/manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--imem-control", type=Path,
                        help="forward-chain replay using the earlier differential IMEM loader")
    parser.add_argument("--identical-rebuild", type=Path,
                        help="verify the entire fresh publication against the paired replay")
    args = parser.parse_args()
    result = comparison(args.before, args.after)
    if args.imem_control:
        comparison(args.before, args.imem_control)
        result["imem_comparison"] = compare_imem_control(args.imem_control, args.after)
    if args.identical_rebuild:
        result["identical_rebuild"] = identical_rebuild(args.after, args.identical_rebuild)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
