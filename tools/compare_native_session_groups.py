"""Compare authenticated grouped full TinyLlama replays on Penguin."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from atlas_mlir.deploy import digest
from report_native_session_phases import report


def comparison(before, after, *, compare_segments=False, compare_activation_dma=None, compare_compact_priority=False,
               compare_input_slots=False, compare_panel_limit=False, compare_attention_batches=False, compare_scalar_literals=False,
               compare_uniform_extended=False, compare_shared_kv=False, compare_shared_weights=False, compare_banked_staging=False, compare_prefills=False, compare_live_ports=False, compare_forwarded=False):
    staging_policy = compare_banked_staging or compare_prefills or compare_live_ports or compare_forwarded
    kv_policy = compare_shared_kv or compare_shared_weights
    unchanged_io = compare_scalar_literals or compare_banked_staging or compare_prefills
    compact_residency = compare_uniform_extended or kv_policy or staging_policy
    packed_schedule = compare_panel_limit or compare_attention_batches or compare_scalar_literals or compact_residency
    records = []
    identities = []
    launch_counts = []
    evidence = {}
    labels = ("greedy", "uniform") if compare_segments else ("four", "eight")
    if compare_compact_priority or compare_input_slots or packed_schedule:
        compare_activation_dma = "live-rows-and-results"
    compare_results = compare_activation_dma == "live-rows-and-results"
    if compare_activation_dma:
        if compare_segments:
            raise ValueError("choose one policy comparison")
        labels = ("live_rows", "compact_results") if compare_results else ("full", "live_rows")
    if compare_compact_priority:
        labels = ("compact_traffic", "compact_dispatches")
    if compare_input_slots:
        labels = ("bf16_stride", "packed_fp8")
    if compare_panel_limit:
        labels = ("uniform_packed", "extended_packed")
    if compare_attention_batches:
        labels = ("separate_matrices", "grouped_matrices")
    if compare_scalar_literals:
        labels = ("absolute_literals", "relative_literals")
    if compare_uniform_extended:
        labels = ("extended", "uniform_26")
    if compare_shared_kv:
        labels = ("independent_heads", "shared_kv_rows")
    if compare_shared_weights:
        labels = ("stacked_queries", "shared_weights")
    if compare_banked_staging:
        labels = ("single_bank", "banked_live_rows")
    if compare_prefills:
        labels = ("banked_live_rows", "banked_live_suffix")
    if compare_live_ports:
        labels = ("strided_activations", "consecutive_activations")
    if compare_forwarded:
        labels = ("host_seeds", "device_seeds")
    check_launch_counts = compare_compact_priority or compare_input_slots or packed_schedule
    for label, root in zip(labels, (before, after), strict=True):
        limit = 4 if label == "four" else 8
        expected_policy = dict(grouping="bounded", max_output_groups=limit, instruction_residency="auto")
        if compact_residency:
            expected_policy["instruction_residency"] = "compact"
        if label == "uniform" or compare_activation_dma:
            expected_policy["k_segments"] = "uniform-continuations"
        if label == "live_rows":
            expected_policy["activation_dma"] = "live-rows" if compare_results else compare_activation_dma
        elif compare_results:
            expected_policy["activation_dma"] = compare_activation_dma
        if label == "compact_dispatches":
            expected_policy["compact_group_priority"] = "dispatches"
        if label == "packed_fp8" or packed_schedule:
            expected_policy["input_slots"] = "packed-fp8"
        if packed_schedule:
            expected_policy["host_writes"] = "adjacent"
            if label == "extended_packed" or compare_attention_batches or compare_scalar_literals or compact_residency:
                expected_policy["k_segments"] = "extended-continuations"
        if label == "uniform_26" or kv_policy or staging_policy:
            expected_policy["k_segments"] = "uniform-26"
        if label == "grouped_matrices" or compare_scalar_literals or compact_residency:
            expected_policy["attention_batches"] = "grouped"
        if label == "relative_literals" or compact_residency:
            expected_policy["scalar_literals"] = "relative"
        if kv_policy or staging_policy:
            expected_policy["host_reads"] = "adjacent"
            if label in ("stacked_queries", "shared_kv_rows"):
                expected_policy["attention_batches"] = "shared-kv-rows"
            if label == "shared_weights" or staging_policy:
                expected_policy["attention_batches"] = "shared-kv"
        if label == "banked_live_suffix":
            expected_policy["dma_staging"] = "banked-live-suffix"
        if label == "banked_live_rows":
            expected_policy["dma_staging"] = "banked-live-rows"
        if compare_live_ports:
            expected_policy["dma_staging"] = "banked-live-suffix"
            if label == "consecutive_activations":
                expected_policy["input_slots"] = "packed-live-rows"
        if compare_forwarded:
            expected_policy.update(input_slots="packed-live-rows", dma_staging="banked-live-suffix")
            if label == "device_seeds":
                expected_policy["continuation_io"] = "forward-reset"
        root = root.resolve()
        phases = report(root)
        evidence.update(phases["evidence"])
        paths = [root / name for name in ("prepared.json", "application/deployment.json", "replay/replay.json")]
        prepared, deployment, replay = [json.loads(path.read_text()) for path in paths]
        evidence.update({str(path): digest(path) for path in paths})
        policy = deployment["native_optimization_policy"]
        if policy != expected_policy:
            raise ValueError(f"unexpected policy for {root}")
        calls = [row for row in deployment["calls"] if row["placement"] == "accelerator"]
        groups = Counter(row["tile_grouping"]["groups"] for row in calls)
        if check_launch_counts:
            launch_counts.append([c["launches_per_invocation"] for c in calls])
        if max(groups) != limit:
            raise ValueError(f"no selected {limit}-output call")
        identity = dict(
            sources=prepared["sources"], compiler=prepared["compiler_inputs"],
            revision=prepared["atlas_commit"], tracked_diff=prepared["tracked_diff_sha256"],
            inputs=digest(root / "inputs.npz"), expected=digest(root / "expected.npz"),
            parameters=deployment["parameters"]["sha256"], mutation=replay["mutation"],
            contractions=[c["source_contraction"] for c in calls],
            checker=replay["implementation_sha256"],
        )
        if label == "uniform":
            for call in calls:
                plan = call["tile_grouping"]
                sizes = {seg["panels"] for seg in plan["segments"] if seg["seeded"]}
                if plan["groups"] > 1 and len(sizes) > 1:
                    raise ValueError("candidate uses multiple seeded lengths in one grouped call")
        if packed_schedule:
            identity["widths"] = [c["tile_grouping"]["groups"] for c in calls]
        if compare_segments or compare_uniform_extended:
            identity["plans_except_segments"] = [
                {k: v for k, v in row["tile_grouping"].items() if k != "segments"} for row in calls
            ]
        if compare_activation_dma:
            # TinyLlama prefill fills the M tile. Only decode may specialize.
            if not (compare_input_slots or packed_schedule):
                identity["prefill"] = phases["phases"]["prefill"]
            if compare_activation_dma == "live-rows-fixed-groups" or (compare_results and not check_launch_counts):
                identity["schedules"] = [
                    (c["tile_grouping"]["groups"], c["tile_grouping"]["segments"], c["launches_per_invocation"])
                    for c in calls
                ]
            predicted = Counter()
            for call in calls:
                tiles, tail = divmod(call["launches_per_invocation"], call["tile_grouping"]["launches_per_m_tile"])
                if tail:
                    raise ValueError("inconsistent grouped M tile count")
                for direction in ("read", "write"):
                    predicted[f"dram_{direction}_bytes"] += tiles * call["tile_grouping"][f"dma_{direction}_bytes_per_m_tile"]
        if compare_forwarded:
            identity["decode"] = phases["phases"]["decode"]
            identity["plans"] = [{k: v for k, v in c["tile_grouping"].items() if k != "forward_first_seed"} for c in calls]
            transitions = transferred = 0
            for c in calls:
                plan = c["tile_grouping"]
                seg = plan["segments"]
                wanted = (label == "device_seeds" and c["source_contraction"]["m"] == 32
                          and plan["groups"] > 1 and len(seg) >= 2 and seg[0]["panels"] <= seg[1]["panels"])
                if plan.get("forward_first_seed", False) != wanted:
                    raise ValueError("forwarded edge selection differs from the full-row schedule")
                if wanted:
                    chains, tail = divmod(c["launches_per_invocation"], len(seg))
                    if tail:
                        raise ValueError("forwarded schedule contains a partial segment group")
                    transitions += chains
                    transferred += chains * plan["groups"] * 2048
        elif staging_policy:
            identity["prefill"] = phases["phases"]["prefill"]
        if unchanged_io or compare_live_ports:
            identity["plans"] = [c["tile_grouping"] for c in calls]
        if compare_attention_batches:
            identity["segments"] = [c["tile_grouping"]["segments"] for c in calls]
            identity["device_bytes"] = dict(predicted)
            for call in calls:
                plan, shape = call["tile_grouping"], call["source_contraction"]
                matrices = plan.get("matrices_per_launch", 1)
                if matrices > 1 and (shape["batch"] % matrices or plan["axis"] != "batch+n"
                        or plan["outputs_per_image"] != matrices * plan["groups"]
                        or plan["outputs_per_image"] > limit or len(plan["segments"]) != 1):
                    raise ValueError("invalid batched attention tile schedule")
        if kv_policy:
            untouched = []
            expected_issued = stacked_calls = shared_calls = 0
            for call in calls:
                plan, source = call["tile_grouping"], call["source_contraction"]
                batch, m, n, k = (source[key] for key in ("batch", "m", "n", "k"))
                stacked = plan.get("heads_per_m_tile", 1)
                decode_attention = batch > 1 and m == 1
                expected_stack = 8 if label != "independent_heads" and decode_attention else 1
                if stacked != expected_stack or batch % stacked or (stacked > 1 and plan["axis"] != "batch-m+n"):
                    raise ValueError("unexpected number of query heads in an M tile")
                stacked_calls += stacked > 1
                if compare_shared_weights and batch > 1 and m == 32:
                    shared = label == "shared_weights"
                    copies = plan["matrices_per_launch"]
                    expected_reads = (copies * m * k + (1 if shared else copies) * n * k)
                    if (plan.get("shared_rhs", False) != shared or copies != 4
                            or call["launches_per_invocation"] != batch // copies
                            or plan["dma_read_bytes_per_m_tile"] != expected_reads):
                        raise ValueError("prefill attention RHS sharing or scheduled traffic differs")
                    shared_calls += shared
                    stable = {k: v for k, v in plan.items() if k not in ("shared_rhs", "dma_read_bytes_per_m_tile")}
                    untouched.append(dict(call, tile_grouping=stable))
                elif compare_shared_weights or not decode_attention:
                    untouched.append(call)
                expected_issued += (batch // stacked) * ((m * stacked + 31) // 32) * ((n + 31) // 32) * ((k + 31) // 32) * 32**3
            identity["unchanged_calls"] = untouched
        cases = {}
        for name in ("original", "mutated"):
            result = replay["cases"][name]
            execution = result["execution"]
            identity[name] = [result["outputs"], execution["runner"]]
            if compare_activation_dma:
                if any(execution["totals"][key] != count for key, count in predicted.items()):
                    raise ValueError("observed device DMA differs from the grouped traffic plan")
                issued = execution["utilization"]["mxu"]["mxu1"]["issued_macs"]
                if kv_policy:
                    if issued != expected_issued:
                        raise ValueError("observed issued MACs differ from the stacked M tile counts")
                else:
                    identity[f"{name}_issued_macs"] = issued
            if compare_segments:
                identity[f"{name}_work"] = [execution["launches"], execution["host_transfers"],
                                             execution["totals"]["dram_read_bytes"], execution["totals"]["dram_write_bytes"],
                                             execution["utilization"]["mxu"]["mxu1"]["issued_macs"]]
            cases[name] = dict(
                exact_outputs=sum(o["exact"] for o in result["outputs"]),
                outputs_checked=len(result["outputs"]), launches=execution["launches"],
                **execution["totals"], host_transfers=execution["host_transfers"],
                instruction_upload_bytes=execution["observed_imem_write_bytes"],
            )
            if compare_live_ports:
                identity[f"{name}_payloads"] = {k: v for k, v in execution["host_transfers"].items() if k != "write_calls"}
            log = root / f"replay/{name}/execution/launches.jsonl"
            evidence[str(log)] = digest(log)
            if unchanged_io:
                memory = sha256()
                count = 0
                with log.open() as stream:
                    for count, line in enumerate(stream, 1):
                        launched = json.loads(line)
                        if launched["index"] != count or not launched["protected_memory_unchanged"]:
                            raise ValueError("incomplete or unprotected device interval")
                        for key in ("input_sha256", "output_sha256"):
                            memory.update(bytes.fromhex(launched[key]))
                if count != execution["launches"]:
                    raise ValueError("launch log count differs from the execution")
                cases[name]["launch_memory_sha256"] = memory.hexdigest()
                identity[f"{name}_memory"] = [count, memory.hexdigest(), execution["host_transfers"]]
        records.append(dict(policy=policy, selected_calls_by_width=dict(groups), cases=cases,
                            image_count=len(deployment["provider"]["images"]), phases=phases["phases"]))
        if unchanged_io:
            records[-1]["image_bytes"] = sum(image["bytes"] for image in deployment["provider"]["images"])
        if compare_attention_batches:
            records[-1]["calls_by_matrices_per_launch"] = dict(Counter(
                c["tile_grouping"].get("matrices_per_launch", 1) for c in calls))
        if compare_forwarded:
            records[-1].update(forwarded_transitions=transitions, forwarded_bytes_per_direction=transferred)
        if kv_policy:
            records[-1]["stacked_attention_calls"] = stacked_calls
        if compare_shared_weights:
            records[-1]["shared_weight_calls"] = shared_calls
        identities.append(identity)
    for key in identities[0]:
        if identities[0][key] != identities[1][key]:
            raise ValueError(f"paired replays differ in {key}")
    details = {}
    if compare_results:
        details["compiler_commit"] = identities[0]["revision"]
        details["tracked_diff_sha256"] = identities[0]["tracked_diff"]
        details["penguin"] = identities[0]["original"][1]
    if check_launch_counts:
        pairs = list(zip(*launch_counts, strict=True))
        if any(new > old for old, new in pairs):
            raise ValueError("candidate increased a contraction's launches")
        details["calls_with_fewer_launches"] = sum(new < old for old, new in pairs)
    evidence[str(Path(__file__).resolve())] = digest(Path(__file__))
    schema = "atlas.penguin-tinyllama-uniform-continuations.v1" if compare_segments else "atlas.penguin-tinyllama-output-groups.v1"
    if compare_activation_dma:
        schema = "atlas.penguin-tinyllama-activation-dma.v1"
    if compare_results:
        schema = "atlas.penguin-tinyllama-compact-result-dma.v1"
    if compare_compact_priority:
        schema = "atlas.penguin-tinyllama-compact-group-priority.v1"
    if compare_input_slots:
        schema = "atlas.penguin-tinyllama-packed-fp8-slots.v1"
    if compare_panel_limit:
        schema = "atlas.penguin-tinyllama-extended-continuations.v1"
    if compare_attention_batches:
        schema = "atlas.penguin-tinyllama-batched-attention.v1"
        if not details["calls_with_fewer_launches"]:
            raise ValueError("batched attention did not remove any launches")
    if compare_uniform_extended:
        schema = "atlas.penguin-tinyllama-uniform-26.v1"
    if compare_shared_kv:
        schema = "atlas.penguin-tinyllama-shared-kv-rows.v1"
        if not records[1]["stacked_attention_calls"] or not details["calls_with_fewer_launches"]:
            raise ValueError("shared KV row packing did not reduce any call's launch count")
    if compare_shared_weights:
        schema = "atlas.penguin-tinyllama-shared-attention-weights.v1"
        if not records[1]["shared_weight_calls"]:
            raise ValueError("no prefill call shared its weights")
    if compare_scalar_literals:
        schema = "atlas.penguin-tinyllama-relative-scalar-literals.v1"
        if records[1]["image_bytes"] >= records[0]["image_bytes"]:
            raise ValueError("relative scalar materialization did not shrink the images")
    if compare_banked_staging:
        schema = "atlas.penguin-tinyllama-banked-dma-staging.v1"
    if compare_prefills:
        schema = "atlas.penguin-tinyllama-trim-dma-prefills.v1"
    if compare_live_ports:
        schema = "atlas.penguin-tinyllama-consecutive-activation-slots.v1"
        for name in ("original", "mutated"):
            before, after = (r["cases"][name]["host_transfers"]["write_calls"] for r in records)
            if after >= before:
                raise ValueError("consecutive activation slots did not reduce host writes")
    if compare_forwarded:
        schema = "atlas.penguin-tinyllama-forwarded-reset-seeds.v1"
        for name in ("original", "mutated"):
            left, right = (r["cases"][name]["host_transfers"] for r in records)
            if not records[1]["forwarded_transitions"] or any(
                    left[f"{direction}_{unit}"] - right[f"{direction}_{unit}"] != records[1][field]
                    for direction in ("read", "write")
                    for unit, field in (("bytes", "forwarded_bytes_per_direction"), ("calls", "forwarded_transitions"))):
                raise ValueError("observed host traffic differs from the forwarded result spans")
    return dict(schema=schema, status="PASS",
                scope="Penguin development replay. Device intervals exclude host execution, uploads and launch gaps.",
                **dict(zip(labels, records, strict=True)), **details, evidence=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("out", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--compare-segments", action="store_true",
                        help="compare greedy and uniform continuations at width eight")
    choice.add_argument("--compare-activation-dma", action="store_const", const="live-rows",
                        help="compare full and live-row activation payloads with uniform continuations")
    choice.add_argument("--compare-fixed-activation-dma", dest="compare_activation_dma", action="store_const",
                        const="live-rows-fixed-groups", help="compare payloads and verify the identical per-call schedule")
    choice.add_argument("--compare-result-dma", dest="compare_activation_dma", action="store_const",
                        const="live-rows-and-results", help="compare compact results against live-row activations")
    choice.add_argument("--compare-compact-priority", action="store_true",
                        help="compare traffic and dispatch priorities for compact grouped results")
    choice.add_argument("--compare-input-slots", action="store_true",
                        help="compare BF16-stride and packed FP8 inputs with compact results and traffic priority")
    choice.add_argument("--compare-panel-limit", action="store_true",
                        help="compare uniform and extended packed continuations using adjacent host writes")
    choice.add_argument("--compare-attention-batches", action="store_true",
                        help="compare separate and grouped independent matrices under the extended packed schedule")
    choice.add_argument("--compare-scalar-literals", action="store_true",
                        help="compare identical batched schedules and verify every launch's DRAM under scalar setup changes")
    choice.add_argument("--compare-uniform-26", action="store_true",
                        help="compare extended and uniform 26-panel continuations with compact instruction residency")
    choice.add_argument("--compare-shared-kv", action="store_true",
                        help="verify stacked decode rows, issued MACs, DMA and unchanged linear/prefill schedules")
    choice.add_argument("--compare-shared-weights", action="store_true",
                        help="verify common KV operands in prefill while preserving stacked decode rows")
    choice.add_argument("--compare-banked-staging", action="store_true",
                        help="compare live-row DMA staging with identical plans, prefill counters and per-launch memory")
    choice.add_argument("--compare-prefills", action="store_true",
                        help="compare prefix clearing with identical schedules, DMA and per-launch memory")
    choice.add_argument("--compare-live-ports", action="store_true",
                        help="compare consecutive live activation slots with identical schedules and transfer payloads")
    choice.add_argument("--compare-forwarded-seeds", action="store_true",
                        help="verify directly forwarded BF16 results and their corresponding host transfer reductions")
    args = parser.parse_args()
    result = comparison(args.before, args.after, compare_segments=args.compare_segments,
                        compare_activation_dma=args.compare_activation_dma, compare_compact_priority=args.compare_compact_priority,
                        compare_input_slots=args.compare_input_slots, compare_panel_limit=args.compare_panel_limit,
                        compare_attention_batches=args.compare_attention_batches, compare_scalar_literals=args.compare_scalar_literals,
                        compare_uniform_extended=args.compare_uniform_26, compare_shared_kv=args.compare_shared_kv,
                        compare_shared_weights=args.compare_shared_weights, compare_banked_staging=args.compare_banked_staging,
                        compare_prefills=args.compare_prefills, compare_live_ports=args.compare_live_ports, compare_forwarded=args.compare_forwarded_seeds)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
