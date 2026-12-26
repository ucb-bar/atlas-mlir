"""Inspect or evaluate an authenticated export."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from atlas_mlir_native.export_loader import load_export
from . import EvaluationError, evaluate, inspect_ops
from .source_io import checked_path, digest, export_capture_rules, export_nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--receipt-sha256", help="trusted export capture binding digest")
    parser.add_argument("--out", type=Path, help="fresh output directory for receipt and successful nonzero references")
    parser.add_argument("--target-rules", type=Path, help="declared source order, host-math supplier, and selected device rules JSON")
    parser.add_argument("--export-capture-binding", type=Path, help="verified source.json for --evaluate-export")
    parser.add_argument("--evaluate-export", action="store_true", help="evaluate authenticated export fixture zero independently")
    args = parser.parse_args()
    rules = json.loads(checked_path(args.target_rules).read_text()) if args.target_rules else {}
    record = {"compiler_decision_metadata_inputs": False,
              "compiler_arithmetic_or_emitted_program_inputs": False,
              "ordinary_framework_kernels_called": False}
    if args.target_rules:
        record["target_rules_sha256"] = digest(args.target_rules)
    implementation_paths = [Path(__file__).parent / name for name in
                            ("__init__.py", "evaluator.py", "source_io.py", "__main__.py", "host.py", "device.py", "export_io.py", "target_rules.py")]
    implementation_hashes = {p.name: digest(p) for p in implementation_paths}
    outputs = None
    supplier_hashes = {}
    config = rules.get("host_math", {})
    if config:
        binding = checked_path(config["binding_path"])
        supplier_paths = [binding, checked_path(config.get("policy_path", binding.parent / "host-unary-math-policy.json")),
                          checked_path(Path(config["build_dir"]) / "build-receipt.json"),
                          checked_path(Path(config["build_dir"]) / "libmerlin-host-math.so")]
        supplier_hashes = {str(path): digest(path) for path in supplier_paths}
        record["host_math_identity"] = supplier_hashes
    try:
        bundle = load_export(checked_path(args.source))
        record.update(mode="export_operator_inventory", metadata=bundle.metadata,
                      inventory=bundle.inventory)
        if bundle.graph_path is None:
            raise ValueError("export has no authenticated source graph")
        if args.evaluate_export:
            from .export_io import dead_forward_values, export_sources
            if args.export_capture_binding is None or not args.receipt_sha256:
                raise ValueError("--evaluate-export requires --export-capture-binding and --receipt-sha256")
            nodes, constants, inputs = export_sources(bundle)
            capability, host_orders = export_capture_rules(args.export_capture_binding, args.receipt_sha256,
                                                           bundle.inventory, nodes)
            record["export_capture_binding_sha256"] = args.receipt_sha256
            record["host_orders"] = host_orders
            declared = rules.get("source_cpu_capability")
            if declared is not None and str(declared).lower() != capability:
                raise ValueError("source_cpu_capability override conflicts with the authenticated capture")
            for node in nodes:
                if node["target"].startswith("aten._upsample_bilinear2d_aa."):
                    node["source_cpu_capability"] = capability
            dead = dead_forward_values(nodes)
            record["dead_forward_values"] = dead
            result = evaluate([node for node in nodes if node["id"] not in dead], constants, inputs, rules,
                              host_orders=host_orders)
            values = result.outputs if isinstance(result.outputs, (list, tuple)) else [result.outputs]
            outputs = {f"output_{i}": v.raw for i, v in enumerate(values)}
            if not outputs or not any(np.count_nonzero(a) for a in outputs.values()):
                raise ValueError("empty or all-zero references refuse coverage")
            record.update(mode="source_export", status="EXPECTED", outputs={key: {
                "shape": list(a.shape), "dtype": str(a.dtype), "nonzero": int(np.count_nonzero(a))}
                for key, a in outputs.items()})
        else:
            record.update(inspect_ops(export_nodes(bundle.graph_path), rules))
        record["qualification"] = ("independent source execution; selected-model arithmetic only, no silicon claim"
                                   if args.evaluate_export else
                                   "operator inventory only; argument domains and arithmetic are not qualified")
    except EvaluationError as error:
        record.update(status="REFUSED", node_id=error.node_id, target=error.target,
                      reason=error.reason, completed_node_ids=error.completed_node_ids)
    except (ValueError, KeyError, OSError) as error:
        record.update(status="REFUSED", reason=str(error))
    if any(digest(path) != expected for path, expected in supplier_hashes.items()):
        record.update(status="REFUSED", reason="host-math supplier identity changed during evaluation")
        outputs = None
    if any(digest(p) != implementation_hashes[p.name] for p in implementation_paths):
        record.update(status="REFUSED", reason="evaluator implementation changed during evaluation")
        outputs = None
    if args.out:
        out = checked_path(args.out)
        out.mkdir(parents=True, exist_ok=False)
        if outputs is not None and record.get("status") == "EXPECTED":
            np.savez(out / "expected.npz", **outputs)
            record["expected_sha256"] = digest(out / "expected.npz")
        record["implementation_sha256"] = implementation_hashes
        (out / "reference.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0 if record.get("status") == "EXPECTED" else 1


if __name__ == "__main__":
    sys.exit(main())
