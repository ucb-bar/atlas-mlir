#!/usr/bin/env python3
"""Import verified Atlas phase exports with their typed native calls and original FX identities."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from atlas_mlir_native.model_import import decompositions
from m2m import convert
from m2m.ir.text import module_to_text
from xdsl.dialects.builtin import StringAttr


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lineage(node):
    pending = list(node.meta.get("from_node", ()))
    names = {(node.name, str(node.target))}
    while pending:
        item = pending.pop()
        names.add((item.name, str(item.target)))
        pending.extend(item.from_node)
    return names


def cpu_profile(*, require=False):
    """Record source CPU semantics; optionally refuse unqualified reduction order."""
    profile = dict(torch_version=torch.__version__, torch_git=torch.version.git_version,
                   capability=torch.backends.cpu.get_cpu_capability(), threads=torch.get_num_threads(),
                   ordered_fp32_mean=False, ordered_bf16_matvec=False)
    try:
        from m2m.ir.cpu_reduction import has_default_x86_sum_profile, has_avx512_bf16_matvec_profile
    except ImportError:
        pass
    else:
        profile['ordered_fp32_mean'] = has_default_x86_sum_profile(torch.empty(2048))
        profile['ordered_bf16_matvec'] = has_avx512_bf16_matvec_profile(
            torch.empty((1, 2048), dtype=torch.bfloat16),
            torch.empty((32000, 2048), dtype=torch.bfloat16).T)
    if require and not (profile['ordered_fp32_mean'] and profile['ordered_bf16_matvec']):
        raise ValueError('qualified source CPU reductions unavailable: use model2MLIR a16e07f or later, '
                         'its qualified PyTorch/oneDNN build and CPU, ATEN_CPU_CAPABILITY=default, '
                         'OMP_NUM_THREADS=1, and MKL_NUM_THREADS=1; observed ' + json.dumps(profile))
    return profile


def emit(source, out, *, require_qualified_cpu=False):
    profile = cpu_profile(require=require_qualified_cpu)
    # PT2 deserialization looks up its torch operator schemas in the pinned exporter.
    from exporter import atlas_fx_ops  # noqa: F401

    program_path = source / "model.pt2"
    exported = torch.export.load(program_path)
    fixtures = load_file(str(source / "fixtures.safetensors"))
    keys = json.loads((source / "parity.json").read_text())["cases"][0]["inputs"]
    result = convert(exported, tuple(fixtures[key] for key in keys), decompositions=decompositions())
    original = [n for n in exported.graph.nodes if str(n.target).startswith("atlas.")]
    prepared = {n.name: n for n in result.exported_program.graph.nodes}
    native = [op for op in result.module.walk() if op.name.startswith("atlas.")]
    rows = []
    for op, source_node in zip(native, original, strict=True):
        name = op.attributes["m2m.fx_node"].data
        source_op = str(source_node.target)
        if source_op != op.name + ".default" or (source_node.name, source_op) not in lineage(prepared[name]):
            raise ValueError(f"unproven FX source for native operation {name} ({source_node.name})")
        op.attributes["m2m.source_fx_node"] = StringAttr(source_node.name)
        rows.append({"operator": source_op, "node": name, "source_node": source_node.name,
                     "operands": [str(v.type) for v in op.operands], "results": [str(v.type) for v in op.results]})
    result.module.verify()
    out.mkdir(exist_ok=True, parents=True)
    mlir = out / "model.mlir"
    mlir.write_text(module_to_text(result.module))
    report = {"pt2_sha256": file_digest(program_path), "mlir_sha256": file_digest(mlir),
              "native_operators": dict(Counter(str(n.target) for n in original)),
              "native_calls": rows, "opaque_host_calls": result.opaque_calls,
              "source_cpu_profile": profile}
    (out / "import.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-qualified-cpu", action="store_true",
                        help="refuse import unless both qualified TinyLlama CPU reduction profiles are available")
    args = parser.parse_args()
    emit(args.source, args.out, require_qualified_cpu=args.require_qualified_cpu)
