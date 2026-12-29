#!/usr/bin/env python3
"""Capture TinyLlama's first Q input in the checkpoint's native BF16 computation."""

import argparse
from copy import deepcopy
from importlib import metadata
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from m2m import convert
from m2m.bundle import sha256, validate_bundle, write_manifest, write_program
from m2m.inspect import census
from merlin.api import load_bundle


class _AtProjection(Exception):
    """Stop the real forward pass as soon as embedding and input RMSNorm complete."""


class Projection(torch.nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.q_proj = projection

    def forward(self, hidden):
        return self.q_proj(hidden)


def capture(checkpoint, parent, out):
    bundle = load_bundle(parent)
    settings = bundle.manifest["workload"]
    pin = settings["params"]["checkpoint"]
    if checkpoint.name != pin["revision"]:
        raise ValueError("select the HF snapshot directory at the parent workload's checkpoint revision")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, num_hidden_layers=1,
                                                 local_files_only=True, tie_word_embeddings=False).eval()
    module_name = "model.layers.0.self_attn.q_proj"
    q_proj = model.get_submodule(module_name)
    source = Projection(q_proj).eval()
    widened = Projection(deepcopy(q_proj).float()).eval()
    observed = []
    programs, evidence = [], {}

    def pre_hook(module, args):
        observed.append(args[0].detach())
        raise _AtProjection

    for program in bundle.programs:
        # Both prefill and decode reach the first Q projection before using rotary positions or the KV cache.
        token_arg, = (arg for arg in program.arguments if arg.kind == "input" and arg.tensor.dtype == "i64"
                      and len(arg.tensor.shape) == 2)
        with np.load(program.directory / token_arg.tensor.file, allow_pickle=False) as store:
            ids = torch.from_numpy(store[token_arg.tensor.key])
        hook = q_proj.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)
        except _AtProjection:
            pass
        finally:
            hook.remove()
        hidden, = observed
        observed.clear()
        if hidden.dtype != torch.bfloat16 or q_proj.weight.dtype != hidden.dtype:
            raise ValueError("expected native BF16 checkpoint Q operands")
        directory = out / "pytorch" / program.name
        directory.mkdir(parents=True)
        with torch.no_grad():
            exported = torch.export.export(source, (hidden,))
            torch.export.save(exported, directory / "q.pt2")
            native = convert(torch.export.load(directory / "q.pt2"), (hidden,))
            native.module.verify()
            if native.opaque_calls:
                raise ValueError(f"opaque calls in native PyTorch projection: {native.opaque_calls}")
            (directory / "q.mlir").write_text(native.mlir_text)
            gold = source(hidden)
            np.savez(directory / "operands.npz", ids=ids.numpy(), activation_bf16=hidden.view(torch.uint16).numpy(),
                     result_bf16=gold.view(torch.uint16).numpy())
            # Merlin samples FP32 parent products. Every source BF16 operand widens exactly.
            lifted = hidden.float()
            if (not torch.equal(lifted.bfloat16().view(torch.uint16), hidden.view(torch.uint16))
                    or not torch.equal(widened.q_proj.weight.bfloat16().view(torch.uint16), q_proj.weight.view(torch.uint16))):
                raise ValueError("widening changed a native BF16 operand")
            projected = convert(widened, (lifted,))
            projected.module.verify()
            if projected.opaque_calls:
                raise ValueError(f"opaque calls in widened source product: {projected.opaque_calls}")
            result = widened(lifted)
        relative = f"programs/{program.name}"
        entry = write_program(out / relative, mlir_text=projected.mlir_text,
                              arguments=projected.arguments, outputs=[result.numpy()])
        programs.append(dict(entry, name=program.name, dir=relative, quantization=None, census=census(projected.module),
                             aten_ops=projected.aten_ops, original_aten_sites=projected.original_aten_sites))
        evidence[program.name] = {"module": module_name, "before": "rotary and attention",
                                  "source_token_key": token_arg.tensor.key, "parent_program": program.name,
                                  "activation_dtype": str(hidden.dtype), "weight_dtype": str(q_proj.weight.dtype),
                                  "artifacts": {str(p.relative_to(out)): sha256(p) for p in directory.iterdir()}}
    shutil.copyfile(parent / "workload.toml", out / "workload.toml")
    write_manifest(out, {"m2m": {"version": metadata.version("m2m")}, "format": "fp32",
                         "ir": {"level": "linalg-on-tensors", "form": "generic", "quant_dialect": None},
                         "quantization": None, "programs": programs, "bindings": [],
                         "workload": {"name": settings["name"], "params": {"checkpoint": pin, "conditioning": "disabled"},
                                      "config_sha256": sha256(out / "workload.toml"),
                                      "source": "first decoder Q projection on native BF16 model inputs",
                                      "checkpoint_file_sha256": sha256(checkpoint / "model.safetensors"),
                                      "tokens_parent_manifest_sha256": sha256(parent / "bundle.json"),
                                      "pytorch": evidence}})
    validate_bundle(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "parent", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    capture(**vars(parser.parse_args()))
