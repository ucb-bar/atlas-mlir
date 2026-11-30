"""Replay a prepared observation through SmolVLA and the Atlas reference_hw contractions."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file


from atlas_mlir_native.exporter_reference import SOURCE_REVISION as EXPORTER_REVISION, sha as digest
EXPORTER_SRC_DIGEST = "5fc5eb7319747f7cb018c5f174ed9f66bf15e745a05b900db6c90cebac221d53"


def exporter(path):
    src = path.resolve() / "src"
    tree = hashlib.sha256()
    for script in sorted(src.rglob("*.py")):
        tree.update(script.relative_to(src).as_posix().encode() + b"\0" + bytes.fromhex(digest(script)))
    if tree.hexdigest() != EXPORTER_SRC_DIGEST:
        raise ValueError(f"expected the Python sources of atlas-torchao {EXPORTER_REVISION}")
    sys.path.insert(0, str(src))


def write(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def tensor_digest(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class Dispatcher:
    def __init__(self, executor, oracle, file):
        self.executor = executor
        self.oracle = oracle
        self.file = file
        self.phase = "prefix"
        self.calls = Counter()

    def bind(self, site, role):
        def run(x, w, b=None, static=False):
            if b is not None:
                raise ValueError("the selected recipe requires host bias")
            count = self.calls[self.phase]
            if self.executor is None:
                result = self.oracle(x, w, None, static=static)
                samples = 0
            else:
                a = x.to(torch.float8_e4m3fn).view(torch.uint8)
                weights = w.to(torch.float8_e4m3fn).view(torch.uint8)
                if w.ndim == 2:
                    raw = self.executor.contract(a.reshape(-1, a.shape[-1]).contiguous(), weights.contiguous())
                    result = raw.reshape(*x.shape[:-1], w.shape[-2]).float()
                else:
                    if x.shape[:-2] != w.shape[:-2]:
                        raise ValueError(f"unexpanded attention operand batches {x.shape}, {w.shape}")
                    lhs = a.reshape(-1, *a.shape[-2:])
                    rhs = weights.reshape(-1, *weights.shape[-2:])
                    raw = torch.stack([self.executor.contract(ai.contiguous(), wi.contiguous())
                                       for ai, wi in zip(lhs, rhs, strict=True)])
                    result = raw.reshape(*x.shape[:-1], w.shape[-2]).float()
                # Probe different live rows, columns and heads using all K terms.
                lhs = x.reshape(-1, x.shape[-1])
                row = count % len(lhs)
                column = count % w.shape[-2]
                wi = w if w.ndim == 2 else w.reshape(-1, *w.shape[-2:])[row // x.shape[-2]]
                expected = self.oracle(lhs[row:row + 1], wi[column:column + 1], None)
                observed = result.reshape(-1, w.shape[-2])[row, column]
                if not torch.equal(observed.view(torch.int32), expected.reshape(()).view(torch.int32)):
                    raise ValueError(f"{site}.{role} disagrees with reference_hw at ({row}, {column})")
                samples = 1
            self.calls[self.phase] += 1
            self.file.write(json.dumps({"phase": self.phase, "call": count, "site": site, "role": role,
                                        "lhs_shape": list(x.shape), "rhs_shape": list(w.shape),
                                        "result_sha256": tensor_digest(result),
                                        "full_k_reference_samples": samples}) + "\n")
            self.file.flush()
            return result
        return run


def bind_products(policy, dispatcher):
    owners = []
    for name, module in policy.named_modules():
        if type(module).__name__ in ("RefQuantLinear", "RefQuantConv2d"):
            role = type(module).__name__
            if module.fm is None:
                raise ValueError(f"{name} lacks a reference_hw accumulator")
            module.fm = dispatcher.bind(name, role)
            owners.append((name, role))
        attention = getattr(module, "_atlas_ref_attn", None)
        if attention is not None:
            for role in ("qk", "av"):
                if attention["fm_" + role] is None:
                    raise ValueError(f"{name} lacks an attention accumulator")
                attention["fm_" + role] = dispatcher.bind(name, role)
                owners.append((name, role))
    return owners


def trajectory(policy, obs, route, output, postprocess):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from reference.ref_attention import new_forward

    m = policy.model
    original = m.denoise_step
    steps = []
    new_forward()

    def traced_step(*args, **kwargs):
        route.phase = f"denoise-{len(steps)}"
        x = kwargs["x_t"]
        row = {"step": len(steps), "time": kwargs["timestep"].tolist(), "input_sha256": tensor_digest(x)}
        v = original(*args, **kwargs)
        row["velocity_sha256"] = tensor_digest(v)
        row["contracts"] = route.calls[route.phase]
        steps.append(row)
        write(output / "steps.json", steps)
        return v

    # This fixture stores the outputs of the original prepare_images and prepare_state.
    # Re-enter _get_action_chunk at those boundaries so the original policy also decodes the actions.
    with ExitStack() as stack:
        stack.enter_context(patch.object(m, "denoise_step", traced_step))
        stack.enter_context(patch.object(policy, "prepare_images",
                                         return_value=([obs["image"].bfloat16()], [obs["image_mask"]])))
        stack.enter_context(patch.object(policy, "prepare_state", return_value=obs["state"].bfloat16()))
        raw = {}
        sample = m.sample_actions

        def traced_sample(*args, **kwargs):
            raw["flow"] = sample(*args, **kwargs)
            return raw["flow"]

        stack.enter_context(patch.object(m, "sample_actions", traced_sample))
        batch = {OBS_LANGUAGE_TOKENS: obs["language_tokens"], OBS_LANGUAGE_ATTENTION_MASK: obs["language_mask"]}
        actions = policy._get_action_chunk(batch, noise=obs["noise"])
    if len(steps) != m.config.num_steps or actions.shape != (len(obs["state"]), m.config.chunk_size,
                                                             policy.config.action_feature.shape[0]):
        raise ValueError("incomplete action trajectory")
    if not torch.isfinite(actions).all():
        raise ValueError("nonfinite policy actions")
    dataset_actions = postprocess(actions)
    if dataset_actions.shape != actions.shape or not torch.isfinite(dataset_actions).all():
        raise ValueError("invalid postprocessed action trajectory")
    saved = {"flow": raw["flow"].contiguous(), "policy_actions": actions.contiguous().clone(),
             "dataset_actions": dataset_actions.contiguous().clone()}
    save_file(saved, str(output / "actions.safetensors"))
    return {"steps": len(steps), "actions_shape": list(actions.shape), "action_domain": "normalized policy output and unnormalized dataset actions",
            "dataset_actions_sha256": tensor_digest(dataset_actions),
            "actions_sha256": tensor_digest(actions), "flow_sha256": tensor_digest(raw["flow"]),
            "artifact_sha256": digest(output / "actions.safetensors")}


def dataset_postprocessor(policy, dataset, provenance):
    from lerobot.configs import FeatureType
    from lerobot.policies.smolvla import make_smolvla_pre_post_processors
    from lerobot.utils.feature_utils import dataset_to_policy_features

    expected = {item["path"]: item["sha256"] for item in provenance["provenance"]["dataset"]["source_files"]}
    for file in ("meta/info.json", "meta/stats.json"):
        if digest(dataset / file) != expected[file]:
            raise ValueError(f"dataset {file} differs from the observation's recorded source")
    cfg = policy.config
    features = dataset_to_policy_features(json.loads((dataset / "meta/info.json").read_text())["features"])
    cfg.input_features = {name: f for name, f in features.items() if f.type is not FeatureType.ACTION}
    cfg.output_features = {name: f for name, f in features.items() if f.type is FeatureType.ACTION}
    stats = json.loads((dataset / "meta/stats.json").read_text())
    _, postprocessor = make_smolvla_pre_post_processors(cfg, stats)
    return postprocessor


@torch.inference_mode()
def main(args):
    exporter(args.exporter)
    from eval_policy import load_policy
    from mxu.accum_backends import get_accumulator
    from quant_modes import quantize

    args.output.mkdir(parents=True, exist_ok=False)
    provenance = json.loads(args.input_provenance.read_text())
    if digest(args.observation) != provenance["output_sha256"]:
        raise ValueError("observation differs from its provenance")
    with np.load(args.observation, allow_pickle=False) as data:
        obs = {k: torch.from_numpy(data[k]) for k in data.files}
    for k, value in obs.items():
        array = value.numpy()
        prefix = array.dtype.str + "\0" + ",".join(map(str, array.shape)) + "\0"
        if hashlib.sha256(prefix.encode("ascii") + array.tobytes()).hexdigest() != provenance["arrays"][k]["sha256"]:
            raise ValueError(f"observation field {k} differs from its provenance")
    checkpoint = args.checkpoint.resolve()
    policy, cfg = load_policy(str(checkpoint), "cpu", torch.bfloat16, no_compile=True)
    policy.requires_grad_(False)
    postprocess = dataset_postprocessor(policy, args.dataset, provenance)
    executor = None
    if args.mode == "device":
        from atlas_mlir_native.model_executor import ModelExecutor
        executor = ModelExecutor(args.spec, args.cache)
    deployed = args.mode != "bf16"
    profile = quantize(policy, "reference_hw", options={"mxu": "ipt", "mxu_impl": "torch",
                                                        "crosscheck": "off"}) if deployed else {}
    with (args.output / "dispatch.jsonl").open("w") as ledger:
        route = Dispatcher(executor, get_accumulator("ipt", "torch") if deployed else None, ledger)
        owners = bind_products(policy, route) if deployed else []
        setup = {"mode": args.mode, "exporter_revision": EXPORTER_REVISION, "profile": profile,
                 "owners": owners, "checkpoint": str(checkpoint), "model_sha256": digest(checkpoint / "model.safetensors"),
                 "checkpoint_key_repair": policy.checkpoint_key_repair, "config_sha256": digest(checkpoint / "config.json"),
                 "observation_sha256": provenance["output_sha256"], "observation_source": provenance["source_label"],
                 "expected_denoise_steps": cfg.num_steps, "chunk_size": cfg.chunk_size, "software": {
                     name: metadata.version(name) for name in ("torch", "lerobot", "transformers", "numpy")}}
        write(args.output / "setup.json", setup)
        print(f"{len(owners)} selected product sites; starting {args.mode} trajectory", flush=True)
        summary = trajectory(policy, obs, route, args.output, postprocess)
    if deployed and (len(route.calls) != cfg.num_steps + 1 or not route.calls["prefix"]):
        raise ValueError("missing live dispatches in a phase")
    summary.update({"mode": args.mode, "calls_by_phase": route.calls, "dispatch_sha256": digest(args.output / "dispatch.jsonl"),
                    "steps_sha256": digest(args.output / "steps.json"), "setup_sha256": digest(args.output / "setup.json")})
    if executor:
        summary["execution"] = executor.receipt()
        executor.close()
    write(args.output / "result.json", summary)
    print(f"{args.mode}: {summary['steps']} steps, dataset actions {summary['actions_shape']}, "
          f"sha256 {summary['dataset_actions_sha256']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["bf16", "reference", "device"], required=True)
    for arg in ("dataset", "checkpoint", "exporter", "observation", "input-provenance", "output"):
        ap.add_argument("--" + arg, required=True, type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--spec", type=Path)
    args = ap.parse_args()
    if args.mode == "device" and (args.cache is None or args.spec is None):
        ap.error("device execution requires --cache and --spec")
    main(args)
