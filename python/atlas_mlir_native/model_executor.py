"""Run a logical FP8 contraction through compiled Atlas images on the functional NPU model."""

from __future__ import annotations

from dataclasses import asdict
import fcntl
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import numpy as np
import torch

from atlas_mlir.toolchain import bin_dir, data_root
from atlas_mlir_native.tile_abi import MAPPING, TileABI

ROOT = data_root().resolve()


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _source_files(root, suffix):
    restricted = ("hammer", "vlsi", "tstech16c", "tstech16i")
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = [name for name in subdirs if not any(word in name.lower() for word in restricted)]
        for name in files:
            if name.endswith(suffix) and not any(word in name.lower() for word in restricted):
                path = Path(directory) / name
                if not path.is_symlink():
                    yield path


def _compiler_inputs():
    """Hash the Python lowering sources, policy, and native binaries used to build these images."""
    import merlin
    import m2m

    binaries = bin_dir(ROOT)
    inputs = {"torch": str(torch.__version__), "xdsl": version("xdsl")}
    for package in (merlin, m2m):
        tree = Path(package.__file__).resolve().parent
        files = sorted(_source_files(tree, ".py"))
        entries = {str(path.relative_to(tree)): _digest(path) for path in files}
        inputs[package.__name__] = sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    for name in ("atlas-opt", "atlas-emit"):
        inputs[name] = _digest(binaries / name)
    module_root = Path(__file__).resolve().parent
    for name in ("model_executor.py", "mxu1_capture.py", "tile_abi.py", "tile_groups.py"):
        inputs[f"python/atlas_mlir_native/{name}"] = _digest(module_root / name)
    sources = [
        ROOT / "tools/compile.py",
        ROOT / "merlin-oot.json",
        *sorted(_source_files(ROOT / "global-opt", ".json")),
    ]
    for path in sources:
        inputs[str(path.resolve().relative_to(ROOT))] = _digest(path)
    return inputs


def _compile(design, geometry, panels, seeded, dest, *, root=ROOT, onchip=False, groups=1, activation_rows=None, compact_results=False, packed_inputs=False, matrices=1, relative_literals=False, shared_weights=False, banked_staging=False, trim_prefills=False, pack_activation_rows=False, reset_output_offset=0, continuation_frame=None):
    from m2m import convert
    from m2m.inspect import census
    from m2m.bundle import write_manifest, write_program, validate_bundle
    from m2m.contract_tile import tile
    from merlin.oot.grading.probe import compile as oot_compile
    from merlin.oot.repository.hooks import lower
    from atlas_mlir_native.mxu1_capture import recipe, register_tile
    from atlas_mlir_native.tile_groups import EXTENDED_MAX_PANELS, GROUPS, IMAGE_POLICY, MAX_PANELS

    if continuation_frame is not None and (
            type(continuation_frame) is not int or continuation_frame not in (0, 1) or not seeded
            or not packed_inputs or groups <= 1 or matrices != 1 or activation_rows is not None or onchip):
        raise ValueError("continuation frames require packed, full-row, single-matrix grouped seeds in DDR")
    if shared_weights and matrices == 1:
        raise ValueError("shared attention weights require multiple query matrices")
    if matrices != 1 and (matrices not in (2, 4) or groups % matrices or groups // matrices < 2 or seeded):
        raise ValueError("a batched image requires independent reset matrices with grouped outputs")
    if (groups not in GROUPS or panels < 1 or groups > geometry.output_slots
            or (packed_inputs and groups == 1) or panels > geometry.group_panel_capacity(groups, seeded, packed_inputs, matrices)
            or groups > 1 and panels > (EXTENDED_MAX_PANELS if packed_inputs else MAX_PANELS)):
        raise ValueError("tile group exceeds the bounded native ABI")

    if activation_rows is not None and (groups == 1 or not 0 < activation_rows < geometry.tile_m):
        raise ValueError("short activation panels require a grouped image with a partial M tile")

    if pack_activation_rows and (not packed_inputs or activation_rows is None):
        raise ValueError("packed activation rows require packed FP8 slots and a known partial M tile")
    if compact_results and activation_rows is None:
        raise ValueError("compact result rows require a known partial activation extent")

    weight_tiles = groups // matrices if shared_weights else groups
    activation_panels = matrices * panels
    identity = register_tile(design)

    class Block(torch.nn.Module):
        def forward(self, *args):
            if groups > 1:
                outputs = []
                for group in range(groups):
                    partial = args[activation_panels + groups * panels + group] if seeded else None
                    matrix = group // (groups // matrices)
                    for k in range(panels):
                        partial = tile(args[matrix * panels + k], args[activation_panels + (group % weight_tiles) * panels + k], *identity, partial)
                    outputs.append(partial)
                return tuple(outputs)
            partial = args[-1] if seeded else None
            for k in range(panels):
                partial = tile(args[2 * k], args[2 * k + 1], *identity, partial)
            return partial

    # Runtime inputs are bound by the image ABI. The zero inputs here are used only
    # to capture the program's static signature and independently known zero golden.
    lhs = torch.zeros(geometry.tile_m, geometry.tile_k, dtype=torch.float8_e4m3fn)
    rhs = torch.zeros(geometry.tile_n, geometry.tile_k, dtype=torch.float8_e4m3fn)
    zero = torch.zeros(geometry.tile_m, geometry.tile_n, dtype=torch.bfloat16)
    args = (tuple(x.clone() for _ in range(panels) for x in (lhs, rhs))
            if groups == 1 else tuple(lhs.clone() for _ in range(activation_panels))
            + tuple(rhs.clone() for _ in range(weight_tiles * panels)))
    args += tuple(zero.clone() for _ in range(groups)) if seeded else ()
    ep = torch.export.export(Block(), args)
    bundle = dest / "bundle"
    bundle.mkdir(parents=True)
    torch.export.save(ep, bundle / "export.pt2")
    captured = convert(ep, args)
    if captured.opaque_calls:
        raise ValueError(f"opaque operations in model2MLIR tile program: {captured.opaque_calls}")
    entry = write_program(
        bundle / "programs" / "tile",
        mlir_text=captured.mlir_text,
        arguments=captured.arguments,
        outputs=[zero.clone() for _ in range(groups)],
    )
    (bundle / "workload.toml").write_text('name = "contract"\n')
    policy = recipe(design)
    policy_path = bundle / "recipe.json"
    policy_path.write_text(json.dumps(policy, sort_keys=True))
    write_manifest(
        bundle,
        {
            "format": "as_authored",
            "workload": {
                "name": "contract",
                "params": {},
                "config_sha256": _digest(bundle / "workload.toml"),
            },
            "m2m": {},
            "environment": {},
            "ir": {"level": "linalg-on-tensors", "form": "generic"},
            "programs": [
                {
                    "name": "tile",
                    "dir": "programs/tile",
                    **entry,
                    "quantization": None,
                    "census": census(captured.module),
                    "aten_ops": captured.aten_ops,
                    "original_aten_sites": captured.original_aten_sites,
                    "deployed_aten_sites": captured.original_aten_sites,
                }
            ],
            "bindings": [],
            "quantization": {
                "recipe": {"path": "recipe.json", "sha256": _digest(policy_path), "schema": policy["schema"]}
            },
        },
    )
    validate_bundle(bundle)
    lowered = dest / "lowered"
    result = lower(root, bundle, [design], lowered, check_level="none")
    if not result["ok"] or result["programs"]["tile"]["forms"] != {"dispatch_tile": panels * groups}:
        raise ValueError("OOT did not place all the source contractions")
    context = lowered / "tile/context.json"
    if onchip or groups > 1:
        record = json.loads(context.read_text())
        if onchip:
            record["atlas_placement"] = "onchip"
        if groups > 1:
            record["atlas_image_policy"] = IMAGE_POLICY
            if trim_prefills:
                record["atlas_trim_dma_prefills"] = True
            if banked_staging:
                record["atlas_banked_dma_staging"] = True
            if relative_literals:
                record["atlas_relative_scalar_literals"] = True
            if reset_output_offset:
                record["atlas_reset_output_offset"] = reset_output_offset
            if continuation_frame is not None:
                record["atlas_continuation_frame"] = dict(index=continuation_frame,
                                                         seed_offset=(groups + matrices) * panels * geometry.register_bytes)
            if pack_activation_rows:
                record["atlas_pack_activation_rows"] = True
            if packed_inputs:
                record["atlas_packed_inputs"] = True
            if activation_rows is not None:
                record["atlas_activation_prefix"] = dict(slots=activation_panels, rows=activation_rows)
                if compact_results:
                    record["atlas_compact_results"] = True
        context.write_text(json.dumps(record, indent=2) + "\n")
    oot_compile(root, lowered / "tile/interface.mlir", dest / "compiled", context=context)


class ModelExecutor:
    def __init__(self, spec, cache_dir):
        from merlin.contracts import load_design

        self.design = load_design(spec)
        self.geometry = TileABI.selected(
            self.design, bin_dir(ROOT)
        )
        self.root = Path(cache_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._images = {}
        self._runs = []
        self._process = None
        self._compiler = None
        self._connection = threading.RLock()

    def _image(self, count, seeded):
        key = (count, seeded)
        if key not in self._images:
            if self._compiler is None:
                self._compiler = _compiler_inputs()
            compiler_key = sha256(json.dumps(self._compiler, sort_keys=True).encode()).hexdigest()
            namespace = self.root / compiler_key
            namespace.mkdir(exist_ok=True)
            dest = namespace / f"{self.design.sha256}-k{count}-seed{int(seeded)}"
            with (namespace / (dest.name + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not (dest / "ready.json").is_file():
                    dest.mkdir(exist_ok=True)
                    # A failed compilation is not reusable. Preserve its diagnostic files.
                    attempt = Path(tempfile.mkdtemp(prefix="build-", dir=dest))
                    _compile(self.design, self.geometry, count, seeded, attempt)
                    ready = {
                        "build": attempt.name,
                        "compiler": self._compiler,
                        "image": _digest(attempt / "compiled/program.bin"),
                        "abi": _digest(attempt / "compiled/abi.json"),
                    }
                    pending = dest / "ready.next"
                    pending.write_text(json.dumps(ready, sort_keys=True))
                    pending.replace(dest / "ready.json")
                entry = json.loads((dest / "ready.json").read_text())
                if entry["compiler"] != self._compiler:
                    raise ValueError("image build does not match selected compiler")
                compiled = dest / entry["build"] / "compiled"
                if (
                    _digest(compiled / "program.bin") != entry["image"]
                    or _digest(compiled / "abi.json") != entry["abi"]
                ):
                    raise ValueError("compiled NPU model image or ABI changed")
                if json.loads((compiled / "abi.json").read_text())["geometry"] != asdict(self.geometry):
                    raise ValueError("compiled ABI geometry differs from the selected mapping")
            self._images[key] = compiled
        return self._images[key]

    def contract(self, lhs_codes, rhs_codes):
        # The line-oriented service has one outstanding invocation at a time.
        with self._connection:
            return self._contract(lhs_codes, rhs_codes)

    def _contract(self, lhs_codes, rhs_codes):
        values = [lhs_codes, rhs_codes]
        if any(
            not isinstance(x, torch.Tensor) or x.dtype != torch.uint8 or x.device.type != "cpu" or x.ndim != 2
            for x in values
        ):
            raise ValueError("expected rank-two CPU tensors containing FP8 bytes")
        m, k = lhs_codes.shape
        n, rk = rhs_codes.shape
        if k != rk or min(m, n, k) < 1:
            raise ValueError("invalid contraction shape")
        # Inspect actual code bytes. The selected contract admits positive zero
        # and finite normal E4M3 values, with NaN, subnormals and -0 refused.
        allowed = np.zeros(256, dtype=bool)
        for lo, hi in self.design.reduction_policy(MAPPING)["encoding"]["admitted_codes"]:
            allowed[lo : hi + 1] = True
        arrays = [x.contiguous().numpy() for x in values]
        if any(not allowed[x].all() for x in arrays):
            raise ValueError("operand bytes are outside the selected FP8 contract")
        images = [str(self._image(count, seeded)) for count, seeded in self.geometry.segments(k)]
        if self._process is None:
            python = os.environ.get("ATLAS_MODEL_CHECKER_PYTHON") or os.environ["NPU_PYTHON"]
            self._process = subprocess.Popen(
                [python, str(ROOT / "tools/run_model_images.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        with tempfile.TemporaryDirectory(dir=self.root, prefix="invocation-") as tmp:
            root = Path(tmp)
            for name, array in zip(("lhs", "rhs"), arrays, strict=True):
                np.save(root / (name + ".npy"), array)
            self._process.stdin.write(json.dumps({"directory": tmp, "images": images}) + "\n")
            self._process.stdin.flush()
            reply = self._process.stdout.readline()
            if not reply:
                code = self._process.poll()
                self.close()
                raise RuntimeError(f"Atlas functional model exited ({code})")
            record = json.loads(reply)
            if "error" in record:
                self.close()
                raise RuntimeError(record["error"])
            out = np.load(root / "output.npy", allow_pickle=False)
            if (
                record["mkn"] != [m, k, n]
                or record["operand_sha256"] != [sha256(x.tobytes()).hexdigest() for x in arrays]
                or record["image_directories"] != images
            ):
                raise ValueError("model reply differs from the submitted contraction")
            if (
                out.shape != (m, n)
                or out.dtype != np.uint16
                or record["output_sha256"] != sha256(out.tobytes()).hexdigest()
            ):
                raise ValueError("invalid NPU model output")
            self._runs.append(record)
            return torch.from_numpy(out).view(torch.bfloat16)

    def receipt(self):
        return {
            "engine": "npu_model physical instruction exec, batched independent functional states",
            "design_sha256": self.design.sha256,
            "tile_abi": asdict(self.geometry),
            "contractions": len(self._runs),
            "calls": list(self._runs),
        }

    def close(self):
        with self._connection:
            if self._process is not None:
                try:
                    self._process.stdin.close()
                except BrokenPipeError:
                    pass
                self._process.stdout.close()
                self._process.wait()
                self._process = None
