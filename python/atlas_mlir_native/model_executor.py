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
import sys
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
    for name in ("device_image.py", "model_executor.py", "mxu1_capture.py", "tile_abi.py"):
        inputs[f"python/atlas_mlir_native/{name}"] = _digest(module_root / name)
    sources = [
        ROOT / "tools/compile.py",
        ROOT / "tools/check_delay_floors.py",
        ROOT / "tools/check_program_decode.py",
        ROOT / "merlin-oot.json",
        *sorted(_source_files(ROOT / "global-opt", ".json")),
    ]
    for path in sources:
        inputs[str(path.resolve().relative_to(ROOT))] = _digest(path)
    return inputs


def _compile(design, geometry, panels, seeded, dest, *, root=ROOT, onchip=False, readout=None, load_sides=0,
             tile_count=1, rows=1, mapping=MAPPING):
    from m2m import convert
    from m2m.inspect import census
    from m2m.bundle import write_manifest, write_program, validate_bundle
    from m2m.contract_tile import tile
    from merlin.oot.grading.probe import compile as oot_compile
    from merlin.oot.repository.forms import forms_of
    from merlin.oot.repository.hooks import lower
    from atlas_mlir_native.mxu1_capture import recipe, register_tile

    identity = register_tile(design, mapping)

    if type(rows) is not int or rows < 1 or rows > 1 and seeded:
        raise ValueError("independent output tiles require a positive count and unseeded accumulation")

    class Block(torch.nn.Module):
        def forward(self, *args):
            partial = args[-1] if seeded else None
            for k in range(panels):
                partial = tile(args[2 * k], args[2 * k + 1], *identity, partial)
            return partial

    class Rows(torch.nn.Module):
        # Each panel's operands are the activations of every output tile, then
        # their one shared weight. Every tile starts its own accumulation.
        def forward(self, *args):
            partials = [None] * rows
            for k in range(panels):
                weight = args[(rows + 1) * k + rows]
                for r in range(rows):
                    partials[r] = tile(args[(rows + 1) * k + r], weight, *identity, partials[r])
            return tuple(partials)

    # Runtime inputs are bound by the image ABI. The zero inputs here are used only
    # to capture the program's static signature and independently known zero golden.
    lhs = torch.zeros(geometry.tile_m, geometry.tile_k, dtype=torch.float8_e4m3fn)
    rhs = torch.zeros(geometry.tile_n, geometry.tile_k, dtype=torch.float8_e4m3fn)
    zero = torch.zeros(geometry.tile_m, geometry.tile_n, dtype=torch.bfloat16)
    if rows == 1:
        args = tuple(x.clone() for _ in range(panels) for x in (lhs, rhs)) + ((zero,) if seeded else ())
    else:
        args = tuple(x.clone() for _ in range(panels) for x in (*(lhs,) * rows, rhs))
    ep = torch.export.export(Block() if rows == 1 else Rows(), args)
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
        outputs=[zero.clone() for _ in range(rows)],
    )
    (bundle / "workload.toml").write_text('name = "contract"\n')
    policy = recipe(design, mapping)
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
    interface = lowered / "tile/interface.mlir"
    forms = forms_of(interface.read_text())
    if (not result["ok"] or result["programs"]["tile"]["forms"] != {"dispatch_tile": len(forms)}
            or [name for form in forms for name in form.get("mappings", [form["mapping"]])] != [mapping] * (panels * rows)):
        raise ValueError("OOT did not place all the source contractions")
    context = lowered / "tile/context.json"
    if onchip or readout is not None:
        record = json.loads(context.read_text())
        if onchip:
            record["atlas_placement"] = "onchip"
        if readout is not None:
            record["atlas_authored_readout"] = readout
            record["atlas_load_sides"] = load_sides
            record["atlas_tile_count"] = tile_count
        context.write_text(json.dumps(record, indent=2) + "\n")
    oot_compile(root, interface, dest / "compiled", context=context)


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
            python = os.environ.get("ATLAS_MODEL_CHECKER_PYTHON", sys.executable)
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
            "engine": "penguin-perfmodel physical image execution, one launch per image",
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
