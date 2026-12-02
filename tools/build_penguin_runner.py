#!/usr/bin/env python3
"""Build the benchmark adapter against a pinned, clean Penguin source checkout."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

PIN = "8781c5940ef08d3f6243208c319c60042227e69b"
SOURCE = Path(__file__).with_name("penguin_runner.rs")


def build(source, out, libtorch_python=None):
    source, out = source.resolve(), out.resolve()
    commit = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", source, "diff", "HEAD"])
    if commit != PIN or dirty:
        raise ValueError(f"select clean penguin-perfmodel {PIN}; do not change timing or numerics for the benchmark")
    out.mkdir(parents=True, exist_ok=True)
    (out / "src").mkdir(exist_ok=True)
    (out / "src/main.rs").write_bytes(SOURCE.read_bytes())
    # Dependency patches are not transitive; carry upstream's torch-sys patch
    # into this small top-level adapter crate without editing the source checkout.
    manifest = f'''[package]
name = "atlas-penguin-runner"
version = "0.1.0"
edition = "2024"

[dependencies]
npu-model-rs = {{ path = {json.dumps(str(source))}, features = ["rtl-numerics"] }}
torch-sys = "=0.27.0"
serde_json = "=1.0.154"

[patch.crates-io]
torch-sys = {{ path = {json.dumps(str(source / "vendor/torch-sys"))} }}
'''
    (out / "Cargo.toml").write_text(manifest)
    (out / "build.rs").write_text('''fn main() {
    if let Ok(dir) = std::env::var("DEP_TCH_LIBTORCH_LIB") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
''')
    # Reuse the model's dependency build; its source remains unmodified.
    target = source / "target"
    established = (out / "build.json").exists() and (out / "Cargo.lock").exists()
    if not established:
        # Seed transitive versions from upstream instead of resolving a second,
        # newer dependency stack merely because this adapter is a new crate.
        shutil.copy2(source / "Cargo.lock", out / "Cargo.lock")
    command = ["cargo", "build", "--release", "--manifest-path", str(out / "Cargo.toml"),
               "--target-dir", str(target), "-j2"]
    if established:
        command.append("--locked")
    environment = {**os.environ, "NPU_CONFIG": "atlas"}
    libtorch = None
    if libtorch_python is not None:
        # Let torch-sys perform its normal exact-version check against an
        # installed PyTorch; this avoids downloading a second LibTorch copy.
        environment.update(LIBTORCH_USE_PYTORCH="1",
                           PATH=str(libtorch_python.absolute().parent) + os.pathsep + os.environ["PATH"])
        libtorch = subprocess.check_output([libtorch_python, "-c",
                                            "import torch; print(torch.__version__)"], text=True).strip()
    subprocess.run(command, env=environment, check=True)
    binary = out / "atlas-penguin-runner"
    shutil.copy2(target / "release/atlas-penguin-runner", binary)
    record = {"schema": "atlas.penguin-runner-build.v1", "simulator_commit": commit,
              "simulator_source": str(source), "hardware": "atlas", "numerics": "rtl",
              "interlocks": "none", "adapter_sha256": sha256(SOURCE.read_bytes()).hexdigest(),
              "binary_sha256": sha256(binary.read_bytes()).hexdigest(),
              "cargo_lock_sha256": sha256((out / "Cargo.lock").read_bytes()).hexdigest(),
              "libtorch_version": libtorch,
              "upstream_lock_sha256": sha256((source / "Cargo.lock").read_bytes()).hexdigest(),
              "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip()}
    (out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--libtorch-python", type=Path,
                        help="reuse an installed PyTorch 2.15 instead of downloading LibTorch")
    args = parser.parse_args()
    build(args.source, args.out, args.libtorch_python)
