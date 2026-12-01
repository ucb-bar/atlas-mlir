"""Identity checks for the wheel and its pinned compiler dependencies."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import unquote, urlparse

from . import toolchain


def install_urls(requirements):
    """Read pinned source URLs from the install requirements."""
    urls = {}
    for requirement in requirements:
        name, _, url = requirement.partition("@")
        name = re.split(r"[\s\[]", name.strip(), maxsplit=1)[0]
        if name in ("merlin", "m2m"):
            if name in urls:
                raise toolchain.ToolchainError(f"atlas-mlir requires {name} more than once")
            urls[name] = url.split(";")[0].strip()
            if not re.search(r"[0-9a-f]{40}", urls[name]):
                raise toolchain.ToolchainError(f"atlas-mlir must pin {name} to a commit")
    if not {"merlin", "m2m"} <= urls.keys():
        raise toolchain.ToolchainError("atlas-mlir must require pinned Merlin and m2m URLs")
    return urls


def _requirements(extra="capture"):
    """pyproject.toml is the one pin authority; an installed wheel carries it as Requires-Dist."""
    if (toolchain.PACKAGE / "build-record.json").is_file():
        requirements = metadata.requires("atlas-mlir") or []
        return [requirement for requirement in requirements
                if ";" not in requirement or requirement.partition(";")[2].strip()
                in (f'extra == "{extra}"', f"extra == '{extra}'")]
    project = tomllib.loads((toolchain.SOURCE_ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    return [*project["dependencies"], *extras[extra]]


INSTALL_URLS = install_urls(_requirements())
OOT_XDSL = "0.72.0"
CAPTURE_XDSL = "0.68.0"
OOT_EXPORTER = "eea3faeedf42bf48673a353e86424443fd7990f4"
PINS = {
    **{name: re.search(r"[0-9a-f]{40}", url).group() for name, url in INSTALL_URLS.items()},
    "atlas-torchao": "6400f1258dadc7c14ce623320062adda42cd826f",
    "npu-model": "b97b2f5a97e432141c4ef8504bec396651d77a8f",
}


def _git(path, *args):
    if args[0] == "status":
        args = (*args, "--ignore-submodules=all", "--", ".",
                ":(exclude,icase)*hammer*", ":(exclude,icase)*vlsi*",
                ":(exclude,icase)*tstech16c*", ":(exclude,icase)*tstech16i*")
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(path), *args],
                                   text=True, stderr=subprocess.DEVNULL).strip()


def _uses_oot():
    try:
        return metadata.version("xdsl") == OOT_XDSL
    except metadata.PackageNotFoundError:
        return False


def _exporter_pin():
    return OOT_EXPORTER if _uses_oot() else PINS["atlas-torchao"]


def dependency_record(name, *, required=True):
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        if required:
            raise toolchain.ToolchainError(f"{name} is missing; install the pinned compiler dependencies")
        return None
    result = {"version": dist.version}
    if name in PINS:
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        revision = direct.get("vcs_info", {}).get("commit_id")
        url = INSTALL_URLS.get(name)
        expected = PINS[name]
        if name in INSTALL_URLS and _uses_oot():
            url = install_urls(_requirements("oot"))[name]
            expected = re.search(r"[0-9a-f]{40}", url).group()
        if name == "merlin" and direct.get("url") == url:
            archive_hash = direct.get("archive_info", {}).get("hashes", {}).get("sha256")
            if not archive_hash:
                raise toolchain.ToolchainError("Merlin archive installation lacks a content hash")
            revision = expected
            result["archive_sha256"] = archive_hash
        if direct.get("dir_info", {}).get("editable"):
            root = Path(unquote(urlparse(direct["url"]).path))
            revision = _git(root, "rev-parse", "HEAD")
            module = {"npu-model": "npu_model"}.get(name, name)
            spec = importlib.util.find_spec(module)
            if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(root):
                raise toolchain.ToolchainError(f"imported {name} is outside its pinned editable checkout")
            if _git(root, "status", "--porcelain", "--untracked-files=no"):
                raise toolchain.ToolchainError(f"{name} checkout has tracked changes")
        if revision != expected:
            raise toolchain.ToolchainError(f"{name} must be installed from commit {expected}; found {revision}")
        result["revision"] = revision
    return result


def unique_plugins():
    for group, name in (("merlin.native_target_compilers", "atlas"),
                        ("m2m.quantization_adapters", "atlas_fp8")):
        entries = [e for e in metadata.entry_points(group=group) if e.name == name]
        if len(entries) != 1 or entries[0].dist.metadata["Name"] != "atlas-mlir":
            raise toolchain.ToolchainError(f"expected one {group}:{name} owned by atlas-mlir; "
                "remove the legacy atlas-mlir-native-support / atlas-m2m-adapter installations")


def build_record():
    record_path = toolchain.PACKAGE / "build-record.json"
    if not record_path.is_file():
        root = toolchain.SOURCE_ROOT
        try:
            return {"kind": "source-checkout", "revision": _git(root, "rev-parse", "HEAD"),
                    "dirty": bool(_git(root, "status", "--porcelain", "--untracked-files=no"))}
        except subprocess.CalledProcessError as error:
            raise toolchain.ToolchainError("wheel build record is missing") from error
    record = json.loads(record_path.read_text())
    for name, expected in record["files"].items():
        path = toolchain.PACKAGE / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise toolchain.ToolchainError(f"packaged file hash mismatch: {name}; reinstall atlas-mlir")
    return record


def environment_record(*, capture=False) -> dict:
    """Authenticate the installed compiler and its dependencies, including the exporter pin for capture."""
    unique_plugins()
    # Merlin pins z3-solver because buffer placement counts its work.
    names = ["merlin", "xdsl", "numpy", "safetensors", "z3-solver"]
    if capture:
        names += ["m2m", "torch"]
    dependencies = {name: dependency_record(name) for name in names}
    xdsl = dependencies["xdsl"]["version"]
    if xdsl not in (CAPTURE_XDSL, OOT_XDSL):
        raise toolchain.ToolchainError(f"install the pinned xDSL {CAPTURE_XDSL} or {OOT_XDSL} compiler stack")
    record = {"atlas": build_record(), "dependencies": dependencies}
    if capture:
        versions = ("2.10.0+cpu", "2.11.0+cpu") if xdsl == OOT_XDSL else ("2.11.0+cpu",)
        if dependencies["torch"]["version"] not in versions:
            raise toolchain.ToolchainError(f"capture requires {' or '.join(versions)} from the PyTorch CPU index")
        record["atlas-torchao"] = {"revision": _exporter_pin()}
    return record
