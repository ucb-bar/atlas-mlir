"""Authenticate the pinned Atlas-TorchAO reference profile before importing its modules."""
import hashlib
import json
import sys

SOURCE_REVISION = "6400f1258dadc7c14ce623320062adda42cd826f"
SOURCE_FILES = (
    "algos/__init__.py", "algos/base.py", "mxu/__init__.py", "mxu/accum_backends.py", "mxu/accum_torch.py",
    "reference/__init__.py", "reference/native_fp8.py", "reference/ref_attention.py", "reference/ref_loader.py",
    "reference/ref_numerics.py", "reference/ref_profile.py",
)
SOURCE_DIGEST = "91b18cda38c22f1218dffbc06baf82a9e3b7a18e2439c6cd737ba85e2fa4072b"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authenticate_reference_hw(exporter_root):
    src = (exporter_root / "src").resolve()
    files = {f: sha(src / f) for f in SOURCE_FILES}
    if hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != SOURCE_DIGEST:
        raise ValueError(f"expected the reference_hw sources from atlas-torchao {SOURCE_REVISION}")
    sys.path.insert(0, str(src))
    return files
