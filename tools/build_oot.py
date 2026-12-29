"""Build the native tools used by the Merlin OOT manifest."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    external = os.environ.get("ATLAS_OOT_BIN_DIR")
    if external:
        binaries = Path(external)
        for tool in ("atlas-opt", "atlas-emit"):
            if not os.access(binaries / tool, os.X_OK):
                raise SystemExit(f"missing executable {binaries / tool}")
    else:
        build = ROOT / "build"
        if not (build / "CMakeCache.txt").is_file():
            configure = ["cmake", "-G", "Ninja", "-S", str(ROOT), "-B", str(build),
                         "-DCMAKE_BUILD_TYPE=Release", "-DATLAS_ENABLE_TESTS=OFF"]
            if mlir := os.environ.get("MLIR_DIR"):
                configure.append(f"-DMLIR_DIR={mlir}")
            subprocess.run(configure, check=True)
        subprocess.run(["cmake", "--build", str(build), "--target", "atlas-opt", "atlas-emit"],
                       check=True)
