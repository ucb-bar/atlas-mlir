"""Import each compiler module from the checkout used by CTest."""
from importlib import import_module
from pathlib import Path


def main():
    from atlas_mlir.torchao import activate

    activate()
    root = Path(__file__).resolve().parents[1] / "python"
    sources = sorted(root.rglob("*.py"))
    if not sources:
        raise RuntimeError(f"no Python sources under {root}")
    for source in sources:
        parts = source.relative_to(root).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        module = import_module(name)
        if Path(module.__file__).resolve() != source:
            raise ImportError(f"{name} loaded from {module.__file__}, expected {source}")
    print(f"Imported {len(sources)} compiler modules")


if __name__ == "__main__":
    main()
