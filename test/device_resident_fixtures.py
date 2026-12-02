"""Small SmolVLA flow application fixtures for device-resident buffer work.

Each fixture is an exact source slice of a compiled flow application: the
selected regions' computations, their typed boundary inputs and every value
escaping the slice. Fixtures are extracted once from a compiler publication
(``source-request.json`` plus ``selected-plan.json``) and stored as ordinary
``KernelRequest`` records with the application precision policy. Parameter
values are not stored; tests generate deterministic in-domain values.

Usage (extraction only):
    python device_resident_fixtures.py <compiled-application> <staged-inputs>
"""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "device_resident"

# Selected region IDs of the flow-v7 publication (first action-expert MLP and
# the following RMS normalization). The IDs are recorded with the fixture and
# re-checked against the source plan when extracting.
FIXTURE_REGIONS = {
    # exact f32->bf16 -> activation quantizer -> already-quantized linear -> bias add
    "quantized_linear": ("region_192", "region_193", "region_195", "region_196"),
    # quantize -> linear -> bias -> SiLU-family math -> quantize -> linear -> bias
    "mlp": ("region_198", "region_199", "region_201", "region_202", "region_203",
            "region_205", "region_206", "region_208", "region_209"),
    # square -> row reduction -> math -> layouts -> scale -> rsqrt -> product -> weight
    "norm": ("region_213", "region_214", "region_215", "region_216", "region_217",
             "region_218", "region_219", "region_220", "region_221"),
}


def extract(compiled: Path, staged: Path, name: str) -> dict:
    from merlin.compile.semantic_regions import extract_semantic_region
    from merlin.semantic_compiler.model import KernelRequest

    source = KernelRequest.from_record(json.loads((compiled / "source-request.json").read_text()))
    plan = json.loads((compiled / "selected-plan.json").read_text())
    pure = [node.id for node in source.nodes if node.effect == "pure"]
    selected = {row["id"]: row for row in plan["selected"]}
    keys = tuple(pure[index] for region in FIXTURE_REGIONS[name] for index in selected[region]["nodes"])
    region = extract_semantic_region(source, keys)
    policy = json.loads((staged / "precision-policy.json").read_text())
    return {
        "schema": "atlas.device_resident_fixture.v1",
        "name": name,
        "regions": list(FIXTURE_REGIONS[name]),
        "flow_request_digest": source.digest(),
        "precision_policy": policy,
        "source": region.record(),
    }


def load(name: str):
    """Return ``(source, policy)`` for a stored fixture."""
    from merlin.semantic_compiler.model import KernelRequest

    record = json.loads((FIXTURE_ROOT / f"{name}.json").read_text())
    if record.get("schema") != "atlas.device_resident_fixture.v1":
        raise ValueError("unknown device-resident fixture schema")
    return KernelRequest.from_record(record["source"]), record["precision_policy"]


# FP8 E4M3 codes the already-quantized intake admits: zero and finite normals
# with exponent field 1..15, both signs (no subnormals, no NaN encodings).
FP8_CODES = np.array([0] + list(range(8, 127)) + list(range(136, 255)), dtype=np.uint8)


def abi_types(source, interface: dict) -> list[dict]:
    """Input dtypes/shapes of a generated ABI; source-float ABIs are all f32."""
    if "input_types" in interface:
        return interface["input_types"]
    return [{"shape": list(source.node(key).type.shape), "dtype": "f32"} for key in interface["inputs"]]


def output_types(source, interface: dict) -> list[dict]:
    if "output_types" in interface:
        return interface["output_types"]
    return [{"shape": list(source.node(key).type.shape), "dtype": "f32"} for key in interface["outputs"]]


def inputs_for(source, interface: dict, seed: int = 0, *, exponents: dict[str, int] | None = None) -> list[np.ndarray]:
    """Deterministic in-domain values for each input of a generated application ABI.

    f32 activations are N(0, 0.5); i8 values are admitted FP8 codes; i32 scalars
    are weight exponents (default -12, the flow's MLP scale, unless supplied); i1 values are all true.
    """
    rng = np.random.default_rng(seed)
    exponents = exponents or {}
    values = []
    for key, spec in zip(interface["inputs"], abi_types(source, interface), strict=True):
        shape, dtype = tuple(spec["shape"]), spec["dtype"]
        if dtype == "f32":
            value = (rng.standard_normal(shape) * 0.5).astype(np.float32)
        elif dtype == "i8":
            value = rng.choice(FP8_CODES, size=shape).astype(np.uint8)
        elif dtype == "i32":
            value = np.full(shape, exponents.get(key, -12), dtype=np.int32)
        elif dtype == "i1":
            value = np.ones(shape, dtype=np.bool_)
        else:
            raise ValueError(f"no fixture generator for {dtype}")
        values.append(np.array(value, order="C"))  # keeps 0-d scalars 0-d
    return values


def main() -> None:
    compiled, staged = map(Path, sys.argv[1:3])
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    for name in FIXTURE_REGIONS:
        record = extract(compiled, staged, name)
        data = (json.dumps(record, sort_keys=True, indent=1) + "\n").encode()
        (FIXTURE_ROOT / f"{name}.json").write_bytes(data)
        print(name, len(record["source"]["nodes"]), sha256(data).hexdigest())


if __name__ == "__main__":
    main()
