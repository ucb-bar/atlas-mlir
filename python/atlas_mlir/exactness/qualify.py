"""Qualify the checker's native dot arithmetic (qualified_native_dot) against the original Python model.

Run by path in the checker's interpreter, with the C compiler the checker will use:

    python qualify.py --model-root NPU_MODEL --model-pin COMMIT --out OUT --cache CACHE [--compiler cc]

It builds the native routine from the files beside this one, compares it bit for bit with npu_model's original
`inner_product_matmul` and `product`, exercises the qualified proxy and its refusals, and writes
OUT/qualification.json, the record `load_qualified_math` accepts. Any difference stops it before that file exists.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def bind_adapter():
    """Load qualified_native_dot from the file beside this one, whatever else is on the import path."""
    spec = importlib.util.spec_from_file_location("exactness_sources", HERE / "sources.py")
    sources = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sources)
    return sources._load("qualified_native_dot", HERE / "qualified_native_dot.py")


def original_sources(model, pin, source_files):
    result = {}
    for name, path in source_files.items():
        relative = path.relative_to(model).as_posix()
        live = path.read_bytes()
        pinned = subprocess.check_output(["git", "-C", str(model), "cat-file", "blob", pin + ":" + relative])
        if live != pinned:
            raise ValueError("original numerical source differs from its pin")
        result[name] = sha256(live).hexdigest()
    return result


def qualify(model, pin, compiler, out, cache):
    if not re.fullmatch(r"[0-9a-f]{40}", pin):
        raise ValueError("the model pin must be a full commit hash")
    head = subprocess.check_output(["git", "-C", str(model), "rev-parse", "HEAD"], text=True).strip()
    if head != pin:
        raise ValueError(f"npu_model checkout is at {head}, not its pin {pin}")
    native = bind_adapter()
    sys.path.insert(0, str(model))
    import torch
    from npu_model.configs import numerics, rtl_math
    source_files = {name: model / ("npu_model/configs/" + name + ".py") for name in ("numerics", "rtl_math")}
    if {name: Path(module.__file__).resolve() for name, module in (("numerics", numerics), ("rtl_math", rtl_math))} != source_files:
        raise ValueError("npu_model was imported from another checkout than --model-root")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    before = original_sources(model, pin, source_files)
    original = numerics.RtlNumerics()
    out.mkdir(parents=True, exist_ok=False)
    candidate = native.candidate_for_qualification(rtl_math.product, cache, compiler)
    identity = native.backend_identity(candidate, original, rtl_math.product, source_files)
    groups, cases = {}, []
    generator = np.random.default_rng(4718599)

    def original_result(a, b, seed):
        aa = torch.from_numpy(np.ascontiguousarray(a)).view(torch.float8_e4m3fn)
        bb = torch.from_numpy(np.ascontiguousarray(b)).view(torch.float8_e4m3fn)
        cc = torch.from_numpy(np.ascontiguousarray(seed)).view(torch.bfloat16)
        return original.inner_product_matmul(aa, bb, cc).contiguous().view(torch.uint16).numpy().copy()

    def compare(name, a, b, seed):
        frozen = [sha256(value.tobytes()).hexdigest() for value in (a, b, seed)]
        expected = original_result(a, b, seed)
        actual = candidate.matmul_codes(a, b, seed)
        if actual.tobytes() != expected.tobytes():
            np.savez(out / "failure.npz", a=a, b=b, seed=seed, actual=actual, expected=expected)
            raise AssertionError("alternate execution differs from original Python: " + name)
        if frozen != [sha256(value.tobytes()).hexdigest() for value in (a, b, seed)]:
            raise AssertionError("alternate execution changed operand bytes")
        cases.append({"case": name, "shape": [a.shape[0], a.shape[1], b.shape[1]],
                      "elements": actual.size, "mismatches": 0})
        return actual

    left = np.repeat(np.arange(256, dtype=np.uint8), 256)
    right = np.tile(np.arange(256, dtype=np.uint8), 256)
    wanted = np.array([(s << 16) | (e << 8) | m for s, e, m in
                       (rtl_math.product(int(a), int(b)) for a, b in zip(left, right, strict=True))], np.uint32)
    if not np.array_equal(candidate.lookup(left, right), wanted) or not np.array_equal(candidate.table, wanted):
        raise AssertionError("exhaustive original product table indexing differs")
    groups["product_table"] = {"status": "PASS", "entries": 65536, "mismatches": 0}
    print(json.dumps({"group": "product_table", "status": "PASS"}), flush=True)

    seed_codes = np.arange(65536, dtype=np.uint16)[None, :]
    vectors = [
        ("zero", np.zeros(32, np.uint8), np.zeros(32, np.uint8)),
        ("unit_cancellation", np.full(32, 0x38, np.uint8), np.tile(np.array([0x38, 0xb8], np.uint8), 16)),
        ("maximum_products", np.full(32, 0x7f, np.uint8), np.full(32, 0x7f, np.uint8)),
        ("mixed_exponents", generator.integers(0, 256, 32, dtype=np.uint8), generator.integers(0, 256, 32, dtype=np.uint8)),
    ]
    for name, a, b in vectors:
        compare("all_seeds_" + name, a[None, :], np.broadcast_to(b[:, None], (32, 65536)).copy(), seed_codes)
        print(json.dumps({"group": "all_seed_codes", "vector": name, "status": "PASS"}), flush=True)
    groups["all_seed_codes"] = {"status": "PASS", "codes": 65536, "vectors": len(vectors), "mismatches": 0}

    for sign in (0, 0x80):
        for small_count in (1, 3):
            a, b = np.zeros((1, 32), np.uint8), np.zeros((32, 1), np.uint8)
            a[0, 0], b[0, 0] = 0x38 ^ sign, 0x38
            a[0, 1:1 + small_count], b[1:1 + small_count, 0] = 0x18 ^ sign, 0x18
            compare(f"rne_tie_sign{sign}_count{small_count}", a, b, np.zeros((1, 1), np.uint16))
        a, b = np.zeros((1, 32), np.uint8), np.zeros((32, 1), np.uint8)
        a[0, :2], b[:2, 0] = [0x40 ^ sign, 0x98 ^ sign], [0x38, 0x18]
        compare("rne_significand_carry_" + str(sign), a, b, np.zeros((1, 1), np.uint16))
    for length in (65, 73, 127, 128, 256, 257):
        compare("int32_wrap_k" + str(length), np.full((1, length), 0x7f, np.uint8),
                np.full((length, 2), 0x7f, np.uint8), np.array([[0, 0x8000]], np.uint16))
    for exponent in (0, 1, 31, 64, 96, 112, 127, 128, 144, 160, 254, 255):
        seed = np.array([[(sign << 15) | (exponent << 7) | fraction for sign in (0, 1) for fraction in (0, 1, 63, 64, 127)]], np.uint16)
        a = np.full((1, 32), 0x38, np.uint8)
        b = np.broadcast_to(np.tile(np.array([0x08, 0x78], np.uint8), 16)[:, None], (32, seed.size)).copy()
        compare("seed_shift_exp" + str(exponent), a, b, seed)
    groups["directed"] = {"status": "PASS", "cases": len(cases) - 4, "mismatches": 0,
                           "scope": "tie parity, significand carry, signed cancellation, shift clipping, flush, saturation, and long-K wrap"}
    print(json.dumps({"group": "directed", "status": "PASS"}), flush=True)

    for case in range(12):
        a = generator.integers(0, 256, (32, 32), dtype=np.uint8)
        b = generator.integers(0, 256, (32, 32), dtype=np.uint8)
        seed = generator.integers(0, 65536, (32, 32), dtype=np.uint16)
        compare("random32_" + str(case), a, b, seed)
    groups["random_matrices"] = {"status": "PASS", "cases": 12, "mismatches": 0}
    for shape in ((1, 32, 1), (3, 32, 7), (5, 32, 2), (17, 32, 19)):
        m, k, n = shape
        compare("independent_shape_" + str(shape), generator.integers(0, 256, (m, k), dtype=np.uint8),
                generator.integers(0, 256, (k, n), dtype=np.uint8), generator.integers(0, 65536, (m, n), dtype=np.uint16))
    groups["non_model_shapes"] = {"status": "PASS", "cases": 4, "mismatches": 0}
    seed = np.zeros((32, 32), np.uint16)
    for case in range(8):
        a = generator.integers(0, 256, (32, 32), dtype=np.uint8)
        b = generator.integers(0, 256, (32, 32), dtype=np.uint8)
        seed = compare("continuation_" + str(case), a, b, seed)
    groups["continuation"] = {"status": "PASS", "cases": 8, "mismatches": 0}
    if original_sources(model, pin, source_files) != before:
        raise AssertionError("original numerical sources changed during qualification")
    record = {"schema": "merlin.qualified_native_dot.v1", "status": "PASS", "mismatches": 0,
              "original_python_comparison": True, "original_model_pin": pin,
              "backend_identity": identity, "case_groups": groups, "cases": cases,
              "qualification_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    bootstrap = out / "bootstrap-qualification.json"
    bootstrap.write_text(json.dumps(record, indent=2) + "\n")
    proxy = native.load_qualified_math(original, rtl_math.product, source_files, bootstrap, cache, compiler)
    aa = torch.from_numpy(a.copy()).view(torch.float8_e4m3fn)
    bb = torch.from_numpy(b.copy()).view(torch.float8_e4m3fn)
    cc = torch.from_numpy(seed.copy()).view(torch.bfloat16)
    if not torch.equal(proxy.inner_product_matmul(aa, bb, cc).view(torch.uint16), original.inner_product_matmul(aa, bb, cc).view(torch.uint16)):
        raise AssertionError("qualified production proxy differs")
    one = torch.ones((2, 2), dtype=torch.bfloat16)
    if not torch.equal(proxy.add(one, one), original.add(one, one)):
        raise AssertionError("qualified proxy does not delegate other arithmetic")
    try:
        native.load_qualified_math(original, rtl_math.product, source_files, None, cache, compiler)
    except ValueError:
        pass
    else:
        raise AssertionError("missing qualification accepted")
    stale = dict(record, backend_identity={**identity, "product_table_sha256": "0" * 64})
    stale_path = out / "deliberately-stale.json"
    stale_path.write_text(json.dumps(stale))
    try:
        native.load_qualified_math(original, rtl_math.product, source_files, stale_path, cache, compiler)
    except ValueError:
        pass
    else:
        raise AssertionError("stale qualification accepted")
    try:
        proxy.inner_product_matmul(aa[:, :16], bb[:16], cc)
    except ValueError:
        pass
    else:
        raise AssertionError("unqualified K length accepted by production proxy")

    record["proxy_checks"] = {"raw_outputs_exact": True, "other_arithmetic_delegated": True,
                              "missing_qualification_refused": True, "stale_qualification_refused": True,
                              "unsupported_production_k_refused": True}
    if native.backend_identity(candidate, original, rtl_math.product, source_files) != identity:
        raise AssertionError("candidate identity changed during qualification")
    final = out / "qualification.json"
    final.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "mismatches": 0, "case_groups": list(groups),
                      "qualification": str(final)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-root", type=Path, required=True, help="the npu_model checkout, at its pin")
    parser.add_argument("--model-pin", required=True, help="npu_model's pinned commit, as a full hash")
    parser.add_argument("--out", type=Path, required=True, help="new qualification directory; must not exist")
    parser.add_argument("--cache", type=Path, required=True, help="native build cache")
    parser.add_argument("--compiler", default="cc", help="the C compiler the checker will use (default: cc)")
    args = parser.parse_args()
    qualify(args.model_root.resolve(), args.model_pin, args.compiler, args.out.resolve(), args.cache.resolve())


if __name__ == "__main__":
    main()
