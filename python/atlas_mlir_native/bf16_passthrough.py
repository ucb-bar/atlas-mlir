"""Exhaustive proof that a consumer's f32->BF16 encode is the identity on BF16 codes.

A producer region whose output is BF16 codes widened exactly to f32 can hand the
raw codes to a consumer only if the consumer's selected source encode would
return the same codes and refuse the same values. This module renders both
generated C paths for one ``FloatBoundarySpec``:

* the f32 path the consumer uses today (``render_f32_array_c``), applied to
  ``widen(b) = b << 16`` for every 16-bit code ``b``;
* the raw-code admission path (``render_bf16_codes_c``) applied to ``b``;

compiles them together and compares acceptance and output for all 65,536 codes.
Classes:

``exact_with_admission``  both paths accept the same codes and the f32 path
                          returns ``b`` for every accepted code; raw codes may
                          pass through with the raw admission check only.
``transition_required``   the spec changes accepted codes (for example -0
                          canonicalization); the raw admission path refuses it,
                          so an explicit transition must perform that change.
``mismatch``              the raw admission renders but disagrees on some code;
                          raw pass-through is refused.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

PASSTHROUGH_SCHEMA = "atlas.bf16_passthrough_proof.v1"
CODES = 1 << 16
_PROOFS: dict[str, "PassthroughProof"] = {}


@dataclass(frozen=True)
class PassthroughProof:
    policy: str
    spec_sha256: str
    verdict: str
    accepted: int
    rejected: int
    rejected_finite: int
    mismatches: int
    first_mismatches: tuple[int, ...]
    reason: str = ""

    @property
    def passes_raw_codes(self) -> bool:
        return self.verdict == "exact_with_admission"

    def record(self) -> dict:
        return {"schema": PASSTHROUGH_SCHEMA, **asdict(self), "first_mismatches": list(self.first_mismatches)}


def _spec_digest(spec) -> str:
    return hashlib.sha256(json.dumps(asdict(spec), sort_keys=True, default=list).encode()).hexdigest()


def passthrough_proof(spec) -> PassthroughProof:
    """Compare both generated encoders on every BF16 code (memoized per spec)."""
    from merlin.compile.c_conversions import render_bf16_codes_c, render_f32_array_c

    if spec.direction != "encode" or spec.format != "bf16":
        raise ValueError("raw BF16 pass-through applies only to BF16 encode boundaries")
    key = _spec_digest(spec)
    if key in _PROOFS:
        return _PROOFS[key]
    f32_path = render_f32_array_c(spec, 1, "proof_f32")
    try:
        raw_path = render_bf16_codes_c(spec, 1, "proof_raw")
    except ValueError as error:
        proof = PassthroughProof(spec.policy, key, "transition_required", 0, 0, 0, 0, (), str(error))
        _PROOFS[key] = proof
        return proof
    harness = f"""{f32_path}
{raw_path}
int proof(uint32_t *summary, uint32_t *mismatch, uint32_t capacity) {{
  uint32_t accepted=0,rejected=0,finite=0,count=0;
  for (uint32_t b=0;b<{CODES}u;++b) {{
    uint32_t bits=b<<16; float value; __builtin_memcpy(&value,&bits,4u);
    uint8_t raw[2]={{(uint8_t)b,(uint8_t)(b>>8)}},a[2]={{0xa5,0xa5}},r[2]={{0x5a,0x5a}};
    int sf=proof_f32(&value,a),sr=proof_raw(raw,r);
    int same=(sf!=0)==(sr!=0) && (sf!=0 || (a[0]==raw[0] && a[1]==raw[1] && r[0]==raw[0] && r[1]==raw[1]));
    if (!same) {{ if (count<capacity) mismatch[count]=b; ++count; }}
    if (sf) {{ ++rejected; if ((b&0x7f80u)!=0x7f80u) ++finite; }} else ++accepted;
  }}
  summary[0]=accepted; summary[1]=rejected; summary[2]=finite; summary[3]=count;
  return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="bf16-passthrough-", dir=os.environ.get("TMPDIR")) as temporary:
        root = Path(temporary)
        (root / "proof.c").write_text(harness)
        library = root / "proof.so"
        subprocess.run(["cc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-frounding-math", "-ffp-contract=off", "-shared", "-fPIC", str(root / "proof.c"),
                        "-o", str(library)], check=True, capture_output=True)
        compiled = ct.CDLL(str(library))
        summary, mismatch = (ct.c_uint32 * 4)(), (ct.c_uint32 * 8)()
        compiled.proof(summary, mismatch, 8)
        accepted, rejected, finite, count = (int(value) for value in summary)
        first = tuple(int(mismatch[i]) for i in range(min(count, 8)))
    if accepted + rejected != CODES:
        raise AssertionError("BF16 pass-through proof did not visit every code")
    proof = PassthroughProof(spec.policy, key, "mismatch" if count else "exact_with_admission",
                             accepted, rejected, finite, count, first)
    _PROOFS[key] = proof
    return proof
