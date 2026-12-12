"""The Atlas op families, as plain data.

Each row names one family the authored path recognizes. Rows hold strings and
tuples only; the compiler binds builders to row names where it emits code
(authored_application.py), so the table can be read without importing them.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    name: str  # family name, recorded in deployment.json and the coverage table
    op: str  # typed source op name, for example "atlas.qlinear"
    placement: str  # "device" (an Atlas program) or "host" (a host C phase)


FAMILIES = (
    Family("qlinear", "atlas.qlinear", "device"),
    Family("qconv2d", "atlas.qconv2d", "device"),
    Family("qk_matmul", "atlas.qk_matmul", "device"),
    Family("pv_matmul", "atlas.pv_matmul", "device"),
    Family("quantize_act", "atlas.quantize_act", "host"),
)

_BY_OP = {row.op: row for row in FAMILIES}
if len(_BY_OP) != len(FAMILIES) or len({row.name for row in FAMILIES}) != len(FAMILIES):
    raise AssertionError("family names and ops must be unique")

DEVICE_OPS = tuple(row.op for row in FAMILIES if row.placement == "device")


def family(op_name):
    """The row for a typed op name, or None."""
    return _BY_OP.get(op_name)
