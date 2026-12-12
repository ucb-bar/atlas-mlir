"""The family table is plain data and agrees with the typed ops and builders."""

from dataclasses import fields

from atlas_mlir_native import authored_application
from atlas_mlir_native.families import DEVICE_OPS, FAMILIES, family
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp


def test_rows_hold_plain_data():
    for row in FAMILIES:
        for field in fields(row):
            assert isinstance(getattr(row, field.name), (str, int, tuple)), (row.name, field.name)


def test_rows_name_the_typed_ops():
    assert {row.op for row in FAMILIES} == {cls.name for cls in (QLinearOp, QConv2DOp, QKMatmulOp, PVMatmulOp,
                                                                  QuantizeActOp)}
    assert set(DEVICE_OPS) == {QLinearOp.name, QConv2DOp.name, QKMatmulOp.name, PVMatmulOp.name}
    assert TypedSource.device_operations == DEVICE_OPS
    assert family(QuantizeActOp.name).placement == "host"
    assert family("atlas.unknown") is None


def test_every_row_has_one_builder():
    host = {row.name for row in FAMILIES if row.placement == "host"}
    device = {row.name for row in FAMILIES if row.placement == "device"}
    assert set(authored_application._HOST_BUILDERS) == host
    assert set(authored_application._DEVICE_BUILDERS) == device
