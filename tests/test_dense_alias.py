"""Same-order dense views, from capture eligibility to driver binding."""
from types import SimpleNamespace

import pytest
import torch

from atlas_mlir_native.dense_alias import saved_sites


def binding(op, source, result, *args):
    graph = torch.fx.Graph()
    value = graph.placeholder('value')
    value.meta['val'] = source
    node = graph.call_function(op, (value, *args))
    node.meta['val'] = result
    saved = SimpleNamespace(graph_signature=SimpleNamespace(input_specs=[
        SimpleNamespace(arg=SimpleNamespace(name=value.name), kind=SimpleNamespace(name='USER_INPUT'))]))
    return saved_sites(saved, [node])


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32, torch.int64])
def test_whole_buffer_views(dtype):
    source = torch.arange(24).to(dtype).reshape(2, 3, 4)
    assert binding(torch.ops.aten.unsqueeze.default, source, source.unsqueeze(1), 1)
    assert binding(torch.ops.aten.flatten.using_ints, source, source.flatten(1), 1, 2)
    assert binding(torch.ops.aten.slice.Tensor, source, source, 1, 0, 3, 1)


def test_reject_partial_and_noncontiguous_views():
    source = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    assert not binding(torch.ops.aten.slice.Tensor, source, source[:, :2], 1, 0, 2, 1)
    transposed = source.transpose(0, 1)
    assert not binding(torch.ops.aten.unsqueeze.default, transposed, transposed.unsqueeze(0), 0)
    assert not binding(torch.ops.aten.flatten.using_ints, transposed, transposed.flatten(1), 1, 2)


def test_reject_dtype_or_shape_drift():
    source = torch.ones(2, 3)
    assert not binding(torch.ops.aten.unsqueeze.default, source, source.unsqueeze(0).to(torch.bfloat16), 0)
    assert not binding(torch.ops.aten.unsqueeze.default, source, source.unsqueeze(1), 0)


def test_driver_producer_lifetime_native_reader_and_return():
    from atlas_mlir_native.dense_alias import bind_driver
    from merlin.runtime import link_regions
    from merlin.runtime.abi import Param
    from merlin.runtime.static import static_driver

    rows = [dict(target='host', operations=[name], inputs=reads, outputs=writes) for name, reads, writes in [
        ('produce', ['x'], ['s']), ('view', ['s'], ['v']), ('intervene', ['x'], ['temp']),
        ('read_view', ['v','temp'], ['answer'])]]
    graph = link_regions(rows, ('answer',), lambda _: None, inputs=('x',))
    types = {key: Param(key,'f32', (8,) if key!='v' else (1,8)) for key in ['x','s','v','temp','answer']}
    entries = [(name,None) for name in ['produce','view','intervene']]
    entries.append(('read_view', (Param('v','f32',(1,8)), Param('temp','f32',(8,)), Param('answer','f32',(8,),True))))
    bound, returns, native = bind_driver(graph, ('answer',), ('x',), types, entries, {'v':'s'})
    assert len(bound.steps)==3 and bound.steps[-1].inputs==('s','temp')
    assert all('s' not in step.release for step in bound.steps[:-1])
    assert 's' in bound.steps[-1].release
    assert native[-1][1][0].shape==(8,)
    driver = static_driver(bound, inputs=('x',), returns=returns, types=types, entries=native)
    assert 'view(' not in driver.source.replace('read_view(', 'reader(')
    # A forwarded return keeps its source live to the final public memmove.
    bound, returns, _ = bind_driver(graph, ('v','answer'), ('x',), types, entries, {'v':'s'})
    assert returns==('s','answer') and all('s' not in step.release for step in bound.steps)
    wrong=dict(types, s=Param('s','f32',(9,)))
    with pytest.raises(ValueError):
        bind_driver(graph, ('answer',), ('x',), wrong, entries, {'v':'s'})


def test_prepared_ir_authenticates_source_result_order_and_encoding():
    from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, TensorType, f32, StringAttr
    from xdsl.dialects.tensor import ExpandShapeOp
    from xdsl.ir import Block
    from atlas_mlir_native.dense_alias import match

    source, other = Block(arg_types=[TensorType(f32, (2, 3))] * 2).args
    groups = ArrayAttr([ArrayAttr([IntegerAttr(i, 64) for i in indices]) for indices in ((0, 1), (2,))])
    op = ExpandShapeOp(source, [], groups, (1, 2, 3), TensorType(f32, (1, 2, 3)))
    binding = dict(operand='source', before=(2, 3), after=(1, 2, 3), dtype='float32')
    identities = {('source', 0): source, ('view', 0): op.result}
    assert match(op, 'view', binding, identities) == (source, ())
    assert match(op, 'view', binding, identities | {('source', 0): other}) is None
    assert match(op, 'view', binding, identities | {('view', 0): other}) is None
    bad_groups = ArrayAttr([ArrayAttr([IntegerAttr(i, 64) for i in indices]) for indices in ((1, 0), (2,))])
    bad = ExpandShapeOp(source, [], bad_groups, (1, 2, 3), TensorType(f32, (1, 2, 3)))
    assert match(bad, 'view', binding, identities | {('view', 0): bad.result}) is None
    encoded = ExpandShapeOp(source, [], groups, (1, 2, 3), TensorType(f32, (1, 2, 3), StringAttr('encoded')))
    assert match(encoded, 'view', binding, identities | {('view', 0): encoded.result}) is None


def test_gather_producers_are_not_host_storage():
    from xdsl.ir import Block
    from atlas_mlir_native.mixed_authored import AuthoredSource

    gather, host, device = object(), object(), object()
    implementations = {gather: '', host: '', device: AuthoredSource.device_operations[0]}
    source = SimpleNamespace(gathers={gather: ()}, _decls=None, device_operations=AuthoredSource.device_operations,
                             implementation=lambda op, decls: implementations[op])
    assert AuthoredSource._host_storage(source, Block())
    assert AuthoredSource._host_storage(source, host)
    assert not AuthoredSource._host_storage(source, gather)
    assert not AuthoredSource._host_storage(source, device)


@pytest.mark.parametrize("existing", [None, {}, {"a": {"base": "d", "offset": 0, "strides": (1, 0)}}])
def test_driver_preserves_existing_aliases(monkeypatch, existing):
    from atlas_mlir_native.dense_alias import bind_driver
    import merlin.runtime as runtime

    # Current Merlin cannot construct affine aliases. Model the pending graph
    # contract, with an independent dense view and a delayed affine reader.
    rows = [("produce", ("x",), ("d",)), ("dense", ("x",), ("v",)),
            ("intervene", ("x",), ("temp",)), ("read", ("a", "v", "temp"), ("answer",))]
    graph = SimpleNamespace(steps=[SimpleNamespace(target="host", inputs=reads, outputs=writes)
                                   for _, reads, writes in rows])
    if existing is not None:
        graph.aliases = existing
    calls = []

    def link(regions, returns, resolver, *, inputs, **kwargs):
        calls.append(kwargs)
        assert kwargs == ({"aliases": existing} if existing else {})
        return SimpleNamespace(steps=regions, aliases=kwargs.get("aliases", {}))

    monkeypatch.setattr(runtime, "link_regions", link)
    bound, returns, entries = bind_driver(graph, ("answer",), ("x",), {},
                                          [(name, None) for name, _, _ in rows], {"v": "x"})
    assert len(calls) == 1
    assert bound.aliases == (existing or {})
    assert [row["operations"] for row in bound.steps] == [["produce"], ["intervene"], ["read"]]
    assert bound.steps[-1]["inputs"] == ("a", "x", "temp")
    assert returns == ("answer",)
    assert [name for name, _ in entries] == ["produce", "intervene", "read"]
