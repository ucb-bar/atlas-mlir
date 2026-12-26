"""Device memory that a published plan lets an Atlas image write."""
import unittest
from model_runtime import output_ranges, active_dram_prefix, check_immutable_memory
import pytest

BASE = 0x90000000


@pytest.mark.parametrize('memory_base', [0, 0x92000000])
@pytest.mark.parametrize('backend', ['cycle', 'functional'])
def test_runtime_uses_published_window_for_host_transfers(memory_base, backend, tmp_path, monkeypatch):
    import ctypes as ct
    import model_runtime

    monkeypatch.setattr(model_runtime, 'authenticate_model', lambda _: {})
    runtime_type = model_runtime.ModelRuntime
    if backend == 'functional':
        import functional_runtime

        monkeypatch.setattr(functional_runtime, 'authenticate_model', lambda _: {})
        runtime_type = functional_runtime.FunctionalModelRuntime
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs/selected-variant-inventory.json').write_text('{}')
    runtime = runtime_type(tmp_path, tmp_path, [], tmp_path / 'execution',
                           memory_base=memory_base, memory_bytes=64)
    incoming, outgoing = ct.create_string_buffer(b'published'), ct.create_string_buffer(9)
    assert runtime.base == memory_base
    assert runtime.put(None, memory_base + 55, incoming, 9) == 0
    assert runtime.get(None, memory_base + 55, outgoing, 9) == 0
    assert outgoing.raw == b'published'
    assert runtime.get(None, memory_base + 56, outgoing, 9) == 1
    assert 'host transfer exceeds declared memory' in runtime.errors[-1]
    if backend == 'functional':
        assert runtime.functional_config.dram_base == memory_base
        assert runtime.functional_config.dram_size == 64


def tile_plan(**changes):
    return dict(dict(schema='atlas.oot.tile-abi.v1', input_addresses=[BASE, BASE + 2048],
                     input_payload_bytes=[2048, 2048], output_addresses=[BASE + 4096, BASE + 8192],
                     output_bytes=2048), **changes)


class MemoryFootprintTests(unittest.TestCase):
    def test_a_tile_plan_writes_only_its_outputs(self):
        ranges = output_ranges(tile_plan(), BASE, 16384)
        self.assertEqual(ranges, ((4096, 6144), (8192, 10240)))
        self.assertEqual(active_dram_prefix(tile_plan(), BASE, 16384), 10240)
        self.assertEqual(active_dram_prefix(tile_plan(input_addresses=[BASE, BASE + 12288]), BASE, 16384), 14336)
        before = bytes([0xa5]) * 16384
        after = bytearray(before)
        after[4096:6144] = after[8192:10240] = bytes(2048)
        check_immutable_memory(before, after, ranges)
        for index in (0, 4095, 6144, 8191, 10240, 16383):
            broken = bytearray(after)
            broken[index] ^= 1
            with self.subTest(index=index), self.assertRaises(AssertionError):
                check_immutable_memory(before, broken, ranges)

    def test_a_tile_plan_refuses_restoration_fields_and_foreign_footprints(self):
        for change in (dict(status_address=BASE + 12288), dict(status_bytes=2048),
                       dict(exponent_addresses=[BASE + 12288, BASE + 14336]), dict(exponent_buffer_bytes=[2048, 2048])):
            with self.subTest(change=change), self.assertRaisesRegex(AssertionError, 'unknown restoration buffer schema'):
                output_ranges(tile_plan(**change), BASE, 16384)
        for change in (dict(output_bytes=0), dict(output_bytes=True), dict(output_addresses=[]),
                       dict(output_addresses=[BASE + 15360]), dict(output_addresses=[BASE - 2048]),
                       dict(input_payload_bytes=[2048]), dict(input_addresses=[BASE, BASE + 15360])):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                active_dram_prefix(tile_plan(**change), BASE, 16384)
        for schema in (None, 'atlas.exact_float.v1', 'atlas.oot.tile-abi.v2'):
            with self.subTest(schema=schema), self.assertRaisesRegex(AssertionError, 'unknown device plan schema'):
                output_ranges(tile_plan(schema=schema), BASE, 16384)
        plan = tile_plan()
        del plan['output_addresses']
        with self.assertRaisesRegex(AssertionError, 'unknown generated device output footprint'):
            output_ranges(plan, BASE, 16384)

    def test_immutable_initial_load_and_call_write_separation(self):
        import ctypes as ct
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import functional_runtime

        with TemporaryDirectory() as temporary, \
                patch('model_runtime.authenticate_model', return_value={}), \
                patch('functional_runtime.authenticate_model', return_value={}):
            root = Path(temporary)
            (root / 'docs').mkdir()
            (root / 'docs/selected-variant-inventory.json').write_text('{}')
            runtime = functional_runtime.FunctionalModelRuntime(
                root, root, [], root / 'execution', memory_base=BASE,
                memory_bytes=64, immutable_loads=[(BASE + 128, b'immutable')],
                capacity_base=BASE, capacity_bytes=256)
            self.assertEqual(runtime.memory[128:137], b'immutable')
            payload = ct.create_string_buffer(b'changed!!')
            self.assertEqual(runtime.put(None, BASE, payload, 9), 0)
            self.assertEqual(runtime.put(None, BASE + 128, payload, 9), 1)
            self.assertEqual(runtime.memory[128:137], b'immutable')
            self.assertEqual(len(runtime.transfers), 1)
            with self.assertRaisesRegex(ValueError, 'capacity or overlaps'):
                functional_runtime.FunctionalModelRuntime(
                    root, root, [], root / 'bad', memory_base=BASE,
                    memory_bytes=64, immutable_loads=[(BASE + 60, b'immutable')],
                    capacity_base=BASE, capacity_bytes=256)


if __name__ == '__main__':
    unittest.main()
