"""Per-step byte routing tests use explicit test transports, never hardware."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from atlas_mlir.chiprunner import composed, step_inputs
from test_chiprunner_composed import fixture, MemoryTransport, inventory as composed_inventory


def composed_kit(root):
    """Composed fixture with one i8 observation and one i8 action."""
    fixture(root)
    manifest = json.loads((root/'manifest.json').read_text())
    manifest['deployment'] = dict(window=dict(address=0x200c0000, bytes=64), inputs=[
        dict(id='observation', index=0, address=0x200c0000, bytes=1, type=dict(dtype='i8', shape=[1]))],
        outputs=[dict(id='action', index=0, address=0x200c0002, bytes=1, type=dict(dtype='i8', shape=[1]),
                      source=dict(region='b', output='y'))])
    (root/'manifest.json').write_text(json.dumps(manifest))
    composed_inventory(root)
    return manifest


class CountingTransport(MemoryTransport):
    def __init__(self, *args):
        super().__init__(*args); self.writes = []
    def write(self, address, data):
        self.writes.append(address); super().write(address, data)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.root = self.work/'bundle'; self.root.mkdir()
        self.manifest = composed_kit(self.root)
        MemoryTransport.instances = []

    def test_session_keeps_weights_resident_and_returns_new_outputs(self):
        session = composed.Session(self.root, self.work/'session', backend='protocol-test',
                                   transport_factory=CountingTransport)
        self.addCleanup(session.close)
        for index, value in enumerate((2, 2)):
            logs = self.work/('step'+str(index))
            journal = session.call(logs)
            expected = bytes([(value % 256 * 3 + 1) % 256])
            self.assertEqual((logs/'output-0.bin').read_bytes(), expected)
            self.assertEqual((logs/'b-output-0.bin').read_bytes(), expected)
            self.assertEqual(journal['completed'][0]['inputs']['inputs:x'], composed.sha(bytes([value % 256])))
        transport, = MemoryTransport.instances
        self.assertEqual(transport.seen, [b'\x02', b'\x06', b'\x02', b'\x06'])
        self.assertEqual(transport.writes.count(0x200c0001), 1)

    def test_shared_weight_ranges_are_rewritten_each_call(self):
        self.manifest['composed']['regions'][1]['weights'] = [dict(id='w', address=0x200c0001, bytes=1, file='weight.bin')]
        (self.root/'manifest.json').write_text(json.dumps(self.manifest)); composed_inventory(self.root)
        session = composed.Session(self.root, self.work/'session', backend='protocol-test',
                                   transport_factory=CountingTransport)
        self.addCleanup(session.close)
        for index in range(2):
            session.call(self.work/('step'+str(index)))
        self.assertEqual(MemoryTransport.instances[0].writes.count(0x200c0001), 4)

    def test_bundle_change_during_session_refuses(self):
        session = composed.Session(self.root, self.work/'session', backend='protocol-test',
                                   transport_factory=MemoryTransport)
        self.addCleanup(session.close)
        session.call(self.work/'step0')
        (self.root/'input.bin').write_bytes(b'\x05'); composed_inventory(self.root)
        with self.assertRaisesRegex(ValueError, 'bundle changed'):
            session.call(self.work/'step1')

    def test_deployment_outputs_must_name_region_output_ranges(self):
        for change in (dict(address=0x200c0003), dict(source=dict(region='b', output='z')), dict(index=1)):
            row = dict(self.manifest['deployment']['outputs'][0], **change)
            manifest = json.loads(json.dumps(self.manifest)); manifest['deployment']['outputs'] = [row]
            (self.root/'manifest.json').write_text(json.dumps(manifest)); composed_inventory(self.root)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'deployment output'):
                composed.load_plan(self.root)

    def test_simulation_qualifies_executed_mutation_and_transport_failures_refuse(self):
        result = step_inputs.qualify(self.root, self.work/'ladder',
            backend='protocol-test', transport_factory=MemoryTransport)
        self.assertEqual(result['negative'], 'expected numerical failure')
        self.assertTrue((self.work/'ladder/negative/a-output-0.bin').is_file())
        with patch.object(MemoryTransport, 'wait', side_effect=TimeoutError('deadline')):
            with self.assertRaises(TimeoutError):
                step_inputs.qualify(self.root, self.work/'timeout',
                    backend='protocol-test', transport_factory=MemoryTransport)

    def test_missing_simulator_dependency_is_failure(self):
        from atlas_mlir.chiprunner.composed_sim import runtime_identity
        # The composed simulator's model is penguin-perfmodel (composed_sim.model_root reads ATLAS_PENGUIN_ROOT).
        with patch.dict(os.environ, {'ATLAS_PENGUIN_ROOT': ''}):
            with self.assertRaisesRegex(ValueError, 'ATLAS_PENGUIN_ROOT is required'): runtime_identity()


if __name__ == '__main__':
    unittest.main()
