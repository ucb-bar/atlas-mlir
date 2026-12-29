"""Parallel work changes when work runs, never its results."""
import unittest
from unittest.mock import patch

from atlas_mlir import deployment_link as d


class StepWorkerTests(unittest.TestCase):
    def test_workers_follow_usable_cores_with_a_cap(self):
        for cores, expected in ((1, 1), (3, 3), (32, 32), (256, d.MAX_STEP_WORKERS)):
            with self.subTest(cores=cores), patch('os.sched_getaffinity', return_value=set(range(cores))):
                self.assertEqual(d.step_workers(), expected)

    def test_parallel_keeps_item_order_and_results(self):
        items = [f'step_{i:03d}' for i in range(50)]
        with patch.object(d, 'step_workers', return_value=8):
            self.assertEqual(list(d._parallel(str.upper, items).items()), [(i, i.upper()) for i in items])


if __name__ == '__main__':
    unittest.main()
