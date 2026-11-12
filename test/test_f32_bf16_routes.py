"""Exact f32 -> bf16 routes agree bit-for-bit with the host reference and each other."""
import os
import random
import re
import unittest
from unittest import mock

from atlas_mlir_native.exact_float_device import conversion_route, prepare_plan, virtual_program
from test_exact_float_device import host_reference, request

ROUTES = ("fused", "paired", "two-pass")
EDGES = [0, 0x80000000, 1, 0x80000001, 0x00007fff, 0x00008000, 0x00008001, 0x00018000, 0x007fffff,
         0x00800000, 0x3f800000, 0x3f807fff, 0x3f808000, 0x3f808001, 0x3f818000, 0x3fff8000, 0x7f7f7fff,
         0x7f7f8000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0xbf808000, 0xbf818000]


def execute(source, raw, route):
    import float_isa_c
    with mock.patch.dict(os.environ, {"ATLAS_EXACT_F32_BF16_ROUTE": route}):
        float_isa_c.executor.cache_clear()
        try:
            return float_isa_c.execute(source, raw)
        finally:
            float_isa_c.executor.cache_clear()


class F32ToBF16RouteTest(unittest.TestCase):
    def test_route_selection_and_record(self):
        p = prepare_plan(request("f32_to_bf16", 64))
        self.assertEqual(conversion_route(p), "fused-scan-scalar-pairs")
        self.assertEqual(p.record()["arithmetic_routes"], ["fused-scan-scalar-pairs"])
        for route, name in (("paired", "two-pass-scalar-pairs"), ("two-pass", "scalar-bit-arithmetic")):
            with mock.patch.dict(os.environ, {"ATLAS_EXACT_F32_BF16_ROUTE": route}):
                self.assertEqual(conversion_route(p), name)
        self.assertEqual(conversion_route(prepare_plan(request("bf16_to_f32", 64))), "scalar-bit-arithmetic")
        with mock.patch.dict(os.environ, {"ATLAS_EXACT_F32_BF16_ROUTE": "vector"}), self.assertRaises(ValueError):
            conversion_route(p)

    def test_all_routes_exact_on_edges_and_multi_tile_random_words(self):
        rng = random.Random(20261112)
        for count in (35, 1056, 1500):
            values = (EDGES * (count // len(EDGES) + 1))[:count]
            values[len(EDGES):] = [rng.getrandbits(32) for _ in values[len(EDGES):]]
            # Every non-NaN encoding is admitted; random NaNs become infinities.
            values = [v & 0xff800000 if (v & 0x7fffffff) > 0x7f800000 else v for v in values]
            source = request("f32_to_bf16", count)
            raw = [b"".join(v.to_bytes(4, "little") for v in values)]
            expected, host_status = host_reference(source, raw)
            self.assertEqual(host_status, 0)
            for route in ROUTES:
                with self.subTest(count=count, route=route):
                    observed, status, _ = execute(source, raw, route)
                    self.assertEqual(status, 0)
                    self.assertEqual(observed, expected)

    def test_any_nan_refuses_without_output_writes(self):
        for count, lane in ((35, 34), (1056, 0), (1056, 600), (1500, 1499)):
            source = request("f32_to_bf16", count)
            values = [0x3f808000] * count
            values[lane] = 0x7f800001 if lane % 2 else 0xffc00000
            raw = [b"".join(v.to_bytes(4, "little") for v in values)]
            for route in ROUTES:
                with self.subTest(count=count, lane=lane, route=route):
                    observed, status, _ = execute(source, raw, route)
                    self.assertNotEqual(status, 0)
                    self.assertEqual(observed, bytes([0xa5]) * len(observed))

    def test_routes_share_one_lane_loop_and_carry_constants(self):
        for route in ("fused", "paired"):
            with self.subTest(route=route), mock.patch.dict(os.environ, {"ATLAS_EXACT_F32_BF16_ROUTE": route}):
                text = virtual_program(prepare_plan(request("f32_to_bf16", 18432)))
                lane_loops = re.findall(r'\^(\w*lane|pair)\(', text)
                self.assertLessEqual(len(set(lane_loops)), 2)
                self.assertNotIn("arith.constant 2147483647", text)
                self.assertEqual(text.count("arith.constant 32767"), 1)


if __name__ == "__main__":
    unittest.main()
