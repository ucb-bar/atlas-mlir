"""Source-policy admission for the bounded reciprocal and square root inputs."""

import unittest


class BoundedPointwiseSourceTest(unittest.TestCase):
    def test_source_conversions_preserve_the_positive_input_requirement(self):
        import numpy as np
        from atlas_mlir_native.pointwise_math import input_specs

        numerator, denominator = input_specs("divide_bf16_lut")
        with self.assertRaises(ValueError):
            input_specs("unknown")
        numerator.encode(np.array([0.0, -0.0, -(2.0**63)], dtype=np.float32))
        denominator.encode(np.array([2.0**-63, 1.0, 2.0**63], dtype=np.float32))
        for value in (0.0, -0.0, -1.0, 2.0**-64, 2.0**64, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                denominator.encode(np.array([value], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
