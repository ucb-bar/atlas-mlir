"""span96 row-sum and partial-sum ports against penguin-perfmodel's rtl-math, without emitted execution.

The EXP, mask, reciprocal, and normalization comparisons are in test_span96_penguin.py, whose setup and comparison
this class reuses.
"""
import unittest

import test_span96_penguin


class Span96PenguinQualification(test_span96_penguin.Span96PenguinArithmetic):
    test_exhaustive_exp_and_masks = None
    test_all_denominators_and_normalization_cartesian = None

    def test_directed_row_sum_subnormals(self):
        from atlas_mlir_native.bf16_domains import row_sum_bf16_nonnegative_bits

        np = self.np
        rows = [np.full(32, x, np.uint16) for x in self.exps]
        for subnormal in range(1, 128):
            for position in range(32):
                row = np.full(32, subnormal, np.uint16)
                row[position] = 0x3f80
                rows.append(row)
            row = np.zeros(32, np.uint16)
            row[0] = subnormal
            rows.append(row)
        rows.extend(np.random.default_rng(7319).choice(self.exps, (1024, 32)))
        rows = np.asarray(rows, np.uint16)
        self.compare("row_sum_subnormal_trees", self.rtl.row_sum(rows),
                     [row_sum_bf16_nonnegative_bits([int(x) for x in row]) for row in rows])

    def test_directed_add_partial_sums(self):
        from atlas_mlir_native.bf16_domains import add_bf16_nonnegative_bits

        np = self.np
        lhs = np.tile(np.arange(0x4481, dtype=np.uint16), 5)
        rhs = np.repeat(np.array([0, 1, 128, 0x3f80, 0x4200], np.uint16), 0x4481)
        rng = np.random.default_rng(7319)
        lhs = np.concatenate((lhs, rng.integers(0, 0x4481, 8192, dtype=np.uint16)))
        rhs = np.concatenate((rhs, rng.integers(0, 0x4481, 8192, dtype=np.uint16)))
        self.compare("add_partial_sums", self.rtl.binary("add", lhs, rhs),
                     [add_bf16_nonnegative_bits(int(x), int(y)) for x, y in zip(lhs, rhs, strict=True)])


if __name__ == "__main__":
    unittest.main()
