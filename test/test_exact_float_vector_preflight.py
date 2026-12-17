"""A vector sufficient-domain proof retains scalar fallback and atomic rejection."""
from dataclasses import replace
import unittest

from atlas_mlir_native.options import codegen_options, current_codegen_options
from atlas_mlir_native import exact_float_device as device

from atlas_test_fixtures.exact_float import request


class VectorPreflightTest(unittest.TestCase):
    def test_widening_option_is_explicit_and_validated(self):
        from atlas_mlir_native.float_virtual import cast_vector_preflight
        source = device.prepare_plan(request('bf16_to_f32', 35))
        with codegen_options(replace(current_codegen_options(), exact_cast_vector_preflight=False)):
            self.assertFalse(cast_vector_preflight())
            ordinary = device.virtual_program(source)
        with codegen_options(replace(current_codegen_options(), exact_cast_vector_preflight=True)):
            self.assertTrue(cast_vector_preflight())
            selected = device.virtual_program(source)
        self.assertNotIn('col_max', ordinary)
        self.assertIn('col_max', selected)
        with self.assertRaises(ValueError), codegen_options(replace(current_codegen_options(), exact_cast_vector_preflight='true')):
            cast_vector_preflight()


if __name__ == '__main__':
    unittest.main()
