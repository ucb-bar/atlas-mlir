"""Exact in-tile products after ordered quantized contraction restoration."""
import unittest


from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.quantized_loop import execution_layout,virtual_source
from test_exponent_restoration import BIN, compile_fixture
from test_quantized_epilogue import case


class QuantizedEpilogueLoweringTest(unittest.TestCase):
    def test_vector_factor_bounds_preserve_selected_product_domain(self):
        from atlas_mlir_native.exponent_restoration import fast_factor_range
        for dtype,operand in (('bf16',0),('f32',1)):
            plan=prepare_source(case(dtype,operand)[0])
            lower,upper=fast_factor_range(plan)
            self.assertEqual((lower,upper),(-18,15))
            spec=plan.epilogue_precision.operand_specs[plan.epilogue_contract_operand]
            for exponent in range(-26,33):
                for sx in range(lower,upper+1):
                    self.assertTrue(-126 <= exponent+sx <= 127)
                    for sw in range(lower,upper+1):
                        target=exponent+sx+sw
                        for sign in (0,0x8000):
                            for mantissa in (0,127):
                                code=sign|((target+127)<<7)|mantissa
                                self.assertTrue(any(first<=code<=last for first,last in spec.admitted_code_ranges))

    @unittest.skipUnless((BIN/'atlas-opt').is_file(),'Atlas compiler binaries unavailable')
    def test_tail_batch_dtypes_and_operand_order_pass_default_checks(self):
        # Four-tile images exercise the explicit zero fallback budget. The
        # two-tile counterparts retain successful full scalar admission.
        for dtype,operand,n in (('bf16',0,35),('f32',1,35),('bf16',0,32),('f32',1,32)):
            source,_,_=case(dtype,operand,n=n);plan=prepare_source(source);layout=execution_layout(plan)
            self.assertEqual(layout['input_addresses'][2],layout['status_address']+layout['status_bytes'])
            self.assertEqual(layout['input_buffer_bytes'][2],layout['output_bytes'])
            virtual=virtual_source(plan,layout);_,program=compile_fixture(virtual)
            self.assertTrue(any(row['operation']=='atlas.vpu_binary' and row['fields']['kind']=='mul' for row in program['instructions']))
            self.assertEqual(sum(row['operation']=='atlas.trap' for row in program['instructions']),1)

if __name__=='__main__':unittest.main()
