"""Counted row-block C transport, atomic publication and original-model check."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from atlas_mlir_native import quantized_loop_c, quantized_row_blocks as blocks
from atlas_mlir_native import quantized_row_blocks_c as native
from atlas_mlir_native.already_quantized import prepare_source
from test_already_quantized import source_request


ROOT=Path(__file__).resolve().parents[1]


def row_source():
    source=source_request(65,5,33,batch=(2,))
    return replace(source,nodes=tuple(replace(node,type=replace(node.type,shape=(2,65,1)))
        if node.id=='sx' else node for node in source.nodes))


class RowBlockExportTest(unittest.TestCase):
    def test_export_rejects_tile_children_before_C_publication(self):
        from types import SimpleNamespace
        source=row_source();plan=prepare_source(source)
        schedule=SimpleNamespace(plan=plan,bodies=(source,),launches=({'body_index':0},))
        manifest={'segments':[dict(path='segments/body_000',binary_sha256='0'*64)]}
        with patch.object(blocks,'verify_publication',return_value=(schedule,manifest)), \
             patch.object(quantized_loop_c,'prepare_c_package',return_value=(
                 dict(execution_route='bounded_k32_tile_dispatch',launches_per_invocation=6,restoration_placement='host'),{})):
            with self.assertRaisesRegex(ValueError,'complete counted children'):native.prepare_c_package(source,Path('unused'),'rows',target_source=ROOT)

    def test_export_carries_only_admitted_default_child_bounds(self):
        from types import SimpleNamespace
        source=row_source();schedule=SimpleNamespace(plan=prepare_source(source),bodies=(source,),launches=({'body_index':0},))
        manifest={'segments':[dict(path='segments/body_000',binary_sha256='0'*64)]}
        child=dict(execution_route='checked_counted_image',launches_per_invocation=1,restoration_placement='device')
        with tempfile.TemporaryDirectory(prefix='atlas-row-block-bound-') as directory:
            root=Path(directory);leaf=root/'segments/body_000';leaf.mkdir(parents=True)
            with patch.object(blocks,'verify_publication',return_value=(schedule,manifest)), \
                 patch.object(quantized_loop_c,'prepare_c_package',return_value=(child,{})):
                for proof in (dict(admitted=False,instruction_bound=100),dict(admitted=True,instruction_bound=1000001)):
                    with self.subTest(proof=proof):
                        (leaf/'restoration-instruction-bound.json').write_text(json.dumps(proof))
                        with self.assertRaisesRegex(ValueError,'admitted default instruction bound'):
                            native.prepare_c_package(source,root,'rows',target_source=ROOT)


if __name__=='__main__':unittest.main()
