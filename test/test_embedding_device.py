"""Runtime-index embedding gather on Atlas: admission, address proof, C export and npu_model bytes."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from atlas_mlir_native.binding import DRAM_BASE, TARGET_IDENTITY
from atlas_mlir_native.embedding_device import (RESIDENT_PARAMETER_BASE, compile_source, prepare_c_package,
                                                prepare_source, virtual_program)
from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin"))


def request(rows=1000, columns=960, shape=(1, 48), dtype="f32"):
    ids = SemanticNode("ids", "input", (), TensorType(shape, "i64", "signed-i64"), effect="input")
    table = SemanticNode("table", "input", (), TensorType((rows, columns), dtype, "raw-bit-pattern"), effect="input")
    output = SemanticNode("rows", "embedding_lookup", (ids.id, table.id),
                          TensorType((*shape, columns), dtype, "raw-bit-pattern"),
                          attrs=(("index_domain", "nonnegative-below-table-rows"),
                                 ("minimum_index_bits", max(2, (rows - 1).bit_length() + 1))))
    return KernelRequest((ids, table, output), (output.id,), ("external",),
                         ((ids.id, "external"), (table.id, "external")), TARGET_IDENTITY, "diagnostic")


def _run_opt(text):
    from atlas_mlir_native.binding import _native_pipeline, _scheduled_virtual_pipeline

    return subprocess.run([str(BIN / "atlas-opt"), *_scheduled_virtual_pipeline(_native_pipeline()), "-"],
                          input=text, text=True, capture_output=True)


class EmbeddingDeviceAdmissionTest(unittest.TestCase):
    def test_plan_places_table_in_reserved_resident_range(self):
        plan = prepare_source(request(rows=49280))
        self.assertEqual(plan.table_address, 0xF4B00000)
        self.assertEqual(plan.table_bytes, 189_235_200)
        self.assertLessEqual(plan.table_address + plan.table_bytes, 1 << 32)
        self.assertEqual(plan.row_chunks, ((0, 2048), (2048, 1792)))
        self.assertEqual(plan.record()["bind_resident_inputs"],
                         [dict(node="table", address=RESIDENT_PARAMETER_BASE, bytes=189_235_200, encoding="dense",
                               upload="per-invocation-until-bind-hook")])

    def test_refuses_ragged_rows_constant_tables_changed_contracts_and_oversized_tables(self):
        source = request()
        ids, table, output = source.nodes
        changed = (lambda: request(columns=3),                 # 12-byte rows are not whole DMA beats
                   lambda: request(rows=60000),                # 230 MB exceeds the reserved range
                   lambda: replace(source, nodes=(ids, table, replace(output, attrs=()))),
                   lambda: replace(source, nodes=(replace(ids, type=replace(ids.type, dtype="i32", numerical_policy="signed-i32")),
                                                  table, output)),
                   lambda: replace(source, input_storages=((ids.id, "external"),)))
        for region in changed:
            with self.assertRaises(ValueError):
                prepare_source(region())

    def test_application_selects_device_embedding(self):
        from atlas_mlir_native.application import AtlasApplicationAdapter
        from atlas_mlir_native.application_precision import SCALED_CONTRACTION_POLICY
        from atlas_mlir_native.pointwise import POINTWISE_POLICY
        from atlas_mlir_native.row_softmax import SOFTMAX_POLICY

        policy = dict(schema="atlas.diagnostic_application_precision.v4", source_sha256="0" * 64,
                      target_identity=TARGET_IDENTITY,
                      contraction=dict(policy=SCALED_CONTRACTION_POLICY, operand_scale_exponents=[4, 4]),
                      row_softmax=SOFTMAX_POLICY, host_support=["transpose", "reshape", "copy"],
                      epilogues=["relu"], pointwise=POINTWISE_POLICY)
        selected = AtlasApplicationAdapter(policy, original_source_sha256="0" * 64).plan(request()).selected
        self.assertEqual([(s.placement, dict(s.metadata)["kind"]) for s in selected],
                         [("accelerator", "embedding_device")])


@unittest.skipUnless((BIN / "atlas-opt").is_file(), "select built Atlas tools")
class EmbeddingDeviceCompilationTest(unittest.TestCase):
    def test_address_proof_admits_shift_add_rows_and_refuses_unaligned_or_unguarded_offsets(self):
        virtual = virtual_program(prepare_source(request()))
        self.assertEqual(_run_opt(virtual).returncode, 0)
        # A 16-byte row term is not a DMA beat multiple at every value.
        unaligned = virtual.replace("arith.constant 8 : i32", "arith.constant 4 : i32", 1)
        self.assertNotEqual(unaligned, virtual)
        self.assertNotEqual(_run_opt(unaligned).returncode, 0)
        # Without the masked select the token id is an unbounded loaded word.
        from unittest import mock
        from atlas_mlir_native.scalar_ssa import ScalarBuilder
        with mock.patch.object(ScalarBuilder, "select", lambda self, yes, no, predicate: yes):
            unguarded = virtual_program(prepare_source(request()))
        self.assertNotEqual(unguarded, virtual)
        self.assertNotEqual(_run_opt(unguarded).returncode, 0)

    def test_checked_c_export_and_publication_replay(self):
        source = request(columns=96, shape=(2, 150))  # two slot groups
        with tempfile.TemporaryDirectory(prefix="atlas-embedding-") as directory:
            compiled = Path(directory) / "compiled"
            compile_source(None, source, target_source=ROOT, destination=compiled, limits=None)
            record, files = prepare_c_package(source, compiled, "embedding", target_source=ROOT)
            self.assertEqual(record["kind"], "embedding_device")
            self.assertEqual(record["input_node_ids"], ["ids", "table"])
            self.assertEqual(record["bind_resident_inputs"][0]["address"], RESIDENT_PARAMETER_BASE)
            package = Path(directory) / "c"
            for name, payload in files.items():
                path = package / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            if shutil.which("cc"):
                subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                                str(package / "embedding.c"), "-I", str(package)], check=True, capture_output=True)
            virtual = compiled / "atlas-virtual.mlir"
            virtual.write_text(virtual.read_text().replace("arith.constant 44 : i32", "arith.constant 43 : i32", 1))
            manifest = json.loads((compiled / "manifest.json").read_text())
            import hashlib
            manifest["stage_artifacts"][virtual.name] = hashlib.sha256(virtual.read_bytes()).hexdigest()
            (compiled / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "replay differs"):
                prepare_c_package(source, compiled, "embedding", target_source=ROOT)

    @unittest.skipUnless(os.environ.get("ATLAS_RUN_NPU_MODEL") == "1", "select npu_model")
    def test_gathered_rows_are_byte_exact_on_npu_model(self):
        import dataclasses
        import torch
        from npu_model.configs import isa_definition as isa
        from npu_model.configs.hardware.default import DefaultHardwareConfig
        from npu_model.logging import LoggerConfig
        from npu_model.simulation import Simulation
        from npu_model.software.program import InstantiableProgram
        from tools.check_program_decode import decode_binary
        from tools.model_instructions import model_instruction

        torch.set_num_threads(1)
        inventory = json.loads((ROOT / "docs/selected-variant-inventory.json").read_text())
        rng = np.random.default_rng(7)
        cases = (("f32", 1000, 960, (1, 48)), ("bf16", 4099, 48, (2, 150)))
        with tempfile.TemporaryDirectory(prefix="atlas-embedding-model-") as directory:
            for dtype, rows, columns, shape in cases:
                with self.subTest(dtype=dtype):
                    source = request(rows=rows, columns=columns, shape=shape, dtype=dtype)
                    plan = prepare_source(source)
                    compiled = Path(directory) / dtype
                    compile_source(None, source, target_source=ROOT, destination=compiled, limits=None)
                    decoded = decode_binary(inventory, (compiled / "program.bin").read_bytes())
                    program = InstantiableProgram([model_instruction(r, inventory, isa) for r in decoded["instructions"]])
                    program.dram_base = DRAM_BASE
                    table = rng.integers(0, 256, plan.table_bytes, dtype=np.uint8)  # includes NaN/subnormal codes
                    ids = rng.integers(0, rows, plan.count, dtype=np.int64)
                    ids[:4] = (0, rows - 1, rows - 1, 0)
                    window = bytearray((i * 29 + 5) % 256 for i in range(plan.output_address - DRAM_BASE + plan.output_bytes + 64))
                    window[:plan.index_bytes] = ids.tobytes()
                    program.memory_regions = [(0, torch.tensor(list(window), dtype=torch.uint8)),
                                              (plan.table_address - DRAM_BASE, torch.from_numpy(table.copy()))]
                    config = DefaultHardwareConfig()
                    config.arch_state_config = dataclasses.replace(config.arch_state_config, numerics="rtl",
                                                                   randomize_init=True, init_seed=191)
                    simulation = Simulation(config, LoggerConfig(filename=str(Path(directory) / (dtype + ".json"))),
                                            program, verbose=False)
                    state = simulation.core.arch_state
                    try:
                        simulation.run(max_cycles=2_000_000)
                        self.assertTrue(state.halted)
                        self.assertEqual(simulation.get_stats().runtime_errors, 0)
                        actual = bytes(state.read_dram(plan.output_address, plan.output_bytes).tolist())
                        expected = table.reshape(rows, plan.row_bytes)[ids].tobytes()
                        self.assertEqual(actual, expected)
                        after = bytes(state.read_dram(plan.output_address + plan.output_bytes, 64).tolist())
                        self.assertEqual(after, bytes(window[-64:]))
                    finally:
                        state.close()


if __name__ == "__main__":
    unittest.main()
