"""Run generated packed-loop C with explicit platform callbacks."""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_looped_mnk import ROOT, build_snapshot, compile_case, seeded_source_request, source_request


@unittest.skipUnless(
    os.environ.get("MERLIN_NATIVE_ROOT") and os.environ.get("ATLAS_OOT_BIN_DIR"),
    "set MERLIN_NATIVE_ROOT and ATLAS_OOT_BIN_DIR",
)
class LoopedCPackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas_mlir_native.looped_c import prepare_c_package

        cls.temporary = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        cls.root = Path(cls.temporary.name)
        cls.snapshot = build_snapshot(cls.root)
        cls.cases = []
        for shape in ((64, 64, 64), (33, 65, 31), (1, 7, 65), (257, 513, 32), (65, 1025, 33)):
            target = cls.root / ("_".join(map(str, shape)))
            _, _, _, _, execution = compile_case(cls.snapshot, shape, target)
            record, files = prepare_c_package(target / "source-request.json", target, "layer", target_source=ROOT)
            package = target / "c-package"
            package.mkdir()
            for name, data in files.items():
                (package / name).write_bytes(data)
            cls.cases.append((shape, target, package, record, execution))
        for shape, relu in (((32, 32, 32), False), ((33, 35, 65), False), ((1, 7, 65), True)):
            target = cls.root / ("seeded_" + "_".join(map(str, shape)))
            _, _, _, _, execution = compile_case(cls.snapshot, shape, target, source=seeded_source_request(shape, relu))
            record, files = prepare_c_package(target / "source-request.json", target, "layer", target_source=ROOT)
            package = target / "c-package"
            package.mkdir()
            for name, data in files.items():
                (package / name).write_bytes(data)
            cls.cases.append((shape, target, package, record, execution))
        from atlas_mlir_native.binding import AtlasNativeBinding

        from merlin.compiler.semantic.search.exploration import SearchLimits

        for shape, relu in (((1, 2, 4097), True), ((1, 2, 8193), False)):
            target = cls.root / ("chunked_" + "_".join(map(str, shape)))
            request = source_request(*shape, relu=relu)
            abi = AtlasNativeBinding.plan_boundary_abi(request)
            manifest = AtlasNativeBinding.compile(
                cls.snapshot,
                request,
                fixed_inputs=abi["fixed_inputs"],
                fixed_outputs=tuple(abi["fixed_outputs"]),
                target_source=ROOT,
                destination=target,
                limits=SearchLimits(),
            )
            record, files = prepare_c_package(target / "source-request.json", target, "layer", target_source=ROOT)
            package = target / "c-package"
            package.mkdir()
            for name, data in files.items():
                (package / name).parent.mkdir(parents=True, exist_ok=True)
                (package / name).write_bytes(data)
            first = target / manifest["segments"][0]["path"]
            execution = json.loads((first / "execution_plan.json").read_text())
            cls.cases.append((shape, target, package, record, execution))
        captured = os.environ.get("ATLAS_LOOPED_CAPTURE")
        if captured:
            target = Path(captured) / "compiled"
            record, files = prepare_c_package(
                target / "source-request.json",
                target,
                "layer",
                target_source=ROOT,
                compile_inputs=Path(captured) / "compile-inputs",
            )
            execution = json.loads((target / "execution_plan.json").read_text())
            shape = (*execution["shape"], execution["reduction_extent"])
            package = cls.root / "captured-c-package"
            package.mkdir()
            for name, data in files.items():
                (package / name).write_bytes(data)
            cls.cases.append((shape, target, package, record, execution))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_cross_compile_matches_the_application_float_abi(self):
        tools = os.environ.get("ATLAS_LLVM_BIN")
        if not tools:
            self.skipTest("select the LLVM toolchain")
        for _, _, package, _, _ in self.cases:
            subprocess.run(
                [
                    str(Path(tools) / "clang"),
                    "--target=riscv64-unknown-elf",
                    "-march=rv64gcv",
                    "-mabi=lp64d",
                    "-mcmodel=medany",
                    "-std=c11",
                    "-O2",
                    "-ffreestanding",
                    "-fno-builtin",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-gcc-install-dir-libstdcxx",
                    "-c",
                    "layer.c",
                    "-o",
                    "layer.o",
                ],
                cwd=package,
                check=True,
                capture_output=True,
            )
            data = (package / "layer.o").read_bytes()
            self.assertEqual(data[:6], b"\x7fELF\x02\x01")
            self.assertEqual(struct.unpack_from("<HH", data, 16), (1, 243))
            self.assertEqual(struct.unpack_from("<I", data, 48)[0] & 6, 4)

    def test_binding_rejects_context_host_overlap_without_mutation(self):
        compiler = shutil.which("cc")
        if not compiler:
            self.skipTest("C compiler unavailable")
        for shape, _, package, record, _ in self.cases:
            if record["schema"] != "atlas.looped_c_package.v1":
                continue
            with self.subTest(shape=shape, seeded="LAYER_SEED_BYTES" in (package / "layer.h").read_text()):
                source = package / "alias-bind.c"
                source.write_text(r'''#include "layer.h"
#include <assert.h>
#include <string.h>
static uint32_t read32(void *p, uintptr_t a) { (void)p; (void)a; return 5; }
static void write32(void *p, uintptr_t a, uint32_t v) { (void)p; (void)a; (void)v; }
static int put(void *p, uintptr_t a, const uint8_t *d, size_t n) {
  (void)p; (void)a; (void)d; (void)n; return 0;
}
static int get(void *p, uintptr_t a, uint8_t *d, size_t n) {
  (void)p; (void)a; (void)d; (void)n; return 0;
}
int main(void) {
  union { atlas_host host; layer_context context;
          unsigned char bytes[sizeof(atlas_host)+sizeof(layer_context)]; } shared;
  unsigned char before[sizeof(shared)];
  static unsigned char workspace[LAYER_WORKSPACE_BYTES];
  atlas_host_map map = {0x20000u,0x40000u,131072u};
  atlas_host_mmio mmio = {read32,write32,0};
  atlas_host_memory memory = {.coherent=1};
  atlas_tile_memory_io io = {put,get,0};
  for (size_t offset=0;offset<=_Alignof(layer_context);offset+=_Alignof(layer_context)) {
    memset(&shared,0xa5,sizeof(shared));
    assert(atlas_host_init(&shared.host,map,mmio,memory)==ATLAS_HOST_OK);
    memcpy(before,&shared,sizeof(shared));
    layer_context *context=(layer_context *)(void *)(shared.bytes+offset);
    assert(layer_bind(context,&shared.host,io,workspace,sizeof(workspace),100)==LAYER_INVALID);
    assert(memcmp(before,&shared,sizeof(shared))==0);
  }
  layer_context disjoint;
  assert(layer_bind(&disjoint,&shared.host,io,workspace,sizeof(workspace),100)==LAYER_OK);
  return 0;
}
''')
                executable = package / "alias-bind"
                subprocess.run(
                    [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                     str(source), str(package / "layer.c"), "-o", str(executable)],
                    check=True, capture_output=True,
                )
                subprocess.run([str(executable)], check=True, capture_output=True)

    def test_cli_rejects_mutated_or_stale_native_members(self):
        from atlas_mlir_native.looped_c import prepare_c_package

        _, compiled, _, _, _ = self.cases[0]
        for member in ("program.bin", "execution_plan.json", "looped-mnk-tiling.json", "atlas-virtual.mlir"):
            with self.subTest(member=member), tempfile.TemporaryDirectory(dir=self.root) as directory:
                copy = Path(directory) / "compiled"
                shutil.copytree(compiled, copy, ignore=shutil.ignore_patterns("c-package"))
                payload = bytearray((copy / member).read_bytes())
                payload[0] ^= 1
                (copy / member).write_bytes(payload)
                with self.assertRaises((ValueError, UnicodeError)):
                    prepare_c_package(compiled / "source-request.json", copy, "layer", target_source=ROOT)
        # Rehashing a false ABI must not make it agree with the source IR.
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            copy = Path(directory) / "compiled"
            shutil.copytree(compiled, copy, ignore=shutil.ignore_patterns("c-package"))
            plan = json.loads((copy / "execution_plan.json").read_text())
            plan["input_addresses"][0] += 0x20000
            payload = (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode()
            (copy / "execution_plan.json").write_bytes(payload)
            manifest = json.loads((copy / "manifest.json").read_text())
            digest = hashlib.sha256(payload).hexdigest()
            manifest["execution_plan_sha256"] = digest
            manifest["stage_artifacts"]["execution_plan.json"] = digest
            (copy / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
            with self.assertRaisesRegex(ValueError, "checked source lowering"):
                prepare_c_package(compiled / "source-request.json", copy, "layer", target_source=ROOT)
        exported = self.root / "cli-package"
        result = subprocess.run(
            [
                os.sys.executable,
                str(ROOT / "tools/atlas_graph_model_bridge.py"),
                "--request",
                str(compiled / "source-request.json"),
                "--compiled",
                str(compiled),
                "--c-package-name",
                "layer",
                "--out",
                str(exported),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = (exported / "manifest.json").read_bytes()
        repeated = subprocess.run(result.args, capture_output=True, text=True, check=False)
        self.assertNotEqual(repeated.returncode, 0)
        self.assertEqual(manifest, (exported / "manifest.json").read_bytes())

    def test_chunk_decomposition_and_storage_are_replayed_after_rehashing(self):
        from atlas_mlir_native.looped_c import prepare_c_package

        _, compiled, _, _, _ = next(case for case in self.cases if case[3]["schema"] == "atlas.chunked_c_package.v1")
        for fault in ("plan", "overlap", "role"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory(dir=self.root) as directory:
                copy = Path(directory) / "compiled"
                shutil.copytree(compiled, copy, ignore=shutil.ignore_patterns("c-package"))
                manifest = json.loads((copy / "manifest.json").read_text())
                if fault == "role":
                    manifest["segments"][0]["role"] = "carry"
                else:
                    path = "chunked-mnk-tiling.json" if fault == "plan" else "chunk-bindings.json"
                    data = json.loads((copy / path).read_text())
                    if fault == "plan":
                        data["k_block_tiles"] += 1
                    else:
                        data["frames"]["seed"] = data["frames"]["out"]
                    payload = (json.dumps(data, sort_keys=True) + "\n").encode()
                    (copy / path).write_bytes(payload)
                    manifest["stage_artifacts"][path] = hashlib.sha256(payload).hexdigest()
                (copy / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
                with self.assertRaises(ValueError):
                    prepare_c_package(compiled / "source-request.json", copy, "layer", target_source=ROOT)

    def test_streamed_panel_mapping_is_replayed_after_rehashing(self):
        from atlas_mlir_native.looped_c import prepare_c_package

        _, compiled, _, record, _ = self.cases[3]
        self.assertIn("streaming", record)
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            copied = Path(directory) / "compiled"
            shutil.copytree(compiled, copied)
            execution = json.loads((copied / "execution_plan.json").read_text())
            execution["streaming"]["launch_counts"][1] += 1
            payload = (json.dumps(execution, sort_keys=True, indent=2) + "\n").encode()
            (copied / "execution_plan.json").write_bytes(payload)
            manifest = json.loads((copied / "manifest.json").read_text())
            digest = hashlib.sha256(payload).hexdigest()
            manifest["execution_plan_sha256"] = digest
            manifest["stage_artifacts"]["execution_plan.json"] = digest
            (copied / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
            with self.assertRaisesRegex(ValueError, "checked source lowering"):
                prepare_c_package(copied / "source-request.json", copied, "changed", target_source=ROOT)

    @unittest.skipUnless(os.environ.get("ATLAS_LOOPED_CAPTURE"), "select a fresh source-bound capture")
    def test_captured_parameter_binding_rejects_changed_weights(self):
        from atlas_mlir_native.looped_c import prepare_c_package

        captured = Path(os.environ["ATLAS_LOOPED_CAPTURE"])
        _, compiled, _, record, _ = self.cases[-1]
        self.assertEqual([row["source_role"] for row in record["source_region"]["runtime_inputs"]], ["lhs"])
        self.assertEqual([row["role"] for row in record["source_region"]["parameters"]], ["rhs"])
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            copied = Path(directory) / "compile-inputs"
            shutil.copytree(captured / "compile-inputs", copied)
            weights = copied / "weights.safetensors"
            raw = bytearray(weights.read_bytes())
            raw[-1] ^= 1
            weights.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "differs"):
                prepare_c_package(
                    compiled / "source-request.json", compiled, "layer", target_source=ROOT, compile_inputs=copied
                )

if __name__ == "__main__":
    unittest.main()
