"""Generated bind setup has bounded frames and preserves ordered failures."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from atlas_mlir_native.application_c_context import application_binding


def capsule(count):
    rows = []
    for i in range(count):
        data = dict(context_type='int', source_context_type='int',
                    binding_function=f'region_{i}_bind', source_binding_function='source_bind')
        if i % 3 == 0:
            data.update(source_binding_index_function='source_bind_index', source_binding_index=i)
        rows.append(dict(placement='host' if i % 5 == 4 else 'device', description=data))
    binding = application_binding('capsule', rows, dict(workspace_bytes=1, inputs=[], outputs=['out']))
    preamble = '''
#include <stddef.h>
#include <stdint.h>
typedef struct { int active; } atlas_host;
typedef struct { void *a, *b, *c; } atlas_tile_memory_io;
typedef struct { int active; } capsule_driver_state;
typedef struct { void **items; size_t count; } capsule_driver_contexts;
static int calls, fail_at=-1, trace[10000];
static void *base;
__attribute__((noinline)) int record(int *p, const atlas_tile_memory_io *io, int source) {
  trace[calls]=(int)((uintptr_t)p-(uintptr_t)base)*2+source;
  asm volatile("" : : "r"(io) : "memory");
  return calls++==fail_at ? 17 : 0;
}
static inline __attribute__((always_inline)) int region_bind(int *p, atlas_host *h,
    atlas_tile_memory_io io, void *scratch, size_t bytes, size_t polls) {
  return record(p,&io,0);
}
static int source_bind(int *p,int *r,void *s,size_t b) {
  atlas_tile_memory_io io={0}; return record(r,&io,1);
}
static int source_bind_index(int *p,int *r,void *s,size_t b,unsigned i) {
  return source_bind(p,r,s,b);
}
static int atlas_host_keep_images(atlas_host *h,void *a,size_t b,void *c,size_t d) { return 0; }
static int capsule_overlap(const void *a, size_t n, const void *b, size_t m) {
  return (uintptr_t)a < (uintptr_t)b + m && (uintptr_t)b < (uintptr_t)a + n;
}
static int capsule_invoke(capsule_driver_state *s,void *w,size_t n,
    const float *const *i,float *const *o,capsule_driver_contexts *d) { return 0; }
'''
    preamble += ''.join(f'static inline __attribute__((always_inline)) int region_{i}_bind(int *p,atlas_host *h,atlas_tile_memory_io io,void *s,size_t b,size_t n) {{ return region_bind(p,h,io,s,b,n); }}\n' for i in range(count))
    harness = '''
static capsule_context context;
static atlas_host host;
int check(int failure) {
  context=(capsule_context){0}; host.active=0;
  calls=0; fail_at=failure; base=&context;
  return capsule_bind(&context,&host,(atlas_tile_memory_io){0},1);
}
int call_count(void) { return calls; }
int event(int i) { return trace[i]; }
int guards(int which) {
  context=(capsule_context){0}; host.active=0; calls=0;
  if(which==0) return capsule_bind(0,&host,(atlas_tile_memory_io){0},1);
  if(which==1) return capsule_bind(&context,0,(atlas_tile_memory_io){0},1);
  if(which==2) return capsule_bind(&context,&host,(atlas_tile_memory_io){0},0);
  if(which==3) context.state.active=1; else host.active=1;
  return capsule_bind(&context,&host,(atlas_tile_memory_io){0},1);
}
'''
    return preamble + binding.declarations + binding.implementation + harness


class ApplicationBindingStackTest(unittest.TestCase):
    def test_many_regions_keep_generated_stack_bounded(self):
        compiler = shutil.which('cc')
        self.assertIsNotNone(compiler, 'a C compiler is required')
        bounds = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for count in (129, 1025):
                with self.subTest(regions=count):
                    source = root / 'capsule.c'
                    source.write_text(capsule(count))
                    subprocess.run([compiler, '-Os', '-fstack-usage', '-c', str(source),
                                    '-o', str(root / 'capsule.o')], check=True, capture_output=True)
                    frames = {}
                    for line in (root / 'capsule.su').read_text().splitlines():
                        location, size, _ = line.split('\t')
                        frames[location.rsplit(':', 1)[-1]] = int(size)
                    helpers = [size for name, size in frames.items() if name.startswith('capsule_bind_chunk_')]
                    self.assertTrue(helpers)
                    self.assertLessEqual(frames['capsule_bind'], 256)
                    bound = frames['capsule_bind'] + max(helpers)
                    self.assertLessEqual(bound, 2048)
                    bounds.append(bound)
        self.assertLessEqual(abs(bounds[1] - bounds[0]), 128)

    def test_bind_order_and_every_failure_prefix(self):
        compiler = shutil.which('cc')
        self.assertIsNotNone(compiler, 'host C compiler is required')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'capsule.c').write_text(capsule(129))
            subprocess.run([compiler, '-Os', '-shared', '-fPIC', str(root / 'capsule.c'),
                            '-o', str(root / 'capsule.so')], check=True, capture_output=True)
            lib = ctypes.CDLL(str(root / 'capsule.so'))
            self.assertEqual(lib.check(-1), 0)
            count = lib.call_count()
            expected = [lib.event(i) for i in range(count)]
            # Layout offsets increase with region order; each raw bind precedes its source bind.
            self.assertEqual(count, 2 * sum(i % 5 != 4 for i in range(129)))
            self.assertEqual(expected, sorted(expected))
            for failure in range(count):
                self.assertEqual(lib.check(failure), -1)
                self.assertEqual(lib.call_count(), failure + 1)
                self.assertEqual([lib.event(i) for i in range(failure + 1)], expected[:failure + 1])
            for guard in range(5):
                self.assertEqual(lib.guards(guard), -1 if guard < 3 else -2)
                self.assertEqual(lib.call_count(), 0)
