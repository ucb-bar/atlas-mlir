/* Back Newlib's malloc/free for MLIR host temporaries. Keep the heap in BSS so
 * it cannot grow into the riscv-tests stacks, which start above _end. */
#include <stddef.h>
#include <stdlib.h>

static unsigned char heap[16 * 1024 * 1024] __attribute__((aligned(64)));
static ptrdiff_t used;

void *_sbrk(ptrdiff_t increment) {
  if (increment < -used || increment > (ptrdiff_t)sizeof(heap) - used)
    exit(EXIT_FAILURE);
  void *previous = heap + used;
  used += increment;
  return previous;
}
