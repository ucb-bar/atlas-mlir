/* Batch independent invocations of the qualified, integer-only model47 dot. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef int (*dot_fn)(const uint32_t *, const uint8_t *, const uint8_t *,
                      const uint16_t *, uint16_t *, size_t, size_t, size_t);

int atlas_batch_dot(dot_fn dot, const uint32_t *table, const uint8_t *a, const uint8_t *b,
                    const uint16_t *c, uint16_t *out, size_t count, int threads) {
    if (!dot || !table || !a || !b || !c || !out || !count ||
        count > SIZE_MAX / (1024 * sizeof(uint16_t)) || threads < 1)
        return -1;
    const uint8_t zeros[32] = {0};
    const uint16_t zero_seed[32] = {0};
    int error = 0;
    #pragma omp parallel for num_threads(threads) reduction(|:error)
    for (size_t i = 0; i < count; ++i) {
        const size_t offset = 1024 * i;
        size_t rows = 32;
        /* Padding contributes +0 only if the prior BF16 seed is also +0. */
        while (rows && !memcmp(a + offset + 32 * (rows - 1), zeros, sizeof zeros) &&
                       !memcmp(c + offset + 32 * (rows - 1), zero_seed, sizeof zero_seed))
            --rows;
        if (rows < 32)
            memset(out + offset + rows * 32, 0, (32 - rows) * 32 * sizeof(uint16_t));
        if (rows)
            error |= dot(table, a + offset, b + offset, c + offset, out + offset, rows, 32, 32);
    }
    return error;
}
