#include "atlas_host.h"

#include <limits.h>
#include <string.h>

enum { ATLAS_HALTED = 1, ATLAS_HALT_REASON_SHIFT = 1, ATLAS_ECALL = 2 };

/* Compiler atomics may emit only FENCE rw,rw on RV64. Atlas MMIO needs the
 * device I/O domains as well as host memory ordered at publication/consumption. */
static void atlas_host_fence(void) {
#if defined(__riscv)
  __asm__ __volatile__("fence iorw, iorw" ::: "memory");
#else
  __sync_synchronize();
#endif
}

uint32_t atlas_host_direct_read32(void *context, uintptr_t address) {
  (void)context;
  atlas_host_fence();
  return *(volatile const uint32_t *)address;
}

void atlas_host_direct_write32(void *context, uintptr_t address, uint32_t word) {
  (void)context;
  *(volatile uint32_t *)address = word;
  atlas_host_fence();
}

int atlas_host_direct_memory_write(void *context, uintptr_t address,
                                   const uint8_t *source, size_t bytes) {
  (void)context;
  if (bytes && (!address || !source || bytes > UINTPTR_MAX - address)) return -1;
  atlas_host_fence();
  if (bytes) memcpy((void *)address, source, bytes);
  atlas_host_fence();
  return 0;
}

int atlas_host_direct_memory_read(void *context, uintptr_t address,
                                  uint8_t *destination, size_t bytes) {
  (void)context;
  if (bytes && (!address || !destination || bytes > UINTPTR_MAX - address)) return -1;
  atlas_host_fence();
  if (bytes) memcpy(destination, (const void *)address, bytes);
  atlas_host_fence();
  return 0;
}

atlas_host_result atlas_host_init(atlas_host *host, atlas_host_map map, atlas_host_mmio mmio,
                                  atlas_host_memory memory) {
  if (!host || !mmio.read32 || !mmio.write32 || (map.imem_base & 3) || (map.csr_base & 3) ||
      map.imem_capacity_bytes < 4 || (map.imem_capacity_bytes & 3) ||
      map.imem_capacity_bytes > UINTPTR_MAX - map.imem_base || map.csr_base > UINTPTR_MAX - ATLAS_CSR_EXEC_CONTROL ||
      (!memory.coherent && !memory.sync))
    return ATLAS_HOST_INVALID;
  *host = (atlas_host){0};
  host->map = map;
  host->mmio = mmio;
  host->memory = memory;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_set_clock(atlas_host *host,
                                      atlas_host_read_clock clock, void *context) {
  if (!host) return ATLAS_HOST_INVALID;
  if (host->active) return ATLAS_HOST_BUSY;
  host->clock = clock;
  host->clock_context = context;
  host->timings = (atlas_host_timings){0};
  return ATLAS_HOST_OK;
}

uint64_t atlas_host_now(const atlas_host *host) {
  return host && host->clock ? host->clock(host->clock_context) : 0;
}

static void drop_images(atlas_host *host) {
  host->image_slot_count = 0;
  host->image_slot_end = 2;
  host->image_selected = 0;
}

uint32_t atlas_host_entry_jump(size_t entry_word) {
  uint32_t immediate = (uint32_t)entry_word * 2u;
  return (((immediate >> 20) & 1u) << 31) | (((immediate >> 1) & 1023u) << 21) |
         (((immediate >> 11) & 1u) << 20) | (((immediate >> 12) & 255u) << 12) | 0x6fu;
}

atlas_host_result atlas_host_keep_images(atlas_host *host, uint32_t *copy, size_t copy_words,
                                         atlas_host_image_slot *slots, size_t slot_capacity) {
  if (!host)
    return ATLAS_HOST_INVALID;
  int release = !copy && !copy_words && !slots && !slot_capacity;
  if (!release && (!copy || !slots || !slot_capacity || copy_words < 3 ||
      copy_words > host->map.imem_capacity_bytes / sizeof(*copy) || copy_words > 0x7ffffu))
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (release && !host->image_slots)
    return ATLAS_HOST_OK;
  atlas_host_result result = atlas_host_invalidate_program(host);
  if (result) return result;
  host->imem_copy = copy;
  host->imem_copy_words = copy_words;
  host->image_slots = slots;
  host->image_slot_capacity = slot_capacity;
  drop_images(host);
  return ATLAS_HOST_OK;
}

static void write_word(atlas_host *host, size_t index, uint32_t word) {
  host->mmio.write32(host->mmio.context, host->map.imem_base + 4 * index, word);
  host->imem_copy[index] = word;
  ++host->imem_words_written;
}

static int same_words(const uint32_t *lhs, const uint32_t *rhs, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (lhs[i] != rhs[i]) return 0;
  return 1;
}

/* The host copy holds every word written since the image was placed, so it
 * proves the slot's IMEM words without reading IMEM back. */
static atlas_host_result place_image(atlas_host *host, const uint32_t *words, size_t count) {
  if (host->active)
    return ATLAS_HOST_BUSY;
  host->program_loaded = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  host->raw_completion = 0;
  if (!words || !count || count > host->imem_copy_words - 2)
    return ATLAS_HOST_INVALID;
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  uint64_t use = host->image_loads + host->image_reuses;
  atlas_host_image_slot *slot = 0, *oldest = 0;
  for (size_t i = 0; i < host->image_slot_count && !slot; ++i) {
    atlas_host_image_slot *candidate = &host->image_slots[i];
    if (candidate->word_count != count) continue;
    if (same_words(host->imem_copy + candidate->offset, words, count)) slot = candidate;
    else if (!oldest || candidate->last_use < oldest->last_use) oldest = candidate;
  }
  if (slot) {
    ++host->image_reuses;
  } else if (oldest) {
    slot = oldest;
    for (size_t i = 0; i < count; ++i)
      if (host->imem_copy[slot->offset + i] != words[i]) write_word(host, slot->offset + i, words[i]);
    ++host->image_loads;
  } else {
    if (host->image_slot_count == host->image_slot_capacity ||
        count > host->imem_copy_words - host->image_slot_end)
      drop_images(host);
    slot = &host->image_slots[host->image_slot_count++];
    *slot = (atlas_host_image_slot){host->image_slot_end, count, 0};
    host->image_slot_end += count;
    for (size_t i = 0; i < count; ++i) write_word(host, slot->offset + i, words[i]);
    ++host->image_loads;
  }
  slot->last_use = use;
  if (host->image_selected != slot->offset) {
    write_word(host, 1, 0x00000013u);
    write_word(host, 0, atlas_host_entry_jump(slot->offset));
    host->image_selected = slot->offset;
  }
  host->program_loaded = 1;
  return ATLAS_HOST_OK;
}

/* Read the line of WORD into the cache. No instruction waits for x0, so the core goes on at once. */
static void read_ahead(const uint32_t *word) {
#if defined(__riscv)
  __asm__ __volatile__("lw x0, %0" ::"m"(*word));
#else
  (void)*(volatile const uint32_t *)word;
#endif
}

/* Write a program from the start of IMEM. A directly mapped IMEM takes two words at a time, while the next four lines of
 * the program come from memory. These stores need no order among themselves, since Atlas is halted, and the fence in
 * start_program puts all of them before the start write. */
static void write_words(atlas_host *host, const uint32_t *words, size_t count) {
  enum { LINE = 64 / sizeof(*words), AHEAD = 4 * LINE };
  const uintptr_t base = host->map.imem_base;
  size_t i = 0;
  if (host->mmio.write32 == atlas_host_direct_write32 && base % 8 == 0) {
    for (size_t line = LINE; line < AHEAD && line < count; line += LINE) read_ahead(words + line);
    for (; i + 1 < count; i += 2) {
      if (i % LINE == 0 && i + AHEAD < count) read_ahead(words + i + AHEAD);
      *(volatile uint64_t *)(base + 4 * i) = words[i] | (uint64_t)words[i + 1] << 32;
    }
  }
  for (; i < count; ++i) host->mmio.write32(host->mmio.context, base + 4 * i, words[i]);
}

static atlas_host_result load_program(atlas_host *host, const uint32_t *words,
                                  size_t word_count) {
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (host->image_slots)
    return place_image(host, words, word_count);
  /* A failed replacement must not leave the previous program launchable. */
  host->program_loaded = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  host->raw_completion = 0;
  if (!words || !word_count ||
      word_count > host->map.imem_capacity_bytes / sizeof(uint32_t))
    return ATLAS_HOST_INVALID;
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  write_words(host, words, word_count);
  host->program_loaded = 1;
  ++host->image_loads;
  host->imem_words_written += word_count;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_load(atlas_host *host, const uint32_t *words,
                                  size_t word_count) {
  uint64_t begin = atlas_host_now(host);
  atlas_host_result result = load_program(host, words, word_count);
  if (host && host->clock) host->timings.load_ticks += atlas_host_now(host) - begin;
  return result;
}

atlas_host_result atlas_host_ensure_loaded(atlas_host *host,
                                         const uint32_t *words, size_t count) {
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (host->image_slots)
    return atlas_host_load(host, words, count);
  if (words && count && count <= host->map.imem_capacity_bytes / sizeof(*words) &&
      host->program_loaded && !host->raw_completion && host->resident_words &&
      host->resident_word_count == count &&
      same_words(host->resident_words, words, count)) {
    if (!(host->mmio.read32(host->mmio.context,
                           host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
      return ATLAS_HOST_NOT_READY;
    ++host->image_reuses;
    return ATLAS_HOST_OK;
  }
  atlas_host_result result = atlas_host_load(host, words, count);
  if (result == ATLAS_HOST_OK) {
    host->resident_words = words;
    host->resident_word_count = count;
  }
  return result;
}

/* No allocation or tensor wrapper: retain original PCs and extend the terminal
 * epilogue in place. These standard CSR encodings match Atlas scalar decode. */
static atlas_host_result load_raw_program(atlas_host *host, const uint32_t *words, size_t word_count) {
  static const uint32_t epilogue[] = {
      0x00000013u,              /* NOP: also separates a preceding DELAY from CSR read. */
      0xc1102ff3u,              /* CSRRS x31, DBG1, x0 */
      0x00000013u, 0xc10f9073u, /* CSRRW x0, DBG0, x31 */
      0x00000013u, 0x00000073u,
  };
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  host->program_loaded = 0;
  host->raw_completion = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  if (host->image_slots) drop_images(host);
  size_t capacity = host->map.imem_capacity_bytes / sizeof(uint32_t);
  if (!words || !word_count || capacity < 6 || word_count > capacity - 5 || words[word_count - 1] != 0x00000073u)
    return ATLAS_HOST_INVALID;
  for (size_t index = 0; index < word_count - 1; ++index) {
    uint32_t word = words[index];
    if (word == 0x00000073u || word == 0x00100073u)
      return ATLAS_HOST_INVALID;
    if ((word & 0x7fu) == 0x73u) {
      unsigned csr = word >> 20, kind = (word >> 12) & 7u;
      unsigned source = (word >> 15) & 31u;
      int writes = kind == 1 || kind == 5 || (kind && source);
      if ((csr == 0xc10u || csr == 0xc11u) && writes)
        return ATLAS_HOST_INVALID;
    }
  }
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  write_words(host, words, word_count - 1);
  for (size_t index = 0; index < sizeof epilogue / sizeof epilogue[0]; ++index)
    host->mmio.write32(host->mmio.context, host->map.imem_base + 4 * (word_count - 1 + index), epilogue[index]);
  host->program_loaded = 1;
  host->raw_completion = 1;
  ++host->image_loads;
  host->imem_words_written += word_count + 5;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_load_raw(atlas_host *host, const uint32_t *words,
                                      size_t word_count) {
  uint64_t begin = atlas_host_now(host);
  atlas_host_result result = load_raw_program(host, words, word_count);
  if (host && host->clock) host->timings.load_ticks += atlas_host_now(host) - begin;
  return result;
}

atlas_host_result atlas_host_invalidate_program(atlas_host *host) {
  if (!host)
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  host->program_loaded = 0;
  host->resident_words = 0;
  host->resident_word_count = 0;
  host->raw_completion = 0;
  if (host->image_slots) drop_images(host);
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_reset_completed(atlas_host *host) {
  if (!host)
    return ATLAS_HOST_INVALID;
  /* This acknowledges the owner's completed reset; it does not reset hardware. */
  host->active = 0;
  host->launch_acknowledged = 0;
  host->active_buffers = 0;
  host->active_buffer_count = 0;
  return atlas_host_invalidate_program(host);
}

static atlas_host_result start_program(atlas_host *host,
                                      const atlas_host_buffer *buffers,
                                      size_t buffer_count) {
  if (!host || (buffer_count && !buffers))
    return ATLAS_HOST_INVALID;
  if (host->active)
    return ATLAS_HOST_BUSY;
  if (!host->program_loaded)
    return ATLAS_HOST_NOT_READY;
  if (!(host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS) & ATLAS_HALTED))
    return ATLAS_HOST_NOT_READY;
  for (size_t index = 0; index < buffer_count; ++index) {
    const atlas_host_buffer *buffer = &buffers[index];
    uintptr_t limit = host->raw_completion ? UINTPTR_MAX : UINT32_MAX;
    if (!buffer->size_bytes || buffer->address > limit || buffer->size_bytes - 1 > limit - buffer->address ||
        buffer->access < ATLAS_HOST_DEVICE_READ || buffer->access > ATLAS_HOST_DEVICE_READ_WRITE)
      return ATLAS_HOST_INVALID;
  }
  if (host->raw_completion && host->invocation_sequence == UINT32_MAX)
    return ATLAS_HOST_NOT_READY;
  if (!host->memory.coherent) {
    for (size_t index = 0; index < buffer_count; ++index)
      if (host->memory.sync(host->memory.context, &buffers[index], 1))
        return ATLAS_HOST_CACHE_ERROR;
  }
  host->active_buffers = buffers;
  host->active_buffer_count = buffer_count;
  host->active = 1;
  host->launch_acknowledged = 0;
  if (host->raw_completion) {
    ++host->invocation_sequence;
    host->mmio.write32(host->mmio.context, host->map.csr_base + ATLAS_CSR_DBG0, 0);
    host->mmio.write32(host->mmio.context, host->map.csr_base + ATLAS_CSR_DBG1, host->invocation_sequence);
  } else {
    /* Atlas is halted, so this count holds until the start write takes effect. */
    host->start_retired = host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_RETIRED);
  }
  atlas_host_fence();
  host->mmio.write32(host->mmio.context, host->map.csr_base + ATLAS_CSR_EXEC_CONTROL, 1);
  ++host->launches;
  return ATLAS_HOST_OK;
}

atlas_host_result atlas_host_start(atlas_host *host,
                                   const atlas_host_buffer *buffers,
                                   size_t buffer_count) {
  uint64_t begin = atlas_host_now(host);
  atlas_host_result result = start_program(host, buffers, buffer_count);
  if (host && host->clock) host->timings.start_ticks += atlas_host_now(host) - begin;
  return result;
}

atlas_host_result atlas_host_poll(atlas_host *host) {
  if (!host || !host->active)
    return ATLAS_HOST_NOT_READY;
  /* Marker first: a status sample preceding publication could be the old
   * invocation's ECALL while the new invocation is still in its epilogue. */
  uint32_t marker =
      host->raw_completion ? host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_DBG0) : 0;
  uint32_t status = host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_STATUS);
  if (!(status & ATLAS_HALTED)) {
    host->launch_acknowledged = 1;
    return ATLAS_HOST_BUSY;
  }
  unsigned reason = (status >> ATLAS_HALT_REASON_SHIFT) & 3;
  if (!reason) {
    host->launch_acknowledged = 1;
    return ATLAS_HOST_BUSY;
  }
  /* A previous ECALL may remain visible until the start write reaches CSRFile.
   * Raw streams publish their invocation marker before ECALL. Legacy streams
   * acknowledge retirement, then consume the following status read. */
  if (host->raw_completion) {
    if (marker != host->invocation_sequence) {
      /* A terminal fault is diagnosable after start was observed; absent
       * that evidence an old halt remains indistinguishable from a new one. */
      if (!host->launch_acknowledged || reason == ATLAS_ECALL)
        return ATLAS_HOST_BUSY;
    }
  } else if (!host->launch_acknowledged) {
    host->launch_acknowledged =
        (host->mmio.read32(host->mmio.context, host->map.csr_base + ATLAS_CSR_RETIRED) != host->start_retired);
    return ATLAS_HOST_BUSY;
  }
  if (reason != ATLAS_ECALL) {
    /* A scalar fault is not a drain: raw ownership remains retained. */
    if (host->raw_completion)
      return ATLAS_HOST_BAD_HALT;
    host->active = 0;
    host->launch_acknowledged = 0;
    host->active_buffers = 0;
    host->active_buffer_count = 0;
    return ATLAS_HOST_BAD_HALT;
  }
  atlas_host_fence();
  if (!host->memory.coherent) {
    for (size_t index = 0; index < host->active_buffer_count; ++index)
      if (host->active_buffers[index].access != ATLAS_HOST_DEVICE_READ &&
          host->memory.sync(host->memory.context, &host->active_buffers[index], 0))
        return ATLAS_HOST_CACHE_ERROR;
  }
  host->active = 0;
  host->launch_acknowledged = 0;
  host->active_buffers = 0;
  host->active_buffer_count = 0;
  return ATLAS_HOST_OK;
}

static atlas_host_result wait_program(atlas_host *host, size_t max_polls) {
  if (!host || !host->active)
    return ATLAS_HOST_NOT_READY;
  for (size_t poll = 0; poll < max_polls; ++poll) {
    atlas_host_result result = atlas_host_poll(host);
    if (result != ATLAS_HOST_BUSY)
      return result;
  }
  return ATLAS_HOST_TIMEOUT;
}

atlas_host_result atlas_host_wait(atlas_host *host, size_t max_polls) {
  uint64_t begin = atlas_host_now(host);
  atlas_host_result result = wait_program(host, max_polls);
  if (host && host->clock) host->timings.wait_ticks += atlas_host_now(host) - begin;
  return result;
}
