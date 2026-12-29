static unsigned long cycle(void) {
  unsigned long value;
  __asm__ volatile("rdcycle %0" : "=r"(value) :: "memory");
  return value;
}
