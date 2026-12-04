"""Instruction residency for the authored, statically ordered tile callbacks."""

from hashlib import sha256

from .imem_residency import choose


def pc_independent(words):
    """Admit straight-line images with one terminal ECALL and the DBG0 write.

    No branch, link register, PC-relative address, early halt, or CSR read can
    observe the relocated PC or escape the selected image. More general images
    retain the word-zero path until their relocation contract is qualified.
    """
    return bool(words) and words[-1] == 0x73 and all(
        word & 0x7f not in (0x17, 0x63, 0x6f)
        # Atlas DELAY shares opcode 0x67 with JALR, but uses funct3=1
        # and has no register operands or control-flow effect.
        and (word & 0x7f != 0x67 or word & 0xfffff == 0x1067)
        and (word & 0x7f != 0x73 or (word >> 20 == 0xc10
             and (word >> 12) & 7 == 1 and (word >> 7) & 31 == 0))
        for word in words[:-1])


def select(deployment, images, schedules, *, enabled, compact=False):
    """Publish exact call/image order and select a cheaper, bounded IMEM policy."""
    if not enabled or deployment['placement'] == 'onchip':
        return None
    provider = deployment['provider']
    words = {sha256(raw).hexdigest(): [int.from_bytes(raw[i:i+4], 'little') for i in range(0, len(raw), 4)]
             for raw in images}
    paths = [row['path'] for row in provider['images']]
    digests = [row['sha256'] for row in provider['images']]
    calls, order, regions = [], [], []
    for index, call in enumerate(deployment['calls']):
        region = dict(call, context_index=index, launches_per_invocation=call.get('launches_per_invocation', 0))
        regions.append(region)
        if not region['launches_per_invocation']:
            continue
        selected, repeat = schedules[index]
        sequence = selected * repeat
        if len(sequence) != region['launches_per_invocation']:
            raise ValueError('authored IMEM schedule differs from the generated tile loop')
        calls.append([index, [paths[i] for i in sequence]])
        order.extend(digests[i] for i in sequence)
        region['device_launch_schedule'] = dict(images=[digests[i] for i in selected],
            groups=[dict(repeat=repeat, runs=[dict(image=i, count=1) for i in range(len(selected))])])
    capacity = provider['host_map']['imem_bytes'] // 4
    host = deployment['host_allocation']
    reserved = sum(row['bytes'] for row in host['declared_reservations'])
    available = host['bytes'] - reserved
    selected = choose(order, words, (), {key: pc_independent(value) for key, value in words.items()},
                      capacity, compact=compact, distinct_host_bytes=available)
    if selected is None:
        return None
    # Both the native and RV64 ABI use three 64-bit fields per image slot. The
    # C assertion and measured ELF sections enforce the actual object footprint.
    selected['host_shadow_bytes'] = 4 * selected['copy_words']
    selected['host_slot_bytes'] = 24 * selected['slots']
    if selected['host_shadow_bytes'] + selected['host_slot_bytes'] > available:
        return None
    selected['calls'] = calls
    provider.update(regions=regions, imem_residency=selected)
    return selected
