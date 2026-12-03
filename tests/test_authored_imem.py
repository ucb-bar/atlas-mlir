"""Admission and bounded fallback for authored instruction image residency."""

from copy import deepcopy
from hashlib import sha256

import pytest

from atlas_mlir_native.authored_imem import pc_independent, select
from atlas_mlir.exactness.resident_schedule import resident_schedule


@pytest.mark.parametrize('instruction', [0x17, 0x63, 0x67, 0x6f, 0x73, 0x100073,
                                       0xc1009173, 0xc1002073, 0xc1109073])
def test_pc_observers_control_flow_and_early_halts_keep_word_zero(instruction):
    assert not pc_independent([instruction, 0x73])


def publication():
    raw = [b''.join(word.to_bytes(4, 'little') for word in words)
           for words in ([0x13] * 8 + [0x1f01067, 0xc1009073, 0x73], [0x13] * 16 + [0x73])]
    assert all(pc_independent([int.from_bytes(image[i:i+4], 'little') for i in range(0, len(image), 4)]) for image in raw)
    deployment = dict(placement='oot_fixed_window', calls=[dict(placement='host'), dict(launches_per_invocation=12)],
                      provider=dict(images=[dict(path=f'tiles/{i}/program.bin', sha256=sha256(image).hexdigest())
                                            for i, image in enumerate(raw)], host_map=dict(imem_bytes=256)),
                      host_allocation=dict(bytes=8192, declared_reservations=[dict(bytes=1024)]))
    return deployment, raw, {1: ([0, 1], 6)}


@pytest.mark.parametrize('fallback', ['disabled', 'onchip', 'host_capacity', 'one_image', 'pc_observer'])
def test_policy_falls_back_without_changing_publication(fallback):
    deployment, raw, schedules = publication()
    if fallback == 'onchip':
        deployment['placement'] = 'onchip'
    elif fallback == 'host_capacity':
        deployment['host_allocation']['bytes'] = 1100
    elif fallback == 'one_image':
        schedules = {1: ([0], 12)}
    elif fallback == 'pc_observer':
        raw[0] = (0x17).to_bytes(4, 'little') + raw[0][4:]
        deployment['provider']['images'][0]['sha256'] = sha256(raw[0]).hexdigest()
    before = deepcopy(deployment)
    assert select(deployment, raw, schedules, enabled=fallback != 'disabled') is None
    assert deployment == before


def test_resident_schedule_binds_launches_to_each_compiled_call():
    deployment, raw, schedules = publication()
    record = select(deployment, raw, schedules, enabled=True)
    assert record['image_loads'] == record['slots'] == 2
    schedule = resident_schedule(deployment)
    assert [digest for digest, _ in schedule['starts']] == [sha256(image).hexdigest() for image in raw] * 6
    record['starts'][0][0] = 1
    with pytest.raises(AssertionError, match="compiled calls' programs"):
        resident_schedule(deployment)


def test_a_missing_launch_cannot_publish_residency():
    deployment, raw, schedules = publication()
    with pytest.raises(ValueError, match='generated tile loop'):
        select(deployment, raw, {1: ([0, 1], 5)}, enabled=True)
