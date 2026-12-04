"""Validate published instruction residency without importing a simulator."""

def resident_schedule(deployment):
    """The deployment's resident start schedule for the functional runtime, or None for the word-0 rule.

    Read as data from provider.imem_residency. `calls` names, for every compiled call that launches, the published
    program of each of its launches; `starts` names each start's image and entry word. Every launching call must
    have its sequence, of its compiled launch count, and a call's own launch schedule must name the same images.
    The starts must then equal those sequences in call order, so each start is bound to the launch compiled for it,
    not to whichever published image IMEM holds. Missing or extra identity data refuses.
    """
    provider = deployment["provider"]
    record = provider.get("imem_residency")
    if not record:
        return None
    images, starts, calls = record.get("images"), record.get("starts"), record.get("calls")
    imem_words = provider["host_map"]["imem_bytes"] // 4
    paths = {row["path"]: row["sha256"] for row in provider["images"]}
    distinct = record.get("schema") == "atlas.imem_residency.v3"
    compact = distinct or record.get("schema") == "atlas.imem_residency.v2"
    capacity = record.get("copy_words")
    if compact:
        runtime = "atlas_host_ensure_distinct_image" if distinct else "atlas_host_ensure_compact_image"
        if (record.get("runtime") != runtime or type(capacity) is not int
                or not 3 <= capacity <= imem_words or record.get("host_shadow_bytes") != capacity * 4):
            raise AssertionError("compact IMEM shadow differs from its hardware capacity")
    elif (record.get("schema") != "atlas.imem_residency.v1" or record.get("runtime") != "atlas_host_keep_images"
          or capacity != imem_words):
        raise AssertionError("resident IMEM record differs from the deployment")
    if (type(images) is not list
            or not set(images) <= set(paths.values())
            or type(starts) is not list or len(starts) != record.get("launches")
            or any(type(row) is not list or len(row) != 2 or type(row[0]) is not int
                   or not 0 <= row[0] < len(images) for row in starts)):
        raise AssertionError("resident IMEM record differs from the deployment")
    launching = [call for call in provider["regions"] if call["launches_per_invocation"]]
    if type(calls) is not list or len(calls) != len(launching):
        raise AssertionError("resident IMEM record lacks a launching call's program identity")
    expected = []
    for call, row in zip(launching, calls):
        if (type(row) is not list or len(row) != 2 or row[0] != call["context_index"] or type(row[1]) is not list
                or len(row[1]) != call["launches_per_invocation"] or any(path not in paths for path in row[1])):
            raise AssertionError("resident IMEM record lacks a launching call's program identity")
        digests = [paths[path] for path in row[1]]
        launch = call.get("device_launch_schedule")
        if launch and digests != [launch["images"][run["image"]] for group in launch["groups"]
                                  for _ in range(group["repeat"]) for run in group["runs"] for _ in range(run["count"])]:
            raise AssertionError("resident call programs differ from the call's compiled launch schedule")
        expected += digests
    schedule = [(images[image], entry) for image, entry in starts]
    if [digest for digest, _ in schedule] != expected:
        raise AssertionError("resident start schedule differs from the compiled calls' programs")
    if compact:
        sizes = {row["sha256"]: row["bytes"] for row in provider["images"]}
        ends = []
        for digest, entry in schedule:
            size = sizes[digest]
            if type(size) is not int or size <= 0 or size % 4 or type(entry) is not int or entry < 2:
                raise AssertionError("invalid compact resident image frame")
            ends.append(entry + size // 4)
        if distinct:
            offsets, cursor = {}, 2
            for digest, entry in schedule:
                if digest not in offsets:
                    offsets[digest] = cursor
                    cursor += sizes[digest] // 4
                if entry != offsets[digest]:
                    raise AssertionError("distinct IMEM slot differs from the published first-use order")
            if record.get("slots") != len(offsets) or record.get("host_slot_bytes") != len(offsets) * 24:
                raise AssertionError("distinct IMEM table differs from the published working set")
        if max(ends, default=0) != capacity:
            raise AssertionError("compact resident frames differ from the published shadow")
    return dict(starts=schedule, imem_words=capacity)

