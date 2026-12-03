"""Check the published resident start before replaying observed reset-entry IMEM."""

import struct


class ResidentReplay:
    @classmethod
    def from_publication(cls, deployment, images):
        provider = deployment["provider"]
        if "imem_residency" not in provider:
            return None
        record = provider["imem_residency"]
        capacity = deployment["host_map"]["imem_bytes"] // 4
        if (record["schema"] != "atlas.imem_residency.v1"
                or record["runtime"] != "atlas_host_keep_images"
                or record["copy_words"] != capacity
                or not record["starts"] or len(record["starts"]) != record["launches"]):
            raise ValueError("invalid published resident IMEM schedule")
        published = {row["path"]: row["sha256"] for row in provider["images"]}
        expected = []
        for region, (context, paths) in zip(provider["regions"], record["calls"], strict=True):
            if context != region["context_index"] or len(paths) != region["launches_per_invocation"]:
                raise ValueError("published resident call differs from the compiled launch count")
            expected.extend(published[path] for path in paths)
        compiled = {identity: tuple(word for word, in struct.iter_unpack("<I", raw))
                    for identity, raw in images.items()}
        starts = []
        for image, entry in record["starts"]:
            if type(image) is not int or not 0 <= image < len(record["images"]):
                raise ValueError("resident start selects an unpublished image index")
            identity = record["images"][image]
            words = compiled[identity]
            if not words or type(entry) is not int or not 2 <= entry <= capacity - len(words):
                raise ValueError("published resident image lies outside IMEM")
            starts.append((identity, entry, words))
        if [identity for identity, _, _ in starts] != expected:
            raise ValueError("resident starts differ from the published call images")
        return cls(starts)

    def __init__(self, starts):
        self.starts = starts

    def launch(self, imem, index):
        if not 0 <= index < len(self.starts):
            raise ValueError("start beyond the published resident schedule")
        identity, entry, words = self.starts[index]
        jump = imem.get(0, 0)
        # Atlas JAL encodes displacement in halfwords. rd and opcode must be JAL x0.
        immediate = ((jump >> 31) << 20 | ((jump >> 21) & 0x3ff) << 1
                     | ((jump >> 20) & 1) << 11 | ((jump >> 12) & 0xff) << 12)
        if jump & 0xfff != 0x6f or immediate != 2 * entry or imem.get(1) != 0x13:
            raise ValueError("reset entry differs from the published resident start")
        if tuple(imem.get(entry + offset) for offset in range(len(words))) != words:
            raise ValueError("selected resident image differs from publication")
        return identity, entry, [imem[offset] for offset in range(entry + len(words))]
