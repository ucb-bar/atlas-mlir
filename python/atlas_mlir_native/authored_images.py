"""Prove authored launch images before their operations claim device placement."""

from dataclasses import replace
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory

from . import device_image
from .deployment_platform import DDR_ALIGNMENT
from .memory_windows import dma_span_in_window
from .soc import SOC, deployment_ddr
from .tile_abi import TileABI


class ImageSelection:
    def __init__(self, design, binaries, *, onchip=False, target_memory=None):
        self.design = design
        self.binaries = Path(binaries).resolve()
        self.onchip = onchip
        self.target_memory = target_memory
        self.geometry = TileABI.selected(design, self.binaries)
        if onchip:
            if target_memory is not None:
                raise ValueError("external DDR profiles require a board deployment")
            self.memory = SOC.memory_region("atlas_data")
            self.geometry = replace(self.geometry, input_base=self.memory.base)
        else:
            self.memory = deployment_ddr({"target_memory": target_memory})[0]
        self._images = {}
        self._refusals = {}
        self.optional = {}
        self.excluded = set()
        self.candidates = ImageTiles(self, building=True)

    def allows(self, phase, *args, operation=None, **kwargs):
        """Try the same complete phase that would run after placement."""
        if operation in self.excluded:
            return False
        tracked = self.onchip and operation is not None
        tiles = ImageTiles(self, building=True) if tracked else self.candidates
        try:
            phase(tiles, *args, **kwargs)
        except (ValueError, CalledProcessError):
            return False
        if tracked:
            self.optional[operation] = tuple(tiles)
        return True

    def exclude_largest(self, tiles):
        active = {op: keys for op, keys in self.optional.items() if op not in self.excluded}
        optional_keys = {key for keys in active.values() for key in keys}

        def footprint(key):
            _, image, (_, outputs), _, _ = tiles[key]
            outputs = (outputs,) if isinstance(outputs, dict) else outputs
            return max(port["address"] + port["bytes"] for port in outputs), len(image)

        largest = max((key for key in tiles if key in optional_keys), key=footprint, default=None)
        if largest is None:
            return False
        self.excluded.update(op for op, keys in active.items() if largest in keys)
        return True

    def _prove(self, key, build):
        if key in self._refusals:
            raise ValueError(self._refusals[key])
        if key not in self._images:
            from .vpu_image import _tool_module

            try:
                with TemporaryDirectory(prefix="atlas-authored-image-") as directory:
                    image, ports, standalone, resident, lowered = build(Path(directory) / "image")
                    self._check_frame(image, ports)
                    if (ring := _tool_module("check_dma_ring").check_binary(image))["status"] != "PASS":
                        raise ValueError(f"DMA ring order check failed at word {ring['word']}: {ring['reason']}")
                    if late := _tool_module("check_delay_floors").check_image(self.design, image):
                        raise ValueError(f"delay floor check failed: {late[0]}")
                    device_image.prove_instruction_budget(lowered, self.binaries)
            except (ValueError, CalledProcessError) as error:
                self._refusals[key] = str(error)
                raise
            self._images[key] = image, ports, standalone, resident
        return self._images[key]

    def _check_frame(self, image, ports):
        capacity = min(self.geometry.imem_bytes, SOC.memory_region("atlas_imem").capacity_bytes)
        if not image or len(image) % 4 or len(image) > capacity:
            raise ValueError("authored image does not fit selected IMEM")
        base = self.geometry.input_base
        if (base % DDR_ALIGNMENT
                or (base != self.memory.base if self.onchip else not self.memory.base < base < self.memory.end)):
            raise ValueError("authored image base is outside the selected I/O window")
        inputs, outputs = ports
        outputs = (outputs,) if isinstance(outputs, dict) else outputs
        for port in (*inputs, *outputs):
            address, size = port["address"], port["bytes"]
            if (address % 32 or size % 32 or not dma_span_in_window(address, size)
                    or address < base or address + size > self.memory.end):
                raise ValueError("authored image DMA span is outside the selected I/O window")

    def publication(self, design, binaries, *, onchip, target_memory):
        if (design.sha256 != self.design.sha256 or Path(binaries).resolve() != self.binaries
                or onchip != self.onchip or target_memory != self.target_memory):
            raise ValueError("publication target differs from the authored image proofs")
        return ImageTiles(self, building=False)


class ImageTiles(dict):
    """Give proved images indices in the order each phase traversal uses them."""

    def __init__(self, selection, *, building):
        super().__init__()
        self.selection = selection
        self.building = building
        self.parameter_images = {}

    def image(self, key, build, *, parameter=None):
        placed_key = (*key, parameter) if parameter is not None else key
        if placed_key not in self:
            if self.building:
                image = self.selection._prove(key, build)
            elif key in self.selection._refusals:
                raise ValueError(self.selection._refusals[key])
            else:
                image = self.selection._images[key]
            self[placed_key] = (len(self), *image)
            if parameter is not None:
                self.parameter_images[placed_key] = (key, parameter, build)
        return self[placed_key]

    def bind_parameters(self, base, offsets):
        for placed_key, (key, parameter, build) in self.parameter_images.items():
            address = base + offsets[parameter]
            index, _, (_, outputs), _, _ = self[placed_key]
            image = self.selection._prove((*key, address), lambda work: build(work, address))
            if outputs != image[1][1]:
                raise ValueError("binding a parameter changed the planned staging footprint")
            self[placed_key] = (index, *image)
