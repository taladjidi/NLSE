"""The fused-axis passes on CUDA: built, launched and cached per device."""

from typing import Any

import cupy as cp
import numpy as np

from . import templating
from .fused_axis import FusedAxisPasses, PassShape

NVRTC_OPTIONS = ("-std=c++17",)
COLUMN_TILES = (4, 2, 1)  # columns per col_pass block, the tuner's candidates
# col_pass blocks an SM is asked to hold at once, where their shared memory fits
COLUMN_BLOCKS_PER_SM = 2
_KERNELS: dict = {}


class FusedAxisKernels(FusedAxisPasses):
    """The passes on the current device, a line pass's tile its own (``_shapes``).

    Args:
        shape (PassShape): The length, and how a block shares it out.
    """

    def __init__(self, shape: PassShape) -> None:
        tw = np.exp(-2j * np.pi * np.arange(shape.n) / shape.n)
        super().__init__(shape, cp.asarray(tw.astype(np.complex64)))

    def _build(self, name: str, defines: dict) -> Any:
        """Compile kernel ``name``."""
        smem = self._shapes[name].local_bytes
        per_sm = cp.cuda.Device().attributes["MaxSharedMemoryPerMultiprocessor"]
        if defines["COLUMN_"]:
            held = COLUMN_BLOCKS_PER_SM * smem <= per_sm
            bound = f", {COLUMN_BLOCKS_PER_SM if held else 1}"
        else:
            # no bound: one of 1 lets nvcc take registers till a block an SM is left
            bound = ""
        source = templating.fused_axis_source("CUDA", {**defines, "MIN_GROUPS_": bound})
        kernel = cp.RawModule(code=source, options=NVRTC_OPTIONS).get_function(name)
        kernel.max_dynamic_shared_size_bytes = smem
        return kernel

    def _launch(self, name: str, kernel: Any, groups: tuple, args: tuple) -> None:
        """Launch blocks of ``_shapes[name]``; a None argument is a null pointer."""
        shape = self._shapes[name]
        kernel(
            groups,
            (shape.threads,),
            tuple(np.uint64(0) if a is None else a for a in args),
            shared_mem=shape.local_bytes,
        )


def fits(shape: PassShape) -> bool:
    """Whether a block of the shape is within the current device's limits."""
    attributes = cp.cuda.Device().attributes
    return (
        shape.local_bytes <= attributes["MaxSharedMemoryPerBlockOptin"]
        and shape.threads <= attributes["MaxThreadsPerBlock"]
    )


def column_tiles(n: int, slots: int) -> tuple:
    """Return the ``COLUMN_TILES`` a col_pass block of length n may take here.

    Those whose threads and shared memory a block of the current device may
    take, widest first.

    Args:
        n (int): The length, one of ``LENGTHS``.
        slots (int): Points a thread holds.
    """
    return tuple(t for t in COLUMN_TILES if fits(PassShape(n, slots, t)))


def kernels(n: int, slots: int, tile: int | None = None) -> FusedAxisKernels | None:
    """Return the kernels of length n, or None where the tile does not fit.

    Each kernel is built at its first launch (``FusedAxisPasses``).

    Args:
        n (int): The length, one of ``LENGTHS``.
        slots (int): Points a thread holds.
        tile (int or None): Columns per col_pass block, the tuner's
            (``cuda_tuning.slots``); None for the widest that fits, as lines
            and an untuned run take it.
    """
    device = cp.cuda.Device()
    key = (device.id, n, slots, tile)
    if key not in _KERNELS:
        tiles = column_tiles(n, slots)
        if tile is None:
            # The widest tile's kernels, shared with a call that names it.
            _KERNELS[key] = kernels(n, slots, tiles[0]) if tiles else None
        elif tile in tiles:
            _KERNELS[key] = FusedAxisKernels(PassShape(n, slots, tile))
        else:
            _KERNELS[key] = None
    return _KERNELS[key]
