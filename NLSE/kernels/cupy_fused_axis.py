"""The fused-axis passes on CUDA: built, launched and cached per device."""

from typing import Any

import cupy as cp
import numpy as np

from . import templating
from .fused_axis import FusedAxisPasses, PassShape, turns

NVRTC_OPTIONS = ("-std=c++17",)
# col_pass blocks an SM is asked to hold at once, where their shared memory fits
COLUMN_BLOCKS_PER_SM = 2
# Bytes a thread may spill at that many blocks before it is built for one, which leaves
# it twice the registers: a Lie step that spills 48 is 10% slower at one block, a
# pair's smooth_col that spills 120 is 7% faster (RTX 3050, 2048 x 2048).
SPILL_BYTES = 64
_KERNELS: dict = {}


class FusedAxisKernels(FusedAxisPasses):
    """The passes on the current device, a line pass's tile its own (``_shape_of``).

    Args:
        shape (PassShape): The length, and how a block shares it out.
    """

    def __init__(self, shape: PassShape) -> None:
        super().__init__(shape, cp.asarray(turns(shape.n)))

    def _build(self, name: str, defines: dict) -> Any:
        """Compile kernel ``name``, a column pass for the blocks an SM that suit it."""
        if not defines["COLUMN_"]:
            # no bound: one of 1 lets nvcc take registers till a block an SM is left
            return self._compiled(name, defines, "")
        smem = self._shape_of(name).local_bytes
        per_sm = cp.cuda.Device().attributes["MaxSharedMemoryPerMultiprocessor"]
        if COLUMN_BLOCKS_PER_SM * smem > per_sm:
            return self._compiled(name, defines, ", 1")
        kernel = self._compiled(name, defines, f", {COLUMN_BLOCKS_PER_SM}")
        if kernel.local_size_bytes <= SPILL_BYTES:
            return kernel
        alone = self._compiled(name, defines, ", 1")
        return min(kernel, alone, key=lambda built: built.local_size_bytes)

    def _compiled(self, name: str, defines: dict, bound: str) -> Any:
        """Compile kernel ``name`` under a launch bound, ``MIN_GROUPS_``'s text."""
        source = templating.fused_axis_source("CUDA", {**defines, "MIN_GROUPS_": bound})
        kernel = cp.RawModule(code=source, options=NVRTC_OPTIONS).get_function(name)
        kernel.max_dynamic_shared_size_bytes = self._shape_of(name).local_bytes
        return kernel

    def _launch(self, name: str, kernel: Any, groups: tuple, args: tuple) -> None:
        """Launch blocks of ``_shape_of(name)``; a None argument is a null pointer."""
        shape = self._shape_of(name)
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


def kernels(shape: PassShape) -> FusedAxisKernels:
    """Return a shape's kernels on the current device, made once.

    Each kernel is built at its first launch (``FusedAxisPasses``).
    """
    key = (cp.cuda.Device().id, shape)
    if key not in _KERNELS:
        _KERNELS[key] = FusedAxisKernels(shape)
    return _KERNELS[key]
