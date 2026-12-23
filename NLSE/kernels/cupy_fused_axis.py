"""The fused-axis passes on CUDA: built, launched and cached per device."""

from typing import Any

import cupy as cp
import numpy as np

from . import templating
from .fused_axis import FusedAxisPasses, PassShape, turns

NVRTC_OPTIONS = ("-std=c++17",)
# col_pass blocks an SM is asked to hold at once, where their shared memory fits
COLUMN_BLOCKS_PER_SM = 2
# Those that keep three lines of a thread's points at once: at 2 blocks rk4_col's
# threads get 128 registers and spill some 500 bytes, pair_nonlocal_col's 64 and 400 on
# 4 columns of 1024, a step 22% longer (RTX 3050).
WIDE_COLUMNS = ("rk4_col", "pair_nonlocal_col")
WIDE_COLUMN_BLOCKS_PER_SM = 1
_KERNELS: dict = {}


class FusedAxisKernels(FusedAxisPasses):
    """The passes on the current device, a line pass's tile its own (``_shapes``).

    Args:
        shape (PassShape): The length, and how a block shares it out.
    """

    def __init__(self, shape: PassShape) -> None:
        super().__init__(shape, cp.asarray(turns(shape.n)))

    def _build(self, name: str, defines: dict) -> Any:
        """Compile kernel ``name``."""
        smem = self._shapes[name].local_bytes
        per_sm = cp.cuda.Device().attributes["MaxSharedMemoryPerMultiprocessor"]
        if name in WIDE_COLUMNS:
            bound = f", {WIDE_COLUMN_BLOCKS_PER_SM}"
        elif defines["COLUMN_"]:
            fit = COLUMN_BLOCKS_PER_SM * smem <= per_sm
            bound = f", {COLUMN_BLOCKS_PER_SM if fit else 1}"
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


def kernels(shape: PassShape) -> FusedAxisKernels:
    """Return a shape's kernels on the current device, made once.

    Each kernel is built at its first launch (``FusedAxisPasses``).
    """
    key = (cp.cuda.Device().id, shape)
    if key not in _KERNELS:
        _KERNELS[key] = FusedAxisKernels(shape)
    return _KERNELS[key]
