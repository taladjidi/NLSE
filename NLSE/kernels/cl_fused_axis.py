"""The fused-axis passes on OpenCL: built, launched and cached per context."""

import threading
from typing import Any

import numpy as np
import pyopencl as cl
from pyopencl import array as cla

from . import templating
from .fused_axis import FusedAxisPasses, PassShape

# As kernels.cl's: a * b + c in one rounding. No fast math: Isat may be inf.
BUILD_OPTIONS = ("-cl-mad-enable",)


class OpenCLPasses(FusedAxisPasses):
    """line_pass and col_pass on a queue's device.

    Args:
        queue (cl.CommandQueue): The queue they launch on.
        shape (PassShape): The length, and how a group shares it out.
    """

    def __init__(self, queue: cl.CommandQueue, shape: PassShape) -> None:
        tw = np.exp(-2j * np.pi * np.arange(shape.n) / shape.n)
        super().__init__(shape, cla.to_device(queue, tw.astype(np.complex64)))
        self._queue = queue
        self._typed: set = set()
        self._launching = threading.Lock()

    def _build(self, name: str, defines: dict) -> cl.Kernel:
        """Compile kernel ``name``.

        Its CL_KERNEL_WORK_GROUP_SIZE is not asked: NVIDIA's driver says 256 for
        every kernel yet runs 1024, and a driver that cannot run a size refuses
        the launch.
        """
        source = templating.fused_axis_source("OpenCL", defines)
        program = cl.Program(self._queue.context, source).build(
            options=list(BUILD_OPTIONS)
        )
        return cl.Kernel(program, name)

    def _launch(self, name: str, kernel: cl.Kernel, groups: tuple, args: tuple) -> None:
        """Launch groups of ``_shapes[name]``; a None argument is a null buffer."""
        # Two threads' arguments must not mix on one cl.Kernel.
        with self._launching:
            if kernel not in self._typed:
                # Untyped scalars cost a launch 130-150 us on Apple.
                kernel.set_scalar_arg_dtypes([_scalar_dtype(a) for a in args])
                self._typed.add(kernel)
            threads = self._shapes[name].threads
            kernel(
                self._queue,
                (groups[0] * threads, groups[1]),
                (threads, 1),
                *(a.data if isinstance(a, cla.Array) else a for a in args),
            )


def _scalar_dtype(value: Any) -> np.dtype | None:
    """Return a scalar argument's type; None for a buffer."""
    return value.dtype if isinstance(value, np.generic) else None


def fits(device: cl.Device, shape: PassShape) -> bool:
    """Whether a group of the shape is within the device's limits."""
    return (
        shape.local_bytes <= device.local_mem_size
        and shape.threads <= device.max_work_group_size
    )
