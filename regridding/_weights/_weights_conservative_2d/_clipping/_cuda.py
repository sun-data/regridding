"""
The clipping kernel on a CUDA device, leaving the result in device memory.

The algorithm is not repeated here.  It lives in
:mod:`._shared`, and
this module compiles that same source for the device, exactly as
:mod:`._host` compiles it
for the host.  What remains here is only what a device needs and a CPU does
not: mapping threads onto cells, allocating the scratch space in local
memory, the prefix sum, and the device allocations.

Each input cell is independent and writes into its own slice of the result,
which is what makes the algorithm suit a GPU in the first place.
"""

import functools
from typing import Any, Callable
import numpy as np
import numba
from numba import cuda
import regridding as rg
from regridding import _cuda
from ._shared import (
    num_slot as _num_slot,
    build as _build_shared,
    check_indices_fit,
)
from ._shared_averaged import (
    num_slot as _num_slot_averaged,
    num_triangle as _num_triangle,
    build as _build_shared_averaged,
)

__all__ = [
    "weights_conservative_2d_clipping_cuda",
]

# `numba` declares several of the names below as intrinsics or with
# annotations which describe how the compiler calls them rather than how a
# kernel does, so the calls to them carry `type: ignore` comments.


def _jit(function: Callable) -> Any:
    """Compile one of the shared kernel bodies for a CUDA device."""
    return cuda.jit(device=True, inline=True)(function)


@functools.cache
def _build() -> tuple[Any, Any]:
    """
    Build the kernels.

    The clipping is done in double precision whatever the weights are
    stored as, which is what the host does and what keeps the two agreeing.
    Narrowing the arithmetic as well would save nothing: the kernel is
    bound by what it writes rather than by what it computes, so single
    precision is only worth having in the result.  Compiling takes a
    moment, so the kernels are kept.
    """

    # `numba.njit` keeps the undecorated source on the dispatcher as
    # `py_func`, and hands back the plain function instead when
    # `NUMBA_DISABLE_JIT` is set; a kernel cannot call the compiled one
    # either way, so it compiles the source for itself
    cross_2d = getattr(rg.geometry.cross_2d, "py_func", rg.geometry.cross_2d)

    num_pair, clip_cell = _build_shared(_jit, _jit(cross_2d))

    # the arrays the two kernels below take are device arrays, which `numba`
    # ships no type for, so they are annotated as `Any`
    @cuda.jit
    def count_cells(  # pragma: nocover
        x: Any,
        y: Any,
        num_output_x: int,
        num_output_y: int,
        counts: Any,
    ) -> None:
        """
        Count the output cells each input cell can touch.

        The prefix sum of this is where each cell writes its result, which is
        what lets the cells run independently.
        """
        index = cuda.grid(1)  # type: ignore[call-arg]
        num_y = x.shape[1] - 1
        if index >= (x.shape[0] - 1) * num_y:
            return
        index_x = index // num_y
        index_y = index - index_x * num_y

        counts[index] = num_pair(x, y, index_x, index_y, num_output_x, num_output_y)

    @cuda.jit
    def clip_cells(  # pragma: nocover
        x: Any,
        y: Any,
        weights_input: Any,
        num_output_x: int,
        num_output_y: int,
        offset: Any,
        indices_input: Any,
        indices_output: Any,
        values: Any,
    ) -> None:
        """
        Clip every input cell against the output cells it touches.

        Slots which receive no overlap keep the sentinel index of ``-1``
        they were initialized with, and the zeros beside it, and are
        dropped by the caller.
        """
        index = cuda.grid(1)  # type: ignore[call-arg]
        num_y = x.shape[1] - 1
        if index >= (x.shape[0] - 1) * num_y:
            return
        index_x = index // num_y
        index_y = index - index_x * num_y

        # `numba` annotates the shape of a local array as a `local`, so each
        # of these needs the annotation waived
        subject_x = cuda.local.array(_num_slot, numba.float64)  # type: ignore[arg-type]
        subject_y = cuda.local.array(_num_slot, numba.float64)  # type: ignore[arg-type]
        clipped_x = cuda.local.array(_num_slot, numba.float64)  # type: ignore[arg-type]
        clipped_y = cuda.local.array(_num_slot, numba.float64)  # type: ignore[arg-type]

        clip_cell(
            x,
            y,
            weights_input,
            num_output_x,
            num_output_y,
            index_x,
            index_y,
            index,
            offset[index],
            subject_x,
            subject_y,
            clipped_x,
            clipped_y,
            indices_input,
            indices_output,
            values,
        )

    return count_cells, clip_cells


@functools.cache
def _build_averaged() -> tuple[Any, Any]:
    """
    Build the kernels for a grid which moves, as :func:`_build` does those for
    one which does not.
    """

    num_pair, clip_cell, _ = _build_shared_averaged(_jit)

    @cuda.jit
    def count_cells(  # pragma: nocover
        x_start: Any,
        y_start: Any,
        x_stop: Any,
        y_stop: Any,
        num_output_x: int,
        num_output_y: int,
        counts: Any,
    ) -> None:
        """Count the output cells each input cell can touch as it moves."""
        index = cuda.grid(1)  # type: ignore[call-arg]
        num_y = x_start.shape[1] - 1
        if index >= (x_start.shape[0] - 1) * num_y:
            return
        index_x = index // num_y
        index_y = index - index_x * num_y

        counts[index] = num_pair(
            x_start,
            y_start,
            x_stop,
            y_stop,
            index_x,
            index_y,
            num_output_x,
            num_output_y,
        )

    @cuda.jit
    def clip_cells(  # pragma: nocover
        x_start: Any,
        y_start: Any,
        x_stop: Any,
        y_stop: Any,
        weights_input: Any,
        num_output_x: int,
        num_output_y: int,
        offset: Any,
        indices_input: Any,
        indices_output: Any,
        values: Any,
    ) -> None:
        """
        Clip the solid which every input cell sweeps out against the output
        cells it touches, leaving the empty slots as the kernel for a grid
        which does not move does.
        """
        index = cuda.grid(1)  # type: ignore[call-arg]
        num_y = x_start.shape[1] - 1
        if index >= (x_start.shape[0] - 1) * num_y:
            return
        index_x = index // num_y
        index_y = index - index_x * num_y

        solid = cuda.local.array((8, 3), numba.float64)  # type: ignore[arg-type]
        num_vertex = cuda.local.array(_num_triangle, numba.int64)  # type: ignore[arg-type]
        pieces = cuda.local.array(  # type: ignore[arg-type]
            (_num_triangle, _num_slot_averaged, 3),
            numba.float64,
        )
        scratch = cuda.local.array(  # type: ignore[arg-type]
            (2, _num_slot_averaged, 3),
            numba.float64,
        )

        clip_cell(
            x_start,
            y_start,
            x_stop,
            y_stop,
            weights_input,
            num_output_x,
            num_output_y,
            index_x,
            index_y,
            index,
            offset[index],
            solid,
            num_vertex,
            pieces,
            scratch,
            indices_input,
            indices_output,
            values,
        )

    return count_cells, clip_cells


def _allocate_result(
    num: int,
    dtype: np.typing.DTypeLike,
    dtype_indices: np.typing.DTypeLike,
) -> tuple[Any, Any, Any]:
    """
    Allocate the three result arrays, initialized as the host leaves them.

    A slot which sees no overlap is never written by the clipping, so it
    keeps whatever it was allocated with.  The host builds its result with
    :func:`numpy.full` and :func:`numpy.zeros`, and this leaves the same,
    rather than leaving a reader which forgets to drop those slots looking
    at arbitrary memory.

    Parameters
    ----------
    num
        The number of slots to reserve.
    dtype
        The type of the weights.
    dtype_indices
        The type of the indices.  The sentinel is every bit set whatever
        the width, so it costs the same to leave.
    """
    return (
        _cuda.fill(_cuda.allocate(num, dtype_indices), -1),
        _cuda.zeros(num, dtype_indices),
        _cuda.zeros(num, dtype),
    )


def weights_conservative_2d_clipping_cuda(
    grid_input: tuple[np.ndarray, np.ndarray],
    grid_output: tuple[np.ndarray, np.ndarray],
    weights_input: None | np.ndarray = None,
    dtype: np.typing.DTypeLike = np.float64,
    dtype_indices: np.typing.DTypeLike = np.int64,
    threads: int = _cuda.threads,
    grid_input_stop: None | tuple[np.ndarray, np.ndarray] = None,
) -> tuple:
    """
    Compute 2D conservative weights on a CUDA device, and leave them there.

    The result uses the same convention as the host kernel, a flat
    ``(indices_input, indices_output, values)`` triple, but the three
    arrays are :class:`numba.cuda.cudadrv.devicearray.DeviceNDArray`.
    They expose ``__cuda_array_interface__``, so :func:`torch.as_tensor`
    wraps them without copying.

    Parameters
    ----------
    grid_input
        The vertices of the old grid.  May already be on the device, in
        which case they are expected in output-cell units and nothing is
        transferred.
    grid_output
        The vertices of the new grid, which must be a uniform,
        axis-aligned lattice.
    weights_input
        Optional weights applied to the values of the input grid before
        resampling.
    dtype
        The floating-point type the weights are stored as.  The clipping
        itself is done in double precision either way, as it is on the
        host.
    dtype_indices
        The integer type the indices are stored as.  The grids bound them,
        so whether they fit is known before any are written.
    threads
        The number of threads in each block.
    grid_input_stop
        Where the vertices of the old grid stop, if they move in straight
        lines from where `grid_input` puts them.  Each value is then the
        average over the motion of the fraction shared.
        If :obj:`None` (the default), they do not move.
    """

    if grid_input_stop is None:
        count_cells, clip_cells = _build()
    else:
        count_cells, clip_cells = _build_averaged()

    x_output, y_output = grid_output
    num_output_x = x_output.shape[0] - 1
    num_output_y = y_output.shape[1] - 1

    # the coordinates the kernels take: those of the grid, or those where it
    # starts followed by those where it stops
    vertices = []
    for grid in (grid_input, grid_input_stop):
        if grid is None:
            continue
        x, y = grid
        if not cuda.is_cuda_array(x):
            origin_x = float(x_output[0, 0])
            origin_y = float(y_output[0, 0])
            step_x = float(x_output[1, 0] - x_output[0, 0])
            step_y = float(y_output[0, 1] - y_output[0, 0])
            x = cuda.to_device(
                np.ascontiguousarray((np.asarray(x, float) - origin_x) / step_x)
            )
            y = cuda.to_device(
                np.ascontiguousarray((np.asarray(y, float) - origin_y) / step_y)
            )
        vertices += [x, y]

    num_x = vertices[0].shape[0] - 1
    num_y = vertices[0].shape[1] - 1
    num_cell = num_x * num_y
    blocks = (num_cell + threads - 1) // threads

    if weights_input is None:
        factor = _cuda.fill(_cuda.allocate((num_x, num_y), np.float64), 1, threads)
    elif cuda.is_cuda_array(weights_input):
        factor = weights_input
    else:
        factor = cuda.to_device(np.ascontiguousarray(weights_input, np.float64))

    check_indices_fit(num_cell, num_output_x * num_output_y, dtype_indices)

    counts = _cuda.allocate(num_cell, np.int64)
    count_cells[blocks, threads](  # type: ignore[index]
        *vertices,
        num_output_x,
        num_output_y,
        counts,
    )

    offset, num_total = _cuda.prefix_sum(counts, num_cell)

    indices_input, indices_output, values = _allocate_result(
        num_total,
        dtype,
        dtype_indices,
    )

    if not num_total:
        return indices_input, indices_output, values

    clip_cells[blocks, threads](  # type: ignore[index]
        *vertices,
        factor,
        num_output_x,
        num_output_y,
        offset,
        indices_input,
        indices_output,
        values,
    )

    return indices_input, indices_output, values
