"""
An alternative 2D conservative weights kernel based on polygon clipping.

:func:`~regridding._weights._weights_conservative_2d._sweep.weights_conservative_2d`
sweeps the grid lines of *both* grids and accumulates boundary integrals,
which is fully general but forces a sequential walk along each line and a
pass over the output grid whose cost is independent of how small the input
grid is.

When the output grid is a uniform, axis-aligned lattice, the intersection of
an input cell with an output cell can instead be computed directly by
clipping, and the output grid is never swept.  Each input cell is clipped
against only the output cells its bounding box touches, so the work per cell
is bounded and every cell is independent of every other.

The clipping itself lives in
:mod:`._shared`, whose
source is compiled here for the CPU and in
:mod:`._cuda` for a
CUDA device.  So does that for cells which move, which is in
:mod:`._shared_averaged`.
"""

from typing import Any, Callable
import numpy as np
import numba
import regridding as rg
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
    "grid_is_uniform_rectilinear",
    "weights_conservative_2d_clipping",
    "cell_volume_averaged",
]


def _jit(function: Callable) -> Any:
    """Compile one of the shared kernel bodies for the CPU."""
    return numba.njit(cache=True, inline="always", error_model="numpy")(function)


def _jit_averaged(function: Callable) -> Any:
    """
    Compile one of the shared kernel bodies for cells which move for the CPU.

    They are not inlined, unlike those of :func:`_jit`, since they call each
    other from many more places, which would take far longer to compile.
    """
    return numba.njit(cache=True, error_model="numpy")(function)


_num_pair, _clip_cell = _build_shared(_jit, rg.geometry.cross_2d)

_num_pair_averaged, _clip_cell_averaged, _volume_averaged = _build_shared_averaged(
    _jit_averaged
)


def grid_is_uniform_rectilinear(
    grid: tuple[np.ndarray, np.ndarray],
    rtol: float = 1e-10,
) -> bool:
    """
    Test whether a grid of cell vertices is a uniform, axis-aligned lattice.

    This is the condition under which
    :func:`weights_conservative_2d_clipping` may be used in place of
    :func:`~regridding._weights._weights_conservative_2d._sweep.weights_conservative_2d`.

    Parameters
    ----------
    grid
        A 2D grid of cell vertices.
    rtol
        The relative tolerance used to decide whether the vertex spacing is
        constant.
    """

    x, y = grid

    if x.ndim != 2:  # pragma: nocover
        return False

    # `x` must vary only along the first axis and `y` only along the second
    if not np.array_equal(x, np.broadcast_to(x[:, :1], x.shape)):
        return False
    if not np.array_equal(y, np.broadcast_to(y[:1, :], y.shape)):
        return False

    step_x = np.diff(x[:, 0])
    step_y = np.diff(y[0, :])

    if step_x.size == 0 or step_y.size == 0:  # pragma: nocover
        return False
    if not np.all(np.isfinite(step_x)) or not np.all(np.isfinite(step_y)):
        return False
    if step_x[0] == 0 or step_y[0] == 0:  # pragma: nocover
        return False

    if not np.allclose(step_x, step_x[0], rtol=rtol, atol=0):
        return False
    if not np.allclose(step_y, step_y[0], rtol=rtol, atol=0):
        return False

    return True


@numba.njit(cache=True, parallel=True, error_model="numpy")
def _count_cells(
    x: np.ndarray,
    y: np.ndarray,
    num_cell_output_x: int,
    num_cell_output_y: int,
    counts: np.ndarray,
) -> None:
    """
    Run the counting pass over the grid, one thread per row of cells.

    What is counted, and why the count is what lets the clipping pass be
    scheduled in any order, is described by
    :func:`._shared.build`'s
    ``num_pair``, which this calls for each cell.

    Parameters
    ----------
    x
        The :math:`x` coordinates of the input grid's vertices, expressed in
        output-cell units.
    y
        The :math:`y` coordinates of the input grid's vertices, expressed in
        output-cell units.
    num_cell_output_x
        The number of output cells along the first axis.
    num_cell_output_y
        The number of output cells along the second axis.
    counts
        An output array for the per-cell counts.
    """

    num_x = x.shape[0] - 1
    num_y = x.shape[1] - 1

    for index_x in numba.prange(num_x):
        for index_y in range(num_y):
            counts[index_x * num_y + index_y] = _num_pair(
                x,
                y,
                index_x,
                index_y,
                num_cell_output_x,
                num_cell_output_y,
            )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def _clip_cells(
    x: np.ndarray,
    y: np.ndarray,
    weights_input: np.ndarray,
    num_cell_output_x: int,
    num_cell_output_y: int,
    offset: np.ndarray,
    indices_input: np.ndarray,
    indices_output: np.ndarray,
    values: np.ndarray,
) -> None:
    """
    Run the clipping pass over the grid, one thread per row of cells.

    The scratch space each row clips in is allocated here, since the host
    and the device allocate it differently.  What a cell does with it, and
    why the cells do not interfere, is described by
    :func:`._shared.build`'s
    ``clip_cell``, which this calls for each cell.

    Parameters
    ----------
    x
        The :math:`x` coordinates of the input grid's vertices, expressed in
        output-cell units.
    y
        The :math:`y` coordinates of the input grid's vertices, expressed in
        output-cell units.
    weights_input
        Weights applied to the values of the input grid before resampling.
    num_cell_output_x
        The number of output cells along the first axis.
    num_cell_output_y
        The number of output cells along the second axis.
    offset
        The index at which each input cell's slice of the output arrays
        begins, with one extra trailing element holding the total.
    indices_input
        An output array for the flattened index of the input cell.
    indices_output
        An output array for the flattened index of the output cell.
    values
        An output array for the weights.
    """

    num_x = x.shape[0] - 1
    num_y = x.shape[1] - 1

    for index_x in numba.prange(num_x):

        subject_x = np.empty(_num_slot)
        subject_y = np.empty(_num_slot)
        clipped_x = np.empty(_num_slot)
        clipped_y = np.empty(_num_slot)

        for index_y in range(num_y):

            index_cell = index_x * num_y + index_y

            _clip_cell(
                x,
                y,
                weights_input,
                num_cell_output_x,
                num_cell_output_y,
                index_x,
                index_y,
                index_cell,
                offset[index_cell],
                subject_x,
                subject_y,
                clipped_x,
                clipped_y,
                indices_input,
                indices_output,
                values,
            )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def _count_cells_averaged(
    x_start: np.ndarray,
    y_start: np.ndarray,
    x_stop: np.ndarray,
    y_stop: np.ndarray,
    num_cell_output_x: int,
    num_cell_output_y: int,
    counts: np.ndarray,
) -> None:
    """
    Run the counting pass over a grid which moves, as :func:`_count_cells`
    does over one which does not.

    Parameters
    ----------
    x_start
        The :math:`x` coordinates of the input grid's vertices where they
        start, expressed in output-cell units.
    y_start
        The :math:`y` coordinates of the input grid's vertices where they
        start, expressed in output-cell units.
    x_stop
        The :math:`x` coordinates of the input grid's vertices where they
        stop, expressed in output-cell units.
    y_stop
        The :math:`y` coordinates of the input grid's vertices where they
        stop, expressed in output-cell units.
    num_cell_output_x
        The number of output cells along the first axis.
    num_cell_output_y
        The number of output cells along the second axis.
    counts
        An output array for the per-cell counts.
    """

    num_x = x_start.shape[0] - 1
    num_y = x_start.shape[1] - 1

    for index_x in numba.prange(num_x):
        for index_y in range(num_y):
            counts[index_x * num_y + index_y] = _num_pair_averaged(
                x_start,
                y_start,
                x_stop,
                y_stop,
                index_x,
                index_y,
                num_cell_output_x,
                num_cell_output_y,
            )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def _clip_cells_averaged(
    x_start: np.ndarray,
    y_start: np.ndarray,
    x_stop: np.ndarray,
    y_stop: np.ndarray,
    weights_input: np.ndarray,
    num_cell_output_x: int,
    num_cell_output_y: int,
    offset: np.ndarray,
    indices_input: np.ndarray,
    indices_output: np.ndarray,
    values: np.ndarray,
) -> None:
    """
    Run the clipping pass over a grid which moves, as :func:`_clip_cells` does
    over one which does not.

    Parameters
    ----------
    x_start
        The :math:`x` coordinates of the input grid's vertices where they
        start, expressed in output-cell units.
    y_start
        The :math:`y` coordinates of the input grid's vertices where they
        start, expressed in output-cell units.
    x_stop
        The :math:`x` coordinates of the input grid's vertices where they
        stop, expressed in output-cell units.
    y_stop
        The :math:`y` coordinates of the input grid's vertices where they
        stop, expressed in output-cell units.
    weights_input
        Weights applied to the values of the input grid before resampling.
    num_cell_output_x
        The number of output cells along the first axis.
    num_cell_output_y
        The number of output cells along the second axis.
    offset
        The index at which each input cell's slice of the output arrays
        begins, with one extra trailing element holding the total.
    indices_input
        An output array for the flattened index of the input cell.
    indices_output
        An output array for the flattened index of the output cell.
    values
        An output array for the weights.
    """

    num_x = x_start.shape[0] - 1
    num_y = x_start.shape[1] - 1

    for index_x in numba.prange(num_x):

        solid = np.empty((8, 3))
        num_vertex = np.empty(_num_triangle, dtype=np.int64)
        pieces = np.empty((_num_triangle, _num_slot_averaged, 3))
        scratch = np.empty((2, _num_slot_averaged, 3))

        for index_y in range(num_y):

            index_cell = index_x * num_y + index_y

            _clip_cell_averaged(
                x_start,
                y_start,
                x_stop,
                y_stop,
                weights_input,
                num_cell_output_x,
                num_cell_output_y,
                index_x,
                index_y,
                index_cell,
                offset[index_cell],
                solid,
                num_vertex,
                pieces,
                scratch,
                indices_input,
                indices_output,
                values,
            )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def cell_volume_averaged(
    x_start: np.ndarray,
    y_start: np.ndarray,
    x_stop: np.ndarray,
    y_stop: np.ndarray,
) -> np.ndarray:
    """
    Compute the volume of the solid which each cell of a stack of 2D grids
    sweeps out while its vertices move, which is what the average weights of
    the cell are normalized by.

    Parameters
    ----------
    x_start
        The :math:`x` coordinates of the vertices where they start, with the
        grids stacked along the first axis.
    y_start
        The :math:`y` coordinates of the vertices where they start.
    x_stop
        The :math:`x` coordinates of the vertices where they stop.
    y_stop
        The :math:`y` coordinates of the vertices where they stop.
    """

    num_t, num_x, num_y = x_start.shape

    result = np.empty((num_t, num_x - 1, num_y - 1))

    for k in numba.prange(num_t * (num_x - 1)):
        t = k // (num_x - 1)
        i = k - t * (num_x - 1)
        for j in range(num_y - 1):
            result[t, i, j] = _volume_averaged(
                x_start[t],
                y_start[t],
                x_stop[t],
                y_stop[t],
                i,
                j,
            )

    return result


def _passes(averaged: bool) -> tuple[Callable[..., None], Callable[..., None]]:
    """
    The counting pass and the clipping pass to run over a grid.

    Parameters
    ----------
    averaged
        Whether the grid moves, and the weights are averaged over the motion.
    """
    if averaged:
        return _count_cells_averaged, _clip_cells_averaged
    return _count_cells, _clip_cells


def weights_conservative_2d_clipping(
    grid_input: tuple[np.ndarray, np.ndarray],
    grid_output: tuple[np.ndarray, np.ndarray],
    weights_input: None | np.ndarray = None,
    dtype: np.typing.DTypeLike = np.float64,
    dtype_indices: np.typing.DTypeLike = np.int64,
    grid_input_stop: None | tuple[np.ndarray, np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2D first-order conservative weights by clipping each input cell
    against the output cells its bounding box touches.

    The result uses the same convention as
    :func:`~regridding._weights._weights_conservative_2d._sweep.weights_conservative_2d`:
    a flat ``(indices_input, indices_output, values)`` triple in which each
    value is the fraction of the input cell shared with the output cell,
    optionally scaled by `weights_input`.  Duplicate pairs are summed by
    :func:`regridding.regrid_from_weights`, so the two kernels are
    interchangeable.

    Parameters
    ----------
    grid_input
        The vertices of the old grid.
        Both components must have the same 2D shape.
    grid_output
        The vertices of the new grid, which must satisfy
        :func:`grid_is_uniform_rectilinear`.
    weights_input
        Optional weights applied to the values of the input grid before
        resampling.
    dtype
        The floating-point type the weights are stored as.
    dtype_indices
        The integer type the indices are stored as.  The grids bound them,
        so whether they fit is known before any are written, which is how
        the device kernel decides it too.
    grid_input_stop
        Where the vertices of the old grid stop, if they move in straight
        lines from where `grid_input` puts them.  Each value is then the
        average over the motion of the fraction shared.
        If :obj:`None` (the default), they do not move.

    Raises
    ------
    ValueError
        If `grid_output` is not a uniform, axis-aligned lattice, or if the
        grids are too large for `dtype_indices` to address.

    Notes
    -----
    Signed areas are used throughout, so an input cell wound in the opposite
    sense to its grid is handled correctly, and so is a cell which is not
    convex.  An input cell whose edges cross each other (a "bowtie") is not,
    since Sutherland-Hodgman assumes a simple polygon.

    Unlike the sweep, this kernel does not need the coordinates to be
    perturbed to break degeneracies: coincident vertices and collinear edges
    are handled exactly.

    Each input cell is clipped against each of its candidate output cells
    once, so no pair is produced twice and the result comes out ordered by
    ``(indices_input, indices_output)`` already.  There is nothing for
    :func:`regridding._weights._weights_arrays._coalesce` to do to it, which
    is why the sweep is the only thing that runs through it.

    All of this is true of a grid which moves as well.  How its average is
    found, and what it is the average of if the cells change shape, is
    described by :mod:`._shared_averaged`.
    """

    if not grid_is_uniform_rectilinear(grid_output):
        raise ValueError(
            "`grid_output` must be a uniform, axis-aligned lattice to use the "
            "clipping kernel; use `weights_conservative_2d` instead"
        )

    x_output, y_output = grid_output

    num_cell_output_x = x_output.shape[0] - 1
    num_cell_output_y = y_output.shape[1] - 1

    # express the input grid in output-cell units, so that output cell
    # (i, j) is the unit square [i, i + 1] x [j, j + 1].  The weight is a
    # ratio of areas, so this change of scale cancels.
    step_x = x_output[1, 0] - x_output[0, 0]
    step_y = y_output[0, 1] - y_output[0, 0]

    # the coordinates the kernels take: those of the grid, or those where it
    # starts followed by those where it stops
    vertices = []
    for grid in (grid_input, grid_input_stop):
        if grid is not None:
            x, y = grid
            x = (np.ascontiguousarray(x, dtype=float) - x_output[0, 0]) / step_x
            y = (np.ascontiguousarray(y, dtype=float) - y_output[0, 0]) / step_y
            vertices += [x, y]

    count_cells, clip_cells = _passes(averaged=grid_input_stop is not None)

    num_x = vertices[0].shape[0] - 1
    num_y = vertices[0].shape[1] - 1

    check_indices_fit(
        num_x * num_y,
        num_cell_output_x * num_cell_output_y,
        dtype_indices,
    )

    if weights_input is None:
        weights_input = np.ones((num_x, num_y))
    else:
        weights_input = np.ascontiguousarray(
            np.broadcast_to(weights_input, (num_x, num_y)),
            dtype=float,
        )

    # an upper bound on the number of output cells each input cell can
    # touch, which reserves each cell a slice of the result and makes the
    # kernel's output independent of the thread schedule
    counts = np.empty(num_x * num_y, dtype=np.int64)
    count_cells(*vertices, num_cell_output_x, num_cell_output_y, counts)

    offset = np.zeros(num_x * num_y + 1, dtype=np.int64)
    np.cumsum(counts, out=offset[1:])

    num_total = int(offset[~0])

    indices_input = np.full(num_total, -1, dtype=dtype_indices)
    indices_output = np.zeros(num_total, dtype=dtype_indices)
    values = np.zeros(num_total, dtype=dtype)

    if num_total:
        clip_cells(
            *vertices,
            weights_input=weights_input,
            num_cell_output_x=num_cell_output_x,
            num_cell_output_y=num_cell_output_y,
            offset=offset,
            indices_input=indices_input,
            indices_output=indices_output,
            values=values,
        )

    keep = indices_input >= 0

    return indices_input[keep], indices_output[keep], values[keep]
