import sys
import numpy as np
import numba
from numba.typed.typedlist import List as TypedList
from numba import literal_unroll
import regridding as rg
from .. import (
    _arrays,
    _grids,
)
from .._arrays import axis_x, axis_y

axes = (
    axis_x,
    axis_y,
)

__all__ = [
    "weights_conservative_2d",
]


@numba.njit(
    cache=True,
    fastmath=True,
)
def _compact_rows(
    rows: TypedList,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Flatten the ragged per-row lists of ``(input, output, weight)`` triples
    accumulated by the sweep into three flat arrays.

    This replaces the previously serial ``typed.List`` merge (a per-element
    append into one shared list) and the separate list-to-array conversion with
    a single copy into preallocated arrays.

    The loop is serial and indexes each row with ``range`` loop variables (which
    numba makes int64, even for ``range(len(...))``). numba casts a typed list's
    unsigned length to int64 -- emitting a warning that fails docs builds --
    when the list is iterated, or indexed inside a ``prange``; a plain serial
    ``range``/index loop avoids that.

    Parameters
    ----------
    rows
        The per-row lists of weight triples from every sweep pass.
    """

    n = len(rows)

    # total number of triples, counted (int64) rather than via the unsigned
    # ``len`` sum, which would be cast to int64 with a warning.
    total = 0
    for i in range(n):
        for _k in range(len(rows[i])):
            total += 1

    indices_input = np.empty(total, dtype=np.int64)
    indices_output = np.empty(total, dtype=np.int64)
    values = np.empty(total, dtype=np.float64)

    w = 0
    for i in range(n):
        row = rows[i]
        for k in range(len(row)):
            index_input, index_output, weight = row[k]
            indices_input[w] = index_input
            indices_output[w] = index_output
            values[w] = weight
            w += 1

    return indices_input, indices_output, values


def weights_conservative_2d(
    grid_input: tuple[np.ndarray, np.ndarray],
    grid_output: tuple[np.ndarray, np.ndarray],
    weights_input: None | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each cell of `grid_output`,
    compute the fraction of area shared with each cell of `grid_input`
    and save as a list of weights.

    The sweep is given its arguments as one type, whatever type they come
    in: writable, C-contiguous arrays of double precision, with weights of
    one if there are none, which leave the weights exactly as they are.  It
    takes minutes to compile, and :mod:`numba` would otherwise compile it
    again for each layout of the arrays it is given.  A grid which is
    already of that type is given as it is, without a copy.

    Parameters
    ----------
    grid_input
        The vertices of the old grid.
        Every component must have the same 2D shape.
    grid_output
        The vertices of the new grid.
        Every component must have the same 2D shape.
    weights_input
        Optional weights applied to the values of the input grid before
        resampling, which must broadcast to the shape of its cells.
    """
    x_input, y_input = (_c_double(c) for c in grid_input)
    x_output, y_output = (_c_double(c) for c in grid_output)

    # the sweep does not check its indices, so weights of the wrong shape
    # are refused here, instead of being read past their end
    shape_cells_input = tuple(n - 1 for n in x_input.shape)
    if weights_input is None:
        weights_input = np.ones(shape_cells_input)
    else:
        weights_input = _c_double(np.broadcast_to(weights_input, shape_cells_input))

    return _weights_conservative_2d(
        grid_input=(x_input, y_input),
        grid_output=(x_output, y_output),
        weights_input=weights_input,
        mirrored=(
            _orientation((x_input, y_input)) != _orientation((x_output, y_output))
        ),
    )


def _orientation(grid: tuple[np.ndarray, np.ndarray]) -> bool:
    """
    Whether the vertices of the cells of a grid go round counterclockwise,
    as they do if its two axes point along :math:`x` and :math:`y`.

    A grid is the way round that most of its cells are, so that a few large
    cells the other way round, such as those across the seam of a grid of
    longitudes that wraps, do not decide it for all of the others.
    Cells with a vertex which is not finite are ignored.

    Parameters
    ----------
    grid
        The vertices of the grid.
    """
    volume = _grids.grid_volume(grid)
    return bool(np.sum(volume < 0) <= np.sum(volume > 0))


def _c_double(a: np.ndarray) -> np.ndarray:
    """
    `a` as a writable, aligned, C-contiguous array of double precision, of
    the class :class:`numpy.ndarray` itself, copied only if it is not one
    already.
    """
    return np.require(a, dtype=np.float64, requirements=["C", "W", "A", "E"])


@numba.njit(
    cache=True,
    fastmath=True,
)
def _weights_conservative_2d(
    grid_input: tuple[np.ndarray, np.ndarray],
    grid_output: tuple[np.ndarray, np.ndarray],
    weights_input: np.ndarray,
    mirrored: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the weights of :func:`weights_conservative_2d`, from arguments of
    the one type it gives.

    Parameters
    ----------
    grid_input
        The vertices of the old grid.
    grid_output
        The vertices of the new grid.
    weights_input
        The weights applied to the values of the input grid before
        resampling, ones if there are none.
    mirrored
        Whether the cells of one grid go round the other way from those of
        the other grid.
    """

    volume_input = _grids.grid_volume(grid_input)

    # The area two cells share is found from the edges of both, each taken in
    # the direction its own grid goes round, and is divided by the area of the
    # input cell, which has the sign of that direction.  Where the edges are
    # those of the output grid, that has to be the direction of the output
    # grid instead.
    if mirrored:
        volume_sweep_output = -volume_input
    else:
        volume_sweep_output = volume_input

    # Collect the ragged per-row lists from every sweep pass, then flatten them
    # in one parallel compaction. The empty-range loops seed the nested typed
    # list element types without adding any elements.
    # `numba.typed.List()` is declared to return a plain `list` when Numba's
    # JIT is disabled, a mode this library is not usable in.
    rows: TypedList = TypedList()  # type: ignore[assignment]
    row_seed: TypedList = TypedList()  # type: ignore[assignment]
    for _ in range(0):  # pragma: nocover
        row_seed.append((0, 0, 0.0))
    for _ in range(0):  # pragma: nocover
        rows.append(row_seed)

    for sweep_input in (False, True):
        _sweep_grid(
            grid_input=grid_input,
            grid_output=grid_output,
            volume_input=volume_input if sweep_input else volume_sweep_output,
            weights_input=weights_input,
            rows=rows,
            sweep_input=sweep_input,
        )

    return _compact_rows(rows)


@numba.njit(
    cache=True,
    fastmath=True,
)
def _sweep_grid(
    grid_input: tuple[np.ndarray, np.ndarray],
    grid_output: tuple[np.ndarray, np.ndarray],
    volume_input: np.ndarray,
    weights_input: np.ndarray,
    rows: TypedList,
    sweep_input: bool,
) -> None:
    """
    Sweep along each of the two axes of either `grid_input` or `grid_output`
    and compute the weights.

    Parameters
    ----------
    grid_input
        The vertices of the old grid.
    grid_output
        The vertices of the new grid.
    volume_input
        The area of the input grid which will used to compute the weight.
    weights_input
        The weights applied to the values of the input grid before
        resampling, ones if there are none.
    rows
        The lists of ``(input, output, weight)`` triples of every row swept
        so far, to which the rows of this sweep are appended.
    sweep_input
        A boolean flag indicating whether to iterate along `grid_input`
        or `grid_output`.
        If :obj:`True`, this function sweeps along `grid_input`.
    """

    shape_input = grid_input[0].shape
    shape_output = grid_output[0].shape

    shape_cells_input = _grids.shape_centers(shape_input)
    shape_cells_output = _grids.shape_centers(shape_output)

    grid_sweep, grid_static = _grid_sweep_static(
        grid_input=grid_input,
        grid_output=grid_output,
        sweep_input=sweep_input,
    )

    x_sweep, y_sweep = grid_sweep
    x_static, y_static = grid_static

    bbox_static_lower = (x_static.min(), y_static.min())
    bbox_static_upper = (x_static.max(), y_static.max())

    boundary_static_x, boundary_static_y = _grids.grid_boundary(grid_static)

    for axis in literal_unroll(axes):

        _sweep_along_axis(
            grid_sweep=(
                _arrays.align_axis_right(x_sweep, axis),
                _arrays.align_axis_right(y_sweep, axis),
            ),
            grid_static=grid_static,
            bbox_static_lower=bbox_static_lower,
            bbox_static_upper=bbox_static_upper,
            boundary_static_x=boundary_static_x,
            boundary_static_y=boundary_static_y,
            volume_input=volume_input,
            shape_cells_input=shape_cells_input,
            shape_cells_output=shape_cells_output,
            weights_input=weights_input,
            rows=rows,
            sweep_input=sweep_input,
            axis_sweep=axis,
        )


@numba.njit(
    cache=True,
    fastmath=True,
    parallel=True,
)
def _sweep_along_axis(
    grid_sweep: tuple[np.ndarray, np.ndarray],
    grid_static: tuple[np.ndarray, np.ndarray],
    bbox_static_lower: tuple[float, float],
    bbox_static_upper: tuple[float, float],
    boundary_static_x: np.ndarray,
    boundary_static_y: np.ndarray,
    volume_input: np.ndarray,
    shape_cells_input: tuple[int, int],
    shape_cells_output: tuple[int, int],
    weights_input: np.ndarray,
    rows: TypedList,
    sweep_input: bool,
    axis_sweep: int,
) -> None:
    """
    Sweep along one logical axis of either `grid_input` or `grid_output`.
    At each edge, compute and save the corresponding weights to the neighboring
    cells.

    Parameters
    ----------
    grid_sweep
        The vertices of the sweep grid.
        The last axis of this grid must be the sweep axis.
    grid_static
        Coordinates of the static grid.
    bbox_static_lower
        The lower-left corner of the static grid's bounding box.
    bbox_static_upper
        The upper-right corner of the static grid's bounding box
    boundary_static_x
        The :math:`x` coordinate of the boundary of the static grid.
    boundary_static_y
        The :math:`y` coordinate of the boundary of the static grid.
    volume_input
        The volume of each cell in the input grid.
    shape_cells_input
        The number of cells along each axis of the input grid.
        This could be calculated from the other arguments,
        but we don't to save computation time.
    shape_cells_output
        The number of cells along each axis of the output grid.
        Like `shape_cells_input`,
        this could be calculated from the other arguments,
        but we don't to save computation time.
    weights_input
        The weights applied to the values of the input grid before
        resampling, ones if there are none.
    rows
        The lists of ``(input, output, weight)`` triples of every row swept
        so far, to which the rows of this sweep are appended.
    sweep_input
        A boolean flag indicating whether to iterate along `grid_input`
        or `grid_output`.
        If :obj:`True`, this function sweeps along `grid_input`.
    axis_sweep
        The logical axis of the sweep grid to iterate along.
    """

    x_sweep, y_sweep = grid_sweep

    shape_sweep = x_sweep.shape

    shape_sweep_x, shape_sweep_y = shape_sweep

    # `numba.typed.List()` is declared to return a plain `list` when Numba's
    # JIT is disabled, a mode this library is not usable in.
    weight_output: TypedList = TypedList()  # type: ignore[assignment]

    for i in range(shape_sweep_x):
        w: TypedList = TypedList()  # type: ignore[assignment]
        for _ in range(0):  # pragma: nocover
            w.append((0, 0, 0.0))
        weight_output.append(w)

    for index_sweep_x_prange in numba.prange(shape_sweep_x):

        # Calling a Numba type is a compile-time cast, but to a static checker
        # `numba.types.int64(...)` looks like the construction of a signature.
        index_sweep_x: int = numba.types.int64(  # type: ignore[assignment]
            index_sweep_x_prange
        )
        index_sweep_y = 0

        index_static_x = sys.maxsize
        index_static_y = sys.maxsize

        sweep_is_outside_static = True
        index_edge_last = sys.maxsize

        x1 = x_sweep[index_sweep_x, index_sweep_y]
        y1 = y_sweep[index_sweep_x, index_sweep_y]

        point_1 = x1, y1

        bbox_static = (bbox_static_lower, bbox_static_upper)

        if rg.geometry.point_is_inside_box_2d(
            point=point_1,
            box=bbox_static,
        ):
            if rg.geometry.point_is_inside_polygon(
                x=x1,
                y=y1,
                vertices_x=boundary_static_x,
                vertices_y=boundary_static_y,
            ):
                index_static_x, index_static_y = _grids.index_of_point_secant(
                    point=point_1,
                    grid=grid_static,
                )
                # The boundary test and the search of the cells round
                # separately, so a point within rounding error of the
                # boundary can pass the first and lie in no cell.  The row
                # then starts outside the static grid, as it would just
                # beyond the boundary.
                sweep_is_outside_static = index_static_x == sys.maxsize

        while index_sweep_y < (shape_sweep_y - 1):

            x2 = x_sweep[index_sweep_x, index_sweep_y + 1]
            y2 = y_sweep[index_sweep_x, index_sweep_y + 1]

            if sweep_is_outside_static:

                (
                    x1,
                    y1,
                    x2,
                    y2,
                    index_sweep_y,
                    index_static_x,
                    index_static_y,
                    index_edge_last,
                    sweep_is_outside_static,
                ) = _step_outside_static(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    index_sweep_y=index_sweep_y,
                    index_static_x=index_static_x,
                    index_static_y=index_static_y,
                    index_static_last=index_edge_last,
                    grid_static=grid_static,
                )

            else:

                (
                    x1,
                    y1,
                    x2,
                    y2,
                    index_sweep_y,
                    index_static_x,
                    index_static_y,
                    index_edge_last,
                    sweep_is_outside_static,
                ) = _step_inside_static(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    index_sweep_x=index_sweep_x,
                    index_sweep_y=index_sweep_y,
                    index_static_x=index_static_x,
                    index_static_y=index_static_y,
                    index_edge_last=index_edge_last,
                    grid_sweep=grid_sweep,
                    grid_static=grid_static,
                    volume_input=volume_input,
                    shape_cells_input=shape_cells_input,
                    shape_cells_output=shape_cells_output,
                    weights_input=weights_input,
                    weights_output=weight_output[index_sweep_x],
                    sweep_input=sweep_input,
                    axis_sweep=axis_sweep,
                )

            x1 = x2
            y1 = y2

    # Hand the ragged per-row lists to the shared collection; a single global
    # compaction (`_compact_rows`) flattens every sweep pass at once, avoiding
    # both the old serial `extend` and any per-pass array + `concatenate`.
    rows.extend(weight_output)


@numba.njit(
    cache=True,
    fastmath=True,
    inline="always",
    error_model="numpy",
)
def _step_outside_static(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    index_sweep_y: int,
    index_static_x: int,
    index_static_y: int,
    index_static_last: int,
    grid_static: tuple[np.ndarray, np.ndarray],
) -> tuple[
    float,
    float,
    float,
    float,
    int,
    int,
    int,
    int,
    bool,
]:
    """
    Check if the current line segment crosses the boundary.
    If it does, compute the intersection and return the intersection point
    and the indices of the `grid_static` where the intersection occurs.

    Parameters
    ----------
    x1
        The :math:`x`-coordinate of the line segment's starting point.
    y1
        The :math:`y`-coordinate of the line segment's starting point.
    x2
        The :math:`x`-coordinate of the line segment's ending point.
    y2
        The :math:`y`-coordinate of the line segment's ending point.
    index_sweep_y
        The vertical index of the current vertex in the sweep grid.
    index_static_x
        The horizontal index of the current vertex in the static grid.
    index_static_y
        The vertical index of the current vertex in the static grid.
    index_static_last
        The 1D index corresponding to the previous cell in the static grid.
    grid_static
        The vertices of the static grid.
    """

    index_edge_last = sys.maxsize
    sweep_is_outside_static = True

    p1 = (x1, y1)
    p2 = (x2, y2)

    x, y = grid_static

    shape_cells_static = _grids.shape_centers(x.shape)

    found_intercept = False
    t_min = np.inf

    for axis in axes:

        x_aligned = _arrays.align_axis_right(x, axis)
        y_aligned = _arrays.align_axis_right(y, axis)

        num_i, num_j = x_aligned.shape

        for direction_face in (0, 1):

            if direction_face > 0:
                j_edge = ~0
            else:
                j_edge = 0

            for i0 in range(num_i - 1):

                i1 = i0 + 1

                x3 = x_aligned[i0, j_edge]
                y3 = y_aligned[i0, j_edge]
                x4 = x_aligned[i1, j_edge]
                y4 = y_aligned[i1, j_edge]

                q1 = (x3, y3)
                q2 = (x4, y4)

                t, u = rg.geometry.two_line_segment_intersection_parameters(
                    p1=p1,
                    p2=p2,
                    q1=q1,
                    q2=q2,
                )

                if rg.geometry.two_line_segments_intersect(t, u):

                    if t < t_min:

                        m = i0
                        if direction_face > 0:
                            n = shape_cells_static[axis] - 1
                        else:
                            n = 0

                        if axis == axis_x:
                            _index_static_x = n
                            _index_static_y = m
                        else:
                            _index_static_x = m
                            _index_static_y = n

                        index_static_flat = _arrays.index_flat(
                            index=(_index_static_x, _index_static_y),
                            shape=shape_cells_static,
                        )

                        if index_static_flat == index_static_last:
                            continue

                        found_intercept = True
                        t_min = t

                        index_static_x = _index_static_x
                        index_static_y = _index_static_y

                        x2, y2 = rg.geometry.two_line_segment_intersection(
                            p1=p1,
                            p2=p2,
                            t=t,
                        )

                        index_edge_last = _arrays.index_flat(
                            index=(direction_face, axis),
                            shape=(2, 2),
                        )

                        sweep_is_outside_static = False

    if not found_intercept:
        index_sweep_y = index_sweep_y + 1

    return (
        x1,
        y1,
        x2,
        y2,
        index_sweep_y,
        index_static_x,
        index_static_y,
        index_edge_last,
        sweep_is_outside_static,
    )


@numba.njit(
    cache=True,
    fastmath=True,
    inline="always",
    error_model="numpy",
)
def _step_inside_static(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    index_sweep_x: int,
    index_sweep_y: int,
    index_static_x: int,
    index_static_y: int,
    index_edge_last: int,
    grid_sweep: tuple[np.ndarray, np.ndarray],
    grid_static: tuple[np.ndarray, np.ndarray],
    volume_input: np.ndarray,
    shape_cells_input: tuple[int, int],
    shape_cells_output: tuple[int, int],
    weights_input: np.ndarray,
    weights_output: TypedList[tuple[int, int, float]],
    sweep_input: bool,
    axis_sweep: int,
) -> tuple[
    float,
    float,
    float,
    float,
    int,
    int,
    int,
    int,
    bool,
]:
    """
    Check if the current line segment crosses any edge of the current cell
    in the static grid.
    If it does, compute the intersection point and indices of the new
    cell in the static grid.
    Otherwise, increment the index of the sweep grid.

    Parameters
    ----------
    x1
        The :math:`x`-coordinate of the line segment's starting point.
    y1
        The :math:`y`-coordinate of the line segment's starting point.
    x2
        The :math:`x`-coordinate of the line segment's ending point.
    y2
        The :math:`y`-coordinate of the line segment's ending point.
    index_sweep_x
        The horizontal index of the current vertex in the sweep grid.
    index_sweep_y
        The vertical index of the current vertex in the sweep grid.
    index_static_x
        The horizontal index of the current vertex in the static grid.
    index_static_y
        The vertical index of the current vertex in the static grid.
    index_edge_last
        The 1D index corresponding to the edge of the static grid crossed in
        the last step.
    grid_sweep
        The vertices of the sweep grid.
        The last axis of this grid must be the sweep axis.
    grid_static
        The vertices of the static grid.
    volume_input
        The volume of each cell in the input grid.
    shape_cells_input
        The number of cells along each axis of the input grid.
        This could be calculated from the other arguments,
        but we don't to save computation time.
    shape_cells_output
        The number of cells along each axis of the output grid.
        Like `shape_cells_input`,
        this could be calculated from the other arguments,
        but we don't to save computation time.
    weights_input
        The weights applied to the values of the input grid before
        resampling, ones if there are none.
    weights_output
        The current list of weights.
        New weights will be appended to this list.
    sweep_input
        A boolean flag indicating whether to iterate along `grid_input`
        or `grid_output`.
        If :obj:`True`, this function sweeps along `grid_input`.
    axis_sweep
        The logical axis of the sweep grid to iterate along.
    """
    sweep_is_outside_static = False

    p1 = (x1, y1)
    p2 = (x2, y2)

    x, y = grid_static

    if sweep_input:
        shape_cells_static = shape_cells_output
    else:
        shape_cells_static = shape_cells_input

    for v in range(len(_grids.indices_cell_vertex)):

        if v == index_edge_last:
            continue

        i3_vertex, j3_vertex = _grids.indices_cell_vertex[v - 1]
        i4_vertex, j4_vertex = _grids.indices_cell_vertex[v]

        i3_vertex = i3_vertex + index_static_x
        i4_vertex = i4_vertex + index_static_x

        j3_vertex = j3_vertex + index_static_y
        j4_vertex = j4_vertex + index_static_y

        x3 = x[i3_vertex, j3_vertex]
        y3 = y[i3_vertex, j3_vertex]

        x4 = x[i4_vertex, j4_vertex]
        y4 = y[i4_vertex, j4_vertex]

        q1 = (x3, y3)
        q2 = (x4, y4)

        t, u = rg.geometry.two_line_segment_intersection_parameters(
            p1=p1,
            p2=p2,
            q1=q1,
            q2=q2,
        )

        if rg.geometry.two_line_segments_intersect(t, u):

            x2, y2 = rg.geometry.two_line_segment_intersection(
                p1=p1,
                p2=p2,
                t=t,
            )

            nx, ny = _grids.cell_normals[v]

            _index_sweep_y = index_sweep_y
            _index_static_x = index_static_x + nx
            _index_static_y = index_static_y + ny
            index_edge_last = (v + 2) % 4

            break

    else:
        _index_sweep_y = index_sweep_y + 1
        _index_static_x = index_static_x
        _index_static_y = index_static_y
        index_edge_last = sys.maxsize

    _calc_and_save_weights(
        p1=(x1, y1),
        p2=(x2, y2),
        index_sweep=(index_sweep_x, index_sweep_y),
        index_static=(index_static_x, index_static_y),
        grid_sweep=grid_sweep,
        volume_input=volume_input,
        shape_cells_input=shape_cells_input,
        shape_cells_output=shape_cells_output,
        weights_input=weights_input,
        weights_output=weights_output,
        sweep_input=sweep_input,
        axis_sweep=axis_sweep,
    )

    if not _arrays.index_in_bounds(
        index=(_index_static_x, _index_static_y),
        shape=shape_cells_static,
    ):
        index_edge_last = _arrays.index_flat(
            index=(index_static_x, index_static_y),
            shape=shape_cells_static,
        )
        _index_static_x = sys.maxsize
        _index_static_y = sys.maxsize
        sweep_is_outside_static = True

    return (
        x1,
        y1,
        x2,
        y2,
        _index_sweep_y,
        _index_static_x,
        _index_static_y,
        index_edge_last,
        sweep_is_outside_static,
    )


@numba.njit(
    cache=True,
    fastmath=True,
    inline="always",
)
def _calc_and_save_weights(
    p1: tuple[float, float],
    p2: tuple[float, float],
    index_sweep: tuple[int, int],
    index_static: tuple[int, int],
    grid_sweep: tuple[np.ndarray, np.ndarray],
    volume_input: np.ndarray,
    shape_cells_input: tuple[int, int],
    shape_cells_output: tuple[int, int],
    weights_input: np.ndarray,
    weights_output: TypedList[tuple[int, int, float]],
    sweep_input: bool,
    axis_sweep: int,
) -> None:

    x_sweep, y_sweep = grid_sweep

    shape_sweep = x_sweep.shape

    i, j = index_sweep

    i_left = i - 1
    i_right = i

    area_sweep = rg.geometry.area_triangle(p1, p2)

    if axis_sweep == 0:
        area_sweep = -area_sweep

    if i_left >= 0:

        index_sweep_left = i_left, j

        index_input_left, index_output_left = _index_input_output(
            index_sweep=index_sweep_left,
            index_static=index_static,
            sweep_input=sweep_input,
            axis_sweep=axis_sweep,
        )

        area_input_left = volume_input[index_input_left]

        weight_left = area_sweep / area_input_left

        weight_left *= weights_input[index_input_left]

        index_input_left = _arrays.index_flat(index_input_left, shape_cells_input)
        index_output_left = _arrays.index_flat(index_output_left, shape_cells_output)

        weights_output.append((index_input_left, index_output_left, weight_left))

    if i_right < (shape_sweep[0] - 1):

        index_sweep_right = i_right, j

        index_input_right, index_output_right = _index_input_output(
            index_sweep=index_sweep_right,
            index_static=index_static,
            sweep_input=sweep_input,
            axis_sweep=axis_sweep,
        )

        area_input_right = volume_input[index_input_right]

        weight_right = -area_sweep / area_input_right

        weight_right *= weights_input[index_input_right]

        index_input_right = _arrays.index_flat(index_input_right, shape_cells_input)
        index_output_right = _arrays.index_flat(index_output_right, shape_cells_output)

        weights_output.append((index_input_right, index_output_right, weight_right))


@numba.njit(
    cache=True,
    fastmath=True,
    inline="always",
)
def _grid_sweep_static(
    grid_input: tuple[np.ndarray, np.ndarray],
    grid_output: tuple[np.ndarray, np.ndarray],
    sweep_input: bool,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """
    Given the input and output grids,
    prepare the sweep and static grids.

    Parameters
    ----------
    grid_input
        The vertices of the old grid.
    grid_output
        The vertices of the new grid.
    sweep_input
        A boolean flag indicating whether to iterate along `grid_input`
        or `grid_output`.
        If :obj:`True`, this function sweeps along `grid_input`.
    """
    if sweep_input:
        grid_sweep = grid_input
        grid_static = grid_output
    else:
        grid_sweep = grid_output
        grid_static = grid_input

    return grid_sweep, grid_static


@numba.njit(
    cache=True,
    fastmath=True,
    inline="always",
)
def _index_input_output(
    index_sweep: tuple[int, int],
    index_static: tuple[int, int],
    sweep_input: bool,
    axis_sweep: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """
    Convert indices on the sweep and static grids into indices on the
    input/output grids.

    Parameters
    ----------
    index_sweep
        The index on the sweep grid to convert.
    index_static
        The index on the static grid to convert.
    sweep_input
        A boolean flag indicating whether to iterate along `grid_input`
        or `grid_output`.
        If :obj:`True`, this function sweeps along `grid_input`.
    axis_sweep
        The logical axis of the `grid_sweep` we're iterating along.
    """

    i_sweep, j_sweep = index_sweep

    if axis_sweep == axis_x:
        index_sweep = j_sweep, i_sweep

    if sweep_input:
        index_input = index_sweep
        index_output = index_static
    else:
        index_input = index_static
        index_output = index_sweep

    return index_input, index_output
