r"""
The clipping algorithm for cells which move, in a form both the host and a
CUDA device can compile.

:mod:`._shared` finds the fraction of a cell which each output cell shares.
This finds the average of that fraction while the vertices of the cell move
in straight lines, at a constant rate, from where they `start` to where they
`stop`.  With the progress :math:`t` of the motion from 0 to 1 as a third
coordinate, the cell sweeps out a solid, and the output cell
:math:`[i, i + 1] \times [j, j + 1]` is a column which spans the whole
motion, so the average is the volume which the two share over the volume of
the solid.

That volume is found from the surface of the solid alone.  By the divergence
theorem, for the field
:math:`(F_i(x), 0, 0)` with :math:`F_i(x) = \min(\max(x - i, 0), 1)`, it is

.. math::

    V_{ij} = \oint_{j \le y \le j + 1} F_i(x) \, dy \, dt,

over the part of the surface in the row :math:`j`, wherever it is in
:math:`x`.  The two ends of the solid, :math:`t = 0` and :math:`t = 1`, have no
extent in :math:`t` and add nothing.  That leaves the four sides which the
edges of the cell sweep out, as two triangles each.  Every triangle is clipped
to one row at a time, and then cut at one column after another, and
:math:`F_i` is linear on every piece.  The shared solid, which can have any
number of faces, is never assembled.

The two cells which share an edge split the side it sweeps out along the same
diagonal, so the solids fill the space between them without gaps or overlaps.

Everything said of :mod:`._shared` about sharing the source between the two
targets applies here too.
"""

from typing import Any, Callable
import numpy as np
from ._shared import _bounds, _corners

__all__ = [
    "num_triangle",
    "num_slot",
    "build",
]

num_triangle = 8
"""The number of triangles in the sides of a cell which moves."""

num_slot = 8
"""
The number of vertex slots reserved for a triangle being clipped.

Each of the two bounds of a row and the two bounds of a column can add a
vertex to a convex polygon, so a triangle has no more than seven.  The last
slot is for rounding, which can leave a polygon slightly less than convex.
"""

_tolerance = 1e-14
"""
The size of a sum of areas, relative to the sum of their magnitudes, under
which it is rounding error.

The surface outside an output cell cancels instead of being skipped, which
leaves rounding error in the output cells which the bounding box of the cell
touches and the cell itself does not.
"""

# the corners of the solid which each triangle joins, numbered as `_corners`
# orders the vertices of a cell, with those where the motion stops after those
# where it starts.  The edges all run from the vertex of lower index to the
# one of higher index, so the two cells which share an edge number its
# triangles the same way, and differ only in the sign.
_triangles = np.array(
    [
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [3, 2, 6],
        [3, 6, 7],
        [0, 3, 7],
        [0, 7, 4],
    ]
)

_signs = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])


def _clip(
    source: "np.ndarray",
    index_source: int,
    num: int,
    axis: int,
    sign: float,
    bound: float,
    closed: bool,
    target: "np.ndarray",
    index_target: int,
) -> int:
    """
    Clip a polygon in three dimensions against a plane normal to an axis.

    The point where an edge crosses the plane is always interpolated from the
    vertex which is clipped away towards the one which is kept, and is put on
    the plane exactly.  The two polygons which share an edge walk it in
    opposite directions, and so they cut it at the same point to the last bit,
    which is what lets the surface outside an output cell cancel.

    Parameters
    ----------
    source
        The polygons to clip one of, with the coordinates of each vertex along
        the last axis.
    index_source
        The index of the polygon in `source`.
    num
        The number of vertices of the polygon.
    axis
        The coordinate the plane is normal to.
    sign
        The side of the plane to keep.
    bound
        The coordinate of the plane.
    closed
        Whether the side to keep includes the plane itself.  A polygon which
        is cut in two needs this for one of its sides and not for the other.
        A polygon within rounding error of the plane can have most of its
        vertices on it, and so most of its area, which both sides would keep
        otherwise.
    target
        An output array for the result, which must not be the polygon itself.
    index_target
        The index of the result in `target`.

    Returns
    -------
    The number of vertices of the result, which is zero if all of the polygon
    is clipped away, and is never one or two, since a polygon which is cut has
    a vertex which is kept and two points where it is cut.
    """
    num_target = 0

    for k in range(num):

        k_next = k + 1
        if k_next == num:
            k_next = 0

        distance_1 = sign * (source[index_source, k, axis] - bound)
        distance_2 = sign * (source[index_source, k_next, axis] - bound)

        if closed:
            inside_1 = distance_1 >= 0
            inside_2 = distance_2 >= 0
        else:
            inside_1 = distance_1 > 0
            inside_2 = distance_2 > 0

        if inside_1:
            for c in range(3):
                target[index_target, num_target, c] = source[index_source, k, c]
            num_target += 1

        if inside_1 != inside_2:
            if inside_1:
                outer = k_next
                inner = k
                fraction = distance_2 / (distance_2 - distance_1)
            else:
                outer = k
                inner = k_next
                fraction = distance_1 / (distance_1 - distance_2)
            for c in range(3):
                a = source[index_source, outer, c]
                b = source[index_source, inner, c]
                target[index_target, num_target, c] = a + fraction * (b - a)
            target[index_target, num_target, axis] = bound
            num_target += 1

    return num_target


def _integrate(
    polygon: "np.ndarray",
    index: int,
    num: int,
    origin: float,
) -> tuple[float, float]:
    r"""
    Integrate 1 and :math:`x - x_0` over a polygon with respect to
    :math:`dy \, dt`.

    Parameters
    ----------
    polygon
        The polygons to integrate over one of.
    index
        The index of the polygon.
    num
        The number of vertices of the polygon.
    origin
        The position :math:`x_0`.
    """
    area = 0.0
    moment = 0.0

    for k in range(1, num - 1):
        y1 = polygon[index, k, 1] - polygon[index, 0, 1]
        t1 = polygon[index, k, 2] - polygon[index, 0, 2]
        y2 = polygon[index, k + 1, 1] - polygon[index, 0, 1]
        t2 = polygon[index, k + 1, 2] - polygon[index, 0, 2]
        term = (y1 * t2 - y2 * t1) / 2

        x0 = polygon[index, 0, 0] - origin
        x1 = polygon[index, k, 0] - origin
        x2 = polygon[index, k + 1, 0] - origin

        area += term
        moment += term * (x0 + x1 + x2) / 3

    return area, moment


def _volume_side(
    x1: float,
    x2: float,
    x3: float,
    x4: float,
    y1: float,
    y2: float,
    y3: float,
    y4: float,
) -> float:
    r"""
    Six times the integral of :math:`x \, dy \, dt` over the side which one
    edge of a cell sweeps out.

    Parameters
    ----------
    x1, x2
        The :math:`x` coordinates of the two ends of the edge at the start.
    x3, x4
        The :math:`x` coordinates of the two ends of the edge at the stop.
    y1, y2
        The :math:`y` coordinates of the two ends of the edge at the start.
    y3, y4
        The :math:`y` coordinates of the two ends of the edge at the stop.
    """
    return (y2 - y1) * (x1 + x2 + x4) + (y4 - y3) * (x1 + x4 + x3)


def build(
    jit: Callable[[Callable], Any],
) -> tuple[Callable, Callable, Callable]:
    """
    Compile the shared kernel bodies for one target.

    Parameters
    ----------
    jit
        A callable which compiles a plain Python function for the target, as
        :func:`._shared.build` takes it.

    Returns
    -------
    The compiled ``(num_pair, clip_cell, volume)``, being the counting pass,
    the clipping pass, and the volume of the solid which a cell sweeps out.
    """

    corners = jit(_corners)
    bounds = jit(_bounds)
    clip = jit(_clip)
    integrate = jit(_integrate)
    volume_side = jit(_volume_side)

    def volume(
        x_start: "np.ndarray",
        y_start: "np.ndarray",
        x_stop: "np.ndarray",
        y_stop: "np.ndarray",
        index_x: int,
        index_y: int,
    ) -> float:
        """
        Compute the signed volume of the solid which a cell sweeps out.

        The motion takes one unit of time, so this is the average area of the
        cell, apart from how the sides are split into triangles.  It is the
        area of the cell if the cell does not change shape.

        Parameters
        ----------
        x_start
            The :math:`x` coordinates of the vertices where they start.
        y_start
            The :math:`y` coordinates of the vertices where they start.
        x_stop
            The :math:`x` coordinates of the vertices where they stop.
        y_stop
            The :math:`y` coordinates of the vertices where they stop.
        index_x
            The index of the cell along the first axis.
        index_y
            The index of the cell along the second axis.
        """
        x1, x2, x3, x4, y1, y2, y3, y4 = corners(x_start, y_start, index_x, index_y)
        x5, x6, x7, x8, y5, y6, y7, y8 = corners(x_stop, y_stop, index_x, index_y)

        # measured from one of the vertices, so that the terms are the size
        # of the cell rather than of its distance from the origin
        x2 = x2 - x1
        x3 = x3 - x1
        x4 = x4 - x1
        x5 = x5 - x1
        x6 = x6 - x1
        x7 = x7 - x1
        x8 = x8 - x1
        x1 = 0.0

        result = volume_side(x1, x2, x5, x6, y1, y2, y5, y6)
        result += volume_side(x2, x3, x6, x7, y2, y3, y6, y7)
        result -= volume_side(x4, x3, x8, x7, y4, y3, y8, y7)
        result -= volume_side(x1, x4, x5, x8, y1, y4, y5, y8)

        return result / 6

    volume = jit(volume)

    def bounds_cell(
        x_start: "np.ndarray",
        y_start: "np.ndarray",
        x_stop: "np.ndarray",
        y_stop: "np.ndarray",
        index_x: int,
        index_y: int,
        num_output_x: int,
        num_output_y: int,
    ) -> tuple[int, int, int, int]:
        """
        Find the block of output cells which the bounding box of a moving cell
        touches.

        The block is empty if any vertex of the cell is not finite, at either
        end of the motion, since nothing is known of where such a cell goes.

        Parameters
        ----------
        x_start
            The :math:`x` coordinates of the vertices where they start.
        y_start
            The :math:`y` coordinates of the vertices where they start.
        x_stop
            The :math:`x` coordinates of the vertices where they stop.
        y_stop
            The :math:`y` coordinates of the vertices where they stop.
        index_x
            The index of the cell along the first axis.
        index_y
            The index of the cell along the second axis.
        num_output_x
            The number of output cells along the first axis.
        num_output_y
            The number of output cells along the second axis.
        """
        x1, x2, x3, x4, y1, y2, y3, y4 = corners(x_start, y_start, index_x, index_y)
        x5, x6, x7, x8, y5, y6, y7, y8 = corners(x_stop, y_stop, index_x, index_y)

        # not zero if any of the coordinates is infinite or NaN, which cannot
        # be converted to the index of an output cell
        total = x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8
        total += y1 + y2 + y3 + y4 + y5 + y6 + y7 + y8
        if total - total != 0:
            return 0, 0, 0, 0

        lower_x, upper_x, lower_y, upper_y = bounds(
            x1, x2, x3, x4, y1, y2, y3, y4, num_output_x, num_output_y
        )
        lower_x_stop, upper_x_stop, lower_y_stop, upper_y_stop = bounds(
            x5, x6, x7, x8, y5, y6, y7, y8, num_output_x, num_output_y
        )

        # a cell which starts off one end of the grid and stops off the other
        # crosses all of it.  Each bound is clamped to the grid on its own side
        # only, so the union of the two blocks says so
        if lower_x_stop < lower_x:
            lower_x = lower_x_stop
        if upper_x_stop > upper_x:
            upper_x = upper_x_stop
        if lower_y_stop < lower_y:
            lower_y = lower_y_stop
        if upper_y_stop > upper_y:
            upper_y = upper_y_stop

        return lower_x, upper_x, lower_y, upper_y

    bounds_cell = jit(bounds_cell)

    def num_pair(
        x_start: "np.ndarray",
        y_start: "np.ndarray",
        x_stop: "np.ndarray",
        y_stop: "np.ndarray",
        index_x: int,
        index_y: int,
        num_output_x: int,
        num_output_y: int,
    ) -> int:
        """
        Count the output cells a moving cell can touch.

        Parameters
        ----------
        x_start
            The :math:`x` coordinates of the vertices where they start.
        y_start
            The :math:`y` coordinates of the vertices where they start.
        x_stop
            The :math:`x` coordinates of the vertices where they stop.
        y_stop
            The :math:`y` coordinates of the vertices where they stop.
        index_x
            The index of the cell along the first axis.
        index_y
            The index of the cell along the second axis.
        num_output_x
            The number of output cells along the first axis.
        num_output_y
            The number of output cells along the second axis.
        """
        lower_x, upper_x, lower_y, upper_y = bounds_cell(
            x_start,
            y_start,
            x_stop,
            y_stop,
            index_x,
            index_y,
            num_output_x,
            num_output_y,
        )

        span_x = upper_x - lower_x
        span_y = upper_y - lower_y
        if span_x < 0:
            span_x = 0
        if span_y < 0:
            span_y = 0

        return span_x * span_y

    num_pair = jit(num_pair)

    def clip_cell(
        x_start: "np.ndarray",
        y_start: "np.ndarray",
        x_stop: "np.ndarray",
        y_stop: "np.ndarray",
        weights_input: "np.ndarray",
        num_output_x: int,
        num_output_y: int,
        index_x: int,
        index_y: int,
        index_cell: int,
        index_write: int,
        solid: "np.ndarray",
        num_vertex: "np.ndarray",
        pieces: "np.ndarray",
        scratch: "np.ndarray",
        indices_input: "np.ndarray",
        indices_output: "np.ndarray",
        values: "np.ndarray",
    ) -> None:
        """
        Find the average fraction of a moving cell in each of the output cells
        its bounding box touches.

        The cell writes only into the slice beginning at `index_write`, which
        the counting pass reserved for it, in the order of the output cells.
        Slots which receive no overlap keep the sentinel index of ``-1`` they
        were initialized with.

        Parameters
        ----------
        x_start
            The :math:`x` coordinates of the vertices where they start,
            expressed in output-cell units.
        y_start
            The :math:`y` coordinates of the vertices where they start,
            expressed in output-cell units.
        x_stop
            The :math:`x` coordinates of the vertices where they stop,
            expressed in output-cell units.
        y_stop
            The :math:`y` coordinates of the vertices where they stop,
            expressed in output-cell units.
        weights_input
            Weights applied to the values of the input grid before resampling.
        num_output_x
            The number of output cells along the first axis.
        num_output_y
            The number of output cells along the second axis.
        index_x
            The index of this cell along the first axis.
        index_y
            The index of this cell along the second axis.
        index_cell
            The flattened index of this cell.
        index_write
            The index at which this cell's slice of the result begins.
        solid
            Scratch space of shape ``(8, 3)``, supplied by the caller because
            the host and the device allocate it differently.
        num_vertex
            Scratch space of `num_triangle` integers.
        pieces
            Scratch space of shape ``(num_triangle, num_slot, 3)``.
        scratch
            Scratch space of shape ``(2, num_slot, 3)``.
        indices_input
            An output array for the flattened index of the input cell.
        indices_output
            An output array for the flattened index of the output cell.
        values
            An output array for the weights.
        """
        lower_x, upper_x, lower_y, upper_y = bounds_cell(
            x_start,
            y_start,
            x_stop,
            y_stop,
            index_x,
            index_y,
            num_output_x,
            num_output_y,
        )

        if upper_x <= lower_x or upper_y <= lower_y:
            return

        volume_cell = volume(x_start, y_start, x_stop, y_stop, index_x, index_y)

        if volume_cell == 0:
            return

        weight_cell = weights_input[index_x, index_y] / volume_cell

        span_y = upper_y - lower_y

        # The corners of the solid, shifted onto the block of candidates to
        # keep significant figures, as :func:`._shared.build` does.
        x1, x2, x3, x4, y1, y2, y3, y4 = corners(x_start, y_start, index_x, index_y)
        x5, x6, x7, x8, y5, y6, y7, y8 = corners(x_stop, y_stop, index_x, index_y)
        solid[0, 0] = x1 - lower_x
        solid[1, 0] = x2 - lower_x
        solid[2, 0] = x3 - lower_x
        solid[3, 0] = x4 - lower_x
        solid[4, 0] = x5 - lower_x
        solid[5, 0] = x6 - lower_x
        solid[6, 0] = x7 - lower_x
        solid[7, 0] = x8 - lower_x
        solid[0, 1] = y1 - lower_y
        solid[1, 1] = y2 - lower_y
        solid[2, 1] = y3 - lower_y
        solid[3, 1] = y4 - lower_y
        solid[4, 1] = y5 - lower_y
        solid[5, 1] = y6 - lower_y
        solid[6, 1] = y7 - lower_y
        solid[7, 1] = y8 - lower_y
        for k in range(4):
            solid[k, 2] = 0.0
            solid[k + 4, 2] = 1.0

        for cell_y in range(lower_y, upper_y):

            bound_y = cell_y - lower_y

            # Clip every triangle to this row, and to the near side of the
            # block, where the grid may end before the cell does.
            for k in range(num_triangle):
                for v in range(3):
                    for c in range(3):
                        scratch[0, v, c] = solid[_triangles[k, v], c]

                num = clip(scratch, 0, 3, 1, 1.0, bound_y, True, scratch, 1)
                num = clip(scratch, 1, num, 1, -1.0, bound_y + 1, True, scratch, 0)
                num_vertex[k] = clip(scratch, 0, num, 0, 1.0, 0.0, True, pieces, k)

            # Walk along the row, cutting each triangle at the far side of each
            # output cell.  What is beyond the cut is the triangle which the
            # next output cell starts from.
            for cell_x in range(lower_x, upper_x):

                bound_x = cell_x - lower_x

                volume_shared = 0.0
                magnitude = 0.0

                for k in range(num_triangle):

                    num = num_vertex[k]
                    if num == 0:
                        continue

                    num_beyond = 0
                    for v in range(num):
                        if pieces[k, v, 0] >= bound_x + 1:
                            num_beyond += 1

                    if num_beyond == num:
                        area, _ = integrate(pieces, k, num, 0.0)
                        moment = area

                    elif num_beyond == 0:
                        area, moment = integrate(pieces, k, num, bound_x)
                        num_vertex[k] = 0

                    else:
                        # what is on the cut itself is beyond it, as it is
                        # where `num_beyond` is counted, and is not near as well
                        cut = bound_x + 1
                        num_near = clip(pieces, k, num, 0, -1.0, cut, False, scratch, 0)
                        num_far = clip(pieces, k, num, 0, 1.0, cut, True, scratch, 1)
                        area, moment = integrate(scratch, 0, num_near, bound_x)
                        area_far, _ = integrate(scratch, 1, num_far, 0.0)
                        area += area_far
                        moment += area_far
                        for v in range(num_far):
                            for c in range(3):
                                pieces[k, v, c] = scratch[1, v, c]
                        num_vertex[k] = num_far

                    volume_shared += _signs[k] * moment
                    magnitude += abs(area)

                if abs(volume_shared) <= _tolerance * magnitude:
                    continue

                index = index_write + bound_x * span_y + bound_y
                indices_input[index] = index_cell
                indices_output[index] = cell_x * num_output_y + cell_y
                values[index] = volume_shared * weight_cell

    clip_cell = jit(clip_cell)

    return num_pair, clip_cell, volume
