import itertools
import pytest
import numpy as np
import scipy.optimize
import scipy.spatial
from ._host import weights_conservative_2d_clipping, cell_volume_averaged

Grid = tuple[np.ndarray, np.ndarray]
"""The coordinates of the vertices of a 2D grid."""


def _lattice(num_x: int, num_y: int) -> Grid:
    """Build the vertices of a lattice of unit cells."""
    x, y = np.meshgrid(np.arange(num_x + 1.0), np.arange(num_y + 1.0), indexing="ij")
    return x, y


def _distorted(strength: float = 1, shift: tuple[float, float] = (0, 0)) -> Grid:
    """Build a rotated and distorted grid near the middle of a 13 by 12 lattice."""
    a, b = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 5), indexing="ij")
    angle = 0.3 * strength
    x = 2.6 * (a * np.cos(angle) - b * np.sin(angle) + 0.2 * strength * a * b)
    y = 2.6 * (a * np.sin(angle) + b * np.cos(angle) + 0.1 * strength * a * a)
    return x + 6.1 + shift[0], y + 5.7 + shift[1]


def _dense(
    weights: tuple[np.ndarray, np.ndarray, np.ndarray],
    grid_input: Grid,
    grid_output: Grid,
) -> np.ndarray:
    """Arrange a triple of weights as a matrix of input by output cells."""
    num_input = (grid_input[0].shape[0] - 1) * (grid_input[0].shape[1] - 1)
    num_output = (grid_output[0].shape[0] - 1) * (grid_output[0].shape[1] - 1)
    indices_input, indices_output, values = weights
    result = np.zeros((num_input, num_output))
    result[indices_input, indices_output] = values
    return result


def _averaged(start: Grid, stop: Grid, grid_output: Grid) -> np.ndarray:
    """Compute the average weights of a grid which moves, as a matrix."""
    weights = weights_conservative_2d_clipping(start, grid_output, grid_input_stop=stop)
    return _dense(weights, start, grid_output)


def _volume_tetrahedron(tetrahedron: np.ndarray, x: int, y: int) -> float:
    """
    Compute the volume which a tetrahedron shares with the column over the
    unit cell at an index, with Qhull.
    """
    lower, upper = tetrahedron.min(axis=0), tetrahedron.max(axis=0)
    if upper[0] <= x or upper[1] <= y or lower[0] >= x + 1 or lower[1] >= y + 1:
        return 0
    halfspaces = np.concatenate(
        [
            scipy.spatial.ConvexHull(tetrahedron).equations,
            [[-1, 0, 0, x], [1, 0, 0, -x - 1], [0, -1, 0, y], [0, 1, 0, -y - 1]],
        ]
    )
    normal, offset = halfspaces[:, :3], halfspaces[:, 3]
    # the center of the largest sphere inside all of them, if there is one
    sphere = scipy.optimize.linprog(
        c=[0, 0, 0, -1],
        A_ub=np.c_[normal, np.linalg.norm(normal, axis=1)],
        b_ub=-offset,
        bounds=3 * [(None, None)] + [(0, None)],
    )
    if sphere.status != 0 or sphere.x[3] < 1e-9:
        return 0
    points = scipy.spatial.HalfspaceIntersection(halfspaces, sphere.x[:3])
    return scipy.spatial.ConvexHull(points.intersections).volume


def _exact(start: Grid, stop: Grid, grid_output: Grid) -> np.ndarray:
    """
    Compute the average weights from the tetrahedra which join the triangles
    on the surface of each solid to a point inside it.
    """
    num_x, num_y = (n - 1 for n in start[0].shape)
    shape_output = tuple(n - 1 for n in grid_output[0].shape)
    result = np.zeros((num_x * num_y, shape_output[0] * shape_output[1]))
    sides = [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))]

    for i, j in np.ndindex(num_x, num_y):

        def vertex(t: int, corner: tuple[int, int]) -> np.ndarray:
            """The position and the time of a corner of the cell."""
            index = i + corner[0], j + corner[1]
            return np.array([*(a[index] for a in (start, stop)[t]), t])

        triangles = [
            [vertex(0, (0, 0)), vertex(0, (0, 1)), vertex(0, (1, 1))],
            [vertex(0, (0, 0)), vertex(0, (1, 1)), vertex(0, (1, 0))],
            [vertex(1, (0, 0)), vertex(1, (1, 1)), vertex(1, (0, 1))],
            [vertex(1, (0, 0)), vertex(1, (1, 0)), vertex(1, (1, 1))],
        ]
        for a, b in sides:
            # every side is split from its lower vertex at the start
            if a < b:
                diagonal = vertex(0, a), vertex(1, b)
                triangles += [[diagonal[0], vertex(0, b), diagonal[1]]]
                triangles += [[diagonal[0], diagonal[1], vertex(1, a)]]
            else:
                diagonal = vertex(0, b), vertex(1, a)
                triangles += [[vertex(0, a), diagonal[0], diagonal[1]]]
                triangles += [[diagonal[0], vertex(1, b), diagonal[1]]]

        center = np.mean(triangles, axis=(0, 1))
        total = 0.0
        for triangle in triangles:
            tetrahedron = np.array([center, *triangle])
            signed = np.linalg.det(tetrahedron[1:] - center) / 6
            total += signed
            for cell in np.ndindex(*shape_output):
                volume = _volume_tetrahedron(tetrahedron, *cell)
                column = np.ravel_multi_index(cell, shape_output)
                result[i * num_y + j, column] += np.sign(signed) * volume
        result[i * num_y + j] /= total

    return result


_motions = [
    pytest.param(_distorted(), _distorted(shift=(2.3, 0)), id="along x"),
    pytest.param(_distorted(), _distorted(shift=(0, -1.7)), id="along y"),
    pytest.param(_distorted(), _distorted(shift=(-2.1, 1.4)), id="diagonal"),
    pytest.param(_distorted(), _distorted(0.2, shift=(1.6, 0.8)), id="deformed"),
    pytest.param(
        tuple(a[::-1] for a in _distorted()),
        tuple(a[::-1] for a in _distorted(shift=(1.2, 0.5))),
        id="mirrored",
    ),
]


@pytest.mark.parametrize(argnames="start,stop", argvalues=_motions)
class TestMotions:
    """What is true of the average weights, however a grid moves."""

    def test_conserved(self, start: Grid, stop: Grid) -> None:
        """A cell which stays on the output grid gives away all it has."""
        result = _averaged(start, stop, _lattice(13, 12))
        assert np.allclose(result.sum(axis=1), 1, rtol=0, atol=1e-13)
        assert np.all(result >= 0)

    def test_tiles(self, start: Grid, stop: Grid) -> None:
        """
        The solids which the cells sweep out have no gaps or overlaps between
        them, so none of the output cells has more than it can hold, and those
        which the grid always covers are full.
        """
        grid_output = _lattice(13, 12)
        volume = cell_volume_averaged(*(a[np.newaxis] for a in (*start, *stop)))
        shared = abs(volume.reshape(-1)) @ _averaged(start, stop, grid_output)
        assert shared.max() == pytest.approx(1, abs=1e-12)
        assert np.sum(np.isclose(shared, 1, rtol=0, atol=1e-12)) >= 2

    def test_ordered(self, start: Grid, stop: Grid) -> None:
        """
        The weights come out in order, without repeats, and without the output
        cells which a cell never touches.
        """
        grid_output = _lattice(13, 12)
        indices_input, indices_output, values = weights_conservative_2d_clipping(
            start, grid_output, grid_input_stop=stop
        )
        index = indices_input * 13 * 12 + indices_output
        assert np.all(np.diff(index) > 0)

        # the output cells touched at any moment of the motion
        touched = np.zeros((20, 13 * 12), dtype=bool)
        for t in np.linspace(0, 1, 41):
            grid = tuple(a + t * (b - a) for a, b in zip(start, stop))
            still = weights_conservative_2d_clipping(grid, grid_output)
            touched |= _dense(still, start, grid_output) > 0
        assert np.all(values[~touched[indices_input, indices_output]] < 1e-3)


@pytest.mark.parametrize(
    argnames="start,stop",
    argvalues=[m for m in _motions if m.id != "deformed"],
)
def test_average(start: Grid, stop: Grid) -> None:
    """
    The weights of a grid which keeps its shape are the average of the weights
    it has at each moment of the motion.
    """
    grid_output = _lattice(13, 12)
    num = 50
    expected = 0
    for t in (np.arange(num) + 0.5) / num:
        grid = tuple(a + t * (b - a) for a, b in zip(start, stop))
        still = weights_conservative_2d_clipping(grid, grid_output)
        expected = expected + _dense(still, start, grid_output) / num

    result = _averaged(start, stop, grid_output)

    # the error of the midpoint rule, for a motion of a few output cells
    assert np.allclose(result, expected, rtol=0, atol=2e-3)

    # which the grid where it is halfway is far from
    grid = tuple((a + b) / 2 for a, b in zip(start, stop))
    still = weights_conservative_2d_clipping(grid, grid_output)
    assert abs(_dense(still, start, grid_output) - expected).max() > 0.1

    # and it spends as long in each output cell going back as going forth
    result_reversed = _averaged(stop, start, grid_output)
    assert np.allclose(result_reversed, result, rtol=0, atol=1e-12)


def test_still() -> None:
    """A grid which does not move has the weights it has without averaging."""
    grid, grid_output = _distorted(), _lattice(13, 12)
    result = weights_conservative_2d_clipping(grid, grid_output, grid_input_stop=grid)
    expected = weights_conservative_2d_clipping(grid, grid_output)
    assert np.array_equal(result[0], expected[0])
    assert np.array_equal(result[1], expected[1])
    assert np.allclose(result[2], expected[2], rtol=0, atol=1e-14)


def test_exact() -> None:
    """
    The weights are those of the solids which the cells sweep out, even when
    no two faces of them are parallel.
    """
    rng = np.random.default_rng(0)
    x, y = _lattice(2, 2)
    start = tuple(0.4 + a + rng.uniform(-0.2, 0.2, a.shape) for a in (x, y))
    stop = tuple(1.1 + a + rng.uniform(-0.2, 0.2, a.shape) for a in (x, y))
    grid_output = _lattice(4, 4)
    result = _averaged(start, stop, grid_output)
    expected = _exact(start, stop, grid_output)
    assert np.allclose(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("distance", [0, 0.25, 1, 2.5, -2.5])
@pytest.mark.parametrize("axis", [0, 1])
def test_rectangle(distance: float, axis: int) -> None:
    """
    The weights of a rectangle which moves along an axis, which are the
    integral of a trapezoid along that axis.
    """
    edges = np.array([3.0, 3.75]), np.array([2.5, 4.0])
    start = np.meshgrid(*edges, indexing="ij")
    stop = [a + distance * (ax == axis) for ax, a in enumerate(start)]
    num = 7

    def covered(x: np.ndarray, lower: float, upper: float) -> np.ndarray:
        """The fraction of an interval which is below a position."""
        return np.clip((x - lower) / (upper - lower), 0, 1)

    cells = np.arange(num + 1)
    expected = [np.diff(covered(cells, *e)) for e in edges]
    if distance != 0:
        # average the fraction below each edge of the output cells exactly,
        # since it is piecewise linear in time between the times at which
        # either end of the rectangle meets that edge
        below = []
        for cell in cells:
            times = (cell - edges[axis]) / distance
            times = np.sort(np.clip([0, 1, *times], 0, 1))
            values = [covered(cell - distance * t, *edges[axis]) for t in times]
            below.append(np.trapezoid(values, times))
        expected[axis] = np.diff(below)

    result = _averaged(tuple(start), tuple(stop), _lattice(num, num))
    result = result.reshape(num, num)
    assert np.allclose(result, np.outer(*expected), rtol=0, atol=1e-14)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("axis", [0, 1])
def test_crosses_grid(axis: int, sign: int) -> None:
    """
    A cell which starts off one end of the output grid and stops off the other
    spends the same time in each of the output cells it crosses.
    """
    grid = [a[:2, :2] + 2 for a in _lattice(2, 2)]
    start, stop = (
        tuple(a + 6 * s * sign * (ax == axis) for ax, a in enumerate(grid))
        for s in (-1, 1)
    )
    result = _averaged(start, stop, _lattice(5, 5)).reshape(5, 5)
    expected = np.zeros((5, 5))
    expected[(slice(None), 2) if axis == 0 else (2, slice(None))] = 1 / 12
    assert np.allclose(result, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("shift", [*itertools.product([-20, 0, 20], repeat=2)])
def test_off_grid(shift: tuple[float, float]) -> None:
    """A cell which never reaches the output grid has no weights."""
    grid_output = _lattice(13, 12)
    start, stop = _distorted(shift=shift), _distorted(shift=(shift[0] + 2, shift[1]))
    result = _averaged(start, stop, grid_output)
    assert np.any(result) == (shift == (0, 0))


def test_hangs_off_grid() -> None:
    """
    The cells of a grid which hangs off the output grid have the weights they
    have on a larger one, where the output grid has cells, and those which
    never reach it have none.
    """
    start, stop = _distorted(), _distorted(shift=(1.6, 0.7))
    x, y = _lattice(5, 4)
    result = _averaged(start, stop, (x, y)).reshape(20, 5, 4)
    expected = _averaged(start, stop, _lattice(13, 12)).reshape(20, 13, 12)
    assert np.allclose(result, expected[:, :5, :4], rtol=0, atol=1e-14)
    assert np.any(result) and np.any(np.all(result == 0, axis=(1, 2)))

    # and off the near sides of it, where the block of output cells is cut off
    result = _averaged(start, stop, (x + 7, y + 6)).reshape(20, 5, 4)
    assert np.allclose(result, expected[:, 7:12, 6:10], rtol=0, atol=1e-14)
    assert np.any(result) and np.any(np.all(result == 0, axis=(1, 2)))


def test_degenerate_cell() -> None:
    """A cell with no area, at any moment of the motion, has no weights."""
    x, y = _distorted()
    x, y = x.copy(), y.copy()
    x[1], y[1] = x[0], y[0]
    result = _averaged((x, y), (x + 1.5, y), _lattice(13, 12)).sum(axis=1)
    assert np.all(result[:4] == 0)
    assert np.allclose(result[4:], 1, rtol=0, atol=1e-13)


@pytest.mark.parametrize("step", [(1, 1), (0.5, 1), (1, 0.25), (2, 2), (1e-3, 1)])
@pytest.mark.parametrize("shift", [(0, 0), (0, 2.25), (2.25, 0), (0, 3), (1, 1)])
def test_almost_aligned(step: tuple[float, float], shift: tuple[float, float]) -> None:
    """
    A cell whose vertices are within rounding error of the lines of the output
    grid has the weights of a cell whose vertices are on them.

    The sides of such a cell which move along a line of the output grid can
    have some vertices on the line and others beside it.  The part on the line
    used to be counted in the output cells on both sides of it.
    """
    grid_output = _lattice(24, 24)
    x, y = np.meshgrid(
        4 + step[0] * np.arange(9), 4 + step[1] * np.arange(9), indexing="ij"
    )
    start, stop = (x, y), (x + shift[0], y + shift[1])
    expected = _averaged(start, stop, grid_output)

    # the area of a narrow cell is only known to the rounding of its vertices
    atol = 1e-12 / (step[0] * step[1])
    rng = np.random.default_rng(42)
    for _ in range(20):
        noisy = [
            tuple(a + rng.integers(-3, 4, a.shape) * np.spacing(a) for a in grid)
            for grid in (start, stop)
        ]
        result = _averaged(*noisy, grid_output)
        assert np.allclose(result, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("component", [0, 1])
@pytest.mark.parametrize("edge", [0, 1])
@pytest.mark.parametrize("vertex", [(0, 0), (2, 2), (5, 4), (0, slice(None))])
def test_not_finite(
    vertex: tuple[int, int | slice],
    edge: int,
    component: int,
    invalid: float,
) -> None:
    """
    A cell with a vertex which is not finite at either end of the motion has
    no weights, and the others have the weights they would have had.
    """
    grid_output = _lattice(13, 12)
    grids = _distorted(), _distorted(shift=(2.3, 0.4))
    expected = _averaged(*grids, grid_output)

    grids[edge][component][vertex] = invalid
    x = grids[edge][component]
    bad = ~np.isfinite(x)
    bad = bad[1:, 1:] | bad[1:, :-1] | bad[:-1, 1:] | bad[:-1, :-1]
    assert 0 < bad.sum() < bad.size

    result = _averaged(*grids, grid_output)
    assert np.all(result[bad.reshape(-1)] == 0)
    assert np.array_equal(result[~bad.reshape(-1)], expected[~bad.reshape(-1)])


@pytest.mark.parametrize("invalid", [1e30, -1e30, 9.97e36])
@pytest.mark.parametrize("component", [0, 1])
@pytest.mark.parametrize("edges", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("vertex", [(0, 0), (2, 2), (5, 4)])
def test_out_of_range(
    vertex: tuple[int, int],
    edges: tuple[int, ...],
    component: int,
    invalid: float,
) -> None:
    """
    A vertex which is finite, and beyond the range of an integer, as the fill
    value of a file is, at either end of the motion or at both, leaves the
    cells which do not touch it with the weights they would have had.
    """
    grid_output = _lattice(13, 12)
    grids = _distorted(), _distorted(shift=(2.3, 0.4))
    expected = _averaged(*grids, grid_output)

    for edge in edges:
        grids[edge][component][vertex] = invalid
    bad = grids[edges[0]][component] == invalid
    bad = bad[1:, 1:] | bad[1:, :-1] | bad[:-1, 1:] | bad[:-1, :-1]
    assert 0 < bad.sum() < bad.size

    result = _averaged(*grids, grid_output)
    assert np.array_equal(result[~bad.reshape(-1)], expected[~bad.reshape(-1)])


def test_weights_input() -> None:
    """The weight of each input cell scales every weight of that cell."""
    start, stop = _distorted(), _distorted(shift=(2.3, 0))
    grid_output = _lattice(13, 12)
    weights_input = 1 + np.arange(20.0).reshape(5, 4)
    weights = weights_conservative_2d_clipping(
        start, grid_output, weights_input, grid_input_stop=stop
    )
    result = _dense(weights, start, grid_output)
    expected = _averaged(start, stop, grid_output) * weights_input.reshape(-1, 1)
    assert np.allclose(result, expected, rtol=1e-14, atol=0)


def test_cell_volume_averaged() -> None:
    """
    The volume a cell sweeps out is its area if it keeps its shape, and close
    to the average of its area if it does not.
    """

    def area(t: float, start: Grid, stop: Grid) -> np.ndarray:
        """Half the cross product of the diagonals of each cell at a moment."""
        x, y = (a + t * (b - a) for a, b in zip(start, stop))
        x1, y1 = x[1:, 1:] - x[:-1, :-1], y[1:, 1:] - y[:-1, :-1]
        x2, y2 = x[:-1, 1:] - x[1:, :-1], y[:-1, 1:] - y[1:, :-1]
        return (x1 * y2 - x2 * y1) / 2

    start = _distorted()
    for stop, atol in [
        (start, 1e-14),
        (_distorted(shift=(5, 3)), 1e-14),
        (_distorted(0.9), 2e-3),
    ]:
        result = cell_volume_averaged(*(a[np.newaxis] for a in (*start, *stop)))
        # the area is quadratic in time, so this is its exact average
        expected = sum(
            weight * area(t, start, stop)
            for t, weight in [(0, 1 / 6), (0.5, 4 / 6), (1, 1 / 6)]
        )
        assert np.allclose(result, expected, rtol=0, atol=atol)
