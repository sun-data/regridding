from typing import Callable
import pytest
import numpy as np
import astropy.units as u
import regridding
from . import _sweep
from ._sweep import weights_conservative_2d

box_x = np.linspace(-1, 1, num=2)[..., np.newaxis]
box_y = np.linspace(-1, 1, num=2)

x = np.linspace(-1, 1, num=6)[..., np.newaxis]
y = np.linspace(-1, 1, num=6)

x2 = np.linspace(-1, 1, num=11)[..., np.newaxis]
y2 = np.linspace(-1, 1, num=11)


@pytest.mark.parametrize(
    argnames="coordinates_input,"
    "coordinates_output,"
    "values_input,"
    "values_output,"
    "axis_input,"
    "axis_output,"
    "weights_input,"
    "result_expected",
    argvalues=[
        (
            (
                box_x,
                box_y,
            ),
            (
                2 * box_x,
                2 * box_y,
            ),
            np.array([[1]]),
            None,
            None,
            None,
            None,
            np.array([[1]]),
        ),
        (
            (
                -box_x,
                -box_y,
            ),
            (
                2 * box_x,
                2 * box_y,
            ),
            np.array([[1]]),
            None,
            None,
            None,
            None,
            np.array([[1]]),
        ),
        (
            (
                2 * box_x,
                2 * box_y,
            ),
            (
                box_x,
                box_y,
            ),
            np.array([[1]]),
            None,
            None,
            None,
            None,
            np.array([[0.25]]),
        ),
        (
            (
                box_x,
                2 * box_y,
            ),
            (
                2 * box_x,
                box_y,
            ),
            np.array([[1]]),
            None,
            None,
            None,
            None,
            np.array([[0.5]]),
        ),
        (
            (
                2 * box_x,
                box_y,
            ),
            (
                box_x,
                2 * box_y,
            ),
            np.array([[1]]),
            None,
            None,
            None,
            None,
            np.array([[0.5]]),
        ),
        (
            (
                np.linspace(-1, 1, num=3)[..., np.newaxis],
                np.linspace(-1, 1, num=3),
            ),
            (
                2 * box_x,
                2 * box_y,
            ),
            np.ones((2, 2)),
            None,
            None,
            None,
            None,
            np.array([[4]]),
        ),
        (
            (
                box_x,
                box_y,
            ),
            (
                np.linspace(-2, 2, num=3)[..., np.newaxis],
                np.linspace(-2, 2, num=3),
            ),
            np.ones((1, 1)),
            None,
            None,
            None,
            None,
            np.ones((2, 2)) / 4,
        ),
        (
            (
                x,
                y,
            ),
            (
                x,
                y,
            ),
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
            None,
            None,
            None,
            None,
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
        ),
        (
            (
                x * np.cos(90 * u.deg) - y * np.sin(90 * u.deg),
                x * np.sin(90 * u.deg) + y * np.cos(90 * u.deg),
            ),
            (
                x,
                y,
            ),
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
            None,
            None,
            None,
            None,
            np.rot90(np.random.RandomState(42).uniform(0, 10, size=(5, 5))),
        ),
        (
            (
                x * np.cos(180 * u.deg) - y * np.sin(180 * u.deg),
                x * np.sin(180 * u.deg) + y * np.cos(180 * u.deg),
            ),
            (
                x,
                y,
            ),
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
            None,
            None,
            None,
            None,
            np.rot90(np.random.RandomState(42).uniform(0, 10, size=(5, 5)), k=2),
        ),
        (
            (
                x * np.cos(270 * u.deg) - y * np.sin(270 * u.deg),
                x * np.sin(270 * u.deg) + y * np.cos(270 * u.deg),
            ),
            (
                x,
                y,
            ),
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
            None,
            None,
            None,
            None,
            np.rot90(np.random.RandomState(42).uniform(0, 10, size=(5, 5)), k=3),
        ),
        (
            (
                x,
                y,
            ),
            (
                x * np.cos(90 * u.deg) - y * np.sin(90 * u.deg),
                x * np.sin(90 * u.deg) + y * np.cos(90 * u.deg),
            ),
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
            None,
            None,
            None,
            None,
            np.rot90(np.random.RandomState(42).uniform(0, 10, size=(5, 5)), k=-1),
        ),
        (
            (
                x,
                y,
            ),
            (
                x,
                y,
            ),
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
            None,
            None,
            None,
            1,
            np.random.RandomState(42).uniform(0, 10, size=(5, 5)),
        ),
        (
            (
                x,
                y,
            ),
            (
                x2,
                y2,
            ),
            10,
            None,
            None,
            None,
            1,
            10 / 2 / 2,
        ),
        (
            (
                x2,
                y2,
            ),
            (
                x,
                y,
            ),
            10,
            None,
            None,
            None,
            1,
            10 * 2 * 2,
        ),
    ],
)
def test_weights_conservative_2d(
    coordinates_input: tuple[np.ndarray, ...],
    coordinates_output: tuple[np.ndarray, ...],
    values_input: np.ndarray,
    values_output: None | np.ndarray,
    axis_input: None | int | tuple[int, ...],
    axis_output: None | int | tuple[int, ...],
    weights_input: None | np.ndarray,
    result_expected: np.ndarray,
) -> None:

    x, y = coordinates_output
    x = x + 1e-6
    y = y + 1e-6
    coordinates_output = (x, y)

    weights = regridding.weights(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        weights_input=weights_input,
        method="conservative",
        perturb=False,
    )
    result = regridding.regrid_from_weights(
        *weights,
        values_input=values_input,
        values_output=values_output,
        axis_input=axis_input,
        axis_output=axis_output,
    )

    assert np.allclose(result, result_expected, rtol=1e-3)


def _dense(
    grid_input: tuple[np.ndarray, np.ndarray],
    grid_output: tuple[np.ndarray, np.ndarray],
    perturb: None | bool = None,
) -> np.ndarray:
    """
    The conservative weights between two grids as a dense matrix, output
    cell by input cell, checking that every index addresses a cell.
    """
    weights, shape_input, shape_output = regridding.weights(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        method="conservative",
        perturb=perturb,
    )
    indices_input, indices_output, values = weights[()]
    num_input = int(np.prod(shape_input))
    num_output = int(np.prod(shape_output))
    assert np.all((0 <= indices_input) & (indices_input < num_input))
    assert np.all((0 <= indices_output) & (indices_output < num_output))
    result = np.zeros((num_output, num_input))
    np.add.at(result, (indices_output, indices_input), values)
    return result


def _area(
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """The area of each cell of a grid, by the shoelace formula."""
    x0, x1, x2, x3 = x[:-1, :-1], x[1:, :-1], x[1:, 1:], x[:-1, 1:]
    y0, y1, y2, y3 = y[:-1, :-1], y[1:, :-1], y[1:, 1:], y[:-1, 1:]
    return 0.5 * np.abs(
        (x0 * y1 - x1 * y0)
        + (x1 * y2 - x2 * y1)
        + (x2 * y3 - x3 * y2)
        + (x3 * y0 - x0 * y3)
    )


def _lattice(
    lower: float,
    upper: float,
    num: int,
) -> np.ndarray:
    """Points from `lower` to `upper`, not quite evenly spaced, so that the sweep is used."""
    result = np.linspace(lower, upper, num)
    return result + 0.002 * (upper - lower) * np.sin(np.arange(num))


def test_scale_invariant() -> None:
    # the weights are fractions of areas, so they do not depend on the scale
    # of the grids.  The locator which starts each row of the sweep used to
    # compare positions to an absolute tolerance, which put every row of
    # grids this small outside the input grid, and left indices which
    # addressed no cell.
    u = np.linspace(-1, 1, 9)
    grid_input = tuple(np.meshgrid(u + 0.013, u - 0.007, indexing="ij"))
    v = _lattice(-1.2, 1.2, 11)
    grid_output = tuple(np.meshgrid(v, v, indexing="ij"))
    expected = _dense(grid_input, grid_output)
    scale = 1e-12
    result = _dense(
        tuple(scale * c for c in grid_input),
        tuple(scale * c for c in grid_output),
    )
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_annulus() -> None:
    # every output cell is inside the annulus, so the area it takes from the
    # input cells adds up to its own.  The locator which starts each row of
    # the sweep used to follow a cell of the annulus across its hole, and
    # left indices which addressed no cell.
    r, t = np.meshgrid(
        np.linspace(1, 2, 6),
        np.linspace(0, 0.9 * 2 * np.pi, 37),
        indexing="ij",
    )
    grid_input = (r * np.cos(t), r * np.sin(t))
    grid_output = tuple(
        np.meshgrid(_lattice(1.2, 1.8, 7), np.linspace(0.1, 0.5, 5), indexing="ij")
    )
    weights = _dense(grid_input, grid_output)
    np.testing.assert_allclose(
        weights @ _area(*grid_input).ravel(),
        _area(*grid_output).ravel(),
        rtol=1e-6,
    )


def test_row_starts_on_face() -> None:
    # Without a perturbation, the first row of the output grid along each
    # axis starts exactly on the face between two input cells.  Rounding
    # used to put that point in neither cell, and the sweep went on from an
    # index which addressed no cell.  Every output cell is inside the input
    # grid, so the area it takes from the input cells adds up to its own.
    r, t = np.meshgrid(
        np.linspace(0.2, 2, 4),
        np.linspace(0, 0.75 * 2 * np.pi, 10),
        indexing="ij",
    )
    grid_input = (r * np.cos(t), r * np.sin(t))
    x, y = grid_input
    # the middle of the face between cells (0, 4) and (0, 5)
    px = (x[0, 5] + x[1, 5]) / 2
    py = (y[0, 5] + y[1, 5]) / 2
    # a lattice which starts there and leaves the face at an angle
    angle = np.arctan2(py, px) + np.pi / 6
    a, b = np.meshgrid(np.linspace(0, 0.4, 5), np.linspace(0, 0.3, 4), indexing="ij")
    grid_output = (
        px + a * np.cos(angle) - b * np.sin(angle),
        py + a * np.sin(angle) + b * np.cos(angle),
    )
    weights = _dense(grid_input, grid_output, perturb=False)
    np.testing.assert_allclose(
        weights @ _area(*grid_input).ravel(),
        _area(*grid_output).ravel(),
        rtol=1e-6,
    )


def _grids_exact() -> tuple[
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    np.ndarray,
]:
    """
    An input lattice, an output lattice with its vertices moved a little at
    random, and weights of the input cells, all of values which single
    precision holds exactly.

    These are given to the sweep directly, without the perturbation which
    :func:`regridding.weights` gives the output grid against degenerate
    grids, so the output lattice is perturbed here instead, so that none of
    its edges is parallel to an edge of the input lattice.
    """
    t = np.linspace(-1, 1, 9)
    grid_input = tuple(np.meshgrid(t + 0.125, t - 0.0625, indexing="ij"))
    v = np.linspace(-1.2, 1.2, 11)
    rng = np.random.default_rng(6)
    grid_output = tuple(
        (c + 0.01 * rng.standard_normal(c.shape)).astype(np.float32).astype(np.float64)
        for c in np.meshgrid(v, v, indexing="ij")
    )
    weights_input = rng.uniform(0.5, 1.5, size=(8, 8))
    weights_input = weights_input.astype(np.float32).astype(np.float64)
    return grid_input, grid_output, weights_input


def _readonly(a: np.ndarray) -> np.ndarray:
    """`a` as a view which cannot be written to."""
    return np.broadcast_to(a, a.shape)


def _strided(a: np.ndarray) -> np.ndarray:
    """`a` as a view which is not contiguous."""
    return np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)[::2, ::2]


def _single(a: np.ndarray) -> np.ndarray:
    """`a` in single precision."""
    return a.astype(np.float32)


_layouts: dict[str, Callable[[np.ndarray], np.ndarray]] = dict(
    readonly=_readonly,
    fortran=np.asfortranarray,
    strided=_strided,
    single=_single,
)
"""Ways to lay out the same values, which :mod:`numba` would compile apart."""


@pytest.mark.parametrize(argnames="layout", argvalues=list(_layouts))
def test_layouts(layout: str) -> None:
    """
    Grids and weights of the input cells in another layout or precision give
    the weights which writable, C-contiguous arrays of double precision give,
    exactly, from the one version of the sweep which :mod:`numba` compiles.
    """
    grid_input, grid_output, weights_input = _grids_exact()
    change = _layouts[layout]

    expected = weights_conservative_2d(grid_input, grid_output, weights_input)
    result = weights_conservative_2d(
        tuple(change(c) for c in grid_input),
        tuple(change(c) for c in grid_output),
        change(weights_input),
    )

    for a, b in zip(result, expected):
        assert a.dtype == b.dtype
        assert np.array_equal(a, b)

    # with the JIT of Numba on, one version was compiled for every layout
    assert len(getattr(_sweep._weights_conservative_2d, "signatures", [None])) == 1


def test_weights_input_none() -> None:
    """No weights of the input cells give the weights which weights of one give."""
    grid_input, grid_output, _ = _grids_exact()
    expected = weights_conservative_2d(grid_input, grid_output, np.ones((8, 8)))
    result = weights_conservative_2d(grid_input, grid_output, None)
    for a, b in zip(result, expected):
        assert np.array_equal(a, b)


def test_weights_input_broadcast() -> None:
    """
    Weights of the input cells which broadcast to the shape of the cells give
    the weights which the weights broadcast by hand give.
    """
    grid_input, grid_output, weights_input = _grids_exact()
    row = weights_input[0]
    expected = weights_conservative_2d(
        grid_input,
        grid_output,
        np.broadcast_to(row, weights_input.shape),
    )
    result = weights_conservative_2d(grid_input, grid_output, row)
    for a, b in zip(result, expected):
        assert np.array_equal(a, b)


def test_weights_input_wrong_shape() -> None:
    """
    Weights of the input cells which do not broadcast to the shape of the
    cells are refused, instead of being read past their end.
    """
    grid_input, grid_output, weights_input = _grids_exact()
    with pytest.raises(ValueError, match="broadcast"):
        weights_conservative_2d(grid_input, grid_output, weights_input[:, :~0])


@pytest.mark.parametrize(argnames="layout", argvalues=[None, *_layouts])
def test_c_double(layout: None | str) -> None:
    """
    An array which is writable, C-contiguous and of double precision already
    is given to the sweep as it is, and any other as such a copy.
    """
    a = np.arange(12.0).reshape(3, 4)
    b = a if layout is None else _layouts[layout](a)

    result = _sweep._c_double(b)

    assert type(result) is np.ndarray
    assert result.dtype == np.float64
    assert result.flags.c_contiguous
    assert result.flags.writeable
    assert np.array_equal(result, a)
    assert (result is b) == (layout is None)


def _matrix(
    grid_input: tuple[np.ndarray, ...],
    grid_output: tuple[np.ndarray, ...],
) -> np.ndarray:
    """
    The weights between two grids as a dense array, with the axes of the input
    cells followed by those of the output cells.

    Parameters
    ----------
    grid_input
        The vertices of the old grid.
    grid_output
        The vertices of the new grid.
    """
    shape_input = tuple(n - 1 for n in grid_input[0].shape)
    shape_output = tuple(n - 1 for n in grid_output[0].shape)
    indices_input, indices_output, values = weights_conservative_2d(
        grid_input=(grid_input[0], grid_input[1]),
        grid_output=(grid_output[0], grid_output[1]),
        weights_input=None,
    )
    result = np.zeros((np.prod(shape_input), np.prod(shape_output)))
    np.add.at(result, (indices_input, indices_output), values)
    return result.reshape(shape_input + shape_output)


@pytest.mark.parametrize(argnames="axis", argvalues=[0, 1, (0, 1)])
@pytest.mark.parametrize(argnames="grid", argvalues=["input", "output", "both"])
def test_mirrored(grid: str, axis: int | tuple[int, ...]) -> None:
    """
    Reversing either grid along an axis, so that its cells go round the other
    way, reverses the weights along that axis and changes nothing else.

    The totals of the cells are not enough to tell, since the areas which were
    once added with the wrong sign cancelled in them.
    """
    grid_input, grid_output, _ = _grids_exact()
    expected = _matrix(grid_input, grid_output)
    assert np.all(expected > -1e-12)

    axis_input = axis_output = tuple(np.atleast_1d(axis))
    if grid == "output":
        axis_input = ()
    if grid == "input":
        axis_output = ()

    result = _matrix(
        tuple(np.flip(c, axis_input) for c in grid_input),
        tuple(np.flip(c, axis_output) for c in grid_output),
    )
    result = np.flip(result, axis_input + tuple(2 + ax for ax in axis_output))

    assert np.allclose(result, expected, rtol=0, atol=1e-12)


def test_orientation() -> None:
    """
    The cells of a grid go round counterclockwise if its axes point along
    :math:`x` and :math:`y`, and reversing or exchanging the axes turns them
    round, whether or not all of its vertices are finite.
    """
    (x, y), _, _ = _grids_exact()
    assert _sweep._orientation((x, y))
    assert _sweep._orientation((x[::-1, ::-1], y[::-1, ::-1]))
    assert not _sweep._orientation((x[::-1], y[::-1]))
    assert not _sweep._orientation((x.T, y.T))

    x = x.copy()
    x[0, 0] = np.nan
    assert _sweep._orientation((x, y))
    assert not _sweep._orientation((x[::-1], y[::-1]))


def test_orientation_seam() -> None:
    """
    A grid of longitudes which wraps is the way round that most of its cells
    are, and not the way round of the few large cells across its seam.
    """
    longitude = np.concatenate([np.arange(300, 351, 10.0), np.arange(0, 61, 10.0)])
    x, y = np.meshgrid(longitude, np.linspace(-30, 30, num=7), indexing="ij")
    assert _sweep._orientation((x, y))
    assert not _sweep._orientation((x[::-1], y[::-1]))
