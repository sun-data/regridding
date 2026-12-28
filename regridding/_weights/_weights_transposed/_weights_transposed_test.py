from typing import Any
import warnings
import pytest
import numpy as np
import astropy.units as u
import regridding
from regridding._weights._weights_transposed import _weights_transposed
from regridding._weights._weights_conservative_2d._grids import grid_volume

x = np.linspace(-1, 1, num=10)
y = np.linspace(-1, 1, num=11)
x_broadcasted, y_broadcasted = np.meshgrid(
    x,
    y,
    indexing="ij",
)

x1 = np.linspace(-1, 1, num=10)[..., np.newaxis]
y1 = np.linspace(-1, 1, num=11)

x2 = np.linspace(-1, 1, num=5)[..., np.newaxis]
y2 = np.linspace(-1, 1, num=6)


@pytest.mark.parametrize(
    argnames="coordinates_input, values_input, axis_input, coordinates_output, values_output, axis_output, method",
    argvalues=[
        (
            (
                x_broadcasted[..., np.newaxis] + np.array([0, 0.001]),
                y_broadcasted[..., np.newaxis] + np.array([0, 0.001]),
            ),
            np.random.normal(size=(x.shape[0] - 1, y.shape[0] - 1, 2)),
            (0, 1),
            (
                1.1 * (x_broadcasted[..., np.newaxis] + np.array([0, 0.001])) + 0.01,
                1.2 * (y_broadcasted[..., np.newaxis] + np.array([0, 0.01])) + 0.001,
            ),
            None,
            (0, 1),
            "conservative",
        ),
    ],
)
def test_transpose_weights(
    coordinates_input: tuple[np.ndarray, ...],
    coordinates_output: tuple[np.ndarray, ...],
    values_input: np.ndarray,
    values_output: None | np.ndarray,
    axis_input: None | int | tuple[int, ...],
    axis_output: None | int | tuple[int, ...],
    method: None | str,
) -> None:
    weights = regridding.weights(
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        method=method,
    )

    data = regridding.regrid_from_weights(
        *weights,
        values_input=values_input,
        values_output=values_output,
        axis_input=axis_input,
        axis_output=axis_output,
    )

    transposed_weights = regridding.transpose_weights(weights)

    reversed_data = regridding.regrid_from_weights(
        *transposed_weights,
        values_input=data,
        values_output=values_output,
        axis_input=axis_input,
        axis_output=axis_output,
    )

    assert reversed_data.shape == values_input.shape


@pytest.mark.parametrize(
    argnames="weights,"
    "coordinates_input,"
    "coordinates_output,"
    "axis_input,"
    "axis_output,"
    "weights_input,"
    "result_expected,",
    argvalues=[
        (
            regridding.weights(
                coordinates_input=y1,
                coordinates_output=y2,
                method="conservative",
            ),
            y1,
            y2,
            None,
            None,
            None,
            regridding.weights(
                coordinates_input=y2,
                coordinates_output=y1,
                method="conservative",
            ),
        ),
        (
            regridding.weights(
                coordinates_input=y1,
                coordinates_output=y2,
                weights_input=2,
                method="conservative",
            ),
            y1,
            y2,
            None,
            None,
            2,
            regridding.weights(
                coordinates_input=y2,
                coordinates_output=y1,
                weights_input=1 / 2,
                method="conservative",
            ),
        ),
        (
            regridding.weights(
                coordinates_input=x1,
                coordinates_output=x2,
                axis_input=0,
                axis_output=0,
                method="conservative",
            ),
            x1,
            x2,
            0,
            0,
            None,
            regridding.weights(
                coordinates_input=x2,
                coordinates_output=x1,
                axis_input=0,
                axis_output=0,
                method="conservative",
            ),
        ),
        (
            regridding.weights(
                coordinates_input=(x1, y1),
                coordinates_output=(x2, y2),
                method="conservative",
            ),
            (x1, y1),
            (x2, y2),
            None,
            None,
            None,
            regridding.weights(
                coordinates_input=(x2, y2),
                coordinates_output=(x1, y1),
                method="conservative",
            ),
        ),
    ],
)
def test_transpose_weights_conservative(
    weights: tuple[np.ndarray, tuple[int, ...], tuple[int, ...]],
    coordinates_input: np.ndarray | tuple[np.ndarray, ...],
    coordinates_output: np.ndarray | tuple[np.ndarray, ...],
    axis_input: None | int | tuple[int, ...],
    axis_output: None | int | tuple[int, ...],
    weights_input: None | np.ndarray,
    result_expected: tuple[np.ndarray, tuple[int, ...], tuple[int, ...]],
) -> None:
    weights_transposed = regridding.transpose_weights_conservative(
        weights=weights,
        coordinates_input=coordinates_input,
        coordinates_output=coordinates_output,
        axis_input=axis_input,
        axis_output=axis_output,
        weights_input=weights_input,
    )

    values = regridding.regrid_from_weights(
        *weights_transposed,
        values_input=np.array(10),
        axis_input=axis_input,
        axis_output=axis_output,
    )

    values_expected = regridding.regrid_from_weights(
        *result_expected,
        values_input=np.array(10),
        axis_input=axis_input,
        axis_output=axis_output,
    )

    assert np.allclose(values, values_expected)


def test_transpose_weights_conservative_inverts_weights_input() -> None:
    """
    A conservative transpose given ``weights_input`` must *invert* that input
    weighting, not merely remove it: transposing a forward-weighted array must
    equal transposing the geometry alone applied to the pre-weighted values and
    then dividing by the weights. This keeps a weighted round trip
    ``Wᵀ(W(r))`` free of any residual ``weights_input`` factor.
    """
    rng = np.random.default_rng(0)

    grid_input = np.linspace(-1, 1, num=21)
    grid_output = grid_input + 0.03

    weights_input = rng.uniform(0.5, 3, size=grid_input.size - 1)
    values = rng.uniform(1, 2, size=grid_input.size - 1)

    weights = regridding.weights(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        weights_input=weights_input,
        method="conservative",
    )
    weights_transposed = regridding.transpose_weights_conservative(
        weights=weights,
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        weights_input=weights_input,
    )
    result = regridding.regrid_from_weights(
        *weights_transposed,
        values_input=regridding.regrid_from_weights(*weights, values_input=values),
    )

    weights_geometry = regridding.weights(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        method="conservative",
    )
    weights_geometry_transposed = regridding.transpose_weights_conservative(
        weights=weights_geometry,
        coordinates_input=grid_input,
        coordinates_output=grid_output,
    )
    result_expected = (
        regridding.regrid_from_weights(
            *weights_geometry_transposed,
            values_input=regridding.regrid_from_weights(
                *weights_geometry,
                values_input=weights_input * values,
            ),
        )
        / weights_input
    )

    assert np.allclose(result, result_expected)


def test_transpose_weights_conservative_inverts_weights_input_2d() -> None:
    """
    Regression test that a spatially-varying ``weights_input`` is inverted on a
    2D grid.

    The forward multiplies each weight by ``weights_input`` at its input cell,
    so the transpose must divide by that *same* cell's value. The resampled axes
    are flattened to build the cell indices, so a 2D ``weights_input`` that
    varies differently along each axis exposes any axis-order mismatch in that
    flattening (a symmetric or constant weight would not). ``perturb=False``
    keeps the two grids identical so the comparison isolates the
    ``weights_input`` handling.
    """
    rng = np.random.default_rng(0)

    grid_x = np.linspace(-1, 1, num=8)
    grid_y = np.linspace(-1, 1, num=12)
    x_input, y_input = np.meshgrid(grid_x, grid_y, indexing="ij")
    x_output, y_output = x_input + 0.03, y_input + 0.02

    # a weight that varies differently along each axis, so a transposed layout
    # would divide by the wrong cell's value.
    index_x = np.arange(grid_x.size - 1)
    index_y = np.arange(grid_y.size - 1)
    weights_input = 1.0 + 0.2 * index_x[:, np.newaxis] + 0.05 * index_y[np.newaxis, :]

    values = rng.uniform(1, 2, size=(grid_x.size - 1, grid_y.size - 1))

    weights = regridding.weights(
        coordinates_input=(x_input, y_input),
        coordinates_output=(x_output, y_output),
        weights_input=weights_input,
        method="conservative",
        perturb=False,
    )
    weights_transposed = regridding.transpose_weights_conservative(
        weights=weights,
        coordinates_input=(x_input, y_input),
        coordinates_output=(x_output, y_output),
        weights_input=weights_input,
    )
    result = regridding.regrid_from_weights(
        *weights_transposed,
        values_input=regridding.regrid_from_weights(*weights, values_input=values),
    )

    weights_geometry = regridding.weights(
        coordinates_input=(x_input, y_input),
        coordinates_output=(x_output, y_output),
        method="conservative",
        perturb=False,
    )
    weights_geometry_transposed = regridding.transpose_weights_conservative(
        weights=weights_geometry,
        coordinates_input=(x_input, y_input),
        coordinates_output=(x_output, y_output),
    )
    result_expected = (
        regridding.regrid_from_weights(
            *weights_geometry_transposed,
            values_input=regridding.regrid_from_weights(
                *weights_geometry,
                values_input=weights_input * values,
            ),
        )
        / weights_input
    )

    assert np.allclose(result, result_expected)


def _grids_rotated(
    num_grid: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    A stack of input grids of 8 by 10 cells, rotated and scaled differently
    so that their cells differ in area, and one output grid which they all
    share.

    Parameters
    ----------
    num_grid
        The number of input grids.
    """
    x, y = np.meshgrid(
        np.linspace(-1, 1, num=9),
        np.linspace(-1.2, 1.2, num=11),
        indexing="ij",
    )
    angle = np.linspace(0.1, 0.7, num=num_grid)[:, np.newaxis, np.newaxis]
    scale = np.linspace(1, 0.8, num=num_grid)[:, np.newaxis, np.newaxis]
    grid_input = (
        scale * (x * np.cos(angle) - y * np.sin(angle)),
        scale * (x * np.sin(angle) + y * np.cos(angle)),
    )
    grid_output = (1.6 * x[np.newaxis], 1.6 * y[np.newaxis])
    return grid_input, grid_output


axes: dict[str, Any] = dict(axis_input=(1, 2), axis_output=(1, 2))
"""The resampled axes of `_grids_rotated`, which have one orthogonal axis first."""


@pytest.mark.parametrize(
    argnames="weights_input",
    argvalues=[
        np.full((8, 10), 50) * u.percent,
        np.full((8, 10), 50, dtype=np.float32) * u.percent,
        np.full((8, 10), 2) * u.cm**2,
    ],
)
def test_transpose_weights_conservative_units(weights_input: u.Quantity) -> None:
    """
    A dimensionless `weights_input` with a scale, such as a percentage, is
    the number it stands for, as it is when the weights are built, and a
    unit with dimensions is dropped, as it always has been.
    """
    grid_input, grid_output = _grids_rotated(2)
    kwargs: dict[str, Any] = dict(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        **axes,
    )

    try:
        number = np.asarray(weights_input.to_value(u.dimensionless_unscaled))
    except u.UnitConversionError:
        number = np.asarray(weights_input.value)
    number = number.astype(np.float64)

    actual = regridding.transpose_weights_conservative(
        regridding.weights(
            **kwargs, weights_input=weights_input, method="conservative"
        ),
        weights_input=weights_input,
        **kwargs,
    )
    expected = regridding.transpose_weights_conservative(
        regridding.weights(**kwargs, weights_input=number, method="conservative"),
        weights_input=number,
        **kwargs,
    )

    for a, e in zip(actual[0], expected[0]):
        assert np.array_equal(a[0], e[0])
        assert np.array_equal(a[1], e[1])
        assert np.allclose(a[2], e[2], rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    argnames="grid",
    argvalues=["swapped", "larger", "output"],
)
def test_transpose_weights_conservative_grids(grid: str) -> None:
    """
    Grids which do not have the cells the weights were built for raise,
    even when they have as many cells or more, rather than being read at
    the wrong cells.
    """
    grid_input, grid_output = _grids_rotated(2)
    weights = regridding.weights(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        method="conservative",
        **axes,
    )

    if grid == "swapped":
        grid_input = tuple(np.swapaxes(c, 1, 2) for c in grid_input)
    elif grid == "larger":
        grid_input = tuple(
            np.pad(c, ((0, 0), (0, 2), (0, 2)), mode="edge") for c in grid_input
        )
    else:
        grid_output = tuple(c[:, :-1] for c in grid_output)

    with pytest.raises(ValueError, match="the weights address"):
        regridding.transpose_weights_conservative(
            weights,
            coordinates_input=grid_input,
            coordinates_output=grid_output,
            **axes,
        )


def test_transpose_weights_conservative_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Grids which the caller has already broadcast along the orthogonal axes,
    as :mod:`named_arrays` broadcasts them, have their volumes computed once
    for each distinct grid, as grids which have not been broadcast do, and
    give the same result.
    """
    grid_input, grid_output = _grids_rotated(6)
    shape = grid_input[0].shape
    grid_output_broadcast = tuple(np.broadcast_to(c, shape) for c in grid_output)
    weights = regridding.weights(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        method="conservative",
        **axes,
    )

    computed = []
    cell_volume_2d = _weights_transposed._cell_volume_2d

    def _cell_volume_2d(grid: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        computed.append(grid[0].shape[0])
        return cell_volume_2d(grid)

    monkeypatch.setattr(_weights_transposed, "_cell_volume_2d", _cell_volume_2d)

    actual = regridding.transpose_weights_conservative(
        weights,
        coordinates_input=grid_input,
        coordinates_output=grid_output_broadcast,
        **axes,
    )
    assert computed == [6, 1]

    expected = regridding.transpose_weights_conservative(
        weights,
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        **axes,
    )
    for a, e in zip(actual[0], expected[0]):
        assert np.array_equal(a[2], e[2])


@pytest.mark.parametrize(
    argnames="num_grid",
    argvalues=[1, 2, 9],
)
def test_cell_volume(num_grid: int) -> None:
    """
    The areas of a stack of grids, computed in one parallel loop over every
    line of edges of every grid, are exactly those of each grid computed
    alone, and a transpose of the stack matches each grid transposed on its
    own.
    """
    grid_input, grid_output = _grids_rotated(num_grid)

    x, y = grid_input
    actual = _weights_transposed._cell_volume_2d((x, y))
    for t in range(num_grid):
        assert np.array_equal(actual[t], grid_volume((x[t], y[t])))

    weights = regridding.weights(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        method="conservative",
        **axes,
    )
    transposed = regridding.transpose_weights_conservative(
        weights,
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        **axes,
    )

    for t in range(num_grid):
        grid_input_t = tuple(c[t] for c in grid_input)
        grid_output_t = tuple(c[0] for c in grid_output)
        expected = regridding.transpose_weights_conservative(
            regridding.weights(grid_input_t, grid_output_t, method="conservative"),
            coordinates_input=grid_input_t,
            coordinates_output=grid_output_t,
        )
        assert np.array_equal(transposed[0][t][0], expected[0][()][0])
        assert np.array_equal(transposed[0][t][1], expected[0][()][1])
        assert np.allclose(transposed[0][t][2], expected[0][()][2], rtol=1e-14, atol=0)


def test_transpose_weights_conservative_multilinear() -> None:
    """
    Weights which address the vertices of the grids rather than their
    cells, as multilinear ones do, raise, and say the weights should be
    conservative ones.
    """
    x_input = np.linspace(-1, 1, num=11)
    x_output = np.linspace(-1, 1, num=7)
    weights = regridding.weights((x_input,), (x_output,), method="multilinear")

    with pytest.raises(ValueError, match='method="conservative"'):
        regridding.transpose_weights_conservative(weights, x_input, x_output)


def test_transpose_weights_conservative_orthogonal() -> None:
    """
    Grids whose orthogonal axes cannot be broadcast against those of the
    weights raise, and say so.
    """
    grid_input, grid_output = _grids_rotated(2)
    weights = regridding.weights(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        method="conservative",
        **axes,
    )

    with pytest.raises(ValueError, match="cannot be broadcast"):
        regridding.transpose_weights_conservative(
            weights,
            coordinates_input=_grids_rotated(3)[0],
            coordinates_output=grid_output,
            **axes,
        )


def test_transpose_weights_conservative_empty() -> None:
    """
    Grids with an orthogonal axis of length zero have no weights, which
    transpose into none.
    """
    grid_input, grid_output = _grids_rotated(2)
    grid_input = tuple(c[:0] for c in grid_input)
    kwargs: dict[str, Any] = dict(
        coordinates_input=grid_input,
        coordinates_output=grid_output,
        **axes,
    )
    weights = regridding.weights(method="conservative", **kwargs)

    result = regridding.transpose_weights_conservative(weights, **kwargs)

    assert result[0].shape == (0,)


def test_transpose_weights_conservative_unused_zero_weight() -> None:
    """
    A `weights_input` of zero in a cell which no weight touches is allowed
    without a warning, as it was before the weight of each cell was folded
    into its volume.
    """
    x_input = np.linspace(-2, 2, num=21)
    x_output = np.linspace(-1, 1, num=11)
    weights_input = np.ones(x_input.size - 1)
    weights_input[0] = 0

    weights = regridding.weights(
        (x_input,),
        (x_output,),
        weights_input=weights_input,
        method="conservative",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = regridding.transpose_weights_conservative(
            weights,
            (x_input,),
            (x_output,),
            weights_input=weights_input,
        )

    assert np.all(np.isfinite(result[0][()][2]))


def test_transpose_weights_conservative_axes() -> None:
    """
    Grids with more resampled axes than the weights have axes raise, rather
    than an `IndexError` from deep inside.
    """
    x_input = np.linspace(-1, 1, num=11)
    x_output = np.linspace(-1, 1, num=7)
    weights = regridding.weights((x_input,), (x_output,), method="conservative")

    grid_input, grid_output = _grids_rotated(1)

    with pytest.raises(ValueError, match="more than"):
        regridding.transpose_weights_conservative(
            weights,
            coordinates_input=tuple(c[0] for c in grid_input),
            coordinates_output=tuple(c[0] for c in grid_output),
        )


@pytest.mark.parametrize(
    argnames="grid",
    argvalues=["input", "output"],
)
@pytest.mark.parametrize(
    argnames="axis",
    argvalues=[0, 1, (0, 1)],
)
@pytest.mark.parametrize(
    argnames="shear",
    argvalues=[
        pytest.param(0, id="clipping"),
        pytest.param(0.1, id="sweep"),
    ],
)
def test_transpose_weights_conservative_mirrored(
    grid: str,
    axis: int | tuple[int, ...],
    shear: float,
) -> None:
    """
    Reversing one of the grids along an axis, so that its cells are the other
    way round from those of the other grid, reverses the result along that
    axis and changes nothing else, whether it is the weights or a
    :class:`regridding.Regridder` which is transposed.
    """
    grid_input, grid_output = _grids_rotated(1)
    grid_input = tuple(c[0] for c in grid_input)
    x_new, y_new = (c[0] for c in grid_output)
    grid_output = (x_new + shear * y_new, y_new)

    values = np.random.default_rng(42).uniform(1, 2, size=(8, 10))

    def transposed(
        grid_input: tuple[np.ndarray, ...],
        grid_output: tuple[np.ndarray, ...],
        values: np.ndarray,
    ) -> np.ndarray:
        """Apply the conservative transpose to some values on the output grid."""
        weights = regridding.weights(grid_input, grid_output, method="conservative")
        operator = regridding.Regridder.from_weights(weights)

        weights = regridding.transpose_weights_conservative(
            weights, grid_input, grid_output
        )
        operator = operator.transpose_conservative(grid_input, grid_output)

        assert np.all(weights[0].item()[2] > 0)

        result = regridding.regrid_from_weights(*weights, values)
        assert np.allclose(operator(values), result, rtol=1e-12, atol=0)
        return result

    expected = transposed(grid_input, grid_output, values)

    if grid == "input":
        grid_input = tuple(np.flip(c, axis) for c in grid_input)
        actual = np.flip(transposed(grid_input, grid_output, values), axis)
    else:
        grid_output = tuple(np.flip(c, axis) for c in grid_output)
        actual = transposed(grid_input, grid_output, np.flip(values, axis))

    assert np.allclose(actual, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    argnames="flip",
    argvalues=[None, 0, 1, (0, 1)],
)
@pytest.mark.parametrize(
    argnames="shear",
    argvalues=[
        pytest.param(0, id="clipping"),
        pytest.param(0.1, id="sweep"),
    ],
)
def test_transpose_weights_conservative_folded(
    flip: None | int | tuple[int, ...],
    shear: float,
) -> None:
    """
    The cells of an input grid which is folded back over itself for one line
    of cells are given the opposite sign to the rest by the transpose,
    whichever way round the grid is, so that the areas still add up to what
    the grid covers.
    """
    edges = np.array([0.0, 1.0, 2.0, 1.5, 3.0, 4.0])
    x, y = np.meshgrid(edges, np.linspace(0, 2, num=3), indexing="ij")
    x_new, y_new = np.meshgrid(
        np.linspace(-1, 5, num=7),
        np.linspace(-1, 3, num=5),
        indexing="ij",
    )
    grid_input = (x + shear * y, y)
    grid_output = (x_new + shear * y_new, y_new)

    # the area of each input cell, which is what the transpose of an array
    # of ones is, since the output cells have an area of one
    expected = np.array([1, 1, -0.5, 1.5, 1])[:, np.newaxis] * np.ones(2)

    if flip is not None:
        grid_input = tuple(np.flip(c, flip) for c in grid_input)
        expected = np.flip(expected, flip)

    weights = regridding.weights(grid_input, grid_output, method="conservative")
    weights = regridding.transpose_weights_conservative(
        weights, grid_input, grid_output
    )

    result = regridding.regrid_from_weights(*weights, np.ones((6, 4)))

    assert np.allclose(result, expected, rtol=0, atol=1e-6)
    assert np.isclose(result.sum(), 8, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    argnames="flip",
    argvalues=[None, 0, 1, (0, 1)],
)
@pytest.mark.parametrize(
    argnames="shear",
    argvalues=[
        pytest.param(0, id="clipping"),
        pytest.param(
            0.1,
            id="sweep",
            marks=pytest.mark.xfail(
                reason="the weights of the sweep are not exact through a fold",
                strict=True,
            ),
        ),
    ],
)
def test_transpose_weights_conservative_folded_total(
    flip: None | int | tuple[int, ...],
    shear: float,
) -> None:
    """
    The transpose through an input grid which is folded back over itself for
    one line of cells conserves the total of an array, which is the total
    given by the same grid without the fold, whichever way round the grid is.
    """
    y = np.linspace(0, 2, num=3)
    x_folded, y_folded = np.meshgrid(
        np.array([0.0, 1.0, 2.0, 1.5, 3.0, 4.0]), y, indexing="ij"
    )
    x_plain, y_plain = np.meshgrid(np.linspace(0, 4, num=5), y, indexing="ij")
    x_new, y_new = np.meshgrid(
        np.linspace(-1, 5, num=7),
        np.linspace(-1, 3, num=5),
        indexing="ij",
    )
    grid_folded = (x_folded + shear * y_folded, y_folded)
    grid_plain = (x_plain + shear * y_plain, y_plain)
    grid_output = (x_new + shear * y_new, y_new)

    if flip is not None:
        grid_folded = tuple(np.flip(c, flip) for c in grid_folded)

    values = np.random.default_rng(42).uniform(1, 2, size=(6, 4))

    def transposed(grid_input: tuple[np.ndarray, ...]) -> np.ndarray:
        """Resample the values on the output grid back onto `grid_input`."""
        weights = regridding.weights(grid_input, grid_output, method="conservative")
        weights = regridding.transpose_weights_conservative(
            weights, grid_input, grid_output
        )
        return regridding.regrid_from_weights(*weights, values)

    result = transposed(grid_folded)
    expected = transposed(grid_plain)

    assert np.isclose(result.sum(), expected.sum(), rtol=1e-9, atol=0)


@pytest.mark.parametrize(
    argnames="flip",
    argvalues=[None, 0, 1, (0, 1)],
)
@pytest.mark.parametrize(
    argnames="shear",
    argvalues=[
        pytest.param(0, id="clipping"),
        pytest.param(0.1, id="sweep"),
    ],
)
def test_transpose_weights_conservative_seam(
    flip: None | int | tuple[int, ...],
    shear: float,
) -> None:
    """
    A grid of longitudes which wraps has one line of large cells the other
    way round across its seam, which outweigh all of the others, and the
    others are still given a positive area, whichever way round the grid is.
    """
    longitude = np.concatenate([np.arange(300, 351, 10.0), np.arange(0, 61, 10.0)])
    x, y = np.meshgrid(longitude, np.linspace(-30, 30, num=7), indexing="ij")
    x_new, y_new = np.meshgrid(
        np.linspace(-5, 365, num=38),
        np.linspace(-35, 35, num=8),
        indexing="ij",
    )
    grid_input = (x + shear * y, y)
    grid_output = (x_new + shear * y_new, y_new)

    # the cells which are not across the seam, each of which has the area
    # of an output cell
    ordinary = np.ones((12, 6), dtype=bool)
    ordinary[5] = False

    if flip is not None:
        grid_input = tuple(np.flip(c, flip) for c in grid_input)
        ordinary = np.flip(ordinary, flip)

    weights = regridding.weights(grid_input, grid_output, method="conservative")
    weights = regridding.transpose_weights_conservative(
        weights, grid_input, grid_output
    )

    result = regridding.regrid_from_weights(*weights, np.ones((37, 7)))

    assert np.allclose(result[ordinary], 1, rtol=0, atol=1e-6)


def test_transpose_weights_conservative_mirrored_not_finite() -> None:
    """
    A grid which is the other way round from the other one is still found to
    be if one of its vertices is not finite, so the cells which do not touch
    that vertex are given what they would be without it.

    The grids are sheared so that the sweep resamples them, since the
    clipping kernel does not take vertices which are not finite.
    """
    shear = 0.1
    x, y = np.meshgrid(
        np.linspace(0, 4, num=5),
        np.linspace(0, 3, num=4),
        indexing="ij",
    )
    x_new, y_new = np.meshgrid(
        np.linspace(-1, 5, num=7),
        np.linspace(-1, 4, num=6),
        indexing="ij",
    )
    x = x + shear * y
    x[1, 1] = np.nan
    grid_input = tuple(np.flip(c, 0) for c in (x, y))
    grid_output = (x_new + shear * y_new, y_new)

    weights = regridding.weights(grid_input, grid_output, method="conservative")
    weights = regridding.transpose_weights_conservative(
        weights, grid_input, grid_output
    )

    result = regridding.regrid_from_weights(*weights, np.ones((6, 5)))
    result = np.flip(result, 0)

    # the cells which do not have the missing vertex as a corner, each of
    # which has the area of an output cell
    whole = np.ones((4, 3), dtype=bool)
    whole[:2, :2] = False

    assert np.allclose(result[whole], 1, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    argnames="grid",
    argvalues=["input", "output"],
)
def test_transpose_weights_conservative_descending(grid: str) -> None:
    """A 1D grid which descends gives the result of the one which ascends."""
    x_input = np.linspace(-1, 1, num=8)
    x_output = np.linspace(-1.5, 1.5, num=6)

    def transposed(x_input: np.ndarray, x_output: np.ndarray) -> np.ndarray:
        """The dense matrix of the conservative transpose, by input cell."""
        weights = regridding.transpose_weights_conservative(
            regridding.weights(x_input, x_output, method="conservative"),
            x_input,
            x_output,
        )
        indices_output, indices_input, values = weights[0].item()
        result = np.zeros((7, 5))
        np.add.at(result, (indices_input, indices_output), values)
        return result

    expected = transposed(x_input, x_output)

    if grid == "input":
        actual = transposed(x_input[::-1], x_output)[::-1]
    else:
        actual = transposed(x_input, x_output[::-1])[:, ::-1]

    assert np.all(expected >= 0)
    assert np.allclose(actual, expected, rtol=0, atol=1e-12)
