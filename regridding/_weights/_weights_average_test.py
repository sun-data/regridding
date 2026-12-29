"""
Test averaging the weights along an axis of the input grid, with
`axis_average`, everywhere the public functions take it.
"""

from typing import Any
import pytest
import numpy as np
import astropy.units as u
import regridding

Weights = tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]
"""Weights in the format :func:`regridding.weights` returns."""

requires_cuda = pytest.mark.cuda
"""Mark a test as needing a CUDA device."""

num_channel = 2
num_bin = 3
num_x = 7
num_y = 6


def _scene() -> tuple[np.ndarray, np.ndarray]:
    """
    Vertices indexed by channel, the edges of the bins, and position, which
    move at a different rate in each bin, in a different direction for each
    channel.
    """
    a, b = np.meshgrid(
        np.linspace(-1, 1, num_x + 1),
        np.linspace(-1, 1, num_y + 1),
        indexing="ij",
    )
    angle = np.array([0.2, 1.3])[:, np.newaxis, np.newaxis, np.newaxis]
    edge = np.array([0, 1.7, 2, 4.4])[:, np.newaxis, np.newaxis]
    x = 3 * (a * np.cos(angle) - b * np.sin(angle) + 0.1 * a * b)
    y = 3 * (a * np.sin(angle) + b * np.cos(angle) + 0.1 * a * a)
    return 6.3 + x + edge, 5.8 + y + 0.1 * np.sign(angle - 1) * edge


def _sensor(num: int = 13) -> tuple[np.ndarray, np.ndarray]:
    """The vertices of a uniform lattice, which the scene stays inside of."""
    x, y = np.meshgrid(np.arange(num + 3.0), np.arange(num + 0.0), indexing="ij")
    return x, y


kwargs_average: dict[str, Any] = dict(
    axis_input=(~1, ~0),
    axis_output=(~1, ~0),
    axis_average=1,
)
"""The axes of the test grids."""


def _weights(**kwargs: Any) -> Weights:
    """The weights between the test grids, averaged over each bin."""
    return regridding.weights(
        **dict(
            coordinates_input=_scene(),
            coordinates_output=_sensor(),
            method="conservative",
            **kwargs_average,
        )
        | kwargs
    )


def _matrix(weights: Weights) -> np.ndarray:
    """
    Arrange weights as dense matrices, for each element, of input by output
    cells, leaving out the slots which are empty.
    """
    array, shape_input, shape_output = weights
    num_input, num_output = (int(np.prod(s[~1:])) for s in (shape_input, shape_output))
    result = np.zeros(array.shape + (num_input, num_output))
    for index in np.ndindex(*array.shape):
        triple = array[index]
        triple = [a.copy_to_host() if hasattr(a, "copy_to_host") else a for a in triple]
        i, j, values = triple
        keep = (i >= 0) & (j >= 0)
        np.add.at(result[index], (i[keep], j[keep]), np.asarray(values)[keep])
    return result


def test_shape() -> None:
    """There is one set of weights for each bin."""
    weights, shape_input, shape_output = _weights()
    assert weights.shape == (num_channel, num_bin)
    assert shape_input == (num_channel, num_bin, num_x, num_y)
    assert shape_output == (15, 12)


def test_quadrature() -> None:
    """The weights of a bin are the average of the weights inside of it."""
    x, y = _scene()
    num = 50
    expected = 0
    for t in (np.arange(num) + 0.5) / num:
        grid = tuple(a[:, :-1] + t * np.diff(a, axis=1) for a in (x, y))
        weights = _weights(coordinates_input=grid, axis_average=None)
        expected = expected + _matrix(weights) / num
    result = _matrix(_weights())
    assert np.allclose(result, expected, rtol=0, atol=2e-3)
    assert np.allclose(result.sum(axis=~0), 1, rtol=0, atol=1e-13)


@pytest.mark.parametrize("axis_average", [0, 1, 2, 3, -1, -4])
def test_axis(axis_average: int) -> None:
    """The bins can be along any axis, counted from either end."""
    axis = axis_average % 4
    grid = tuple(np.moveaxis(a, 1, axis) for a in _scene())
    axis_input = tuple(ax for ax in range(4) if ax != axis)[1:]
    result = _weights(
        coordinates_input=grid,
        axis_input=axis_input,
        axis_average=axis_average,
    )
    shape_input = [num_channel, num_x, num_y]
    shape_input.insert(axis, num_bin)
    assert result[1] == tuple(shape_input)

    weights = _weights()
    expected = _matrix(weights)
    if axis == 0:
        expected = np.moveaxis(expected, 1, 0)
    assert np.array_equal(_matrix((result[0], *weights[1:])), expected)


def test_axis_missing() -> None:
    """
    A coordinate which does not change along the bins can lack their axis, or
    have a length of one along it.
    """
    x, y = _scene()
    x, y = x[0], y[0, 0]
    expected = _weights(
        coordinates_input=(x, np.broadcast_to(y, x.shape)), axis_average=0
    )
    for a in (y, y[np.newaxis]):
        result = _weights(coordinates_input=(x, a), axis_average=0)
        assert result[1:] == expected[1:]
        assert np.array_equal(_matrix(result), _matrix(expected))


def test_output_bins() -> None:
    """The output grid can be a different one for each bin."""
    x, y = _sensor()
    shift = np.array([0, 0.5, 2])[:, np.newaxis, np.newaxis]
    result = _matrix(_weights(coordinates_output=(x - shift, y)))
    for i in range(num_bin):
        expected = _weights(coordinates_output=(x - shift[i], y))
        assert np.array_equal(result[:, i], _matrix(expected)[:, i])


def test_units() -> None:
    """The grids can be in different units."""
    grid = [a << u.mm for a in _scene()]
    grid_output = [(a * 1e3) << u.um for a in _sensor()]
    result = _weights(coordinates_input=grid, coordinates_output=grid_output)
    assert np.allclose(_matrix(result), _matrix(_weights()), rtol=0, atol=1e-12)


def test_weights_input() -> None:
    """Each bin of each channel has weights of its own for its input cells."""
    shape = (num_channel, num_bin, num_x, num_y)
    weights_input = np.random.default_rng(0).uniform(1, 2, shape)
    result = _matrix(_weights(weights_input=weights_input))
    expected = weights_input.reshape(num_channel, num_bin, -1, 1) * _matrix(_weights())
    assert np.allclose(result, expected, rtol=1e-14, atol=0)


def test_dtype() -> None:
    """The weights are narrowed only once they are computed."""
    result = _weights(dtype_values=np.float32, dtype_indices=np.int32)
    expected = _weights()
    for a, b in zip(result[0].flat, expected[0].flat):
        assert [c.dtype for c in a] == [np.int32, np.int32, np.float32]
        for c, d in zip(a, b):
            assert np.array_equal(c, d.astype(c.dtype))


def test_regrid() -> None:
    """Resampling in one step averages too."""
    values = np.random.default_rng(0).uniform(size=(num_channel, num_bin, num_x, num_y))
    shape = (num_channel, num_bin, 15, 12)
    result = regridding.regrid(
        coordinates_input=_scene(),
        coordinates_output=tuple(np.broadcast_to(a, (1, 1, 16, 13)) for a in _sensor()),
        values_input=values,
        method="conservative",
        **kwargs_average,
    )
    expected = np.einsum(
        "cbij,cbijk->cbk",
        values,
        _matrix(_weights()).reshape(values.shape + (-1,)),
    )
    assert np.allclose(result, expected.reshape(shape), rtol=1e-13, atol=1e-15)
    assert result.sum() == pytest.approx(values.sum(), rel=1e-13)


@pytest.mark.parametrize(
    argnames="kwargs,match",
    argvalues=[
        (dict(method="multilinear"), "conservative method"),
        (dict(axis_average=2), "should not be one of the axes"),
        (dict(axis_average=4), "out of bounds"),
        (
            dict(coordinates_input=tuple(a[:, :1] for a in _scene())),
            "at least two elements",
        ),
        (
            dict(
                coordinates_output=tuple(
                    a + 0.1 * b for a, b in zip(_sensor(), _sensor()[::-1])
                )
            ),
            "uniform, axis-aligned lattice",
        ),
        (
            dict(
                coordinates_input=_scene()[0][0, :, :, 0],
                coordinates_output=np.arange(13.0),
                axis_input=1,
                axis_output=0,
                axis_average=0,
            ),
            "two resampled axes",
        ),
    ],
)
def test_invalid(kwargs: dict[str, Any], match: str) -> None:
    """What cannot be averaged is refused rather than left as it is."""
    with pytest.raises(ValueError, match=match):
        _weights(**kwargs)


class TestTransposeConservative:
    """The conservative transpose of the average weights."""

    @staticmethod
    def _transpose(weights: Weights, **kwargs: Any) -> Weights:
        """Transpose the weights of the test grids."""
        return regridding.transpose_weights_conservative(
            weights,
            coordinates_input=_scene(),
            coordinates_output=_sensor(),
            **kwargs_average | kwargs,
        )

    def test_normalized(self) -> None:
        """
        Each output cell is shared out in full where the scene covers it for
        the whole bin, and no more than that anywhere.
        """
        weights = _weights()
        result = _matrix(self._transpose(weights))
        assert result.shape == (num_channel, num_bin, 15 * 12, num_x * num_y)
        total = result.sum(axis=~0)
        assert total.max() == pytest.approx(1, abs=1e-12)
        assert np.sum(np.isclose(total, 1, rtol=0, atol=1e-12)) > 30

        # each is the same volume as before, over that of the output cell
        ratio = np.swapaxes(result, ~1, ~0)[_matrix(weights) > 0]
        ratio = ratio / _matrix(weights)[_matrix(weights) > 0]
        assert np.ptp(ratio) > 0.01

    def test_weights_input(self) -> None:
        """The transpose inverts the weight of each input cell."""
        shape = (num_channel, num_bin, num_x, num_y)
        weights_input = np.random.default_rng(0).uniform(1, 2, shape)
        result = self._transpose(
            _weights(weights_input=weights_input),
            weights_input=weights_input,
        )
        expected = _matrix(self._transpose(_weights()))
        expected = expected / weights_input.reshape(num_channel, num_bin, 1, -1)
        assert np.allclose(_matrix(result), expected, rtol=1e-13, atol=0)

    def test_still(self) -> None:
        """A scene which does not move has the transpose it always had."""
        x, y = (a[:, :1] for a in _scene())
        grid = tuple(np.repeat(a, 2, axis=1) for a in (x, y))
        kwargs = dict(
            coordinates_output=_sensor(), axis_input=(2, 3), axis_output=(0, 1)
        )
        weights = _weights(coordinates_input=grid)
        result = regridding.transpose_weights_conservative(
            weights, grid, axis_average=1, **kwargs
        )
        expected = regridding.transpose_weights_conservative(weights, (x, y), **kwargs)
        assert np.allclose(_matrix(result), _matrix(expected), rtol=1e-12, atol=0)

    @pytest.mark.parametrize("axis", [2, 3])
    def test_mirrored(self, axis: int) -> None:
        """
        Reversing the scene along an axis, so that its cells go round the
        other way, reverses the transpose along that axis and changes nothing
        else.
        """
        grid = tuple(np.flip(a, axis) for a in _scene())
        weights = _weights(coordinates_input=grid)
        result = regridding.transpose_weights_conservative(
            weights, grid, _sensor(), **kwargs_average
        )
        expected = _matrix(self._transpose(_weights()))
        shape = expected.shape[:-1] + (num_x, num_y)
        expected = np.flip(expected.reshape(shape), axis + 1)
        assert np.allclose(_matrix(result).reshape(shape), expected, rtol=0, atol=1e-13)

    def test_byte_order(self) -> None:
        """
        A scene in the other byte order, as one read from a FITS file is, gives
        the transpose of one in the byte order of this machine, which is given
        first so that its version of each function is the one which is compiled.
        """
        weights = _weights()
        expected = self._transpose(weights)
        grid = tuple(a.astype(a.dtype.newbyteorder("S")) for a in _scene())
        result = regridding.transpose_weights_conservative(
            weights, grid, _sensor(), **kwargs_average
        )
        assert np.array_equal(_matrix(result), _matrix(expected))

    def test_regridder(self) -> None:
        """The operators assembled from the weights have the same transpose."""
        weights = _weights()
        weights = weights[0], weights[1], (num_channel, num_bin, 15, 12)
        expected = _matrix(self._transpose(_weights()))

        regridder = regridding.Regridder.from_weights(
            weights,
            shape_input=(num_channel, num_bin, num_x, num_y),
            shape_output=(num_channel, num_bin, 15, 12),
            axis_input=(2, 3),
            axis_output=(2, 3),
        )
        grids = dict(coordinates_input=_scene(), coordinates_output=_sensor())
        transposed = regridder.transpose_conservative(**grids, axis_average=1)

        values = np.random.default_rng(0).uniform(size=(num_channel, num_bin, 15, 12))
        expected = np.einsum(
            "cbk,cbki->cbi", values.reshape(num_channel, num_bin, -1), expected
        )
        expected = expected.reshape(num_channel, num_bin, num_x, num_y)
        assert np.allclose(transposed(values), expected, rtol=1e-13, atol=0)

        # and so does a builder which is given one bin at a time
        builder = regridding.RegridderBuilder(
            shape_input=(num_channel, num_bin, num_x, num_y),
            shape_output=(num_channel, num_bin, 15, 12),
            axis_input=(2, 3),
            axis_output=(2, 3),
            shape_weights=(num_channel, num_bin),
            conservative=True,
        )
        pieces = [
            (
                (weights[0][:, i : i + 1], (num_channel, 1, num_x, num_y), weights[2]),
                (0, i),
            )
            for i in range(num_bin)
        ]
        for piece in pieces:
            builder.count(*piece)
        for i, piece in enumerate(pieces):
            builder.place(
                *piece,
                coordinates_input=tuple(a[:, i : i + 2] for a in _scene()),
                coordinates_output=_sensor(),
                axis_average=1,
            )
        for result, e in zip(builder.build(), (regridder, transposed)):
            assert result is not None
            assert np.array_equal(result.indices, e.indices)
            assert np.allclose(result.data, e.data, rtol=1e-14, atol=0)

    @staticmethod
    def _transposed_moving(
        edges: np.ndarray,
        flip: None | int | tuple[int, ...],
        values: np.ndarray,
    ) -> np.ndarray:
        """
        Resample values on a uniform lattice of unit cells back onto a grid
        with the given edges along :math:`x`, which moves across an interval,
        with the grid reversed along the axes `flip`.
        """
        x, y = np.meshgrid(edges, np.linspace(0, 2, num=3), indexing="ij")
        grid = (np.stack([x, x + 0.4]), np.stack([y, y + 0.3]))
        lattice = np.meshgrid(
            np.linspace(-1, 6, num=8),
            np.linspace(-1, 4, num=6),
            indexing="ij",
        )
        if flip is not None:
            grid = tuple(np.flip(c, flip) for c in grid)
        kwargs = dict(axis_input=(1, 2), axis_output=(0, 1), axis_average=0)
        weights = regridding.weights(grid, lattice, method="conservative", **kwargs)
        weights = regridding.transpose_weights_conservative(
            weights, grid, lattice, **kwargs
        )
        return regridding.regrid_from_weights(
            *weights, values, axis_input=(0, 1), axis_output=(1, 2)
        )

    @pytest.mark.parametrize("flip", [None, 1, 2, (1, 2)])
    def test_folded(self, flip: None | int | tuple[int, ...]) -> None:
        """
        The cells of a scene which is folded back over itself for one line of
        cells are given the opposite sign to the rest, whichever way round
        the scene is, so that the transpose conserves the total of an array,
        which is the total given by the same scene without the fold.
        """
        folded = np.array([0.0, 1.0, 2.0, 1.5, 3.0, 4.0])

        # the area of each cell, which is what the transpose of an array of
        # ones is, since the output cells have an area of one
        expected = np.array([1, 1, -0.5, 1.5, 1])[:, np.newaxis] * np.ones(2)
        if flip is not None:
            expected = np.flip(expected[np.newaxis], flip)[0]

        result = self._transposed_moving(folded, flip, np.ones((7, 5)))
        assert np.allclose(result[0], expected, rtol=0, atol=1e-12)

        values = np.random.default_rng(42).uniform(1, 2, size=(7, 5))
        result = self._transposed_moving(folded, flip, values)
        expected = self._transposed_moving(np.linspace(0, 4, num=5), None, values)
        assert np.isclose(result.sum(), expected.sum(), rtol=1e-12, atol=0)

    @pytest.mark.parametrize("flip", [None, 1, 2, (1, 2)])
    def test_outweighed(self, flip: None | int | tuple[int, ...]) -> None:
        """
        A scene with one line of large cells the other way round, as across
        the seam of a grid of longitudes which wraps, which outweigh all of
        the others, still has a positive area for the others, whichever way
        round the scene is.
        """
        edges = np.array([3.0, 3.5, 4.0, 4.5, 0.0, 0.5, 1.0, 1.5])

        expected = np.array([0.5, 0.5, 0.5, -4.5, 0.5, 0.5, 0.5])
        expected = expected[:, np.newaxis] * np.ones(2)
        if flip is not None:
            expected = np.flip(expected[np.newaxis], flip)[0]

        result = self._transposed_moving(edges, flip, np.ones((7, 5)))
        assert np.allclose(result[0], expected, rtol=0, atol=1e-12)

    def test_infinite(self) -> None:
        """
        The cells of a scene with a vertex at infinity, which sweep out an
        infinite volume, are not counted when which way round the scene is
        is found, so that the cells which are finite keep their sign even if
        there are fewer of them.
        """
        a, b = np.meshgrid(
            np.linspace(-1, 1, num=3),
            np.linspace(-1, 1, num=7),
            indexing="ij",
        )
        x = 6.1 + 2.6 * (a * np.cos(0.3) - b * np.sin(0.3))
        y = 5.7 + 2.6 * (a * np.sin(0.3) + b * np.cos(0.3))
        lattice = np.meshgrid(np.arange(13.0), np.arange(13.0), indexing="ij")
        kwargs = dict(axis_input=(1, 2), axis_output=(0, 1), axis_average=0)

        def transposed(x: np.ndarray) -> np.ndarray:
            """Resample ones back onto the scene with the coordinates `x`."""
            grid = (np.stack([x, x + 0.7]), np.stack([y, y + 0.2]))
            weights = regridding.weights(grid, lattice, method="conservative", **kwargs)
            weights = regridding.transpose_weights_conservative(
                weights, grid, lattice, **kwargs
            )
            return regridding.regrid_from_weights(
                *weights, np.ones((12, 12)), axis_input=(0, 1), axis_output=(1, 2)
            )

        expected = transposed(x)

        # three cells with a vertex at infinity, and one cell left with all
        # of its vertices finite
        x = x.copy()
        x[0, 1::2] = np.inf
        x[2, 2:] = np.nan
        result = transposed(x)

        assert expected[0, 1, 0] > 0
        assert result[0, 1, 0] == pytest.approx(expected[0, 1, 0], rel=1e-12)

    def test_invalid(self) -> None:
        """Only two resampled axes can be averaged."""
        x = np.linspace(0, 4, 5)
        weights = regridding.weights(x, x, method="conservative")
        with pytest.raises(ValueError, match="two resampled axes"):
            regridding.transpose_weights_conservative(
                weights,
                np.stack([x, x]),
                x,
                axis_input=1,
                axis_output=0,
                axis_average=0,
            )


class TestCuda:
    """The weights built on a CUDA device."""

    @requires_cuda
    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_matches_host(self, dtype: type[np.floating]) -> None:
        """The device builds the same weights as the host, in order."""
        weights_input = np.random.default_rng(0).uniform(1, 2, (num_x, num_y))
        kwargs = dict(weights_input=weights_input, dtype_values=dtype)
        result = _weights(**kwargs, device="cuda")
        expected = _weights(**kwargs)
        assert result[1:] == expected[1:]
        for a, b in zip(result[0].flat, expected[0].flat):
            i, j, values = (c.copy_to_host() for c in a)
            keep = i >= 0
            assert np.array_equal(i[keep], b[0])
            assert np.array_equal(j[keep], b[1])
            assert values.dtype == dtype
            rtol = 8 * np.finfo(dtype).eps
            assert np.allclose(values[keep], b[2], rtol=rtol, atol=1e-15)

    @requires_cuda
    def test_transpose_conservative(self) -> None:
        """The weights are transposed where they are."""
        transpose = TestTransposeConservative._transpose
        result = _matrix(transpose(_weights(device="cuda")))
        expected = _matrix(transpose(_weights()))
        assert np.allclose(result, expected, rtol=0, atol=1e-13)

    @requires_cuda
    def test_grid_on_device(self) -> None:
        """Grids which are already on the device are taken as they are."""
        from numba import cuda
        from ._weights_conservative_2d import weights_conservative_2d_clipping_cuda

        x, y = (a[0] for a in _scene())
        grids = [(x[i], y[i]) for i in (0, 1)]
        weights = np.empty((), dtype=object)
        weights[()] = weights_conservative_2d_clipping_cuda(
            *(tuple(cuda.to_device(a) for a in grids[0]), _sensor()),
            grid_input_stop=tuple(cuda.to_device(a) for a in grids[1]),
        )
        result = _matrix((weights, (num_x, num_y), (15, 12)))
        assert np.allclose(result, _matrix(_weights())[0, 0], rtol=0, atol=1e-13)
