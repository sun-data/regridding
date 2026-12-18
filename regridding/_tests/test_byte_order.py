"""
Tests that arrays which are not in the byte order of this machine, as the
arrays read from a FITS file are not, give the same results as arrays which are.
"""

from typing import Any, Callable
import pytest
import numpy as np
from numba import cuda
import astropy.units as u
import regridding
from regridding import _util

axes: dict[str, Any] = dict(axis_input=(-2, -1), axis_output=(-2, -1))

x, y = np.meshgrid(
    np.linspace(1.3, 5.1, num=5),
    np.linspace(2.2, 6.4, num=5),
    indexing="ij",
)

lattice = tuple(np.meshgrid(np.arange(11.0), np.arange(10.0), indexing="ij"))
"""A uniform output grid, which the clipping kernel resamples onto."""

curved = (lattice[0] + 0.05 * lattice[1], lattice[1] - 0.03 * lattice[0])
"""An output grid which is not a lattice, which the sweep resamples onto."""

moving = (np.stack([x, x + 0.4]), np.stack([y, y + 0.3]))
"""The input grid at the two edges of an interval, which it moves across."""

points = (x[:3, :3] + 0.2, y[:3, :3] + 0.2)
"""Points inside the input grid, to interpolate onto."""

x_1d = np.linspace(1.3, 5.1, num=5)
x_1d_new = np.linspace(0.2, 5.9, num=8)

rng = np.random.default_rng(42)
values_cell = rng.uniform(1, 2, size=(4, 4))
values_vertex = rng.uniform(1, 2, size=(5, 5))
values_missing = np.where(values_cell < 1.2, np.nan, values_cell)
kernel = rng.uniform(1, 2, size=(3, 3))
sorted_1d = np.sort(rng.uniform(size=9))


def _weights() -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Conservative weights of the grids, in the byte order of this machine."""
    return regridding.weights((x, y), lattice, method="conservative", **axes)


def _swap(a: Any) -> Any:
    """
    The same array, or the same arrays, in the other byte order.

    Parameters
    ----------
    a
        An array, a tuple of arrays, or the weights of
        :func:`regridding.weights`.
    """
    if isinstance(a, tuple):
        return tuple(_swap(b) for b in a)
    if not isinstance(a, np.ndarray):
        return a
    if a.dtype == object:
        result = np.empty_like(a)
        for index in np.ndindex(*a.shape):
            result[index] = _swap(tuple(np.asarray(b) for b in a[index]))
        return result
    return a.astype(a.dtype.newbyteorder("S"))


def _entries(
    weights: tuple[np.ndarray, tuple[int, ...], tuple[int, ...]],
) -> np.ndarray:
    """The indices and the values of the weights of one pair of grids."""
    return np.stack([np.asarray(a, dtype=float) for a in weights[0].item()])


def _regrid_in_place(output: np.ndarray) -> np.ndarray:
    """Resample into an array which the caller gives, and return that array."""
    regridding.regrid_from_weights(*_weights(), values_cell, output, **axes)
    return output


@pytest.mark.parametrize(
    argnames="func, args",
    argvalues=[
        pytest.param(
            lambda *grids: _entries(
                regridding.weights(*grids, method="conservative", **axes)
            ),
            ((x, y), lattice),
            id="weights-clipping",
        ),
        pytest.param(
            lambda *grids: _entries(
                regridding.weights(*grids, method="conservative", **axes)
            ),
            ((x, y), curved),
            id="weights-sweep",
        ),
        pytest.param(
            lambda *grids: _entries(
                regridding.weights(
                    *grids, method="conservative", axis_average=0, **axes
                )
            ),
            (moving, lattice),
            id="weights-average",
        ),
        pytest.param(
            lambda *grids: _entries(regridding.weights(*grids, method="conservative")),
            (x_1d, x_1d_new),
            id="weights-1d",
        ),
        pytest.param(
            lambda *grids: _entries(
                regridding.weights(*grids, method="multilinear", **axes)
            ),
            ((x, y), points),
            id="weights-multilinear",
        ),
        pytest.param(
            lambda w: _entries(
                regridding.weights(
                    (x, y), lattice, weights_input=w, method="conservative", **axes
                )
            ),
            (values_cell,),
            id="weights_input",
        ),
        pytest.param(
            lambda w: _entries(
                regridding.weights(
                    x_1d, x_1d_new, weights_input=w, method="conservative"
                )
            ),
            (values_cell[0],),
            id="weights_input-1d",
        ),
        pytest.param(
            lambda v: regridding.regrid((x, y), lattice, v, method="conservative"),
            (values_cell,),
            id="regrid",
        ),
        pytest.param(
            lambda v: regridding.regrid((x, y), points, v, method="multilinear"),
            (values_vertex,),
            id="regrid-multilinear",
        ),
        pytest.param(
            lambda w, v: regridding.regrid_from_weights(*w, v, **axes),
            (_weights(), values_cell),
            id="regrid_from_weights",
        ),
        pytest.param(
            _regrid_in_place,
            (np.ones((10, 9)),),
            id="regrid_from_weights-output",
        ),
        pytest.param(
            lambda w, *grids: _entries(
                regridding.transpose_weights_conservative(w, *grids, **axes)
            ),
            (_weights(), (x, y), lattice),
            id="transpose_weights_conservative",
        ),
        pytest.param(
            lambda *grids: _entries(
                regridding.transpose_weights_conservative(
                    regridding.weights(x_1d, x_1d_new, method="conservative"), *grids
                )
            ),
            (x_1d, x_1d_new),
            id="transpose_weights_conservative-1d",
        ),
        pytest.param(
            lambda *grids: _entries(
                regridding.transpose_weights_conservative(
                    regridding.weights(
                        moving, lattice, method="conservative", axis_average=0, **axes
                    ),
                    *grids,
                    axis_average=0,
                    **axes,
                )
            ),
            (moving, lattice),
            id="transpose_weights_conservative-average",
        ),
        pytest.param(
            lambda w, v: regridding.Regridder.from_weights(w, **axes)(v),
            (_weights(), values_cell),
            id="Regridder",
        ),
        pytest.param(
            lambda v: regridding.Regridder.from_weights(_weights(), **axes).to("cuda")(
                v
            ),
            (values_cell,),
            id="Regridder-cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(
                    not cuda.is_available(), reason="needs a CUDA device"
                ),
            ],
        ),
        pytest.param(
            lambda *grids: regridding.Regridder.from_weights(
                _weights(), **axes
            ).transpose_conservative(*grids)(np.ones((10, 9))),
            ((x, y), lattice),
            id="Regridder-transpose_conservative",
        ),
        pytest.param(
            lambda w, k: _entries(
                regridding.convolve_weights(w, k, axis_output=(-2, -1))
            ),
            (_weights(), kernel),
            id="convolve_weights",
        ),
        pytest.param(
            lambda *grids: regridding.find_indices(*grids, method="brute")[0],
            (sorted_1d, sorted_1d[:-1] + 1e-3),
            id="find_indices-brute",
        ),
        pytest.param(
            lambda *grids: regridding.find_indices(*grids, method="searchsorted")[0],
            (sorted_1d, sorted_1d[:-1] + 1e-3),
            id="find_indices-searchsorted",
        ),
        pytest.param(
            regridding.fill,
            (values_missing,),
            id="fill",
        ),
        pytest.param(
            regridding.ndarray_linear_interpolation,
            (values_vertex, (x_1d[:3] - 1, x_1d[:3] - 0.8)),
            id="ndarray_linear_interpolation",
        ),
    ],
)
def test_byte_order(func: Callable[..., np.ndarray], args: tuple[Any, ...]) -> None:
    """
    The results are exactly those of arrays in the byte order of this machine,
    which are given first, so that the compiled functions which they need are
    the ones :mod:`numba` finds for the others.
    """
    expected = func(*(a.copy() if isinstance(a, np.ndarray) else a for a in args))
    actual = func(*_swap(args))

    assert np.any(expected != 0)
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("unit_values", [None, u.mm])
@pytest.mark.parametrize("unit_output", [None, u.mm, u.percent])
def test_values_output_units(
    unit_output: None | u.UnitBase,
    unit_values: None | u.UnitBase,
) -> None:
    """
    An array to put the output in, whatever its unit, is given the same numbers
    in either byte order, and what is returned has the same type and unit, and
    the memory of that array.
    """
    values = values_cell if unit_values is None else values_cell * unit_values
    output = np.ones((10, 9))
    if unit_output is not None:
        output = output * unit_output
    output_swapped = _swap(output)

    expected = regridding.regrid_from_weights(*_weights(), values, output, **axes)
    result = regridding.regrid_from_weights(*_weights(), values, output_swapped, **axes)

    for a, b in [(result, expected), (output_swapped, output)]:
        assert type(a) is type(b)
        assert getattr(a, "unit", None) == getattr(b, "unit", None)
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert np.any(np.asarray(expected) != 0)
    assert np.shares_memory(np.asarray(result), np.asarray(output_swapped))


@pytest.mark.parametrize("unit", [None, u.mm])
def test_native_broadcast(unit: None | u.UnitBase) -> None:
    """
    An array which has been broadcast is still broadcast once it has been
    converted, instead of being copied out to its full shape.
    """
    a = np.arange(12.0).reshape(3, 1, 4)
    if unit is not None:
        a = a * unit
    a = np.broadcast_to(a, (5, 3, 2, 4), subok=True)

    b = _swap(a[:1, :, :1])
    b = np.broadcast_to(b, a.shape, subok=True)
    result = _util._native(b)

    assert type(result) is type(a)
    assert result.dtype.isnative
    assert np.all(result == a)
    assert result.strides == (0, 32, 0, 8)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        np.arange(4.0),
        np.arange(4, dtype=np.float32),
        np.arange(4),
        np.arange(4) > 1,
        np.arange(4.0) * u.mm,
        [0, 1, 2, 3],
        3.0,
    ],
)
def test_native(a: Any) -> None:
    """
    Only an array in the other byte order is copied, and it keeps its type,
    its precision and its unit.
    """
    assert _util._native(a) is a

    if isinstance(a, np.ndarray) and a.dtype.itemsize > 1:
        result = _util._native(a.astype(a.dtype.newbyteorder("S")))
        assert type(result) is type(a)
        assert result.dtype == a.dtype
        assert result.dtype.isnative
        assert np.all(result == a)
