from typing import Any, Sequence
import dataclasses
import math
import weakref
import numpy as np
import numba
from numba import cuda
from numba.typed.typedlist import List as TypedList
from regridding import _cuda, _util
from regridding._weights._weights_transposed._weights_transposed import (
    _check_grids,
    _factors,
    _normalize,
)

__all__ = [
    "Regridder",
]


@dataclasses.dataclass(eq=False)
class Regridder:
    r"""
    A sparse linear operator which resamples arrays from one grid onto
    another, stored as a single matrix in compressed sparse row (CSR) form.

    The weights computed by :func:`regridding.weights` hold one sparse matrix
    for each element along the orthogonal axes, the axes which are not
    resampled.  This assembles them into one matrix, which is applied in a
    single pass over its rows, with every row summed in a fixed order, so
    that the result is the same every time on the host and on a device.

    The operator maps arrays of shape :attr:`shape_input` onto arrays of
    shape :attr:`shape_output`.  Along the resampled axes, these are the
    shapes of the grids.  Along each orthogonal axis, they say what the
    operator does there:

    =======  =====  ======  ==============================================
    weights  input  output  the operator
    =======  =====  ======  ==============================================
    N        N      N       applies each element to its own input
    N        1      N       applies every element to the same input
    N        N      1       sums what the elements give
    N        1      1       applies the sum of the elements
    1        M      M       applies the same matrix to every input
    =======  =====  ======  ==============================================

    The first four are folded into the matrix, which has as many entries as
    the weights whatever the shapes.  The last is a batch axis, which the
    matrix is applied along, as it is along any leading axes the values have
    beyond :attr:`shape_input`.

    Transposing the operator swaps the two shapes, so the elements applied
    to the same input are summed instead, and vice versa.

    Build one with :meth:`from_weights`, or with a
    :class:`~regridding.RegridderBuilder` from weights too large to hold
    at once.
    """

    shape_input: tuple[int, ...]
    """The shape of the arrays this operator accepts."""

    shape_output: tuple[int, ...]
    """The shape of the arrays this operator returns."""

    axis_input: tuple[int, ...]
    """The resampled axes of the input, ascending and non-negative."""

    axis_output: tuple[int, ...]
    """The resampled axes of the output, ascending and non-negative."""

    shape_weights: tuple[int, ...]
    """The length of the weights along each orthogonal axis, in order."""

    indptr: Any
    """
    Where each row of the matrix starts in :attr:`indices` and :attr:`data`.

    The arrays of the matrix are :mod:`numpy` arrays on the host, and
    :mod:`torch` tensors on a device.
    """

    indices: Any
    """The column of each entry of the matrix."""

    data: Any
    """The value of each entry of the matrix."""

    unit: Any = None
    """The unit of the weights, if they have one."""

    device: None | str = None
    """
    Where the operator is stored and applied: on the host if :obj:`None`, or
    on a CUDA device if ``"cuda"``.
    """

    _transposed: "None | Regridder" = dataclasses.field(
        default=None,
        init=False,
        repr=False,
    )
    """The transpose of this operator, once :attr:`T` has computed it."""

    _original: "None | weakref.ReferenceType[Regridder]" = dataclasses.field(
        default=None,
        init=False,
        repr=False,
    )
    """
    The operator this one is the transpose of, if :attr:`T` computed it.

    The reference is weak, so that an operator and its transpose do not keep
    each other alive, and dropping the operator frees both matrices at once
    rather than at the next collection of cycles.
    """

    _arrays_device: None | tuple[tuple[Any, ...], tuple[Any, ...]] = dataclasses.field(
        default=None,
        init=False,
        repr=False,
    )
    """The arrays of the matrix and their views, see :meth:`_arrays_numba`."""

    _layouts: dict[tuple[int, ...], "_Layout"] = dataclasses.field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    @classmethod
    def from_weights(
        cls,
        weights: tuple[np.ndarray, tuple[int, ...], tuple[int, ...]],
        axis_input: None | int | Sequence[int] = None,
        axis_output: None | int | Sequence[int] = None,
        shape_input: None | tuple[int, ...] = None,
        shape_output: None | tuple[int, ...] = None,
        device: None | str = None,
        dtype: type = np.float64,
    ) -> "Regridder":
        """
        Assemble an operator from weights computed by
        :func:`regridding.weights`.

        The operator is assembled where it will be applied.  On a device, the
        weights are read where they are, one element at a time, so weights
        built on the device never visit the host.  Either way the entries of
        each row are in the order of the elements of the weights, so the two
        give exactly the same matrix from the same weights.

        Parameters
        ----------
        weights
            The weights computed by :func:`regridding.weights`, with the
            shapes of the grids they were computed for, on the host or on a
            device.  Their empty slots are dropped.
        axis_input
            The resampled axes of the input, as given to
            :func:`regridding.weights`.
        axis_output
            The resampled axes of the output, as given to
            :func:`regridding.weights`.
        shape_input
            The shape of the arrays the operator accepts.  If :obj:`None`,
            the shape of the input grid, so that the operator applies each
            element of the weights to its own input.
        shape_output
            The shape of the arrays the operator returns.  If :obj:`None`,
            the shape of the output grid.
        device
            Where to store and apply the operator, see :attr:`device`.  An
            operator on a device is assembled on the current stream of
            :mod:`torch`.
        dtype
            The type of the entries of the matrix.  :obj:`numpy.float32`
            halves the memory the values take, for operators which would not
            otherwise fit, and gives products in single precision of values
            in single precision, see :meth:`__call__`.
        """
        _check_device(device)

        array, shape_grid_input, shape_grid_output = weights

        array = np.asarray(array)
        shape_weights = array.shape
        num_orthogonal = array.ndim

        # the resampled axes are counted from the end, as
        # `regridding.regrid_from_weights` counts them, since the grids can
        # have fewer orthogonal axes than the weights, which broadcast them.
        # The input and the output can have different numbers of them, as
        # multilinear weights onto scattered points do
        axis_input = _util._normalize_axis(axis_input, len(shape_grid_input))
        axis_output = _util._normalize_axis(axis_output, len(shape_grid_output))

        ndim_input = num_orthogonal + len(axis_input)
        ndim_output = num_orthogonal + len(axis_output)

        shape_cells_input = _shape_cells(
            shape_grid_input, axis_input, shape_weights, ndim_input
        )
        shape_cells_output = _shape_cells(
            shape_grid_output, axis_output, shape_weights, ndim_output
        )

        if shape_input is None:
            shape_input = shape_cells_input
        if shape_output is None:
            shape_output = shape_cells_output

        shape_input = tuple(int(n) for n in shape_input)
        shape_output = tuple(int(n) for n in shape_output)

        axis_input = _axes(axis_input, ndim_input)
        axis_output = _axes(axis_output, ndim_output)

        for shape, shape_cells, axis, name in (
            (shape_input, shape_cells_input, axis_input, "input"),
            (shape_output, shape_cells_output, axis_output, "output"),
        ):
            if len(shape) != len(shape_cells):
                raise ValueError(
                    f"the {name} should have {len(shape_cells)} axes, one for "
                    f"each orthogonal axis of the weights and each resampled "
                    f"axis, but has a shape of {shape}"
                )
            for ax in axis:
                if shape[ax] != shape_cells[ax]:
                    raise ValueError(
                        f"the {name} has {shape[ax]} elements along the "
                        f"resampled axis {ax}, but the grid the weights were "
                        f"built for has {shape_cells[ax]}"
                    )

        orthogonal_input = _orthogonal(len(shape_input), axis_input)
        orthogonal_output = _orthogonal(len(shape_output), axis_output)

        _check_orthogonal(
            shape_input=shape_input,
            shape_output=shape_output,
            orthogonal_input=orthogonal_input,
            orthogonal_output=orthogonal_output,
            shape_weights=shape_weights,
        )

        result = cls(
            shape_input=shape_input,
            shape_output=shape_output,
            axis_input=axis_input,
            axis_output=axis_output,
            shape_weights=shape_weights,
            indptr=np.empty(0, dtype=np.int64),
            indices=np.empty(0, dtype=np.int64),
            data=np.empty(0),
            device=device,
        )

        strides_columns = result._strides_input
        strides_rows = result._strides_output
        lookup_columns = _lookup(shape_input, axis_input, strides_columns)
        lookup_rows = _lookup(shape_output, axis_output, strides_rows)

        blocks = []
        offsets_columns = []
        offsets_rows = []
        unit = None
        for index in np.ndindex(*shape_weights):
            indices_input, indices_output, values = array[index]
            unit_values = getattr(values, "unit", None)
            if unit_values is not None:
                unit = unit_values
                values = values.value
            blocks.append((indices_input, indices_output, values))
            offsets_columns.append(
                _offset(
                    index, orthogonal_input, shape_input, strides_columns, shape_weights
                )
            )
            offsets_rows.append(
                _offset(
                    index, orthogonal_output, shape_output, strides_rows, shape_weights
                )
            )

        num_rows, num_columns = result.shape_matrix
        offsets_rows = np.array(offsets_rows, dtype=np.int64)
        offsets_columns = np.array(offsets_columns, dtype=np.int64)

        if device is not None:
            from . import _cuda as _cuda_regridder

            indptr, indices, data = _cuda_regridder.assemble(
                blocks=blocks,
                offsets_rows=offsets_rows,
                offsets_columns=offsets_columns,
                lookup_rows=lookup_rows,
                lookup_columns=lookup_columns,
                num_rows=num_rows,
                dtype_indices=_index_dtype(num_columns),
                dtype=dtype,
            )
        else:
            indptr, indices, data = _assemble(
                blocks=blocks,
                offsets_rows=offsets_rows,
                offsets_columns=offsets_columns,
                lookup_rows=lookup_rows,
                lookup_columns=lookup_columns,
                num_rows=num_rows,
                dtype_indices=_index_dtype(num_columns),
                dtype=dtype,
            )

        result.indptr = indptr
        result.indices = indices
        result.data = data
        result.unit = unit

        return result

    @property
    def _orthogonal_input(self) -> tuple[int, ...]:
        """The orthogonal axes of the input, in order."""
        return _orthogonal(len(self.shape_input), self.axis_input)

    @property
    def _orthogonal_output(self) -> tuple[int, ...]:
        """The orthogonal axes of the output, in order."""
        return _orthogonal(len(self.shape_output), self.axis_output)

    @property
    def _batch_input(self) -> tuple[int, ...]:
        """The axes of the input which the matrix is applied along."""
        return tuple(
            ax for ax, n in zip(self._orthogonal_input, self.shape_weights) if n == 1
        )

    @property
    def _batch_output(self) -> tuple[int, ...]:
        """The axes of the output which the matrix is applied along."""
        return tuple(
            ax for ax, n in zip(self._orthogonal_output, self.shape_weights) if n == 1
        )

    @property
    def _matrix_input(self) -> tuple[int, ...]:
        """The axes of the input which index the columns of the matrix."""
        batch = self._batch_input
        return tuple(ax for ax in range(len(self.shape_input)) if ax not in batch)

    @property
    def _matrix_output(self) -> tuple[int, ...]:
        """The axes of the output which index the rows of the matrix."""
        batch = self._batch_output
        return tuple(ax for ax in range(len(self.shape_output)) if ax not in batch)

    @property
    def _strides_input(self) -> dict[int, int]:
        """How far apart in the columns the elements along each axis are."""
        return _strides(self.shape_input, self._matrix_input)

    @property
    def _strides_output(self) -> dict[int, int]:
        """How far apart in the rows the elements along each axis are."""
        return _strides(self.shape_output, self._matrix_output)

    @property
    def shape_matrix(self) -> tuple[int, int]:
        """The number of rows and columns of the matrix."""
        num_rows = math.prod(self.shape_output[ax] for ax in self._matrix_output)
        num_columns = math.prod(self.shape_input[ax] for ax in self._matrix_input)
        return num_rows, num_columns

    @property
    def num_entries(self) -> int:
        """The number of entries stored in the matrix."""
        return int(self.indptr[~0])

    def to(self, device: None | str) -> "Regridder":
        """
        The same operator, stored and applied on the host or on a device.

        Parameters
        ----------
        device
            Where to store and apply the operator, see :attr:`device`.
        """
        _check_device(device)
        if device == self.device:
            return self
        arrays = (self.indptr, self.indices, self.data)
        if device is None:
            arrays = tuple(a.cpu().numpy() for a in arrays)
        else:
            torch = _cuda.import_torch()
            arrays = tuple(torch.as_tensor(a, device=device) for a in arrays)
        indptr, indices, data = arrays
        return dataclasses.replace(
            self,
            indptr=indptr,
            indices=indices,
            data=data,
            device=device,
        )

    @property
    def T(self) -> "Regridder":
        """
        The exact transpose of this operator.

        It is computed once and kept, and its own transpose is this
        operator, for as long as anything else keeps this one: the transpose
        refers back to it only weakly.
        """
        transposed = self._transpose_kept()
        if transposed is None:
            transposed = self._transpose()
            self._transposed = transposed
        return transposed

    def _transpose_kept(self) -> "None | Regridder":
        """The exact transpose of this operator, if one is kept, see :attr:`T`."""
        if self._transposed is not None:
            return self._transposed
        if self._original is not None:
            return self._original()
        return None

    def _transpose(self) -> "Regridder":
        """Compute the exact transpose of this operator, without keeping it."""
        num_rows, num_columns = self.shape_matrix
        if self.device is not None:
            from . import _cuda as _cuda_regridder

            indptr, indices, data = _cuda_regridder.transpose(
                indptr=self.indptr,
                indices=self.indices,
                data=self.data,
                num_columns=num_columns,
                dtype_indices=_index_dtype(num_rows),
            )
        else:
            num_chunks = _num_chunks(num_columns)
            # each chunk of rows has about as many entries as the others
            bounds = np.searchsorted(
                self.indptr,
                np.linspace(0, self.num_entries, num_chunks + 1),
                side="left",
            )
            bounds[0] = 0
            bounds[~0] = num_rows
            cursors = _transpose_count(self.indptr, self.indices, num_columns, bounds)
            indptr = _cursors(cursors)
            indices = np.empty(self.num_entries, dtype=_index_dtype(num_rows))
            data = np.empty(self.num_entries, dtype=self.data.dtype)
            _transpose_scatter(
                self.indptr, self.indices, self.data, bounds, cursors, indices, data
            )

        return self._transpose_from(indptr, indices, data)

    def _transpose_from(self, indptr: Any, indices: Any, data: Any) -> "Regridder":
        """The transpose of this operator, given the arrays of its matrix."""
        result = Regridder(
            shape_input=self.shape_output,
            shape_output=self.shape_input,
            axis_input=self.axis_output,
            axis_output=self.axis_input,
            shape_weights=self.shape_weights,
            indptr=indptr,
            indices=indices,
            data=data,
            unit=self.unit,
            device=self.device,
        )
        original: Regridder = self
        result._original = weakref.ref(original)
        return result

    def transpose_conservative(
        self,
        coordinates_input: np.ndarray | tuple[np.ndarray, ...],
        coordinates_output: np.ndarray | tuple[np.ndarray, ...],
        weights_input: None | np.ndarray = None,
        axis_average: None | int = None,
    ) -> "Regridder":
        """
        The transpose of this operator, normalized to conserve flux, as
        :func:`regridding.transpose_weights_conservative` computes it.

        Each entry of the exact transpose is multiplied by the volume of its
        input cell, divided by the square of that cell's weight, and divided
        by the volume of its output cell.  The cells are those of the element
        of the weights the entry came from, so this is done for each entry
        rather than as two scalings of the whole matrix: an element whose
        input is shared with others, or whose output is summed with others',
        can still have cells of its own size.

        The result shares the indices of the exact transpose.  If :attr:`T`
        has not been computed yet, the exact transpose is computed for this
        and not kept, so that its values, which the conservative ones
        replace, are freed rather than kept as long as this operator: 4 or 8
        bytes for each entry.

        Parameters
        ----------
        coordinates_input
            The vertices of the input grid given to :func:`regridding.weights`.
        coordinates_output
            The vertices of the output grid given to :func:`regridding.weights`.
        weights_input
            The weights applied to the input values by
            :func:`regridding.weights`, if any.
        axis_average
            The axis of `coordinates_input` which :func:`regridding.weights`
            averaged the weights along, if any.

        Raises
        ------
        NotImplementedError
            If an orthogonal axis is summed by the operator after its input
            is shared along it, and either grid varies along it, since the
            element an entry came from is then lost.  A
            :class:`~regridding.RegridderBuilder`, which knows the element of
            each entry, builds the transpose of such an operator.
        """
        factor, strides_factor, volume, strides_volume = self._factors_flat(
            coordinates_input=coordinates_input,
            coordinates_output=coordinates_output,
            weights_input=weights_input,
            shape_weights=self.shape_weights,
            axis_average=axis_average,
        )

        orthogonal_input = self._orthogonal_input
        orthogonal_output = self._orthogonal_output

        # each entry of the transpose finds the cells of the element it came
        # from in its row, which is a column of this operator, and its
        # column, which is a row of this operator: the resampled axes of
        # each side, and each orthogonal axis in whichever side keeps it
        table_rows = []
        for ax, stride in self._strides_input.items():
            if self.shape_input[ax] == 1:
                continue
            coefficient_volume = 0
            if ax in orthogonal_input:
                k = orthogonal_input.index(ax)
                coefficient_volume = strides_volume[orthogonal_output[k]]
            table_rows.append(
                (stride, self.shape_input[ax], strides_factor[ax], coefficient_volume)
            )

        table_columns = []
        for ax, stride in self._strides_output.items():
            if self.shape_output[ax] == 1:
                continue
            coefficient_factor = 0
            coefficient_volume = strides_volume[ax]
            if ax in orthogonal_output:
                k = orthogonal_output.index(ax)
                if self.shape_input[orthogonal_input[k]] > 1:
                    # already found in the row
                    coefficient_volume = 0
                else:
                    coefficient_factor = strides_factor[orthogonal_input[k]]
            table_columns.append(
                (stride, self.shape_output[ax], coefficient_factor, coefficient_volume)
            )

        for k in range(len(orthogonal_input)):
            ax_input = orthogonal_input[k]
            ax_output = orthogonal_output[k]
            lost = self.shape_input[ax_input] == 1 and self.shape_output[ax_output] == 1
            varies = strides_factor[ax_input] != 0 or strides_volume[ax_output] != 0
            if lost and varies:
                raise NotImplementedError(
                    f"orthogonal axis {k} is summed after the input is shared "
                    f"along it, and the grids vary along it, so the element "
                    f"each entry came from is lost"
                )

        # MART, for one, needs only the conservative values, so an exact
        # transpose which is not kept already is not kept for this either
        transposed = self._transpose_kept()
        if transposed is None:
            transposed = self._transpose()
        table_rows = np.array(table_rows, dtype=np.int64).reshape(-1, 4)
        table_columns = np.array(table_columns, dtype=np.int64).reshape(-1, 4)

        scale = _scale_unit(self.unit)

        if self.device is not None:
            from . import _cuda as _cuda_regridder

            result = _cuda_regridder.scale(
                indptr=transposed.indptr,
                indices=transposed.indices,
                data=transposed.data,
                scale=scale,
                table_rows=table_rows,
                table_columns=table_columns,
                factor=factor,
                volume=volume,
            )
        else:
            result = np.empty_like(transposed.data)
            _scale(
                transposed.indptr,
                transposed.indices,
                transposed.data,
                scale,
                table_rows,
                table_columns,
                factor,
                volume,
                result,
            )

        # the copy starts without the caches of the exact transpose, whose
        # values it does not share
        return dataclasses.replace(transposed, data=result, unit=None)

    def _factors_flat(
        self,
        coordinates_input: np.ndarray | tuple[np.ndarray, ...],
        coordinates_output: np.ndarray | tuple[np.ndarray, ...],
        weights_input: None | np.ndarray,
        shape_weights: tuple[int, ...],
        axis_average: None | int = None,
    ) -> tuple[np.ndarray, tuple[int, ...], np.ndarray, tuple[int, ...]]:
        """
        What the conservative transpose multiplies and divides the entries
        of some elements of the weights by, computed from their grids and
        laid out flat: the volume of each input cell over the square of its
        weight, and the volume of each output cell.

        Parameters
        ----------
        coordinates_input
            The vertices of the input grid of the elements.
        coordinates_output
            The vertices of the output grid of the elements.
        weights_input
            The weights applied to the input values of the elements, if any.
        shape_weights
            The number of the elements along each orthogonal axis: those of
            all the weights, or of a piece of them.
        axis_average
            The axis of `coordinates_input` the weights were averaged along,
            if any.

        Returns
        -------
        The factors of the input cells and the stride of each axis of the
        input in them, which is zero along the axes they do not vary along,
        then the same for the volumes of the output cells.
        """
        ndim_input = len(self.shape_input)
        ndim_output = len(self.shape_output)

        (
            coordinates_input,
            coordinates_input_stop,
            coordinates_output,
            axis_input,
            axis_output,
            _,
        ) = _normalize(
            coordinates_input=coordinates_input,
            coordinates_output=coordinates_output,
            axis_input=tuple(ax - ndim_input for ax in self.axis_input),
            axis_output=tuple(ax - ndim_output for ax in self.axis_output),
            axis_average=axis_average,
        )
        axis_input = tuple(sorted(axis_input))
        axis_output = tuple(sorted(axis_output))

        shape_cells_input = _cells(
            self.shape_input, self._orthogonal_input, shape_weights
        )
        shape_cells_output = _cells(
            self.shape_output, self._orthogonal_output, shape_weights
        )

        _check_grids(
            coordinates_input=coordinates_input,
            coordinates_output=coordinates_output,
            axis_input=axis_input,
            axis_output=axis_output,
            shape_input=shape_cells_input,
            shape_output=shape_cells_output,
        )

        factor, volume = _factors(
            coordinates_input=coordinates_input,
            coordinates_output=coordinates_output,
            axis_input=axis_input,
            axis_output=axis_output,
            shape_input=shape_cells_input,
            weights_input=weights_input,
            coordinates_input_stop=coordinates_input_stop,
        )
        factor, strides_factor = _flat(factor, shape_cells_input, "input")
        volume, strides_volume = _flat(volume, shape_cells_output, "output")
        return factor, strides_factor, volume, strides_volume

    def __call__(self, values: Any) -> Any:
        """
        Apply this operator to an array of values.

        Parameters
        ----------
        values
            An array which broadcasts to :attr:`shape_input`, after any
            leading axes it has beyond it, which the operator is applied
            along.  An operator on a device takes anything an operator on
            the host does, sends it to the device, and returns the result on
            the host.  It also takes values already on the device, which it
            applies there, on the current stream of :mod:`torch`: a
            :mod:`torch` tensor gives a tensor, and any other array on the
            device gives a :mod:`numba` array.

        Raises
        ------
        TypeError
            If the operator has a unit and the values are on a device, where
            there is nothing to carry it.

        Notes
        -----
        The result is in single precision if both `values` and the matrix
        are, and in double precision otherwise.  Either way, each row is
        summed in double precision and rounded once, so a product in single
        precision is the product of the same numbers in double precision,
        rounded.  The rule is the same on the host and on a device, where
        :mod:`torch` would otherwise promote integers differently from
        :mod:`numpy`.

        The units of the values on the host and of the weights multiply.
        """
        if self.device is not None:
            from . import _cuda as _cuda_regridder

            torch = _cuda.import_torch()
            if isinstance(values, torch.Tensor):
                self._check_unitless()
                return self._call_device(values)
            if cuda.is_cuda_array(values):
                self._check_unitless()
                # an array of `numba` is written and read on its default stream
                _cuda_regridder.after_numba()
                result = self._call_device(torch.as_tensor(values, device="cuda"))
                result = result.contiguous()
                _cuda_regridder.before_numba()
                return cuda.as_cuda_array(result)

        unit = getattr(values, "unit", None)
        values = _util._native(np.asarray(getattr(values, "value", values)))

        if self.device is not None:
            torch = _cuda.import_torch()
            values = torch.as_tensor(values, device="cuda")
            result = self._call_device(values).cpu().numpy()
        else:
            result = self._call_host(values)

        if self.unit is not None:
            unit = self.unit if unit is None else unit * self.unit
        if unit is not None:
            result = result << unit

        return result

    def _check_unitless(self) -> None:
        """Raise if this operator has a unit, for values on a device."""
        if self.unit is not None:
            raise TypeError(
                f"this operator has a unit, {self.unit}, which values on a "
                f"device have nowhere to carry; give it values on the host, "
                f"or weights without a unit"
            )

    def _call_host(self, values: np.ndarray) -> np.ndarray:
        """Apply this operator on the host, see :meth:`__call__`."""
        layout = self._layout(self._shape_lead(values.shape))
        try:
            values = np.broadcast_to(values, layout.shape_input)
        except ValueError as error:
            raise ValueError(
                f"values of shape {values.shape} cannot be broadcast to the "
                f"input of this operator, {self.shape_input}"
            ) from error

        single = values.dtype == np.float32 and self.data.dtype == np.float32
        dtype = np.float32 if single else np.float64

        x = np.ascontiguousarray(values.transpose(layout.order_input), dtype=dtype)
        x = x.reshape(layout.num_columns, layout.num_batch)
        y = np.empty((layout.num_rows, layout.num_batch), dtype=dtype)

        _matmul(self.indptr, self.indices, self.data, x, y, numba.get_num_threads())

        return y.reshape(layout.shape_result).transpose(layout.order_result)

    def _shape_lead(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """The leading axes of values of `shape`, beyond :attr:`shape_input`."""
        return shape[: max(len(shape) - len(self.shape_input), 0)]

    def _layout(self, shape_lead: tuple[int, ...]) -> "_Layout":
        """
        How values with leading axes of `shape_lead` are laid out as a dense
        matrix with a row for each column of this operator, and how the
        product is laid out as the result.

        The axes which index the matrix come first, followed by the leading
        axes and the batch axes, which become the columns of the dense
        matrix.  It is worked out once for each `shape_lead`, since an
        operator is usually applied to the same shape many times.
        """
        if shape_lead in self._layouts:
            return self._layouts[shape_lead]

        num_lead = len(shape_lead)
        lead = list(range(num_lead))
        order_input = (
            [num_lead + ax for ax in self._matrix_input]
            + lead
            + [num_lead + ax for ax in self._batch_input]
        )
        order_output = (
            [num_lead + ax for ax in self._matrix_output]
            + lead
            + [num_lead + ax for ax in self._batch_output]
        )
        shape_result = (
            tuple(self.shape_output[ax] for ax in self._matrix_output)
            + shape_lead
            + tuple(self.shape_output[ax] for ax in self._batch_output)
        )
        num_rows, num_columns = self.shape_matrix
        num_batch = math.prod(shape_lead) * math.prod(
            self.shape_input[ax] for ax in self._batch_input
        )
        result = _Layout(
            order_input=tuple(order_input),
            order_result=tuple(int(ax) for ax in np.argsort(order_output)),
            shape_input=shape_lead + self.shape_input,
            shape_result=shape_result,
            num_rows=num_rows,
            num_columns=num_columns,
            num_batch=num_batch,
        )
        self._layouts[shape_lead] = result
        return result

    def _call_device(self, values: Any) -> Any:
        """
        Apply this operator on the device to a :mod:`torch` tensor, see
        :meth:`__call__`.
        """
        torch = _cuda.import_torch()
        from . import _cuda as _cuda_regridder

        layout = self._layout(self._shape_lead(tuple(values.shape)))
        try:
            values = values.broadcast_to(layout.shape_input)
        except RuntimeError as error:
            raise ValueError(
                f"values of shape {tuple(values.shape)} cannot be broadcast to "
                f"the input of this operator, {self.shape_input}"
            ) from error

        single = values.dtype == torch.float32 and self.data.dtype == torch.float32
        dtype = torch.float32 if single else torch.float64

        x = values.permute(layout.order_input).to(dtype).contiguous()
        x = x.reshape(layout.num_columns, layout.num_batch)
        shape_y = (layout.num_rows, layout.num_batch)

        if x.numel() and layout.num_rows:
            y = torch.empty(shape_y, dtype=dtype, device="cuda")
            indptr, indices, data = self._arrays_numba()
            _cuda_regridder.matmul(
                indptr,
                indices,
                data,
                cuda.as_cuda_array(x),
                cuda.as_cuda_array(y),
            )
        else:
            # `numba` cannot view an empty tensor, and a matrix with no
            # columns has no entries, so each row of its product is zero
            y = torch.zeros(shape_y, dtype=dtype, device="cuda")

        return y.reshape(layout.shape_result).permute(layout.order_result)

    def _arrays_numba(self) -> tuple[Any, ...]:
        """
        The arrays of the matrix on the device, as :mod:`numba` arrays.

        Viewing a tensor takes about 35 µs, so the views are kept, and made
        again only once the fields hold other arrays.
        """
        arrays = (self.indptr, self.indices, self.data)
        kept = self._arrays_device
        if kept is None or any(a is not b for a, b in zip(arrays, kept[0])):
            kept = (arrays, tuple(cuda.as_cuda_array(a) for a in arrays))
            self._arrays_device = kept
        return kept[1]


@dataclasses.dataclass(frozen=True)
class _Layout:
    """How the values given to a :class:`Regridder` are laid out, see
    :meth:`Regridder._layout`."""

    order_input: tuple[int, ...]
    """The order to transpose the values to."""

    order_result: tuple[int, ...]
    """The order to transpose the product to, to give the result."""

    shape_input: tuple[int, ...]
    """The shape the values are broadcast to, leading axes included."""

    shape_result: tuple[int, ...]
    """The shape of the product, before it is transposed."""

    num_rows: int
    """The number of rows of the matrix."""

    num_columns: int
    """The number of columns of the matrix."""

    num_batch: int
    """
    The number of columns of the dense matrix the values are laid out as,
    one for each element of the leading axes and the batch axes.
    """


def _check_device(device: None | str) -> None:
    """
    Raise if `device` is not somewhere an operator can be, see
    :attr:`Regridder.device`.

    Anything else would otherwise be taken for the current CUDA device.
    """
    if device is not None and device != "cuda":
        raise ValueError(
            f"an operator is stored on the host, with `device=None`, or on the "
            f"current CUDA device, with `device='cuda'`, not {device!r}"
        )


def _check_orthogonal(
    shape_input: tuple[int, ...],
    shape_output: tuple[int, ...],
    orthogonal_input: tuple[int, ...],
    orthogonal_output: tuple[int, ...],
    shape_weights: tuple[int, ...],
) -> None:
    """
    Raise if the input or the output has a length along an orthogonal axis
    which does not give the operator one of the roles of
    :class:`Regridder` there.

    Parameters
    ----------
    shape_input
        The shape of the arrays the operator accepts.
    shape_output
        The shape of the arrays the operator returns.
    orthogonal_input
        The orthogonal axes of the input, in order.
    orthogonal_output
        The orthogonal axes of the output, in order.
    shape_weights
        The length of the weights along each orthogonal axis, in order.
    """
    for k, num_weights in enumerate(shape_weights):
        num_input = shape_input[orthogonal_input[k]]
        num_output = shape_output[orthogonal_output[k]]
        if num_weights > 1:
            if num_input not in (1, num_weights) or num_output not in (
                1,
                num_weights,
            ):
                raise ValueError(
                    f"the weights have {num_weights} elements along "
                    f"orthogonal axis {k}, so the input and output should "
                    f"have either 1 or {num_weights} along it, but they "
                    f"have {num_input} and {num_output}"
                )
        elif num_input != num_output:
            raise ValueError(
                f"the weights are the same along orthogonal axis {k}, so "
                f"the input and output should have the same length along "
                f"it, but they have {num_input} and {num_output}"
            )


def _assemble(
    blocks: list[tuple[Any, Any, Any]],
    offsets_rows: np.ndarray,
    offsets_columns: np.ndarray,
    lookup_rows: np.ndarray,
    lookup_columns: np.ndarray,
    num_rows: int,
    dtype_indices: type,
    dtype: type,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assemble the matrix in CSR form on the host.

    Parameters
    ----------
    blocks
        The ``(indices_input, indices_output, values)`` of each element of
        the weights, on the host or on a device, in order.
    offsets_rows
        Where the rows of each element start in the matrix.
    offsets_columns
        Where the columns of each element start in the matrix.
    lookup_rows
        Where each output index lands in the rows, after the offset.
    lookup_columns
        Where each input index lands in the columns, after the offset.
    num_rows
        The number of rows of the matrix.
    dtype_indices
        The type of the column indices.
    dtype
        The type of the entries.
    """
    if not blocks:
        # `numba` cannot type a list which has nothing in it
        return (
            np.zeros(num_rows + 1, dtype=np.int64),
            np.empty(0, dtype=dtype_indices),
            np.empty(0, dtype=dtype),
        )

    list_input, list_output, list_values = _lists(blocks)

    starts = np.zeros(len(list_values) + 1, dtype=np.int64)
    starts[1:] = np.cumsum([v.shape[0] for v in list_values])

    cursors = _assemble_count(
        list_input,
        list_output,
        offsets_rows,
        lookup_rows,
        starts,
        num_rows,
        _num_chunks(num_rows),
    )
    indptr = _cursors(cursors)

    num_entries = int(indptr[~0])
    indices = np.empty(num_entries, dtype=dtype_indices)
    data = np.empty(num_entries, dtype=dtype)
    _assemble_scatter(
        list_input,
        list_output,
        list_values,
        offsets_rows,
        lookup_rows,
        offsets_columns,
        lookup_columns,
        starts,
        cursors,
        indices,
        data,
    )
    return indptr, indices, data


def _lists(
    blocks: list[tuple[Any, Any, Any]],
) -> tuple[TypedList, TypedList, TypedList]:
    """
    The input indices, output indices and values of each element of the
    weights, on the host, as lists :mod:`numba` can take.

    Parameters
    ----------
    blocks
        The ``(indices_input, indices_output, values)`` of each element of
        the weights, on the host or on a device, in order.  There has to
        be at least one, since :mod:`numba` cannot type a list which has
        nothing in it.
    """
    blocks_host = []
    for indices_input, indices_output, values in blocks:
        if cuda.is_cuda_array(values):
            indices_input = indices_input.copy_to_host()
            indices_output = indices_output.copy_to_host()
            values = values.copy_to_host()
        block = (indices_input, indices_output, np.asarray(values))
        blocks_host.append(tuple(_util._native(a) for a in block))

    # the values of every element are given to `numba` as one type, which is
    # theirs if they share one, so that weights in single precision are not
    # copied to double precision on their way into a matrix in single
    # precision
    dtype_values = np.result_type(*(values.dtype for _, _, values in blocks_host))

    # `numba.typed.List()` is declared to return a plain `list` when Numba's
    # JIT is disabled, a mode this library is not usable in.
    list_input: TypedList = TypedList()  # type: ignore[assignment]
    list_output: TypedList = TypedList()  # type: ignore[assignment]
    list_values: TypedList = TypedList()  # type: ignore[assignment]
    for indices_input, indices_output, values in blocks_host:
        list_input.append(indices_input)
        list_output.append(indices_output)
        list_values.append(values.astype(dtype_values, copy=False))

    return list_input, list_output, list_values


def _axes(
    axis: None | int | Sequence[int],
    ndim: int,
) -> tuple[int, ...]:
    """Normalize resampled axes to be non-negative and ascending."""
    return tuple(sorted(ax % ndim for ax in _util._normalize_axis(axis, ndim)))


def _shape_cells(
    shape_grid: tuple[int, ...],
    axis: tuple[int, ...],
    shape_weights: tuple[int, ...],
    ndim: int,
) -> tuple[int, ...]:
    """
    The shape of the cells of a grid broadcast against its weights: the
    grid's lengths along the resampled axes and the weights' along the
    orthogonal ones.

    Parameters
    ----------
    shape_grid
        The shape of the cells of the grid, as :func:`regridding.weights`
        returns it.
    axis
        The resampled axes, counted from the end.
    shape_weights
        The shape of the weights, one length for each orthogonal axis.
    ndim
        The number of axes of the result.
    """
    result = [0] * ndim
    for ax in axis:
        result[ax] = int(shape_grid[ax])
    orthogonal = _orthogonal(ndim, tuple(ax % ndim for ax in axis))
    for ax, n in zip(orthogonal, shape_weights):
        result[ax] = int(n)
    return tuple(result)


def _cells(
    shape: tuple[int, ...],
    orthogonal: tuple[int, ...],
    shape_weights: tuple[int, ...],
) -> tuple[int, ...]:
    """
    The shape of the cells of the grid of some elements of the weights:
    `shape` along the resampled axes, and the number of the elements along
    the orthogonal ones.

    Parameters
    ----------
    shape
        The shape of the input or the output of the operator.
    orthogonal
        The orthogonal axes of `shape`.
    shape_weights
        The number of the elements along each orthogonal axis.
    """
    result = list(shape)
    for ax, n in zip(orthogonal, shape_weights):
        result[ax] = n
    return tuple(result)


def _orthogonal(
    ndim: int,
    axis: tuple[int, ...],
) -> tuple[int, ...]:
    """The axes of an array with `ndim` axes which are not in `axis`."""
    return tuple(ax for ax in range(ndim) if ax not in axis)


def _strides(
    shape: tuple[int, ...],
    axis: tuple[int, ...],
) -> dict[int, int]:
    """
    The strides, in elements, of a C-ordered array of `shape` restricted to
    the axes `axis`, keyed by axis.
    """
    result = {}
    stride = 1
    for ax in reversed(axis):
        result[ax] = stride
        stride *= shape[ax]
    return dict(sorted(result.items()))


def _lookup(
    shape: tuple[int, ...],
    axis: tuple[int, ...],
    strides: dict[int, int],
) -> np.ndarray:
    """
    Where each flat cell index of a set of weights lands in the rows or
    columns of the matrix, given the `strides` of the resampled axes `axis`.

    The flat cell indices count the resampled axes in ascending order, as
    :func:`regridding.regrid_from_weights` does.
    """
    shape_cells = tuple(shape[ax] for ax in axis)
    result = np.zeros(shape_cells, dtype=np.int64)
    for j, ax in enumerate(axis):
        index = np.arange(shape[ax], dtype=np.int64) * strides[ax]
        result = result + index.reshape((-1,) + (1,) * (len(axis) - j - 1))
    return result.reshape(-1)


def _offset(
    index: tuple[int, ...],
    orthogonal: tuple[int, ...],
    shape: tuple[int, ...],
    strides: dict[int, int],
    shape_weights: tuple[int, ...],
) -> int:
    """
    Where the element of the weights at `index` starts in the rows or
    columns of the matrix.

    An orthogonal axis which the values have a length of one along is shared
    by every element along it, so it does not move them.
    """
    return sum(
        index[k] * strides[ax]
        for k, ax in enumerate(orthogonal)
        if shape_weights[k] > 1 and shape[ax] > 1
    )


def _index_dtype(num: int) -> type:
    """The narrowest integer type which can index `num` elements."""
    if num <= np.iinfo(np.int32).max:
        return np.int32
    return np.int64  # pragma: nocover


def _flat(
    a: np.ndarray,
    shape: tuple[int, ...],
    name: str,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """
    Flatten an array defined on the cells of a grid, which may have a length
    of one along axes it does not vary along.

    Parameters
    ----------
    a
        The array, with no more axes than `shape`.
    shape
        The shape of the cells of the grid.
    name
        Which grid it is defined on, should it not fit.

    Returns
    -------
    The flat array, and the stride of each axis of `shape` in it, in
    elements, which is zero along axes it does not vary along.
    """
    a = np.asarray(a, dtype=np.float64)
    a = a.reshape((1,) * (len(shape) - a.ndim) + a.shape)
    # compared axis by axis, since `numpy.broadcast_shapes()` raises its own
    # error for shapes which cannot broadcast at all
    if any(n not in (1, m) for n, m in zip(a.shape, shape)):
        raise ValueError(
            f"the {name} grid has cells of shape {a.shape}, which do not fit "
            f"the {shape} the weights were built for"
        )
    a = np.ascontiguousarray(a)
    strides = tuple(
        0 if n == 1 else s // a.itemsize for n, s in zip(a.shape, a.strides)
    )
    return a.reshape(-1), strides


_num_counts = 2**25
"""
The most counts the histograms of a parallel sort may hold between them.

Each chunk of a sort counts its own entries in every row of the result, so
the histograms grow with the number of chunks times the number of rows.
Past this, fewer chunks are used than there are threads.
"""


def _num_chunks(num_rows: int) -> int:
    """
    How many chunks to sort the entries of a matrix into `num_rows` rows
    with: one for each thread, unless the histograms would be too large.
    """
    return max(1, min(numba.get_num_threads(), _num_counts // max(num_rows, 1)))


@numba.njit(cache=True, parallel=True)
def _assemble_count(
    indices_input: TypedList,
    indices_output: TypedList,
    offsets_rows: np.ndarray,
    lookup_rows: np.ndarray,
    starts: np.ndarray,
    num_rows: int,
    num_chunks: int,
) -> np.ndarray:
    """
    Count the entries of the weights in each row of the matrix, skipping
    empty slots, separately for each of `num_chunks` equal runs of the
    entries, taken in the order of the elements of the weights.

    Parameters
    ----------
    indices_input
        The input index of each entry, for each element of the weights.
    indices_output
        The output index of each entry, for each element of the weights.
    offsets_rows
        Where the rows of each element start in the matrix.
    lookup_rows
        Where each output index lands in the rows, after the offset.
    starts
        Where each element starts among all the entries, with the total last.
    num_rows
        The number of rows of the matrix.
    num_chunks
        The number of runs to count separately.
    """
    total = starts[~0]
    counts = np.zeros((num_chunks, num_rows), dtype=np.int64)
    for c in numba.prange(num_chunks):
        start = c * total // num_chunks
        stop = (c + 1) * total // num_chunks
        b = np.searchsorted(starts, start, side="right") - 1
        g = start
        while g < stop:
            g_stop = min(starts[b + 1], stop)
            indices_input_b = indices_input[b]
            indices_output_b = indices_output[b]
            offset = offsets_rows[b]
            for w in range(g - starts[b], g_stop - starts[b]):
                o = indices_output_b[w]
                if indices_input_b[w] < 0 or o < 0:
                    continue
                counts[c, offset + lookup_rows[o]] += 1
            g = g_stop
            b += 1
    return counts


@numba.njit(cache=True, parallel=True)
def _assemble_scatter(
    indices_input: TypedList,
    indices_output: TypedList,
    values: TypedList,
    offsets_rows: np.ndarray,
    lookup_rows: np.ndarray,
    offsets_columns: np.ndarray,
    lookup_columns: np.ndarray,
    starts: np.ndarray,
    cursors: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
) -> None:
    """
    Place the entries of the weights in the rows of the matrix, using the
    cursors :func:`_cursors` made from the counts of :func:`_assemble_count`,
    so that each row holds its entries in the order of the elements of the
    weights, however many chunks there are.
    """
    num_chunks = cursors.shape[0]
    total = starts[~0]
    for c in numba.prange(num_chunks):
        start = c * total // num_chunks
        stop = (c + 1) * total // num_chunks
        b = np.searchsorted(starts, start, side="right") - 1
        g = start
        while g < stop:
            g_stop = min(starts[b + 1], stop)
            indices_input_b = indices_input[b]
            indices_output_b = indices_output[b]
            values_b = values[b]
            offset_rows = offsets_rows[b]
            offset_columns = offsets_columns[b]
            for w in range(g - starts[b], g_stop - starts[b]):
                i = indices_input_b[w]
                o = indices_output_b[w]
                if i < 0 or o < 0:
                    continue
                r = offset_rows + lookup_rows[o]
                p = cursors[c, r]
                cursors[c, r] = p + 1
                indices[p] = offset_columns + lookup_columns[i]
                data[p] = values_b[w]
            g = g_stop
            b += 1


@numba.njit(cache=True, parallel=True)
def _cursors(cursors: np.ndarray) -> np.ndarray:
    """
    Turn the counts of each chunk in each row into where each chunk starts
    writing that row, in place, and return where each row starts.

    The chunks of a row are laid out in order, so that the entries of a row
    keep the order they had before they were sorted.
    """
    num_chunks, num_rows = cursors.shape
    counts = np.zeros(num_rows + 1, dtype=np.int64)
    for r in numba.prange(num_rows):
        total = 0
        for c in range(num_chunks):
            n = cursors[c, r]
            cursors[c, r] = total
            total += n
        counts[r + 1] = total
    indptr = np.cumsum(counts)
    for r in numba.prange(num_rows):
        for c in range(num_chunks):
            cursors[c, r] += indptr[r]
    return indptr


@numba.njit(cache=True, parallel=True)
def _transpose_count(
    indptr: np.ndarray,
    indices: np.ndarray,
    num_columns: int,
    bounds: np.ndarray,
) -> np.ndarray:
    """
    Count the entries of a matrix in CSR form in each of its columns,
    separately for each chunk of rows between consecutive `bounds`.
    """
    num_chunks = bounds.shape[0] - 1
    counts = np.zeros((num_chunks, num_columns), dtype=np.int64)
    for c in numba.prange(num_chunks):
        for k in range(indptr[bounds[c]], indptr[bounds[c + 1]]):
            counts[c, indices[k]] += 1
    return counts


@numba.njit(cache=True, parallel=True)
def _transpose_scatter(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    bounds: np.ndarray,
    cursors: np.ndarray,
    indices_transposed: np.ndarray,
    data_transposed: np.ndarray,
) -> None:
    """
    Transpose a matrix in CSR form, using the cursors :func:`_cursors` made
    from the counts of :func:`_transpose_count`, so that each row of the
    transpose holds its entries in the order of the rows they came from.
    """
    num_chunks = bounds.shape[0] - 1
    for c in numba.prange(num_chunks):
        for r in range(bounds[c], bounds[c + 1]):
            for k in range(indptr[r], indptr[r + 1]):
                j = indices[k]
                p = cursors[c, j]
                cursors[c, j] = p + 1
                indices_transposed[p] = r
                data_transposed[p] = data[k]


_rows_per_block = 64
"""
How many consecutive rows of the matrix one thread computes at a time.

Enough that threads do not share the cache lines they write to, while the
blocks are still dealt out to the threads in turn, so that rows with many
entries are spread over all of them.
"""


@numba.njit(cache=True, parallel=True)
def _matmul(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    num_threads: int,
) -> None:
    """
    Multiply a matrix in CSR form by a dense matrix, writing the product to
    `y`.

    Each row is summed in double precision, in the order its entries are
    stored, by one thread, so the result does not depend on how many threads
    there are.  The sum is rounded once, to the type of `y`.  The number of
    threads is passed in rather than asked for here, which would keep
    :mod:`numba` from caching the compiled function.
    """
    num_rows, num_batch = y.shape
    num_blocks = (num_rows + _rows_per_block - 1) // _rows_per_block
    num_chunks = min(num_threads, num_blocks)
    for c in numba.prange(num_chunks):
        for b in range(c, num_blocks, num_chunks):
            stop = min((b + 1) * _rows_per_block, num_rows)
            for r in range(b * _rows_per_block, stop):
                for t in range(num_batch):
                    total = 0.0
                    for k in range(indptr[r], indptr[r + 1]):
                        total += np.float64(data[k]) * np.float64(x[indices[k], t])
                    y[r, t] = total


def _scale_unit(unit: Any) -> float:
    """
    What the conservative transpose scales the weights by for their `unit`:
    the number a dimensionless one, like a percentage, stands for, and one
    for any other, which is dropped, as
    :func:`regridding.transpose_weights_conservative` does.
    """
    if unit is None:
        return 1.0
    return float(_util._dimensionless(1.0 << unit, strict=False))


@numba.njit(cache=True)
def _scaled(
    value: float,
    scale: float,
    factor: float,
    volume: float,
) -> float:
    """
    The value of an entry of the conservative transpose, from its value in
    the operator: multiplied by `scale` and by the factor of its input cell,
    and divided by the volume of its output cell.

    :meth:`Regridder.transpose_conservative` and
    :class:`~regridding.RegridderBuilder` both scale their entries here, so
    that they do it in the same order and give exactly the same numbers.
    """
    return value * scale * factor / volume


@numba.njit(cache=True, parallel=True)
def _scale(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    scale: float,
    table_rows: np.ndarray,
    table_columns: np.ndarray,
    factor: np.ndarray,
    volume: np.ndarray,
    result: np.ndarray,
) -> None:
    """
    Scale each entry of a transposed matrix with :func:`_scaled`, by `scale`,
    the factor of its input cell and the volume of its output cell.

    Each row of a table describes one axis of the rows or the columns: its
    stride and length there, and its stride in `factor` and in `volume`.
    """
    num_rows = indptr.shape[0] - 1
    for r in numba.prange(num_rows):
        offset_factor = 0
        offset_volume = 0
        for a in range(table_rows.shape[0]):
            i = (r // table_rows[a, 0]) % table_rows[a, 1]
            offset_factor += i * table_rows[a, 2]
            offset_volume += i * table_rows[a, 3]
        for k in range(indptr[r], indptr[r + 1]):
            c = indices[k]
            f = offset_factor
            v = offset_volume
            for a in range(table_columns.shape[0]):
                i = (c // table_columns[a, 0]) % table_columns[a, 1]
                f += i * table_columns[a, 2]
                v += i * table_columns[a, 3]
            result[k] = _scaled(data[k], scale, factor[f], volume[v])
