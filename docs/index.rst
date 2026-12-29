regridding
==========

The :mod:`regridding` package provides Numba-accelerated resampling of
logically-rectangular curvilinear grids.

Resampling a rectilinear grid onto another rectilinear grid is covered well by
:func:`numpy.interp` and :mod:`scipy.interpolate`.
This package addresses two cases those tools do not:

*   the grids can be **curvilinear**, meaning that every vertex carries its own
    coordinates and the cells are arbitrary quadrilaterals, not the outer
    product of two 1D axes;
*   the resampling can be **conservative**, meaning that the sum of the
    resampled array matches the sum of the original array (up to the portion of
    the input grid not covered by the output grid).
    This is essential when the array stores an extensive quantity, such as a
    number of photons, rather than an intensity.

Since these operations are expensive, the inner loops are compiled with
:mod:`numba`, and the sparse matrix relating the two grids can be saved using
:func:`regridding.weights` and reused for every array defined on that grid.

Installation
------------

:mod:`regridding` is published on the
`Python Package Index <https://pypi.org/project/regridding/>`_
and can be installed using pip::

    pip install regridding

Features
--------

*   :func:`regridding.regrid`, which resamples an array onto a new grid using
    either of two methods:

    *   ``"multilinear"``, linear interpolation on logically-rectangular grids
        of any number of dimensions, rectilinear or curvilinear, at points
        which may be arranged along any number of axes;
    *   ``"conservative"``, first-order conservative resampling of 1D grids and
        of 2D logically-rectangular curvilinear grids, by one of two
        algorithms described below.

*   :func:`regridding.weights` and :func:`regridding.regrid_from_weights`,
    which split the operation into an expensive build and a cheap application,
    so that many arrays defined on the same grid share one build.
    A build is reproducible, so it can be saved to disk and reused across
    sessions.
*   :func:`regridding.transpose_weights` and
    :func:`regridding.transpose_weights_conservative`,
    which reverse a saved resampling, as needed by iterative inversions.
*   :func:`regridding.convolve_weights`, which folds a convolution of the
    output, such as a point-spread function, into a saved resampling, so that
    it is applied and transposed along with it.
*   Averaging the weights over the motion of a grid which moves, with the
    ``axis_average`` argument of :func:`regridding.weights`, such as the cells
    of a scene which a spectrograph disperses across its detector over the
    width of a wavelength bin.
*   Building the weights on a CUDA device and applying them there, with the
    ``device`` argument of :func:`regridding.weights`.
    The result is left in device memory, so a scene which is already on the
    card is never brought back, and :func:`regridding.convolve_weights`
    convolves weights which are there without bringing them back either.
*   :func:`regridding.fill`, which fills the missing values of an array by
    interpolating from the valid points.
*   :func:`regridding.find_indices`, which locates the input cell containing
    each output vertex.

Key concepts
------------

**A grid is a tuple of coordinate arrays.**
``coordinates_input`` and ``coordinates_output`` each contain one array per
resampled dimension, and these arrays are broadcast against each other,
as returned by :func:`numpy.meshgrid` with ``indexing="ij"``.
A 1D grid is therefore ``(x,)`` and a 2D grid is ``(x, y)``.

**The coordinates describe vertices, and the values describe cells.**
The ``conservative`` method interprets ``coordinates_input`` as the edges of
each cell, so ``values_input`` has one fewer element along each resampled axis.
The ``multilinear`` method interprets the coordinates as the sample points
themselves, so the shapes match.

.. list-table:: Length of ``values_input`` along an axis resampled from ``n`` coordinates.
    :header-rows: 1
    :widths: 20 40 20

    * - ``method``
      - meaning of ``coordinates_input``
      - length of ``values_input``
    * - ``"multilinear"``
      - the sample points
      - ``n``
    * - ``"conservative"``
      - the edges of each cell
      - ``n - 1``

**Only the selected axes are resampled.**
The ``axis_input`` and ``axis_output`` arguments select which axes participate
in the operation, and default to all of them.
The remaining axes are orthogonal to the operation, and the resampling is
repeated independently for every position along them.
This is how a stack of images, or a spectrum for each pixel, is resampled in
one call.
The ``multilinear`` method interpolates at points rather than resampling cells,
so an explicit ``axis_output`` may select any number of axes, such as a single
axis of scattered points to interpolate a 2D grid at.

**The conservative method has two algorithms, and picks between them.**
Both compute the same weights: the fraction of each input cell shared with
each output cell.

For a general output grid it sweeps the grid lines of both grids and
accumulates the boundary integrals, following :footcite:t:`Ramshaw1985`.
This works for any output grid, but it walks each line in order and its cost
follows the size of the output grid whether or not the input reaches it.

Where every output grid is a uniform, axis-aligned lattice, it instead clips
each input cell against the output cells its bounding box touches, taking the
signed area of what is left, after :footcite:t:`Sutherland1974`.
Each cell is then independent of every other, so the work follows the input
grid rather than the output one, and nothing has to be walked in order.
For a 1000 by 1000 grid onto a 1000 by 2000 lattice this is about fifteen
times faster, and it is the algorithm which the ``device`` argument of
:func:`regridding.weights` runs on a GPU.

Which one runs is decided from the output grid, and nothing has to be passed
to choose.

**A grid can move.**
With ``axis_average``, the input grid has the edges of some intervals along
that axis, such as wavelength bins, and the weights of each interval are
averaged over the motion of the cells from one of its edges to the other.
Each cell then sweeps out a solid, and its weights are the fractions of the
volume of that solid over each of the output cells, which are found from the
surface of the solid alone.
This is a kind of clipping, so it needs the output grid to be a uniform,
axis-aligned lattice too, and runs on a GPU as well.

**Degenerate grids are perturbed, where that is what it takes.**
Where a vertex of the output grid lands exactly on an edge of the input grid,
the overlap between the two cells is ambiguous.
For a general output grid the ``conservative`` method sweeps the grid lines of
both grids, which cannot resolve that, so it jitters the output grid by
``1e-9`` of its width first.
The jitter can be controlled using the ``perturb`` argument of
:func:`regridding.regrid` and :func:`regridding.weights`.

Where the output grid is a uniform, axis-aligned lattice, the method clips
each input cell against the output cells it reaches instead.
Clipping resolves coincident vertices and collinear edges exactly, so nothing
is jittered and the ``perturb`` and ``seed`` arguments make no difference to
the result.

**The result is reproducible.**
The jitter is drawn from a :class:`numpy.random.Generator` with a fixed seed,
so repeated calls on the same grids return identical weights, and a saved build
can be compared or cached.
The ``seed`` argument accepts an integer or a generator of your own, and
``seed=None`` restores an independent perturbation on every call.

Examples
========
Regrid a 1D array using multilinear interpolation.

.. jupyter-execute::

    import numpy as np
    import matplotlib.pyplot as plt
    import regridding

    # Define the input grid
    x_input = np.linspace(-1, 1, num=11)

    # Define the input array
    values_input = np.square(x_input)

    # Define the output grid
    x_output = np.linspace(-1, 1, num=51)

    # Regrid the input array onto the output grid
    values_output = regridding.regrid(
        coordinates_input=(x_input,),
        coordinates_output=(x_output,),
        values_input=values_input,
        method="multilinear",
    )

    # Plot the results
    plt.figure(figsize=(6, 3));
    plt.scatter(x_input, values_input, s=100, label="input", zorder=1);
    plt.scatter(x_output, values_output, label="interpolated", zorder=0);
    plt.legend();

|

Regrid a 1D array using conservative resampling.

.. jupyter-execute::

    # Define the edges of the input grid
    x_input = np.linspace(-1, 1, num=21)

    # Define the edges of the output grid
    # with a small offset to prevent degenerate cells
    x_output = np.linspace(-1, 1, num=11)[::-1] + 1e-6

    # Compute the centers of the input grid
    x = (x_input[1:] + x_input[:-1]) / 2

    # Define an array of values for each cell
    # of the input grid
    values = np.exp(-(x / 0.25) ** 2 /2)

    # Regrid the array of values onto the output grid
    values_new = regridding.regrid(
        coordinates_input=x_input,
        coordinates_output=x_output,
        values_input=values,
        method="conservative",
    )

    # Plot the result
    fig, ax = plt.subplots()
    ax.stairs(values, x_input, label="input")
    ax.stairs(values_new, x_output, label="output")
    ax.legend();

|

Regrid a 2D array using conservative resampling.

.. jupyter-execute::

    # Define the number of edges in the input grid
    num_x = 66
    num_y = 66

    # Define a dummy linear grid
    x = np.linspace(-5, 5, num=num_x)
    y = np.linspace(-5, 5, num=num_y)
    x, y = np.meshgrid(x, y, indexing="ij")

    # Define the curvilinear input grid using the dummy grid
    angle = 0.4
    x_input = x * np.cos(angle) - y * np.sin(angle) + 0.05 * x * x
    y_input = x * np.sin(angle) + y * np.cos(angle) + 0.05 * y * y

    # Define the test pattern
    pitch = 16
    a_input = 0 * x[:~0,:~0]
    a_input[::pitch, :] = 1
    a_input[:, ::pitch] = 1
    a_input[pitch//2::pitch, pitch//2::pitch] = 1

    # Define a rectilinear output grid using the limits of the input grid
    x_output = np.linspace(x_input.min(), x_input.max(), num_x // 2)
    y_output = np.linspace(y_input.min(), y_input.max(), num_y // 2)
    x_output, y_output = np.meshgrid(x_output, y_output, indexing="ij")

    # Regrid the test pattern onto the new grid
    a_output = regridding.regrid(
        coordinates_input=(x_input, y_input),
        coordinates_output=(x_output, y_output),
        values_input=a_input,
        method="conservative",
    )

    fig, axs = plt.subplots(
        ncols=2,
        sharex=True,
        sharey=True,
        figsize=(8, 4),
        constrained_layout=True,
    );
    axs[0].pcolormesh(x_input, y_input, a_input);
    axs[0].set_title("input array");
    axs[1].pcolormesh(x_output, y_output, a_output);
    axs[1].set_title("regridded array");

|
|

Save the weights relating two grids, and reuse them to regrid several arrays.

.. jupyter-execute::

    # Define the input grid
    x_input = np.linspace(-4, 4, num=51)
    y_input = np.linspace(-4, 4, num=51)
    x_input, y_input = np.meshgrid(x_input, y_input, indexing="ij")

    # Define a rotated output grid
    angle = 0.2
    x_output = x_input * np.cos(angle) - y_input * np.sin(angle)
    y_output = x_input * np.sin(angle) + y_input * np.cos(angle)

    # Compute the centers of the input grid
    x = (x_input[1:, 1:] + x_input[:~0, :~0]) / 2
    y = (y_input[1:, 1:] + y_input[:~0, :~0]) / 2

    # Define two arrays of values defined on the same grid
    envelope = np.exp(-(np.square(x) + np.square(y)) / 8)
    values_1 = envelope * np.cos(2 * x)
    values_2 = envelope * np.sin(2 * y)

    # Save the weights relating the input and output grids
    weights = regridding.weights(
        coordinates_input=(x_input, y_input),
        coordinates_output=(x_output, y_output),
        method="conservative",
    )

    # Regrid both arrays of values using the saved weights
    values_1_output = regridding.regrid_from_weights(*weights, values_input=values_1)
    values_2_output = regridding.regrid_from_weights(*weights, values_input=values_2)

    # Plot the results
    fig, axs = plt.subplots(
        nrows=2,
        ncols=2,
        sharex=True,
        sharey=True,
        figsize=(8, 8),
        constrained_layout=True,
    );
    axs[0, 0].pcolormesh(x_input, y_input, values_1);
    axs[0, 0].set_title("values_1");
    axs[0, 1].pcolormesh(x_input, y_input, values_2);
    axs[0, 1].set_title("values_2");
    axs[1, 0].pcolormesh(x_output, y_output, values_1_output);
    axs[1, 0].set_title("values_1 regridded");
    axs[1, 1].pcolormesh(x_output, y_output, values_2_output);
    axs[1, 1].set_title("values_2 regridded");

|

Fill the missing values of an array by interpolating from the valid points.

.. jupyter-execute::

    # Define an array with a few missing values
    a = np.sin(np.linspace(-2, 2, num=51)[:, np.newaxis])
    a = a * np.cos(np.linspace(-2, 2, num=51)[np.newaxis, :])
    a[10:20, 10:20] = np.nan
    a[35:45, 25:35] = np.nan

    # Fill the missing values
    a_filled = regridding.fill(a, method="gauss_seidel", num_iterations=50)

    # Plot the result
    fig, axs = plt.subplots(
        ncols=2,
        sharex=True,
        sharey=True,
        figsize=(8, 4),
        constrained_layout=True,
    );
    axs[0].pcolormesh(a, vmin=-1, vmax=1);
    axs[0].set_title("original array");
    axs[1].pcolormesh(a_filled, vmin=-1, vmax=1);
    axs[1].set_title("filled array");

|

Citation
========

If you use :mod:`regridding` in your research, please cite it.
The citation metadata is kept in
`CITATION.cff <https://github.com/sun-data/regridding/blob/main/CITATION.cff>`_,
which the "Cite this repository" button on the
`GitHub page <https://github.com/sun-data/regridding>`_
can export as BibTeX or APA.

Every release of :mod:`regridding` is archived on Zenodo with its own DOI.
The concept DOI,
`10.5281/zenodo.23069898 <https://doi.org/10.5281/zenodo.23069898>`_,
always resolves to the latest version,
and the Zenodo page lists the DOI of every version.
Please include the version of :mod:`regridding` that you used,
which is given by ``importlib.metadata.version("regridding")``.
The BibTeX entry below uses the concept DOI.
To cite a specific version instead,
replace ``doi`` with the DOI of that version.

.. code-block:: bibtex

    @software{regridding,
      author = {Smart, Roy T. and Parker, Jacob D.},
      title = {regridding},
      version = {X.Y.Z},
      doi = {10.5281/zenodo.23069898},
      url = {https://github.com/sun-data/regridding},
    }

API Reference
=============

.. autosummary::
    :toctree: _autosummary
    :template: module_custom.rst
    :recursive:

    regridding


Bibliography
============

.. footbibliography::


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
