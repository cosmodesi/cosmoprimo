import os
import functools
import logging

logging.getLogger('jax._src.lib.xla_bridge').addFilter(
    logging.Filter('No GPU/TPU found, falling back to CPU.')
)


import numpy as np

try:
    # raise ImportError
    import jax
    from jax import numpy, scipy
    if 'JAX_ENABLE_X64' not in os.environ:  # else, the choice of the user
        jax.config.update('jax_enable_x64', True)
except ImportError:
    jax = None
    import numpy
    import scipy


def jit(*args, **kwargs):
    """Return :mod:`jax` just-in-time compiler."""

    def get_wrapper(func):
        if jax is None:
            return func
        return jax.jit(func, **kwargs)

    if kwargs or not args:
        return get_wrapper

    if len(args) != 1:
        raise ValueError('unexpected args: {}'.format(args))

    return get_wrapper(args[0])


def use_jax(*arrays, tracer_only=False):
    """Whether any of ``arrays`` is a JAX array or, with ``tracer_only``, is being traced."""
    if jax is None:
        return False
    # Traced values are instances of jax.Array too. No array is created here, as this would start the GPU backend at import, with all visible devices.
    return any(isinstance(array, jax.core.Tracer if tracer_only else jax.Array) for array in arrays)


def numpy_jax(*args, return_use_jax=False):
    """Return numpy or jax.numpy depending on whether array is jax's object."""
    uj = use_jax(*args)
    toret = numpy if uj else np
    if return_use_jax:
        return toret, uj
    return toret


def exception_numpy(fun, *args, level='error'):
    return fun(*args)


# Lowest level of the checks `exception_jax` compiles into traced code as a `jax.debug.callback`.
# The callback runs on the host at every execution, once per point of a vmapped batch: a
# device -> host round trip inside an otherwise jitted likelihood.
_EXCEPTION_LEVELS = {'warning': 0, 'error': 1}


def _get_exception_level(level):
    if level in (None, 'none'):
        return None
    if level not in _EXCEPTION_LEVELS:
        raise ValueError('exception callback level must be one of {}, got {!r}'.format(list(_EXCEPTION_LEVELS) + [None], level))
    return level


_exception_level = _get_exception_level(os.environ.get('COSMOPRIMO_EXCEPTION_CALLBACKS', 'warning'))


def set_exception_callbacks(level='warning'):
    """
    Set which run-time checks are compiled into traced code.

    Checks below *level* are dropped from traced (jitted, vmapped) code, e.g. the engine warnings
    of :class:`~cosmoprimo.eisenstein_hu.EisensteinHuEngine` at ``level='error'``; checks on
    concrete values always run, directly.
    Takes effect at trace time: a function already jitted keeps what it was traced with.
    The default can be set with the environment variable ``COSMOPRIMO_EXCEPTION_CALLBACKS``
    (``warning``, ``error`` or ``none``).

    Parameters
    ----------
    level : str, None, default='warning'
        'warning' for warnings and errors, 'error' for errors only (e.g. interpolation ``bounds_error``),
        ``None`` (or 'none') for no checks in traced code.
    """
    global _exception_level
    _exception_level = _get_exception_level(level)


def exception_jax(fun, *args, level='error'):
    if _exception_level is None or _EXCEPTION_LEVELS[level] < _EXCEPTION_LEVELS[_exception_level]:
        if args and not use_jax(*args, tracer_only=True):
            return fun(*args)
        return None

    def host_fun(*args):
        # The callback receives jax arrays: any jax op on them (e.g. ``Omega_k != 0.``) would dispatch a computation from
        # inside the running one, which on CPU waits for the XLA execution slot that computation holds (deadlock).
        # Hand the check plain numpy values instead.
        return fun(*[np.asarray(arg) for arg in args])

    return jax.debug.callback(host_fun, *args)


if jax:
    exception = exception_jax
    from jax import vmap
    from jax.tree_util import register_pytree_node_class
    from jax.tree_util import Partial
else:
    exception = exception_numpy
    vmap = numpy.vectorize
    def register_pytree_node_class(cls):
        return cls
    from functools import partial as Partial


# _SPLINE_ORDERS gives the spline method each order means, and _SPLINE_METHODS the order of each method, whose name a caller may pass
# instead of an order. Both cubics are order 3: 'cubic2' is the C2 spline and 'cubic' the C1 one.
_SPLINE_METHODS = {'linear': 1, 'cubic': 3, 'cubic2': 3}
_SPLINE_ORDERS = {1: 'linear', 3: 'cubic2'}


def _supported_order(k, size):
    """
    Return the order of the spline *k* that *size* nodes can carry, 1 (linear) through fewer than ``order + 1`` nodes.

    Parameters
    ----------
    k : int, str
        Spline order, or one of :data:`_SPLINE_METHODS`.
    size : int, None
        Number of nodes. ``None`` keeps the order of *k*.

    Returns
    -------
    order : int
    """
    if isinstance(k, str) and k not in _SPLINE_METHODS:
        raise ValueError(f'unknown spline {k!r}; available {sorted(_SPLINE_METHODS)} or an order in {sorted(_SPLINE_ORDERS)}')
    order = _SPLINE_METHODS[k] if isinstance(k, str) else int(k)
    # A cubic system through fewer than four nodes is smaller than its stencil, and the GPU tridiagonal solver fails on it (measured on an
    # A100 with 2 nodes, jaxlib/gpu/sparse_kernels.cc). Two nodes do occur, e.g. the two effective redshifts of a tracer split in two caps.
    return 1 if size is not None and size < order + 1 else order


def _spline_method(k, size=None):
    """
    Return the spline method of *k*, ``'linear'`` if *size* nodes cannot carry it.

    Parameters
    ----------
    k : int, str
        Spline order (3 means ``'cubic2'``), or one of :data:`_SPLINE_METHODS`.
    size : int, default=None
        Number of nodes.

    Returns
    -------
    method : str
        ``'linear'``, ``'cubic'`` (C1, the derivative at a knot from the slopes around it) or ``'cubic2'`` (C2, not-a-knot).
    """
    # Neither cubic is more accurate everywhere. On a spectrum over (516 k, 8 z) read back against CLASS over 0.002 < k < 0.5 h/Mpc and
    # 0.2 < z < 2.6, 'cubic' errs by 7.7e-4 at worst against 1.4e-3 for 'cubic2', its local estimates doing better along the short axis.
    # On the background's grids (DefaultBackground with m_ncdm = 0.4), 'cubic' reproduces the numpy comoving distance to 1.4e-4 against
    # 1e-6 for 'cubic2'. So order 3 means 'cubic2', and a caller whose grid is fine in every direction asks for 'cubic' by name.
    method = k if isinstance(k, str) else _SPLINE_ORDERS[int(k)]
    if _SPLINE_METHODS[method] > _supported_order(k, size):
        method = 'linear'
    return method


# The most knots along an axis for which a 'cubic2' spline over fixed knots takes its derivatives at the knots from one product with a
# matrix, by platform and spline dimension (2048 on other platforms). Above, it solves the tridiagonal system. On a GPU the solve launches
# a kernel per system, per point under vmap. The value and gradient of a DESI BAO + supernova posterior on the Eisenstein-Hu engine took
# 68 us per point at a batch of 1024 with the solve, and 4 us with the product (A100). On a CPU the product costs knots**2 per column
# against knots for the solve. In 1D they are at parity for one point up to 119 knots, and the product is slower from 256 knots (89 us
# against 46 for 8 columns). In 2D, which solves along both axes, the product is faster at every size measured, up to (516, 60) knots.
_CUBIC2_PRODUCT_MAX_KNOTS = {('cpu', 1): 128, ('cpu', 2): 600}


def _fixed_knots(x, assume_sorted=False, interp='lin'):
    """
    Return the knots *x* as a sorted numpy array, in the coordinate the spline interpolates in, or ``None`` if *x* is traced.

    Parameters
    ----------
    x : array
        Knots.
    assume_sorted : bool, default=False
        Whether *x* is sorted already.
    interp : str, default='lin'
        ``'log'`` to return the log10 of the knots.

    Returns
    -------
    knots : array, None
    """
    if use_jax(x, tracer_only=True):
        return None
    knots = np.asarray(x, dtype='f8')
    if not assume_sorted:
        knots = np.sort(knots)
    return np.log10(knots) if interp == 'log' else knots


def _cubic2_system(x, fun):
    """
    Return the tridiagonal system whose solution is the derivatives at the knots of the ``'cubic2'`` spline (C2, not-a-knot at both ends).

    Parameters
    ----------
    x : array of shape (n,)
        Knots.
    fun : array of shape (n, m)
        Values at the knots, in columns.

    Returns
    -------
    lower, diagonal, upper : arrays of shape (n,)
        Diagonals of the system. ``lower[i]`` is the coefficient of row ``i`` on the unknown ``i - 1`` (``lower[0] = 0``), ``upper[i]``
        that on the unknown ``i + 1`` (``upper[-1] = 0``).
    right_hand_side : array of shape (n, m)
    """
    jnp = numpy_jax(x, fun)
    width = jnp.diff(x)
    # The slope of an interval of zero width (repeated knots) is zero.
    slope = jnp.diff(fun, axis=0) * jnp.where(width == 0, 0., 1. / jnp.where(width == 0, 1., width))[:, None]
    # The not-a-knot conditions span the first two and the last two intervals.
    width_start, width_end = x[2:3] - x[:1], x[-1:] - x[-3:-2]
    zero = jnp.zeros(1)
    lower = jnp.concatenate([zero, width[1:], width_end])
    diagonal = jnp.concatenate([width[1:2], 2. * (width[:-1] + width[1:]), width[-2:-1]])
    upper = jnp.concatenate([width_start, width[:-1], zero])
    width_column, start_column, end_column = width[:, None], width_start[:, None], width_end[:, None]
    right_hand_side = jnp.concatenate([
        ((width_column[:1] + 2. * start_column) * width_column[1:2] * slope[:1] + width_column[:1]**2 * slope[1:2]) / start_column,
        3. * (width_column[1:] * slope[:-1] + width_column[:-1] * slope[1:]),
        (width_column[-1:]**2 * slope[-2:-1] + (2. * end_column + width_column[-1:]) * width_column[-2:-1] * slope[-1:]) / end_column], axis=0)
    # A knot between intervals of zero width gets a zero derivative, which keeps the system regular.
    repeated = diagonal == 0
    return (jnp.where(repeated, 0., lower), jnp.where(repeated, 1., diagonal), jnp.where(repeated, 0., upper),
            jnp.where(repeated[:, None], 0., right_hand_side))


def _solve_tridiagonal(lower, diagonal, upper, right_hand_side):
    """
    Solve a tridiagonal system by parallel cyclic reduction, without pivoting, which the splines do not need.

    Parameters
    ----------
    lower, diagonal, upper : arrays of shape (n,)
        Diagonals of the system, see :func:`_cubic2_system`.
    right_hand_side : array of shape (n, m)

    Returns
    -------
    solution : array of shape (n, m)
    """
    # Each step expresses the unknowns in terms of others twice further away. On a GPU, it is one array operation per step for all points of a batch, while
    # jax.lax.linalg.tridiagonal_solve launches several kernels per system: about 100 ms of the 770 ms of the value and gradient of 64 DESI + CMB posteriors (A100).
    from jax import numpy as jnp
    rows = jnp.stack([lower, diagonal, upper], axis=1)
    rows = jnp.concatenate([rows, right_hand_side], axis=1) / diagonal[:, None]  # the diagonal is 1 from now on
    distance, size = 1, len(diagonal)
    outside = jnp.zeros((size, rows.shape[1])).at[:, 1].set(1.)  # equations of unknowns that are 0
    while distance < size:
        below = jnp.concatenate([outside[:distance], rows[:-distance]])
        above = jnp.concatenate([rows[distance:], outside[:distance]])
        lower, upper = rows[:, :1], rows[:, 2:3]
        diagonal = 1. - lower * below[:, 2:3] - upper * above[:, :1]
        rows = jnp.concatenate([-lower * below[:, :1], diagonal, -upper * above[:, 2:3], rows[:, 3:] - lower * below[:, 3:] - upper * above[:, 3:]], axis=1) / diagonal
        distance *= 2
    return rows[:, 3:]


@functools.lru_cache(maxsize=32)  # up to 32 MB each on a GPU
def _cubic2_operator(knots_bytes):
    """
    Return the matrix whose product with the values at fixed knots gives the derivatives there of the ``'cubic2'`` spline.

    Parameters
    ----------
    knots_bytes : bytes
        Knots, float64, as bytes (the key of the cache).

    Returns
    -------
    operator : array of shape (n, n), None
        ``None`` if the system is singular or the matrix is not finite.
    """
    from scipy.linalg import solve_banded
    knots = np.frombuffer(knots_bytes, dtype='f8')
    # The derivatives are linear in the values, so the matrix holds the derivatives of the columns of the identity.
    lower, diagonal, upper, right_hand_side = _cubic2_system(knots, np.eye(knots.size))
    # solve_banded takes the upper diagonal in row 0, shifted right by one, the diagonal in row 1, and the lower diagonal in row 2, shifted left.
    banded = np.array([np.concatenate([[0.], upper[:-1]]), diagonal, np.concatenate([lower[1:], [0.]])])
    try:
        operator = solve_banded((1, 1), banded, right_hand_side, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    return operator if np.isfinite(operator).all() else None


def _spline_derivatives(x, fun, method, axis=0, knots=None, ndim=1):
    """
    Return the derivatives at the knots of the spline through *fun* along *axis*.

    Parameters
    ----------
    x : array of shape (n,)
        Knots.
    fun : array
        Values at the knots, of size n along *axis*.
    method : str
        ``'cubic'`` (C1) or ``'cubic2'`` (C2, not-a-knot).
    axis : int, default=0
        Axis of *fun* along the knots.
    knots : array, default=None
        The knots as a numpy array if they are fixed (see :func:`_fixed_knots`), ``None`` if they are traced.
    ndim : int, default=1
        Dimension of the spline, 1 or 2.

    Returns
    -------
    derivatives : array, of the shape of *fun*
    """
    fun = numpy.moveaxis(fun, axis, 0)
    shape = fun.shape
    fun = fun.reshape(shape[0], -1)
    if method == 'cubic':
        # The derivative at a knot is the mean of the slopes of the two intervals around it, and the end slope at either end.
        width = numpy.diff(x)
        slope = numpy.diff(fun, axis=0) * numpy.where(width == 0, 0., 1. / numpy.where(width == 0, 1., width))[:, None]
        derivatives = numpy.concatenate([slope[:1], 0.5 * (slope[:-1] + slope[1:]), slope[-1:]], axis=0)
    else:
        # Fixed knots up to _CUBIC2_PRODUCT_MAX_KNOTS take one product with a matrix, the others a tridiagonal solve.
        max_knots = _CUBIC2_PRODUCT_MAX_KNOTS.get((jax.default_backend(), ndim), 2048)
        operator = _cubic2_operator(knots.tobytes()) if knots is not None and knots.size <= max_knots else None
        if operator is None:
            solve = jax.lax.linalg.tridiagonal_solve if jax.default_backend() == 'cpu' else _solve_tridiagonal
            derivatives = solve(*_cubic2_system(x, fun))
        else:
            derivatives = numpy.dot(operator, fun)
    return numpy.moveaxis(derivatives.reshape(shape), 0, axis)


def _mask_bounds(arrays, limits, bounds_error=False):
    """
    Return the masks of the points of each array within its limits.

    Parameters
    ----------
    arrays : list of arrays
        Points, one array per axis.
    limits : list of tuples
        Lower and upper limits, one tuple per axis.
    bounds_error : bool, default=False
        Whether to raise a :class:`ValueError` if a point is outside the limits.

    Returns
    -------
    masks : list of boolean arrays
    """
    exception = exception_jax if use_jax(*arrays) else exception_numpy
    masks = [(array >= lower) & (array <= upper) for array, (lower, upper) in zip(arrays, limits)]
    if bounds_error:
        # The masks and the arrays are arguments of the check rather than closed over, so that the check receives numpy values in the callback.
        def raise_error(*values):
            for mask, array, (lower, upper) in zip(values[:len(masks)], values[len(masks):], limits):
                if not mask.all():
                    raise ValueError(f'input outside of extrapolation range (min: {array.min()} vs. {lower}; max: {array.max()} vs. {upper})')
        exception(raise_error, *masks, *arrays)
    return masks


def _hermite(position, value0, value1, slope0, slope1):
    """
    Return the cubic through *value0* and *value1* at the ends of an interval, with the derivatives *slope0* and *slope1* there.

    Parameters
    ----------
    position : array
        Position in the interval, 0 and 1 at its ends.
    value0, value1 : array
        Values at the ends.
    slope0, slope1 : array
        Derivatives at the ends, times the width of the interval.

    Returns
    -------
    value : array
    """
    return value0 + position * (slope0 + position * (3. * (value1 - value0) - 2. * slope0 - slope1 + position * (2. * (value0 - value1) + slope0 + slope1)))


def _evaluate_spline(query, x, fun, derivatives=None, dx=0):
    """
    Return the spline through *fun* at *query*, or its derivative of order *dx*, the end pieces continued beyond the knots.

    Parameters
    ----------
    query : array of shape (nq,)
        Points.
    x : array of shape (n,)
        Knots, sorted.
    fun : array of shape (n, m)
        Values at the knots, in columns.
    derivatives : array of shape (n, m), default=None
        Derivatives at the knots of a cubic spline (see :func:`_spline_derivatives`), ``None`` for a linear spline.
    dx : int, default=0
        Order of the derivative.

    Returns
    -------
    value : array of shape (nq, m)
    """
    # The interval of a point is the last one starting at or before it, the first or the last one beyond the knots.
    index = numpy.clip(numpy.searchsorted(x, query, side='right'), 1, x.size - 1)
    start = x[index - 1]
    width = x[index] - start
    inverse_width = numpy.where(width == 0, 0., 1. / numpy.where(width == 0, 1., width))[:, None]
    position = (query - start)[:, None] * inverse_width
    value0, value1 = fun[index - 1], fun[index]
    if derivatives is None:
        if dx == 0:
            # The linear spline takes the value at the right end of an interval of zero width.
            return numpy.where((width == 0)[:, None], value1, value0 + position * (value1 - value0))
        return (value1 - value0) * inverse_width if dx == 1 else numpy.zeros_like(value0)
    width = width[:, None]
    slope0, slope1 = derivatives[index - 1] * width, derivatives[index] * width
    if dx == 0:
        return _hermite(position, value0, value1, slope0, slope1)
    # The cubic is value0 + slope0 t + coefficient2 t^2 + coefficient3 t^3 in the position t, whose derivative with respect to x is the
    # inverse width.
    coefficient2, coefficient3 = 3. * (value1 - value0) - 2. * slope0 - slope1, 2. * (value0 - value1) + slope0 + slope1
    if dx == 1:
        derivative = slope0 + position * (2. * coefficient2 + 3. * coefficient3 * position)
    elif dx == 2:
        derivative = 2. * coefficient2 + 6. * coefficient3 * position
    else:
        derivative = 6. * coefficient3 if dx == 3 else numpy.zeros_like(coefficient3)
    return derivative * inverse_width**dx


def interp1d(query, x, fun, method='cubic2'):
    """
    Interpolate *fun* along its first axis, the end pieces continued beyond the knots.

    Parameters
    ----------
    query : array
        Points, of any shape.
    x : array of shape (n,)
        Knots, sorted. Knots given as a numpy array are fixed, which makes a ``'cubic2'`` spline faster.
    fun : array of shape (n, ...)
        Values at the knots.
    method : str, default='cubic2'
        ``'linear'``, ``'cubic'`` (C1) or ``'cubic2'`` (C2, not-a-knot), lowered to ``'linear'`` through fewer than 4 knots.

    Returns
    -------
    value : array of shape ``query.shape + fun.shape[1:]``
    """
    knots = _fixed_knots(x, assume_sorted=True)
    query, x, fun = (numpy.asarray(array, dtype='f8') for array in (query, x, fun))
    values = fun.reshape(fun.shape[0], -1)
    method = _spline_method(method, x.size)
    derivatives = None if method == 'linear' else _spline_derivatives(x, values, method, knots=knots)
    return _evaluate_spline(query.ravel(), x, values, derivatives).reshape(query.shape + fun.shape[1:])


@register_pytree_node_class
class Interpolator1D(object):

    """
    1D interpolation along the first axis of *fun*.

    Parameters
    ----------
    x : array of shape (n,)
        Nodes.
    fun : array of shape (n, ...)
        Values at the nodes.
    k : int, str, default=3
        Spline order, 1 or 3. Order 3 is the not-a-knot cubic spline. With :mod:`jax` input, ``'linear'``, ``'cubic'`` (C1) or ``'cubic2'``
        (C2, not-a-knot) may be given instead (see :func:`_spline_method`).
    interp_x : str, default='lin'
        ``'log'`` to interpolate in the log10 of *x*.
    interp_fun : str, default='lin'
        ``'log'`` to interpolate the log10 of *fun*.
    extrap : bool, default=False
        Whether to continue the end pieces beyond the nodes, else return NaN there.
    assume_sorted : bool, default=False
        Whether *x* is sorted already.
    """

    def __init__(
        self,
        x,
        fun,
        k=3,
        interp_x='lin',
        interp_fun='lin',
        extrap=False,
        assume_sorted=False,
    ):
        self._use_jax = use_jax(x, fun)
        self._np = numpy if self._use_jax else np
        self.interp_x = str(interp_x)
        self.interp_fun = str(interp_fun)
        knots = _fixed_knots(x, assume_sorted=assume_sorted, interp=self.interp_x) if self._use_jax else None
        x = self._np.array(x, dtype='f8')
        fun = self._np.array(fun, dtype='f8')
        self.shape = fun.shape[1:]
        if not assume_sorted:
            ix = self._np.argsort(x)
            x, fun = (xx[ix] for xx in (x, fun))
        self.xmin, self.xmax = x[0], x[-1]
        self._x, self._fun = x, fun
        if self.interp_x == 'log':
            x = self._np.log10(x)
        if self.interp_fun == 'log':
            fun = self._np.log10(fun)
        self.extrap = bool(extrap)
        self._mask_nan = None
        self._nan_columns = None
        fun = fun.reshape(x.size, -1)
        if self._use_jax:
            # A column holding a NaN is NaN at every point, whatever the method: the spline is built with zeros in place of the NaN, and
            # __call__ restores the NaN over these columns.
            self._nan_columns = numpy.isnan(fun).any(axis=0)
            fun = numpy.where(numpy.isnan(fun), 0., fun)
            method = _spline_method(k, x.size)
            # The spline holds the knots, the values and the derivatives at the knots, None for a linear spline (see _evaluate_spline).
            self._spline = (x, fun, None if method == 'linear' else _spline_derivatives(x, fun, method, knots=knots))
        else:
            from scipy import interpolate
            # hack: scipy returns NaN for all shape[1] if any is NaN
            self._mask_nan = ~np.isnan(fun).all(axis=0)

            fun = fun[..., self._mask_nan]

            def _spline(x, **kwargs):
                return np.full(x.shape + fun.shape[1:], np.nan)

            if fun.size:
                from scipy.interpolate import CubicSpline  #, UnivariateSpline
                if k == 3:
                    if not np.isnan(fun).any():  # else scipy raises ValueError
                        spline = CubicSpline(
                            x,
                            fun,
                            axis=0,
                            bc_type='not-a-knot',
                            extrapolate=self.extrap,
                        )

                        def _spline(x, dx=0):
                            return spline(x, nu=dx)
                else:
                    _spline = interpolate.interp1d(x, fun, kind={1: 'linear', 3: 'cubic'}[_supported_order(k, x.size)], axis=0, bounds_error=False,
                                                   fill_value='extrapolate' if self.extrap else numpy.nan, assume_sorted=True)

            self._spline = _spline

    def __call__(self, x, bounds_error=False, **kwargs):
        """May provide dx != 0 for derivatives."""
        from .utils import _bcast_dtype
        dtype = _bcast_dtype(x)
        x = self._np.asarray(x, dtype=dtype)
        toret_shape = x.shape + self.shape
        x = x.ravel()
        mask_x, = _mask_bounds([x], [(self.xmin, self.xmax)], bounds_error=bounds_error)
        if self.interp_x == 'log':
             x = self._np.log10(x)
        if self._use_jax:
            tmp = _evaluate_spline(x, *self._spline, **kwargs)
        else:
            tmp = self._spline(x, **kwargs)
        if self._nan_columns is not None:
            # The columns that held a NaN are NaN at every point (see __init__).
            tmp = self._np.where(self._nan_columns, self._np.nan, tmp)
        if self.interp_fun == 'log': tmp = 10**tmp
        toret = tmp = tmp if self.extrap else self._np.where(mask_x, tmp.T, self._np.nan).T
        if self._mask_nan is not None:
            toret = self._np.full((x.size, self._mask_nan.size), self._np.nan)
            toret[..., self._mask_nan] = tmp
        return toret.astype(dtype).reshape(toret_shape)

    def tree_flatten(self):
        # WARNING: does not preserve key orders in _params
        # The columns that held a NaN (see __init__) are computed from the values, traced under jit, so they are a child rather than aux data.
        children = (self._spline, self.xmin, self.xmax, self._nan_columns)
        aux_data = {name: getattr(self, name) for name in ['interp_x', 'interp_fun', '_np', '_use_jax', '_mask_nan', 'shape', 'extrap'] if hasattr(self, name)}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.__dict__.update(aux_data)
        new._spline, new.xmin, new.xmax, new._nan_columns = children
        return new


@register_pytree_node_class
class Interpolator2D(object):

    """
    2D interpolation on a grid.

    Parameters
    ----------
    x : array of shape (nx,)
        Nodes along the first axis.
    y : array of shape (ny,)
        Nodes along the second axis.
    fun : array of shape (nx, ny)
        Values at the nodes.
    kx : int, str, default=3
        Spline order along *x*, as in :class:`Interpolator1D`. With :mod:`jax` input both axes take the lesser of *kx* and *ky*.
    ky : int, str, default=3
        Spline order along *y*.
    interp_x : str, default='lin'
        ``'log'`` to interpolate in the log10 of *x*.
    interp_y : str, default='lin'
        ``'log'`` to interpolate in the log10 of *y*.
    interp_fun : str, default='lin'
        ``'log'`` to interpolate the log10 of *fun*.
    extrap : bool, default=False
        Whether to continue the end pieces beyond the nodes, else return NaN there.
    assume_sorted : bool, default=False
        Whether *x* and *y* are sorted already.
    """

    def __init__(
        self,
        x,
        y,
        fun,
        kx=3,
        ky=3,
        interp_x='lin',
        interp_y='lin',
        interp_fun='lin',
        extrap=False,
        assume_sorted=False,
    ):
        self._use_jax = use_jax(x, y, fun)
        self._np = numpy if self._use_jax else np
        self.interp_x = str(interp_x)
        self.interp_y = str(interp_y)
        self.interp_fun = str(interp_fun)
        if self._use_jax:
            knots_x, knots_y = (_fixed_knots(xx, assume_sorted=assume_sorted, interp=interp) for xx, interp in [(x, self.interp_x), (y, self.interp_y)])
        x, y = (self._np.array(xx, dtype='f8') for xx in (x, y))
        fun = self._np.array(fun, dtype='f8')
        if not assume_sorted:
            ix, iy = (self._np.argsort(xx) for xx in (x, y))
            x, y, fun = x[ix], y[iy], fun[self._np.ix_(ix, iy)]
        self.xmin, self.xmax = x[0], x[-1]
        self.ymin, self.ymax = y[0], y[-1]
        self._x, self._y, self._fun = x, y, fun
        if self.interp_x == 'log':
            x = self._np.log10(x)
        if self.interp_y == 'log':
            y = self._np.log10(y)
        if self.interp_fun == 'log':
            fun = self._np.log10(fun)
        self.extrap = bool(extrap)
        self._nan = None
        if self._use_jax:
            # Both axes take one method, the lesser of the two ('cubic' before 'cubic2'), since the evaluation is bilinear or bicubic. A y
            # axis too short for a cubic makes the x axis linear too, and the remedy is to give the short axis enough nodes.
            method = min((_spline_method(kx, x.size), _spline_method(ky, y.size)), key=lambda name: (_SPLINE_METHODS[name], name != 'cubic'))
            # A surface holding a NaN is NaN at every point: the spline is built with zeros in place of the NaN, and __call__ restores the
            # NaN everywhere. The check comes after the log, so that it also catches a non-positive value (an extrapolation gone wrong).
            self._nan = numpy.isnan(fun).any()
            fun = numpy.where(numpy.isnan(fun), 0., fun)
            # The spline holds the knots, the values and, for a bicubic, the derivatives at the knots along x, along y and along both.
            self._spline = (x, y, fun)
            if method != 'linear':
                derivative_x = _spline_derivatives(x, fun, method, axis=0, knots=knots_x, ndim=2)
                self._spline += (derivative_x, _spline_derivatives(y, fun, method, axis=1, knots=knots_y, ndim=2),
                                 _spline_derivatives(y, derivative_x, method, axis=1, knots=knots_y, ndim=2))
        else:
            from scipy.interpolate import RectBivariateSpline
            # Each axis takes its own order here, so a short y axis does not lower the order along x. Without _supported_order, a two-node
            # axis reaches FITPACK, which refuses it ("(my>ky) failed for hidden my") rather than lowering the order.
            self._spline = RectBivariateSpline(x, y, fun, kx=_supported_order(kx, x.size),
                                               ky=_supported_order(ky, y.size), s=0)

    def __call__(self, x, y, grid=True, bounds_error=False):
        from .utils import _bcast_dtype
        dtype = _bcast_dtype(x, y)
        x, y = (self._np.asarray(xx, dtype=dtype) for xx in (x, y))
        if grid:
            toret_shape = x.shape + y.shape
        else:
            toret_shape = x.shape
        x, y = (xx.ravel() for xx in (x, y))
        mask_x, mask_y = _mask_bounds(
            [x, y],
            [(self.xmin, self.xmax), (self.ymin, self.ymax)],
            bounds_error=bounds_error,
        )
        if grid:
            mask_x = mask_x[:, None] & mask_y
        else:
            mask_x = mask_x & mask_y
        if self.interp_x == 'log':
            x = self._np.log10(x)
        if self.interp_y == 'log':
            y = self._np.log10(y)
        if self._use_jax:
            _shape = (x.size, y.size)
            if grid:
                x, y = (array.ravel() for array in self._np.meshgrid(x, y, indexing='ij'))
            knots_x, knots_y, fun = self._spline[:3]
            # The interval of a point along each axis is the last one starting at or before it, the first or the last one beyond the knots.
            index_x = numpy.clip(numpy.searchsorted(knots_x, x, side='right'), 1, knots_x.size - 1)
            index_y = numpy.clip(numpy.searchsorted(knots_y, y, side='right'), 1, knots_y.size - 1)
            start_x, start_y = knots_x[index_x - 1], knots_y[index_y - 1]
            width_x, width_y = knots_x[index_x] - start_x, knots_y[index_y] - start_y
            inverse_width_x = numpy.where(width_x == 0, 0., 1. / numpy.where(width_x == 0, 1., width_x))
            inverse_width_y = numpy.where(width_y == 0, 0., 1. / numpy.where(width_y == 0, 1., width_y))
            if len(self._spline) == 3:
                # The bilinear interpolation is zero in an interval of zero width.
                weight_y0, weight_y1 = knots_y[index_y] - y, y - start_y
                tmp = inverse_width_x * inverse_width_y * ((knots_x[index_x] - x) * (weight_y0 * fun[index_x - 1, index_y - 1] + weight_y1 * fun[index_x - 1, index_y])
                                                           + (x - start_x) * (weight_y0 * fun[index_x, index_y - 1] + weight_y1 * fun[index_x, index_y]))
            else:
                derivative_x, derivative_y, derivative_xy = self._spline[3:]
                position_x, position_y = (x - start_x) * inverse_width_x, (y - start_y) * inverse_width_y
                # The cubics along y at the two x knots of the interval give the values there and their x derivatives, whose y derivatives
                # are derivative_xy. The cubic along x through them gives the value.
                values = [_hermite(position_y, fun[index, index_y - 1], fun[index, index_y], derivative_y[index, index_y - 1] * width_y,
                                   derivative_y[index, index_y] * width_y) for index in (index_x - 1, index_x)]
                slopes = [_hermite(position_y, derivative_x[index, index_y - 1], derivative_x[index, index_y], derivative_xy[index, index_y - 1] * width_y,
                                   derivative_xy[index, index_y] * width_y) * width_x for index in (index_x - 1, index_x)]
                tmp = _hermite(position_x, *values, *slopes)
            if grid:
                tmp = tmp.reshape(_shape)
        else:
            if grid:
                i_x = self._np.argsort(x)
                i_y = self._np.argsort(y)
                tmp = self._spline(x[i_x], y[i_y], grid=True)[  # type: ignore[call-arg]
                    self._np.ix_(self._np.argsort(i_x), self._np.argsort(i_y))
                ]
            else:
                tmp = self._spline(x, y, grid=False)
        if self.interp_fun == 'log': tmp = 10**tmp
        if self._nan is not None:
            # A surface that held a NaN is NaN at every point (see __init__).
            tmp = self._np.where(self._nan, self._np.nan, tmp)
        toret = tmp if self.extrap else self._np.where(mask_x, tmp, self._np.nan)
        return toret.astype(dtype).reshape(toret_shape)

    def tree_flatten(self):
        # WARNING: does not preserve key orders in _params
        # Whether the surface held a NaN (see __init__) is computed from the values, traced under jit, so it is a child rather than aux data.
        children = (self._spline, self.xmin, self.xmax, self.ymin, self.ymax, self._nan)
        aux_data = {
            name: getattr(self, name)
            for name in ['interp_x', 'interp_y', 'interp_fun', '_np', '_use_jax', 'extrap']
            if hasattr(self, name)
        }
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.__dict__.update(aux_data)
        new._spline, new.xmin, new.xmax, new.ymin, new.ymax, new._nan = children
        return new


def scan_numpy(f, init, xs, length=None):
    if xs is None:
        xs = [None] * length
    carry = init
    ys = []
    for x in xs:
        carry, y = f(carry, x)
        ys.append(y)
    return carry, np.stack(ys)


def for_cond_loop_numpy(lower, upper, cond_fun, body_fun, init_val):
    val = init_val
    for i in range(lower, upper):
        if not cond_fun(i, val):
            break
        val = body_fun(i, val)
    return val


def for_cond_loop_jax(lower, upper, cond_fun, body_fun, init_val, **kwargs):

    def body(i, val):
        return jax.lax.cond(cond_fun(i, val), body_fun, lambda i, val: val, i, val)

    return jax.lax.fori_loop(lower, upper, body, init_val, **kwargs)


def switch_numpy(index, branches, *operands):
    return branches[index](*operands)


def switch(index, branches, *operands):
    if use_jax(index):
        return jax.lax.switch(index, branches, *operands)
    return switch_numpy(index, branches, *operands)


def select_numpy(pred, on_true, on_false):
    if pred:
        return on_true
    return on_false


def select(pred, on_true, on_false):
    if use_jax(pred):
        return jax.lax.select(pred, on_true, on_false)
    return select_numpy(pred, on_true, on_false)


def cond_numpy(pred, true_fun, false_fun, *operands):
    if pred:
        return true_fun(*operands)
    return false_fun(*operands)


def cond(pred, true_fun, false_fun, *operands):
    if use_jax(pred):
        return jax.lax.cond(pred, true_fun, false_fun, *operands)
    return cond_numpy(pred, true_fun, false_fun, *operands)


def opmask(array, mask, value, op='set'):
    if use_jax(array):
        if op == 'set':
            return array.at[mask].set(value)
        if op == 'add':
            return array.at[mask].add(value)
    else:
        if op == 'set':
            array[mask] = value
            return array
        if op == 'add':
            array[mask] += value
            return array


def simpson(y, x=None, dx=1, axis=-1, even='avg'):
    """
    Taken from :mod:`scipy.integrate`, https://github.com/scipy/scipy/blob/v1.0.0/scipy/integrate/quadrature.py#L332-L436.

    Integrate y(x) using samples along the given axis and the composite
    Simpson's rule.  If x is None, spacing of dx is assumed.

    If there are an even number of samples, N, then there are an odd
    number of intervals (N-1), but Simpson's rule requires an even number
    of intervals.  The parameter 'even' controls how this is handled.

    Parameters
    ----------
    y : array_like
        Array to be integrated.
    x : array_like, optional
        If given, the points at which `y` is sampled.
    dx : int, optional
        Spacing of integration points along axis of `y`. Only used when
        `x` is None. Default is 1.
    axis : int, optional
        Axis along which to integrate. Default is the last axis.
    even : str {'avg', 'first', 'last'}, optional
        'avg' : Average two results:1) use the first N-2 intervals with
                  a trapezoidal rule on the last interval and 2) use the last
                  N-2 intervals with a trapezoidal rule on the first interval.

        'first' : Use Simpson's rule for the first N-2 intervals with
                a trapezoidal rule on the last interval.

        'last' : Use Simpson's rule for the last N-2 intervals with a
               trapezoidal rule on the first interval.

    See Also
    --------
    quad: adaptive quadrature using QUADPACK
    romberg: adaptive Romberg quadrature
    quadrature: adaptive Gaussian quadrature
    fixed_quad: fixed-order Gaussian quadrature
    dblquad: double integrals
    tplquad: triple integrals
    romb: integrators for sampled data
    cumtrapz: cumulative integration for sampled data
    ode: ODE integrators
    odeint: ODE integrators

    Notes
    -----
    For an odd number of samples that are equally spaced the result is
    exact if the function is a polynomial of order 3 or less.  If
    the samples are not equally spaced, then the result is exact only
    if the function is a polynomial of order 2 or less.

    """
    y = numpy.asarray(y)
    nd = len(y.shape)
    N = y.shape[axis]
    last_dx = dx
    first_dx = dx
    returnshape = 0

    def tupleset(t, i, value):
        l = list(t)
        l[i] = value
        return tuple(l)

    def _basic_simpson(y, start, stop, x, dx, axis):
        nd = len(y.shape)
        if start is None:
            start = 0
        step = 2

        slice_all = (slice(None),) * nd
        slice0 = tupleset(slice_all, axis, slice(start, stop, step))
        slice1 = tupleset(slice_all, axis, slice(start + 1, stop + 1, step))
        slice2 = tupleset(slice_all, axis, slice(start + 2, stop + 2, step))

        if x is None:  # Even spaced Simpson's rule.
            result = numpy.sum(dx / 3.0 * (y[slice0] + 4 * y[slice1] + y[slice2]), axis=axis)
        else:
            # Account for possibly different spacings.
            #    Simpson's rule changes a bit.
            h = numpy.diff(x, axis=axis)
            sl0 = tupleset(slice_all, axis, slice(start, stop, step))
            sl1 = tupleset(slice_all, axis, slice(start + 1, stop + 1, step))
            h0 = h[sl0]
            h1 = h[sl1]
            hsum = h0 + h1
            hprod = h0 * h1
            h0divh1 = h0 / h1
            tmp = hsum / 6.0 * (y[slice0] * (2 - 1.0 / h0divh1) +
                                y[slice1] * hsum * hsum / hprod +
                                y[slice2] * (2 - h0divh1))
            result = numpy.sum(tmp, axis=axis)
        return result

    if x is not None:
        x = numpy.asarray(x)
        if len(x.shape) == 1:
            shapex = [1] * nd
            shapex[axis] = x.shape[0]
            saveshape = x.shape
            returnshape = 1
            x = x.reshape(tuple(shapex))
        elif len(x.shape) != len(y.shape):
            raise ValueError("If given, shape of x must be 1-d or the "
                             "same as y.")
        if x.shape[axis] != N:
            raise ValueError("If given, length of x along axis must be the "
                             "same as y.")
    if N % 2 == 0:
        val = 0.0
        result = 0.0
        slice1 = (slice(None),)*nd
        slice2 = (slice(None),)*nd
        if even not in ['avg', 'last', 'first']:
            raise ValueError("Parameter 'even' must be "
                             "'avg', 'last', or 'first'.")
        # Compute using Simpson's rule on first intervals
        if even in ['avg', 'first']:
            slice1 = tupleset(slice1, axis, -1)
            slice2 = tupleset(slice2, axis, -2)
            if x is not None:
                last_dx = x[slice1] - x[slice2]
            val += 0.5 * last_dx * (y[slice1] + y[slice2])
            result = _basic_simpson(y, 0, N - 3, x, dx, axis)
        # Compute using Simpson's rule on last set of intervals
        if even in ['avg', 'last']:
            slice1 = tupleset(slice1, axis, 0)
            slice2 = tupleset(slice2, axis, 1)
            if x is not None:
                first_dx = x[tuple(slice2)] - x[tuple(slice1)]
            val += 0.5 * first_dx * (y[slice2] + y[slice1])
            result += _basic_simpson(y, 1, N - 2, x, dx, axis)
        if even == 'avg':
            val /= 2.0
            result /= 2.0
        result = result + val
    else:
        result = _basic_simpson(y, 0, N - 2, x, dx, axis)
    if returnshape:
        x = x.reshape(saveshape)  # type: ignore[union-attr]
    return result


def exception_or_nan(value, cond, error):
    """Raise error if not JAX-traced, else set nan."""
    if use_jax(cond, tracer_only=True):
        value = numpy.where(cond, numpy.nan, value)
    else:
        if np.any(cond):
            error(value)
    return value


def romberg(function, a, b, args=(), epsabs=1e-8, epsrel=1e-8, divmax=10, return_error=False):
    """
    Romberg integration of a callable function or method.

    .. deprecated:: 1.12.0

        This function is deprecated as of SciPy 1.12.0 and will be removed
        in SciPy 1.15.0. Please use `scipy.integrate.quad` instead.

    Returns the integral of `function` (a function of one variable)
    over the interval (`a`, `b`).

    If `show` is 1, the triangular array of the intermediate results
    will be printed. If `vec_func` is True (default is False), then
    `function` is assumed to support vector arguments.

    Parameters
    ----------
    function : callable
        Function to be integrated.
    a : float
        Lower limit of integration.
    b : float
        Upper limit of integration.

    Returns
    -------
    results : float
        Result of the integration.

    Other Parameters
    ----------------
    args : tuple, optional
        Extra arguments to pass to function. Each element of `args` will
        be passed as a single argument to `func`. Default is to pass no
        extra arguments.
    divmax : int, optional
        Maximum order of extrapolation. Default is 10.

    See Also
    --------
    fixed_quad : Fixed-order Gaussian quadrature.
    quad : Adaptive quadrature using QUADPACK.
    dblquad : Double integrals.
    tplquad : Triple integrals.
    romb : Integrators for sampled data.
    simpson : Integrators for sampled data.
    cumulative_trapezoid : Cumulative integration for sampled data.

    References
    ----------
    .. [1] 'Romberg's method' https://en.wikipedia.org/wiki/Romberg%27s_method

    Examples
    --------
    Integrate a gaussian from 0 to 1 and compare to the error function.

    >>> from scipy import integrate
    >>> from scipy.special import erf
    >>> import numpy as np
    >>> gaussian = lambda x: 1/np.sqrt(np.pi) * np.exp(-x**2)
    >>> result = integrate.romberg(gaussian, 0, 1, show=True)
    Romberg integration of <function vfunc at ...> from [0, 1]

    ::

    Steps  StepSize  Results
        1  1.000000  0.385872
        2  0.500000  0.412631  0.421551
        4  0.250000  0.419184  0.421368  0.421356
        8  0.125000  0.420810  0.421352  0.421350  0.421350
        16  0.062500  0.421215  0.421350  0.421350  0.421350  0.421350
        32  0.031250  0.421317  0.421350  0.421350  0.421350  0.421350  0.421350

    The final result is 0.421350396475 after 33 function evaluations.

    >>> print("%g %g" % (2*result, erf(1)))
    0.842701 0.842701

    """
    def _difftrap(function, interval, numtraps):
        """
        Perform part of the trapezoidal rule to integrate a function.
        Assume that we had called difftrap with all lower powers-of-2
        starting with 1. Calling difftrap only returns the summation
        of the new ordinates. It does _not_ multiply by the width
        of the trapezoids. This must be performed by the caller.
            'function' is the function to evaluate (must accept vector arguments).
            'interval' is a sequence with lower and upper limits
                    of integration.
            'numtraps' is the number of trapezoids to use (must be a
                    power-of-2).
        """
        numtosum = numtraps // 2
        h = (interval[1] - interval[0]) * 1. / numtosum
        lox = interval[0] + 0.5 * h
        points = lox + h * numpy.arange(numtosum)
        s = numpy.sum(function(points), axis=0)
        return s

    def _romberg_diff(b, c, k):
        """
        Compute the differences for the Romberg quadrature corrections.
        See Forman Acton's "Real Computing Made Real," p 143.
        """
        tmp = 4.0**k
        return (tmp * c - b) / (tmp - 1.0)

    def vfunc(x):
        return function(x, *args)
    n = 1
    interval = [a, b]
    intrange = b - a
    ordsum = 0.5 * (vfunc(interval[0]) + vfunc(interval[1]))

    if use_jax(ordsum):
        from jax import numpy
        scan = jax.lax.scan
    else:
        import numpy
        scan = scan_numpy

    result = intrange * ordsum
    last_row = numpy.array([result] * (divmax + 1))
    err = numpy.inf

    def scan_fun(carry, y):
        x, k = carry
        x = _romberg_diff(y, x, k + 1)
        return (x, k + 1), x

    last_row = numpy.array([result])

    for i in range(1, divmax + 1):
        n *= 2
        ordsum += _difftrap(vfunc, interval, n)
        x = intrange * ordsum / n
        _, row = scan(scan_fun, (x, 0), last_row[:i])
        row = numpy.concatenate([x[None, ...], row])
        err = numpy.abs(last_row[i - 1] - row[i])
        last_row = row

    result = last_row[i]

    def error(*args):
        raise ValueError('precision not achieved: abs={:.3e} (vs {:.3e}), rel={:.3e} (vs {:.3e})'.format(err.max(), epsabs, (err / numpy.abs(result)).max(), epsrel))

    cond = (err < epsabs) & (err < numpy.abs(result) * epsrel)
    result = exception_or_nan(result, ~cond, error)
    if return_error:
        return result, err
    return result


def cumulative_quad(func, t, y0=0.):
    """
    Cumulative integral of a *t*-only integrand: ``y(t) = y0 + int_{t[0]}^{t} func(t') dt'``.

    Exactly equivalent to ``odeint(lambda y, t: func(t), y0, t, method='rk4')`` -- for a
    right-hand side that does not depend on ``y``, RK4 reduces algebraically to Simpson's
    rule on each interval, ``h / 6 * (g(a) + 4 g((a + b) / 2) + g(b))`` -- but evaluates
    *func* ONCE, vectorised, at the grid points and the midpoints, instead of four times per
    step inside a scan.  That matters when *func* is expensive per call (the background
    integrands go through interpolator-backed densities).

    Parameters
    ----------
    func : callable
        Integrand, vectorised over *t*.
    t : array
        Integration nodes, in increasing order; the result is returned at these nodes.
    y0 : float, default=0.
        Value at ``t[0]``.

    Returns
    -------
    y : array
        Cumulative integral at each node of *t*.
    """
    # The nodes are static (a fixed z / eta grid); it is the INTEGRAND VALUES that may be
    # traced, so dispatch numpy/jax on those, not on *t*.
    t = np.asarray(t)
    mid = (t[:-1] + t[1:]) / 2.
    values = func(np.concatenate([t, mid]))
    jnp = numpy_jax(values, y0)
    values = jnp.asarray(values)
    grid_values, mid_values = values[:t.size], values[t.size:]
    increments = jnp.asarray((t[1:] - t[:-1]) / 6.) * (grid_values[:-1] + 4. * mid_values + grid_values[1:])
    return jnp.concatenate([jnp.zeros(1, dtype=increments.dtype) + y0, y0 + jnp.cumsum(increments)])


def odeint(fun, y0, t, args=(), method='rk4', linear=False):
    r"""
    Solve :math:`y' = f(y, t)` on the nodes ``t``, by Runge-Kutta steps between them.

    Parameters
    ----------
    fun : callable
        :math:`f`, ``fun(y, t, *args)``.
    y0 : float, array
        The solution at ``t[0]``.
    t : array
        Nodes.
    args : tuple, default=()
        Further arguments of ``fun``.
    method : str, default='rk4'
        'rk1' (Euler), 'rk2' (midpoint) or 'rk4'.
    linear : bool, default=False
        Whether :math:`f` is affine in :math:`y`, :math:`f(y, t) = A(t) y + b(t)` (the caller's statement: not checked). Under jax, the
        steps are then computed in parallel rather than one after the other: each is a matrix on :math:`(y, 1)`, with :math:`A`
        and :math:`b` read off ``fun`` (forward Jacobian at :math:`y = 0`, and its value there) at every node and midpoint, and their
        cumulative products are a parallel prefix (``jax.lax.associative_scan``), of depth :math:`\log_2` of the number of steps.
        The same Runge-Kutta arithmetic but for the order of the products; on GPU a sequential scan is bound by the launch latency
        of its steps (HMcode's growth, 300 RK4 steps of a 2 x 2 system, batch of 16: 8.1 ms, against 0.31 ms in parallel).

    Returns
    -------
    y : array
        The solution at ``t``, shape ``t.shape + np.shape(y0)``.
    """
    jnp = numpy_jax(t)
    t = jnp.asarray(t)  # type: ignore[union-attr]
    shape = t.shape
    t = t.ravel()

    def func(y, t):
        return fun(y, t, *args)

    if method == 'rk1':
        def integrator(carry, t):
            y, t_last = carry
            h = t - t_last
            k1 = func(y, t_last)
            y = y + h * k1
            return (y, t), y

    if method == 'rk2':
        def integrator(carry, t):
            y, t_last = carry
            h = t - t_last
            k1 = func(y, t_last)
            k2 = func(y + h * k1 / 2, t_last + h / 2)
            y = y + h * k2
            return (y, t), y

    if method == 'rk4':
        def integrator(carry, t):
            y, t_last = carry
            h = t - t_last
            k1 = func(y, t_last)
            k2 = func(y + h * k1 / 2, t_last + h / 2)
            k3 = func(y + h * k2 / 2, t_last + h / 2)
            k4 = func(y + h * k3, t)
            y = y + h / 6. * (k1 + 2 * k2 + 2 * k3 + k4)
            return (y, t), y

    tmp = func(y0, t[0])
    if linear and use_jax(tmp) and t.size > 1:
        toret = _linear_odeint(func, y0, t, method, np.shape(tmp), tmp.dtype)
    else:
        s = jax.lax.scan if use_jax(tmp) else scan_numpy
        toret = s(integrator, (y0, t[0]), t)[1]
    if not shape:
        toret = toret[0]
    return toret.reshape(shape + np.shape(tmp))


def _linear_odeint(func, y0, t, method, state_shape, dtype):
    """:func:`odeint` of an affine ``func``, the steps in parallel (see ``linear``): the solution at ``t``, shape ``(t.size,) + state_shape``."""
    import jax.numpy as jnp
    size = int(np.prod(state_shape, dtype=int))
    zero = jnp.zeros(size, dtype=dtype)

    def flat_func(y, time):
        return jnp.ravel(func(y.reshape(state_shape), time))

    def augmented(time):
        # [[A, b], [0, 0]] on (y, 1)
        matrix = jax.jacfwd(lambda y: flat_func(y, time))(zero)
        top = jnp.concatenate([matrix, flat_func(zero, time)[:, None]], axis=1)
        return jnp.concatenate([top, jnp.zeros((1, size + 1), dtype=top.dtype)], axis=0)

    matrices = jax.vmap(augmented)
    step = t[1:] - t[:-1]
    identity = jnp.eye(size + 1, dtype=dtype)
    start = matrices(t[:-1])
    if method == 'rk1':
        steps = identity + step[:, None, None] * start
    else:
        middle = matrices(t[:-1] + step / 2)
        step = step[:, None, None]
        if method == 'rk2':
            steps = identity + step * (middle @ (identity + step * start / 2))
        elif method == 'rk4':
            k1 = start
            k2 = middle @ (identity + step * k1 / 2)
            k3 = middle @ (identity + step * k2 / 2)
            k4 = matrices(t[1:]) @ (identity + step * k3)
            steps = identity + step / 6. * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            raise ValueError(f'unknown method {method!r}')
    # the product of each step by the earlier ones
    products = jax.lax.associative_scan(lambda earlier, later: later @ earlier, steps)
    initial = jnp.concatenate([jnp.ravel(jnp.asarray(y0, dtype=dtype)), jnp.ones(1, dtype=dtype)])
    states = jnp.concatenate([initial[None, :], products @ initial], axis=0)[:, :size]
    return states.reshape((t.size,) + tuple(state_shape))


def bracket(f, init, maxiter=15, maxtries=3):
    """
    Find a bracket (interval) where the function `f` changes sign.

    This function attempts to locate two points, `x1` and `x2`, such that `f(x1)` and `f(x2)` have opposite signs,
    indicating the presence of a root in the interval `[x1, x2]`. The search starts from an initial point and expands
    the interval iteratively.

    Parameters:
    ----------
    f : callable
        The function for which the bracket is to be found. It must accept a single argument and return a scalar value.
    init : tuple
        Initial guess for the bracket. If `len(init) == 2`, it should contain `(x1, dx)`, where `x1` is the starting
        point and `dx` is the initial step size. If `len(init) == 3`, it should contain `(x1, dx, f1)`, where `f1` is
        the value of `f(x1)`.
    maxiter : int, default=15
        Maximum number of iterations to expand the bracket.
    maxtries : int, default=3
        Maximum number of attempts to compute `f(x2)` in case of errors (e.g., `ValueError`).

    Returns:
    -------
    xs : numpy.ndarray
        A sorted array containing the two points `[x1, x2]` that form the bracket where `f(x1)` and `f(x2)` have
        opposite signs.
    """
    # Taken from class_public

    if len(init) == 2:
        x1, dx = init
        f1 = f(x1)
    else:
        x1, dx, f1 = init
    dx = 1.5 * dx  # dx = y * dxdy

    if use_jax(f1):

        def body_fun(i, state):
            (x1, f1), cond, (x1, x2) = state
            x2 = x1 - dx
            f2 = f(x2)
            cond = f1 * f2 > 0
            x1 = numpy.where(cond, x2, x1)
            f1 = numpy.where(cond, f2, f1)
            return (x1, f1), cond, (x1, x2)

        def cond_fun(i, state):
            cond = state[1]
            return cond

        xs = for_cond_loop_jax(0, maxiter, cond_fun, body_fun, ((x1, f1), f1**2 > 0, (x1, x1 - dx)))[-1]
        xs = numpy.sort(numpy.array(xs))
        return xs

    else:

        for iter in range(maxiter):
            x2 = x1 - dx
            for itry in range(maxtries):
                try:
                    f2 = f(x2)
                except ValueError:
                    if itry == maxtries - 1:
                        raise
                    dx = 0.5 * dx
                    x2 = x1 - dx
                else:
                    break
            if f1 * f2 <= 0:
                break
            x1 = x2
            f1 = f2
        xs = np.sort([x1, x2])
        return xs


def bisect(f, limits, flimits=None, xtol=1e-6, maxiter=100, method='ridders'):
    """
    Find the root of a function `f` within a given interval using the bisection or Ridders' method.

    This function attempts to locate a root of the function `f` within the interval `[a, b]` 
    where `f(a)` and `f(b)` have opposite signs. The method used can be either the standard 
    bisection method or Ridders' method for faster convergence.

    Parameters:
    ----------
    f : callable
        The function for which the root is to be found. 
        It must accept a single argument and return a scalar value.
    limits : tuple
        A tuple `(a, b)` specifying the interval within which to search for the root.
    flimits : tuple, optional
        A tuple `(fa, fb)` specifying the values of `f(a)` and `f(b)`. 
        If not provided, these will be computed.
    xtol : float, optional
        The absolute tolerance for the root. 
        The algorithm stops when the interval width is less than `xtol`.
        Default is `1e-6`.
    maxiter : int, optional
        The maximum number of iterations to perform. Default is `100`.
    method : {'bisection', 'ridders'}, optional
        The method to use for root finding. Options are:
        - `'bisection'`: Standard bisection method.
        - `'ridders'`: Ridders' method for faster convergence. Default is `'ridders'`.

    Returns:
    -------
    root : float
        The estimated root of the function `f` within the interval `[a, b]`.
        If `f(a)` and `f(b)` do not have opposite signs, raise a `ValueError` 
        if not JAX-traced, else set to `nan`.

    Examples:
    --------
    >>> def f(x):
    ...     return x**2 - 4
    >>> bisect(f, (1, 3))
    2.0

    >>> bisect(f, (1, 3), method='bisection')
    2.0
    """
    # Taken from class_public

    a, b = limits
    fa, fb = (flimits if flimits is not None else (f(a), f(b)))

    def error(*args):
        raise ValueError(
            'f({}), f({}) = {}, {} are not of different signs', a, b, fa, fb
        )



    if use_jax(fa):
        sign = numpy.where((fa < 0) & (fb >= 0), 1, numpy.where((fa > 0) & (fb <= 0), -1, 0))

        if method == 'ridders':

            def body_fun(i, state):
                (xflow, xfhigh), _, _ = state
                mid = 0.5 * (xflow[0] + xfhigh[0])
                xfmid = numpy.array([mid, f(mid)])
                s = numpy.sqrt(xfmid[1] * xfmid[1] - xflow[1] * xfhigh[1])
                sign = numpy.where(xflow[1] >= 0., 1, -1.)
                new = xfmid[0] + (xfmid[0] - xflow[0]) * sign * xfmid[1] / s
                xfnew = numpy.array([new, f(new)])
                #xf = numpy.array([xflow, xfhigh])
                xf = numpy.where(xfmid[1] * xfnew[1] <= 0,
                                 numpy.array([xfmid, xfnew]),
                                 numpy.where(xflow[1] * xfnew[1] < 0,
                                 numpy.array([xflow, xfnew]),
                                 numpy.array([xfnew, xfhigh])))
                return (xf, xfhigh[0] - xflow[0], new)

            state = numpy.array([[a, fa], [b, fb]])

        else:

            def body_fun(i, state):
                (low, high, sign), _, x = state
                value = f(x)
                too_large = sign * value > 0
                high = numpy.where(too_large, x, high)
                low = numpy.where(too_large, low, x)
                new = 0.5 * (low + high)
                return ((low, high, sign), high - low, new)

            state = (a, b, sign)

        def cond_fun(i, state):
            diff = state[1]
            return numpy.abs(diff) > xtol

        new = for_cond_loop_jax(0, maxiter, cond_fun, body_fun, (state, 1 + xtol, (a + b) / 2.))[-1]
        return exception_or_nan(new, sign == 0., error)

    else:
        sign = np.where((fa < 0) & (fb >= 0), 1, np.where((fa > 0) & (fb <= 0), -1, 0))

        def solve(f):

            if method == 'ridders':

                low, high = a, b
                flow, fhigh = fa, fb

                for i in range(maxiter):
                    mid = 0.5 * (low + high)
                    fmid = f(mid)
                    s = np.sqrt(fmid * fmid - flow * fhigh)
                    if not (s > 0.):
                        # f(mid) == 0, or a discriminant driven negative by rounding: no Ridders
                        # step is defined and mid is the best estimate available.
                        return mid
                    flow_sign = 1. if flow >= 0 else -1.
                    new = mid + (mid - low) * flow_sign * fmid / s
                    fnew = f(new)
                    if (fmid * fnew <= 0):
                        low, flow = mid, fmid
                        high, fhigh = new, fnew
                    elif (flow * fnew < 0):
                        high, fhigh = new, fnew
                    elif (fhigh * fnew < 0):
                        low, flow = new, fnew
                    else:
                        # No sign change left among low, mid, new, high: the residual has reached
                        # rounding noise about the root, so the bracket can no longer shrink and
                        # the next iteration would repeat this one until maxiter. Without this the
                        # loop falls off the end and returns None.
                        return new if np.abs(fnew) <= np.abs(fmid) else mid
                    if np.abs(high - low) < xtol:
                        return new
                raise ValueError('did not converge to xtol = {:.3e} in {:d} iterations, last interval is [{}, {}]'.format(xtol, maxiter, low, high))

            else:

                low, high = a, b
                for i in range(maxiter):
                    x = 0.5 * (low + high)
                    value = f(x)
                    too_large = sign * value > 0
                    high = np.where(too_large, x, high)
                    low = np.where(too_large, low, x)
                    if np.abs(high - low) < xtol:
                        break
                return x

        return exception_or_nan(solve(f), sign == 0., error)
