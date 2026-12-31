import pytest
import numpy as np

from cosmoprimo import (Cosmology, Transfer, Fourier, PowerSpectrumInterpolator1D, PowerSpectrumInterpolator2D,
                        CorrelationFunctionInterpolator2D)


def check_shape_1d(interp, shape=()):
    assert interp(0.1).shape == shape
    assert interp([]).shape == (0,) + shape
    assert interp([[0.1, 0.2]] * 3).shape == (3, 2) + shape
    assert interp(np.array([[0.1, 0.2]] * 3, dtype='f4')).dtype.itemsize == 4
    assert np.allclose(interp([0.2, 0.1]), interp([0.1, 0.2])[::-1], atol=0)


def check_shape_2d(interp, grid=True):
    assert interp(0.1, 0.1).shape == ()
    if grid:
        assert interp(np.array([]), np.array(0.1)).shape == (0, )
        assert interp([], []).shape == (0, 0)
        assert interp(0.1, [0.1, 0.1]).shape == (2, )
        assert interp([[0.1, 0.2]] * 3, 0.1).shape == (3, 2)
        assert interp([[0.1, 0.2]] * 3, [0.1]).shape == (3, 2, 1)
        assert interp([[0.1, 0.2]] * 3, [[0.1, 0.1, 0.2]] * 3).shape == (3, 2, 3, 3)
        assert interp(np.array([[0.1, 0.2]] * 3, dtype='f4'), np.array(0.1, dtype='f4')).dtype.itemsize == 4
        #print(interp([0.2, 0.1], [0.1, 0.]), interp([0.1, 0.2], [0., 0.1])[::-1, ::-1])
        assert np.allclose(interp([0.2, 0.1], [0.1, 0.]), interp([0.1, 0.2], [0., 0.1])[::-1, ::-1], atol=0)
    else:
        assert interp([], [], grid=False).shape == (0, )
        assert interp([0.1, 0.2], [0.1, 0.2], grid=False).shape == (2, )
        assert interp([[0.1, 0.2]] * 3, [[0.1, 0.2]] * 3, grid=False).shape == (3, 2)
        assert np.allclose(interp([0.2, 0.1], [0.1, 0.], grid=False), interp([0.1, 0.2], [0., 0.1], grid=False)[::-1], atol=0)


def test_power_spectrum():

    cosmo = Cosmology()
    tr = Transfer(cosmo, engine='eisenstein_hu')
    k = np.logspace(-3, 1.5, 100)
    pk = tr.transfer_k(k)**2 * k ** cosmo['n_s']
    interp = PowerSpectrumInterpolator1D(k, pk)
    check_shape_1d(interp)
    interp2d = PowerSpectrumInterpolator2D(k, z=[0., 0.5, 1., 1.5], pk=np.repeat(pk[:, None], 4, axis=-1))
    interp2d(k, z=0.)

    interp = PowerSpectrumInterpolator1D(k, pk)
    check_shape_1d(interp)
    interp2 = interp.clone()
    assert np.all(interp2(np.ones((4, 2))) == interp(np.ones((4, 2))))
    check_shape_1d(interp.sigma_r)

    interp = PowerSpectrumInterpolator2D(k, z=0, pk=pk, growth_factor_sq=lambda z: np.ones_like(z))
    assert np.allclose(interp(k, z=np.random.uniform(0., 1., 10)), pk[:, None], atol=0, rtol=1e-5)
    check_shape_2d(interp)
    check_shape_2d(interp, grid=False)
    interp2 = interp.clone()
    assert np.all(interp2._pk == interp._pk)
    assert np.allclose(interp2(k, z=[0] * 2), interp(k, z=[0] * 2), atol=1e-18, rtol=1e-18)

    rng = np.random.RandomState(seed=42)
    z = np.linspace(1., 0., 10)
    interp = PowerSpectrumInterpolator2D(k, z=z, pk=np.array([pk] * len(z)).T)
    check_shape_2d(interp)
    assert np.allclose(interp(k, z=rng.uniform(0., 1., 10)), pk[:, None], atol=0, rtol=1e-5)  # ok as same pk for all z
    check_shape_1d(interp.sigma8_z)
    check_shape_1d(interp.sigma_dz)
    check_shape_2d(interp.sigma_rz)
    interp = PowerSpectrumInterpolator2D(k, z=z, pk=np.array([pk * (iz + 1) / len(z) for iz in range(len(z))]).T)
    #print(interp.sigma_rz(3., [ 0.099, -0.001]))
    check_shape_2d(interp.growth_rate_rz)
    dz = 1e-3
    #print(interp.growth_rate_rz(8., dz * 2., dz=dz), interp.growth_rate_rz(8., 0., dz=dz))
    assert np.allclose(interp.growth_rate_rz(8., dz * 2., dz=dz), interp.growth_rate_rz(8., 0., dz=dz), rtol=1e-2)

    interp = PowerSpectrumInterpolator2D(k, z=z, pk=np.array([pk] * len(z)).T, extrap_kmin=1e-6, extrap_kmax=1e2)
    check_shape_2d(interp)

    cosmo = Cosmology()
    for engine in ['eisenstein_hu', 'eisenstein_hu_nowiggle_variants', 'class']:
        fo = Fourier(cosmo, engine=engine)
        interp = fo.pk_interpolator()
        k = np.logspace(-4, 2, 100)
        z = np.linspace(0, 4, 10)
        check_shape_2d(interp)
        pk = interp(k, z)
        interp2 = interp.clone()
        assert np.allclose(interp2(k, z), pk, rtol=1e-4)
        interp2 = interp.clone(pk=2 * interp.pk)
        assert np.allclose(interp2(k, z), 2 * pk, rtol=1e-4)
        for iz, zz in enumerate(z):
            interp1d = interp.to_1d(z=zz)
            check_shape_1d(interp1d)
            assert np.allclose(interp1d.extrap_kmin, interp.extrap_kmin)
            assert np.allclose(interp1d.extrap_kmax, interp.extrap_kmax)
            #print(engine, iz, zz, interp1d(k) / pk[:, iz])
            assert np.allclose(interp1d(k), pk[:, iz], rtol=2e-5)
            assert np.allclose(interp.sigma8_z(zz), interp.to_1d(zz).sigma8(), rtol=1e-4)
            assert np.allclose(interp.sigma_dz(zz), interp.to_1d(zz).sigma_d(), rtol=1e-4)
            assert np.allclose(interp.sigma_dz(zz, nk=None), interp.to_1d(zz).sigma_d(), rtol=1e-4)

        interp2 = PowerSpectrumInterpolator2D.from_callable(interp.k, interp.z, interp)
        check_shape_2d(interp2)
        check_shape_2d(interp2, grid=False)
        assert np.allclose(interp2(k, z), interp(k, z), rtol=1e-4)
        interp_1d = interp.to_1d(z=0.)
        check_shape_1d(interp_1d)
        interp_1d2 = interp_1d.from_callable(interp_1d.k, interp_1d)
        check_shape_1d(interp_1d2)
        assert np.allclose(interp_1d2(k), interp_1d(k), rtol=1e-4)

        k = np.logspace(-4, 2, 1000)
        z = np.linspace(0, 4, 10)
        pk_interp = fo.pk_interpolator()
        pk_interp = PowerSpectrumInterpolator2D(k, z, pk_interp(k, z))
        pk_interp_1d = pk_interp.to_1d(z=z)
        assert np.allclose(pk_interp_1d(k), pk_interp(k, z))
        check_shape_1d(pk_interp_1d, shape=(len(z),))
        xi_interp_1d = pk_interp_1d.to_xi()
        s = xi_interp_1d.s
        assert np.allclose(xi_interp_1d(s), pk_interp.to_xi()(s, z))


def test_correlation_function(plot=True):
    if plot:
        from matplotlib import pyplot as plt
    cosmo = Cosmology()
    for engine in ['eisenstein_hu', 'eisenstein_hu_nowiggle_variants', 'class']:
        fo = Fourier(cosmo, engine=engine)
        pk_interp = fo.pk_interpolator()
        xi_interp = pk_interp.clone(extrap_kmin=1e-5, extrap_kmax=1e2).to_xi()
        pk_interp2 = xi_interp.to_pk()
        if plot:
            k = np.geomspace(pk_interp.extrap_kmin, pk_interp.extrap_kmax, 1024)
            kw = dict(z=0., ignore_growth=False)
            plt.loglog(k, pk_interp(k, **kw))
            plt.loglog(k, pk_interp2(k, **kw))
            plt.show()

        s = np.logspace(-2, 2, 100)
        z = np.linspace(0, 4, 10)
        assert np.allclose(xi_interp.clone()(s, z), xi_interp(s, z), rtol=1e-4)
        check_shape_2d(xi_interp)
        xi_interp2 = CorrelationFunctionInterpolator2D.from_callable(xi_interp.s, xi_interp.z, xi_interp)
        check_shape_2d(xi_interp2)
        assert np.allclose(xi_interp2(s, z), xi_interp(s, z), rtol=1e-4)
        xi_interp_1d = xi_interp.to_1d(z=0.)
        check_shape_1d(xi_interp_1d)
        xi_interp_1d2 = xi_interp_1d.from_callable(xi_interp_1d.s, xi_interp_1d)
        check_shape_1d(xi_interp_1d2)
        assert np.allclose(xi_interp_1d2(s), xi_interp_1d(s), rtol=1e-4)
        #pk_interp2 = xi_interp.to_pk()
        k = np.logspace(-4, 1, 100)
        z = np.linspace(0, 4, 10)
        assert np.allclose(pk_interp(k, z), pk_interp2(k, z), rtol=1e-2)
        z = np.linspace(0, 4, 10)[1:]
        for zz in z:
            pk_interp = fo.pk_interpolator().to_1d(z=zz)
            pk_interp2 = pk_interp.clone(extrap_kmin=1e-5, extrap_kmax=1e2).to_xi().to_pk()
            assert np.allclose(pk_interp(k), pk_interp2(k), rtol=1e-2)
            pk_interp2 = pk_interp.clone(extrap_kmin=1e-5, extrap_kmax=1e2).to_xi().clone().to_pk()
            assert np.allclose(pk_interp(k), pk_interp2(k), rtol=1e-2)
            #print(zz, xi_interp.sigma_dz(zz), xi_interp.to_pk().to_1d(zz).sigma_d(), pk_interp.sigma_d())
            assert np.allclose(xi_interp.sigma_dz(zz), pk_interp.sigma_d(), rtol=1e-4)
            assert np.allclose(xi_interp.sigma8_z(zz), pk_interp.sigma8(), rtol=1e-4)
            assert np.allclose(xi_interp.sigma8_z(zz), xi_interp.to_1d(zz).sigma8(), rtol=1e-4)


def test_extrap_1d(plot=True):
    if plot:
        from matplotlib import pyplot as plt
    cosmo = Cosmology()

    fo = Fourier(cosmo, engine='eisenstein_hu')
    k = np.logspace(-4, 2, 1000)
    k_extrap = np.logspace(-6, 3, 1000)
    k_eval = k_extrap[1:-1]  # to avoid error with rounding
    pk_interp_callable = fo.pk_interpolator(k=k_extrap, extrap_kmin=k_extrap[0], extrap_kmax=k_extrap[-1]).to_1d(z=0.)
    xi_interp_callable = pk_interp_callable.to_xi()
    pk_interp_tab = PowerSpectrumInterpolator1D(k, pk_interp_callable(k), extrap_kmin=k_extrap[0], extrap_kmax=k_extrap[-1])
    assert np.allclose(pk_interp_tab(k), pk_interp_callable(k), atol=0, rtol=0.1)
    assert np.allclose(pk_interp_tab(k_eval), pk_interp_callable(k_eval), atol=0, rtol=0.1)
    assert np.allclose(pk_interp_tab.extrap_kmin, pk_interp_callable.k[0])
    assert np.allclose(pk_interp_tab.extrap_kmax, pk_interp_callable.k[-1])
    pk_interp_callable(k_eval / 2., bounds_error=False)
    pk_interp_callable(k_eval * 2., bounds_error=False)
    pk_interp_tab(k_eval, bounds_error=True)
    assert np.isnan(pk_interp_tab(k_eval[0] / 2.))
    assert np.isnan(pk_interp_tab(k_eval[-1] * 2))
    #assert np.allclose(pk_interp_tab(k_eval[0] / 2., bounds_error=False), pk_interp_tab(k_extrap[0], bounds_error=False), atol=0.)
    #assert np.allclose(pk_interp_tab(k_eval[-1] * 2., bounds_error=False), pk_interp_tab(k_extrap[-1], bounds_error=False), atol=0.)
    with pytest.raises(ValueError):
        pk_interp_tab(k_eval / 2., bounds_error=True)
    with pytest.raises(ValueError):
        pk_interp_tab(k_eval * 2., bounds_error=True)

    if plot:
        plt.loglog(k_eval, pk_interp_callable(k_eval), label='callable')
        plt.loglog(k_eval, pk_interp_tab(k_eval), label='tab')
        plt.legend()
        plt.show()

    xi_interp_callable = pk_interp_callable.to_xi()
    xi_interp_tab = pk_interp_tab.to_xi()
    s_eval = xi_interp_tab.s
    xi_interp_tab(s_eval, bounds_error=True)
    assert np.isnan(xi_interp_tab(s_eval[0] / 2., bounds_error=False))
    assert np.isnan(xi_interp_tab(s_eval[-1] * 2., bounds_error=False))
    #assert np.allclose(xi_interp_tab(s_eval[0] / 2., bounds_error=False), xi_interp_tab(s_eval[0], bounds_error=False), atol=0.)
    #assert np.allclose(xi_interp_tab(s_eval[-1] * 2., bounds_error=False), xi_interp_tab(s_eval[-1], bounds_error=False), atol=0.)
    with pytest.raises(ValueError):
        xi_interp_tab(s_eval / 2., bounds_error=True)
    with pytest.raises(ValueError):
        xi_interp_tab(s_eval * 2., bounds_error=True)
    assert np.allclose(xi_interp_tab(s_eval), xi_interp_callable(s_eval), rtol=0.1)
    if plot:
        plt.plot(s_eval, s_eval**2 * xi_interp_callable(s_eval), label='callable')
        plt.plot(s_eval, s_eval**2 * xi_interp_tab(s_eval), label='tab')
        plt.xscale('log')
        plt.legend()
        plt.show()

    pk_interp_tab2 = xi_interp_tab.to_pk()
    if plot:
        plt.loglog(k_eval, pk_interp_callable(k_eval), label='callable')
        plt.loglog(k_eval, pk_interp_tab2(k_eval), label='tab')
        plt.legend()
        plt.show()

    assert np.allclose(pk_interp_tab2(k), pk_interp_callable(k), atol=0, rtol=1e-2)


def test_extrap_2d(plot=False):
    if plot:
        from matplotlib import pyplot as plt
    cosmo = Cosmology()

    fo = Fourier(cosmo, engine='eisenstein_hu')
    k = np.logspace(-4, 2, 1000)
    z = np.linspace(0, 4, 10)
    k_extrap = np.logspace(-6, 3, 1000)
    k_eval = k_extrap[1:-1]  # to avoid error with rounding
    z_eval = z
    pk_interp_callable = fo.pk_interpolator(k=k_extrap, z=z, extrap_kmin=k_extrap[0], extrap_kmax=k_extrap[-1])
    pk_interp_tab = PowerSpectrumInterpolator2D(k, z, pk_interp_callable(k, z), extrap_kmin=k_extrap[0], extrap_kmax=k_extrap[-1])
    assert np.allclose(pk_interp_tab(k, z_eval), pk_interp_callable(k, z_eval), atol=0, rtol=0.1)
    assert np.allclose(pk_interp_tab(k_eval, z_eval), pk_interp_callable(k_eval, z_eval), atol=0, rtol=0.1)
    assert np.allclose(pk_interp_tab.extrap_kmin, pk_interp_callable.k[0])
    assert np.allclose(pk_interp_tab.extrap_kmax, pk_interp_callable.k[-1])
    pk_interp_callable(k_eval / 2., z_eval, bounds_error=False)
    pk_interp_callable(k_eval * 2., z_eval, bounds_error=False)
    pk_interp_tab(k_eval, z_eval)
    assert np.isnan(pk_interp_tab(k_eval[0] / 2., z_eval, bounds_error=False)).all()
    assert np.isnan(pk_interp_tab(k_eval[-1] * 2., z_eval, bounds_error=False)).all()
    #assert np.allclose(pk_interp_tab(k_eval[0] / 2., z_eval, bounds_error=False), pk_interp_tab(k_extrap[0], z_eval, bounds_error=False), atol=0.)
    #assert np.allclose(pk_interp_tab(k_eval[-1] * 2., z_eval, bounds_error=False), pk_interp_tab(k_extrap[-1], z_eval, bounds_error=False), atol=0.)
    with pytest.raises(ValueError):
        pk_interp_tab(k_eval / 2., z_eval, bounds_error=True)
    with pytest.raises(ValueError):
        pk_interp_tab(k_eval * 2., z_eval, bounds_error=True)
    with pytest.raises(ValueError):
        pk_interp_tab(k_eval, z_eval * 2., bounds_error=True)
    assert np.isnan(pk_interp_tab(k_eval, z_eval[-1] * 2., bounds_error=False)).all()
    #assert np.allclose(pk_interp_tab(k_eval, z_eval[-1] * 2., bounds_error=False), pk_interp_tab(k_eval, z_eval[-1], bounds_error=False), atol=0.)

    if plot:
        plt.loglog(k_eval, pk_interp_callable(k_eval, z_eval), linestyle='-')
        plt.loglog(k_eval, pk_interp_tab(k_eval, z_eval), linestyle='--')
        plt.show()

    xi_interp_callable = pk_interp_callable.to_xi()
    xi_interp_tab = pk_interp_tab.to_xi()
    s_eval = xi_interp_tab.s
    xi_interp_tab(s_eval, z_eval)
    assert np.isnan(xi_interp_tab(s_eval[0] / 2., z_eval, bounds_error=False)).all()
    assert np.isnan(xi_interp_tab(s_eval[-1] * 2., z_eval, bounds_error=False)).all()
    #assert np.allclose(xi_interp_tab(s_eval[0] / 2., z_eval, bounds_error=False), xi_interp_tab(s_eval[0], z_eval, bounds_error=False), atol=0.)
    #assert np.allclose(xi_interp_tab(s_eval[-1] * 2., z_eval, bounds_error=False), xi_interp_tab(s_eval[-1], z_eval, bounds_error=False), atol=0.)
    with pytest.raises(ValueError):
        xi_interp_tab(s_eval / 2., z_eval, bounds_error=True)
    with pytest.raises(ValueError):
        xi_interp_tab(s_eval * 2., z_eval, bounds_error=True)
    with pytest.raises(ValueError):
        xi_interp_tab(s_eval, z_eval * 2., bounds_error=True)
    assert np.isnan(xi_interp_tab(s_eval, z_eval[-1] * 2., bounds_error=False)).all()
    #assert np.allclose(xi_interp_tab(s_eval, z_eval[-1] * 2., bounds_error=False), xi_interp_tab(s_eval, z_eval[-1], bounds_error=False), atol=0.)

    assert np.allclose(xi_interp_tab(s_eval, z_eval), xi_interp_callable(s_eval, z_eval), rtol=0.1)
    if plot:
        plt.plot(s_eval, s_eval[:, None]**2 * xi_interp_callable(s_eval, z_eval), linestyle='-')
        plt.plot(s_eval, s_eval[:, None]**2 * xi_interp_tab(s_eval, z_eval), linestyle='--')
        plt.xscale('log')
        plt.show()

    pk_interp_tab2 = xi_interp_tab.to_pk()
    if plot:
        plt.loglog(k_eval, pk_interp_callable(k_eval, z_eval), linestyle='-')
        plt.loglog(k_eval, pk_interp_tab2(k_eval, z_eval), linestyle='--')
        plt.show()

    assert np.allclose(pk_interp_tab2(k, z=0.), pk_interp_callable(k, z=0.), atol=0, rtol=1e-2)


def test_jax():

    from jax import jit
    from jax import numpy as jnp

    def test(a):
        k = jnp.logspace(-4, 2, 1000)
        s = jnp.linspace(1., 10., 200)
        interp = PowerSpectrumInterpolator1D(k, a * k)
        interp(k)
        interp.to_xi()(s)
        interp = PowerSpectrumInterpolator1D(k, a * k[:, None][:, [0] * 4])
        interp(k)
        interp.to_xi()(s)
        z = jnp.linspace(0., 1., 10)
        interp2 = PowerSpectrumInterpolator2D(k, z, a * k[:, None] * (1. + z))
        interp2(k, z)
        interp2.to_xi()(s, z)
        return interp.sigma8(), interp2.sigma8_z(z)

    test(2.)
    test = jit(test)
    print(test(2.))


def test_nan():
    k = np.logspace(-4, 2, 1000)
    pk = k**2
    pk[:2] *= -1
    # scipy's CubicSpline naturally raises ValueError when input NaN, behaviour that we avoid here
    interp = PowerSpectrumInterpolator1D(k, pk)
    assert np.isnan(interp(k)).all()
    z = np.linspace(0., 2., 4)
    interp = PowerSpectrumInterpolator2D(k, z, pk[..., None][..., [0] * len(z)])
    assert np.isnan(interp(k, z=1.)).all()


def test_gradient():
    """Forward- and reverse-mode derivatives agree inside the bounds, also when points outside the bounds are evaluated and dropped."""
    import jax
    from jax import numpy as jnp
    from cosmoprimo.jax import Interpolator1D

    k, z = np.geomspace(1e-3, 10., 64), np.linspace(0., 2., 8)
    pk = k[:, None]**-1.5 * (1. + z)
    k_in = jnp.geomspace(1e-2, 1., 5)
    k_out = jnp.concatenate([k_in, jnp.array([1e4])])

    def drop_nan(value):
        return jnp.where(jnp.isnan(value), 0., value).sum()

    functions = {'Interpolator1D': lambda amplitude, k_eval: drop_nan(Interpolator1D(k, amplitude * pk[:, 0], k=3)(k_eval)),
                 'PowerSpectrumInterpolator1D': lambda amplitude, k_eval: drop_nan(PowerSpectrumInterpolator1D(k, amplitude * pk[:, 0])(k_eval)),
                 'PowerSpectrumInterpolator2D': lambda amplitude, k_eval: drop_nan(PowerSpectrumInterpolator2D(k, z, amplitude * pk)(k_eval, 0.5))}
    for name, function in functions.items():
        for k_eval in [k_in, k_out]:
            # The spectra are proportional to the amplitude.
            expected = function(1., k_eval)
            for derivative in [jax.jacfwd, jax.grad, lambda function: jax.jit(jax.grad(function))]:
                assert np.allclose(derivative(function)(1., k_eval), expected, rtol=1e-6), name

    def sigma8(amplitude):
        return PowerSpectrumInterpolator2D(k, z, amplitude * pk).sigma8_z(0.5)

    assert np.allclose(jax.grad(sigma8)(1.), sigma8(1.) / 2., rtol=1e-6)


def test_too_few_nodes_for_a_cubic():
    """A cubic spline needs four nodes; with fewer, the interpolator falls back to linear.

    An emulated cosmology reaches this: a redshift axis is as short as the requirement asks for,
    and two z nodes used to send a cubic build into the solver, which on a GPU took cuSPARSE's
    tridiagonal kernel down (jaxlib/gpu/sparse_kernels.cc, no python-level error).
    """
    for size in [2, 3, 4]:
        x = np.linspace(0.1, 0.4, size)
        y = 1. + 2. * x
        interp = PowerSpectrumInterpolator1D(x, y, interp_order_k=3, extrap_kmin=0.05, extrap_kmax=1.)
        assert np.allclose(interp(x), y, rtol=1e-9)
        z = np.linspace(0., 1., size)
        pk = y[:, None] * (1. + z)[None, :]
        interp2d = PowerSpectrumInterpolator2D(x, z, pk, interp_order_k=3, interp_order_z=3,
                                               extrap_kmin=0.05, extrap_kmax=1.)
        assert np.allclose(interp2d(x, z), pk, rtol=1e-9)


def test_splines_match_scipy():
    """The jax splines give scipy's values and derivatives, over fixed and traced knots, beyond both ends in 1D."""
    pytest.importorskip('jax')
    import jax
    from jax import numpy as jnp
    from scipy.interpolate import CubicHermiteSpline, CubicSpline, RectBivariateSpline, interp1d
    from cosmoprimo.jax import Interpolator1D, Interpolator2D

    rng = np.random.default_rng(42)
    x, y = np.sort(rng.uniform(0., 2., 40)), np.linspace(-1., 1., 12)  # irregular knots
    values = np.sin(3. * x)[:, None] * np.cos(2. * y) + 0.1 * rng.normal(size=(x.size, y.size))
    slopes = np.diff(values, axis=0) / np.diff(x)[:, None]
    expected = {'linear': interp1d(x, values, axis=0, fill_value='extrapolate'), 'cubic2': CubicSpline(x, values, bc_type='not-a-knot'),
                'cubic': CubicHermiteSpline(x, values, np.concatenate([slopes[:1], 0.5 * (slopes[:-1] + slopes[1:]), slopes[-1:]]))}
    xq, options = np.linspace(-0.3, 2.3, 101), dict(extrap=True, assume_sorted=True)
    for method, spline in expected.items():
        for dx in ([0] if method == 'linear' else [0, 1, 2]):
            reference = spline(xq, dx) if dx else spline(xq)

            def evaluate(knots):
                return Interpolator1D(knots, jnp.asarray(values), k=method, **options)(xq, dx=dx)

            assert np.allclose(evaluate(x), reference, rtol=1e-9, atol=1e-9)
            assert np.allclose(jax.jit(evaluate)(x), reference, rtol=1e-9, atol=1e-9)

    xq, yq = np.linspace(x[0], x[-1], 31), np.linspace(y[0], y[-1], 21)
    for order in [1, 3]:
        reference = RectBivariateSpline(x, y, values, kx=order, ky=order, s=0)(xq, yq)

        def evaluate(knots_x, knots_y):
            return Interpolator2D(knots_x, knots_y, jnp.asarray(values), kx=order, ky=order, **options)(xq, yq)

        assert np.allclose(evaluate(x, y), reference, rtol=1e-9, atol=1e-9)
        assert np.allclose(jax.jit(evaluate)(x, y), reference, rtol=1e-9, atol=1e-9)


def test_tridiagonal_solver_of_gpus():
    """The solver of the C2 splines on GPUs, here on any platform: derivatives of scipy for knots of very different widths, and the gradients of jax's own solver."""
    pytest.importorskip('jax')
    import jax
    from jax import numpy as jnp
    from scipy.interpolate import CubicSpline
    from cosmoprimo.jax import _cubic2_system, _solve_tridiagonal

    rng = np.random.default_rng(42)
    for x in [np.linspace(0., 1., 4), np.linspace(0., 1., 33), np.geomspace(1e-4, 10., 300)] + [np.cumsum(10.**rng.uniform(-4., 0., size)) for size in [4, 5, 30, 500]]:
        values = np.stack([np.sin(8. * x / x[-1]), rng.normal(size=x.size)], axis=1)
        reference = CubicSpline(x, values, bc_type='not-a-knot')(x, 1)
        derivatives = _solve_tridiagonal(*(jnp.asarray(array) for array in _cubic2_system(x, values)))
        assert np.allclose(derivatives, reference, rtol=0., atol=1e-9 * np.abs(reference).max())
        gradients = [jax.grad(lambda x, values: jnp.sum(solve(*_cubic2_system(x, values))**2), argnums=(0, 1))(jnp.asarray(x), jnp.asarray(values))
                     for solve in [_solve_tridiagonal, jax.lax.linalg.tridiagonal_solve]]
        for gradient, reference in zip(*gradients):
            assert np.allclose(gradient, reference, rtol=0., atol=1e-8 * np.abs(reference).max())


def test_splines_match_interpax():
    """The jax splines give interpax's values, which they replace: linear, C1 and C2 cubics, 1D and 2D, derivatives, beyond both ends,
    over fixed knots (one product with a matrix for the C2 derivatives) and traced ones (a tridiagonal solve), under jit, vmap and grad."""
    interpax = pytest.importorskip('interpax')
    import jax
    from jax import numpy as jnp
    from cosmoprimo.jax import interp1d, Interpolator1D, Interpolator2D

    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(0., 2., 40))  # irregular knots
    y = np.linspace(-1., 1., 12)
    values = np.sin(3. * x)[:, None] * np.cos(2. * y) + 0.1 * rng.normal(size=(x.size, y.size))
    xq, yq = np.linspace(-0.3, 2.3, 101), np.linspace(-1.2, 1.2, 101)  # beyond both ends
    tolerance = dict(rtol=1e-9, atol=1e-9)
    for method in ['linear', 'cubic', 'cubic2']:
        expected = interpax.interp1d(xq, x, values, method=method, extrap=True)
        assert np.allclose(interp1d(xq, x, values, method=method), expected, **tolerance)
        assert np.allclose(jax.jit(lambda knots: interp1d(xq, knots, values, method=method))(x), expected, **tolerance)
        for dx in [0, 1, 2]:
            expected = interpax.interp1d(xq, x, values, method=method, derivative=dx, extrap=True)
            interpolator = Interpolator1D(jnp.asarray(x), jnp.asarray(values), k=method, extrap=True, assume_sorted=True)
            assert np.allclose(interpolator(xq, dx=dx), expected, **tolerance)
            traced = jax.jit(lambda knots: Interpolator1D(knots, jnp.asarray(values), k=method, extrap=True, assume_sorted=True)(xq, dx=dx))
            assert np.allclose(traced(jnp.asarray(x)), expected, **tolerance)
        expected = interpax.interp2d(xq, yq, x, y, values, method=method, extrap=True)
        interpolator = Interpolator2D(jnp.asarray(x), jnp.asarray(y), jnp.asarray(values), kx=method, ky=method, extrap=True, assume_sorted=True)
        assert np.allclose(interpolator(xq, yq, grid=False), expected, **tolerance)
        traced = jax.jit(lambda knots_x, knots_y: Interpolator2D(knots_x, knots_y, jnp.asarray(values), kx=method, ky=method, extrap=True,
                                                                 assume_sorted=True)(xq, yq, grid=False))
        assert np.allclose(traced(jnp.asarray(x), jnp.asarray(y)), expected, **tolerance)

    # the C2 solve over traced knots, batched and differentiated
    scales = np.array([0.8, 1., 1.3])
    batched = jax.vmap(lambda scale: interp1d(xq, scale * x, values, method='cubic2'))(scales)
    expected = np.stack([interpax.interp1d(xq, scale * x, values, method='cubic2', extrap=True) for scale in scales])
    assert np.allclose(batched, expected, **tolerance)
    gradient = jax.grad(lambda knots, column: jnp.sum(interp1d(xq, knots, column, method='cubic2')**2), argnums=(0, 1))
    expected = jax.grad(lambda knots, column: jnp.sum(interpax.interp1d(xq, knots, column, method='cubic2', extrap=True)**2), argnums=(0, 1))
    for value, reference in zip(gradient(jnp.asarray(x), jnp.asarray(values[:, 0])), expected(jnp.asarray(x), jnp.asarray(values[:, 0]))):
        assert np.allclose(value, reference, rtol=1e-8, atol=1e-8)


if __name__ == '__main__':

    test_splines_match_scipy()
    test_tridiagonal_solver_of_gpus()
    test_splines_match_interpax()
    test_power_spectrum()
    test_correlation_function(plot=False)
    test_extrap_1d(plot=False)
    test_extrap_2d(plot=False)
    test_jax()
    test_nan()
    test_gradient()
    test_too_few_nodes_for_a_cubic()
