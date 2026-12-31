"""Tests for the DISCO-EB engine.

The DISCO-EB engine wraps DISCO-EB (version 2) and DISCO-CMB, whose solves run on a GPU, or on a CPU with the environment variable
MODAX_TARGET=cpu: the tests that solve are skipped otherwise. The other tests check the engine's wiring, which runs anywhere.

The first solve of a model compiles its kernels (minutes for the derivatives), which DISCO-EB caches on disk. The settings below are kept
small (``nk``) and shared between tests, so that the same kernels serve the whole session.
"""

import importlib.util
import os

import numpy as np
import pytest

from cosmoprimo import Cosmology, CosmologyInputError, CosmologyComputationError
from cosmoprimo.discoeb import DISCOEBEngine, yhe_bbn


try:
    import jax
    _HAS_JAX = True
except ImportError:
    _HAS_JAX = False

_HAS_DISCOEB = importlib.util.find_spec('discoeb') is not None
_CAN_SOLVE = _HAS_JAX and (jax.default_backend() == 'gpu' or os.environ.get('MODAX_TARGET') == 'cpu')

requires_discoeb = pytest.mark.skipif(
    not (_HAS_DISCOEB and _CAN_SOLVE),
    reason='the DISCO-EB engine requires DISCO-EB (version 2), jax, and a GPU or MODAX_TARGET=cpu')


# Fiducial parameters, close to Planck/DESI (a single massive neutrino family, as DISCO-EB uses).
FID = dict(Omega_cdm=0.25, Omega_b=0.05, h=0.67742, A_s=2.1064e-9, n_s=0.96822,
           m_ncdm=[0.06], N_eff=3.044, T_cmb=2.7255)

#: Common perturbation grid for the Fourier tests.
FOURIER_EXTRA = dict(nk=32, kmin=1e-4, kmax=5., z=[0., 1.])


# --------------------------------------------------------------------------------------------
# Tests that do not run DISCO-EB at all (engine wiring).
# --------------------------------------------------------------------------------------------

def test_registered():
    from cosmoprimo.cosmology import get_engine
    for name in ['discoeb', 'disco_eb', 'disco-eb', 'DISCOEB']:
        assert get_engine(name) is DISCOEBEngine


def test_params_mapping():
    cosmo = Cosmology(engine='discoeb', **FID)
    engine = cosmo.engine
    p = engine._discoeb_params
    h = FID['h']
    # DISCO-EB's Omega_m is cdm + baryon (massive neutrinos are handled through N_mnu, m_nu)
    assert np.isclose(p['Omega_m'], FID['Omega_cdm'] + FID['Omega_b'])
    assert np.isclose(p['Omega_b'], FID['Omega_b'])
    assert np.isclose(p['H_0'], 100. * h)
    assert np.isclose(p['T_cmb'], FID['T_cmb'])
    # the primordial spectrum is the engine's: the solve takes placeholders, without derivative
    assert p['A_s'] == 1. and p['n_s'] == 1.
    assert np.isclose(engine._A_s, FID['A_s'])
    # neutrinos: one degenerate massive family + the remaining massless species
    assert engine._massive and p['N_mnu'] == 1.
    assert np.isclose(p['m_nu'], 0.06)
    assert np.isclose(p['N_eff'], FID['N_eff'] - 1)
    # helium from BBN consistency
    assert 0.24 < p['Y_He'] < 0.26
    # a cosmological constant, no fluid; no curvature
    assert not engine._fluid and 'w_DE_0' not in p
    assert np.isclose(p['Omega_k'], 0.)
    # the wavenumbers, in 1/Mpc, cover kmin to kmax h/Mpc for h in h_range
    extra = engine._extra_params
    assert np.isclose(engine._kmodes[0], extra['kmin'] * extra['h_range'][0])
    assert np.isclose(engine._kmodes[-1], extra['kmax'] * extra['h_range'][1])


def test_fluid():
    cosmo = Cosmology(engine='discoeb', w0_fld=-0.9, wa_fld=0.2, **FID)
    p = cosmo.engine._discoeb_params
    assert cosmo.engine._fluid
    assert np.isclose(p['w_DE_0'], -0.9, rtol=0., atol=2e-4) and p['w_DE_a'] == 0.2
    # a single fluid cannot cross w = -1
    with pytest.raises(CosmologyInputError):
        Cosmology(engine='discoeb', w0_fld=-0.75, wa_fld=-0.85, **FID)


def test_yhe_bbn():
    # BBN helium mass fraction, ~0.245 for Planck baryon density
    assert np.isclose(yhe_bbn(0.0222, N_eff=3.044), 0.2453, atol=2e-3)
    # increases with the baryon density
    assert yhe_bbn(0.024, N_eff=3.044) > yhe_bbn(0.020, N_eff=3.044)


def test_background():
    cosmo = Cosmology(engine='discoeb', **FID)
    ba = cosmo.get_background()
    assert np.isclose(ba.H0, FID['h'] * 100.)
    assert np.isclose(ba.Omega0_b, FID['Omega_b'])
    # distances, growth, age are all provided by the (well-tested) DefaultBackground
    assert ba.comoving_radial_distance(1.) > 0.
    assert 0. < ba.growth_factor(1.) < 1.
    assert 0. < ba.growth_rate(0.) < 1.
    assert 13. < ba.age < 14.5


def test_primordial():
    cosmo = Cosmology(engine='discoeb', **FID)
    pm = cosmo.get_primordial()
    assert np.isclose(pm.A_s, FID['A_s'])
    assert np.isclose(pm.n_s, FID['n_s'])
    assert np.isclose(pm.k_pivot, cosmo['k_pivot'] / FID['h'])
    k = np.logspace(-3, 0, 10)
    assert np.allclose(pm.pk_interpolator()(k), pm.pk_k(k), rtol=1e-3)


def test_non_linear_raises():
    with pytest.raises(CosmologyInputError):
        Cosmology(engine='discoeb', non_linear='mead', **{k: v for k, v in FID.items()})


def test_reionization():
    # the optical depth of CAMB for a reionization at this redshift (Planck 2018 cosmology)
    params = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.12, m_ncdm=0.06, YHe=0.2454)
    pytest.importorskip('discoeb')
    for tau_reio, z_reio in [(0.0544, 7.69), (0., 0.)]:
        engine = Cosmology(engine='discoeb', tau_reio=tau_reio, **params).engine
        assert np.isclose(engine._get_z_reio()[0], z_reio, atol=0.02)
    with pytest.raises(CosmologyInputError):
        Cosmology(engine='discoeb', tau_reio=2., **params).engine._get_z_reio()


@pytest.mark.skipif(_CAN_SOLVE, reason='checks the error without a GPU')
def test_no_gpu_raises():
    with pytest.raises((CosmologyComputationError, CosmologyInputError)):
        Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), **FID).get_fourier()


def test_state_and_clone():
    cosmo = Cosmology(engine='discoeb', extra_params={'nk': 128, 'rtol': 1e-4}, **FID)
    state = cosmo.__getstate__()
    assert state['engine']['name'] == 'discoeb'
    assert state['engine']['extra_params']['nk'] == 128
    new = Cosmology.__new__(Cosmology)
    new.__setstate__(state)
    assert new.engine.name == 'discoeb'
    assert new.engine._extra_params['nk'] == 128
    assert np.isclose(new.engine._discoeb_params['Omega_m'], FID['Omega_cdm'] + FID['Omega_b'])
    clone = cosmo.clone()
    assert clone.engine.name == 'discoeb' and clone.engine._extra_params['nk'] == 128


# --------------------------------------------------------------------------------------------
# Tests running the real DISCO-EB solver.
# --------------------------------------------------------------------------------------------

@requires_discoeb
def test_perturbation_plumbing():
    cosmo = Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), **FID)
    kmodes, perturbations, z = cosmo.engine._get_perturbations()
    assert kmodes.shape == (32,)
    assert np.allclose(z, [0., 1.])
    for name in ['delta_m', 'theta_m', 'delta_cb', 'theta_cb', 'delta_ncdm', 'theta_ncdm', 'delta_g', 'delta_ur']:
        assert perturbations[name].shape == (32, 2)
        assert np.all(np.isfinite(perturbations[name]))
    # on large scales today, the velocity divergence over -aH is f delta, f ~ 0.5
    ratio = perturbations['theta_cb'][:, 0] / perturbations['delta_cb'][:, 0]
    assert np.all((0.4 < ratio[5:20]) & (ratio[5:20] < 0.6))


@requires_discoeb
def test_fourier_units_and_spectra():
    cosmo = Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), **FID)
    h = FID['h']
    fo = cosmo.get_fourier()
    kmodes, perturbations, z = cosmo.engine._get_perturbations()

    ka, za, pka = fo.table(of='delta_m')
    assert np.allclose(ka, kmodes / h)                    # k: 1/Mpc -> h/Mpc
    assert np.allclose(za, z)
    assert np.all(np.isfinite(pka)) and np.all(pka > 0.)

    # interpolating the table at its own nodes reproduces it exactly, and the two public entry
    # points agree
    assert np.allclose(fo.pk_interpolator(of='delta_m')(ka, z=0.), pka[:, 0], rtol=1e-6)
    kk = np.logspace(-2, 0, 8)
    assert np.allclose(fo.pk_interpolator(of='delta_m')(kk, z=0.), fo.pk_kz(kk, z=0., of='delta_m'))

    # sigma(r, z) and sigma8 are wired up and in the right ballpark
    assert np.all(np.isfinite(fo.sigma_rz([8.], [0., 1.], of='delta_m')))
    assert np.isfinite(fo.sigma8_m) and 0.5 < fo.sigma8_m < 1.1
    assert np.isfinite(fo.sigma8_cb) and 0.5 < fo.sigma8_cb < 1.1
    # no fluid without dark energy perturbations
    with pytest.raises(CosmologyInputError):
        fo.table(of='delta_fld')


@requires_discoeb
def test_transfer():
    cosmo = Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), **FID)
    tr = cosmo.get_transfer()
    k = np.logspace(-3, 0.5, 20)
    t = tr.transfer_k(k)
    assert np.all(np.isfinite(t)) and np.all(t > 0.)
    # normalised to unity on the largest scales
    assert np.isclose(tr.transfer_k([1e-4])[0], 1., rtol=1e-3)


@requires_discoeb
def test_sigma8_rescaling():
    # with sigma8 as input, the (linear-in-A_s) spectrum is rescaled to match it exactly
    params = {k: v for k, v in FID.items() if k != 'A_s'}
    cosmo = Cosmology(engine='discoeb', sigma8=0.81, extra_params=dict(FOURIER_EXTRA), **params)
    fo = cosmo.get_fourier()
    assert np.isclose(fo.sigma8_m, 0.81, rtol=1e-5)
    assert np.isclose(cosmo.get_primordial().A_s / cosmo.engine._A_s, cosmo.engine._rsigma8**2)


@requires_discoeb
def test_thermodynamics():
    cosmo = Cosmology(engine='discoeb', **FID)
    th = cosmo.get_thermodynamics()
    # recombination / drag epochs and sound horizon, against the eisenstein_hu engine
    ceh = Cosmology(engine='eisenstein_hu', **FID)
    theh = ceh.get_thermodynamics()
    assert 1050. < th.z_drag < 1090.
    assert 1060. < th.z_star < 1120.
    assert np.isclose(th.rs_drag, theh.rs_drag, rtol=2e-2)
    assert np.isclose(th.rs_drag / cosmo.get_background().rs(th.z_drag), 1., rtol=2e-2)
    assert 0.008 < th.theta_star < 0.011
    # helium is fully ionized today, and once at z = 5
    assert th.x_e(0.) > th.x_e(5.) > 1.05
    assert 1e-4 < th.x_e(20.) < 1e-3 and th.x_e(1100.) > 0.01
    assert np.isclose(th.kappa(50.), cosmo['tau_reio'], rtol=1e-2)


@requires_discoeb
def test_thermodynamics_gradients():
    # The thermodynamics is traceable: its forward-mode derivatives match finite differences.
    base = {name: value for name, value in FID.items() if name != 'Omega_b'}

    def thermodynamics(Omega_b):
        th = Cosmology(engine='discoeb', Omega_b=Omega_b, **base).get_thermodynamics()
        return jax.numpy.stack([th.rs_drag, th.z_drag, th.z_star, th.theta_star, th.theta_cosmomc])

    x = FID['Omega_b']
    g_auto = np.asarray(jax.jacfwd(thermodynamics)(x))
    eps = 1e-4
    g_fd = (np.asarray(thermodynamics(x + eps)) - np.asarray(thermodynamics(x - eps))) / (2 * eps)
    assert np.all(np.isfinite(g_auto)) and np.all(g_auto != 0.)
    assert np.allclose(g_auto, g_fd, rtol=0.05, atol=0.)
    # Rounding errors change the steps of the solve, thus the result, much below its tolerance.
    assert np.allclose(jax.jit(thermodynamics)(x), thermodynamics(x), rtol=1e-6, atol=0.)


@requires_discoeb
def test_fourier_vs_eisenstein_hu():
    # compare DISCO-EB (a full Boltzmann solve) to the Eisenstein & Hu analytic fit, for a
    # massless-neutrino cosmology so that both engines describe the same model.
    params = {k: v for k, v in FID.items() if k != 'm_ncdm'}
    cosmo = Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), **params)
    fo = cosmo.get_fourier()
    fo_eh = Cosmology(engine='eisenstein_hu', **params).get_fourier()
    k = np.logspace(-2.5, 0., 20)
    pk = fo.pk_interpolator(of='delta_m')(k, z=0.)
    pk_eh = fo_eh.pk_interpolator(of='delta_m')(k, z=0.)
    # the analytic EH fit is itself only good to ~10-15% against a Boltzmann code
    assert np.allclose(pk, pk_eh, rtol=0.2)
    assert np.isfinite(fo.sigma8_m) and 0.5 < fo.sigma8_m < 1.1


# --------------------------------------------------------------------------------------------
# Gradients / Jacobians.  The important test is the *interpolated* spectrum, which is what a user
# actually evaluates: it goes through cosmoprimo's own interpolator on top of the solver.  The
# Cosmology (and hence the interpolator) must be built inside the traced function; reusing an
# interpolator built from concrete parameters would naturally give a identically zero derivative.
# --------------------------------------------------------------------------------------------

@requires_discoeb
def test_gradients_real_interpolator():
    base = {name: value for name, value in FID.items() if name != 'Omega_cdm'}
    # Traced and plain values are not interpolated in the same way: this takes enough wavenumbers.
    extra_params = FOURIER_EXTRA | dict(nk=400)

    def pk_interp(k):
        # k is a free vector, built outside the traced function, as a user would build it
        def pk(Omega_cdm):
            cosmo = Cosmology(engine='discoeb', extra_params=extra_params, Omega_cdm=Omega_cdm, **base)
            return cosmo.get_fourier().pk_interpolator(of='delta_m')(k, z=0.)
        return pk

    x = FID['Omega_cdm']
    kq = jax.numpy.geomspace(1e-3, 1., 8)
    g_auto = np.asarray(jax.jacfwd(pk_interp(kq))(x))
    assert np.all(np.isfinite(g_auto))
    assert np.any(g_auto != 0.)
    eps = 3e-3
    g_fd = (np.asarray(pk_interp(kq)(x + eps)) - np.asarray(pk_interp(kq)(x - eps))) / (2 * eps)
    assert np.allclose(g_auto, g_fd, rtol=0.01, atol=0.)


@requires_discoeb
def test_gradients_cosmological_constant():
    # The equations of the dark energy fluid divide by 1 + w: the derivative with respect to w0_fld must hold at w0_fld = -1, up to large k.
    def logpk(w0_fld):
        cosmo = Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), w0_fld=w0_fld, **FID)
        return jax.numpy.log(cosmo.get_fourier().table(of='delta_m')[2])

    gradient, eps = np.asarray(jax.jacfwd(logpk)(-1.)), 0.02
    finite_difference = (np.asarray(logpk(-1. + eps)) - np.asarray(logpk(-1. - eps))) / (2 * eps)
    # The tolerance of the solves makes the finite differences noisy at large k.
    assert np.allclose(gradient, finite_difference, rtol=0.05, atol=0.)


@requires_discoeb
def test_reverse_mode_gradients():
    # Reverse mode integrates a forward sensitivity per parameter (modax.by_forward_mode), so jax.grad equals jax.jacfwd.
    # jax.jit must sit outside jax.grad.
    base = {name: value for name, value in FID.items() if name not in ['Omega_cdm', 'h']}

    def logpk_and_rs_drag(params):
        cosmo = Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), **params, **base)
        pk = cosmo.get_fourier().table(of='delta_m')[2][:, 0]
        return jax.numpy.sum(jax.numpy.log(pk)) + cosmo.get_thermodynamics().rs_drag

    params = dict(Omega_cdm=FID['Omega_cdm'], h=FID['h'])
    g_forward = jax.jacfwd(logpk_and_rs_drag)(params)
    value, g_reverse = jax.jit(jax.value_and_grad(logpk_and_rs_drag))(params)
    # The derivatives take part in the choice of the time steps: the results agree within the tolerance of the solves, 1e-4.
    assert np.allclose(value, logpk_and_rs_drag(params), rtol=1e-5, atol=0.)
    for name in params:
        assert np.isfinite(g_reverse[name]) and g_reverse[name] != 0.
        assert np.allclose(g_reverse[name], g_forward[name], rtol=1e-3, atol=0.)


@requires_discoeb
def test_fluid_crossing_traced_is_nan():
    # Traced, the crossing of w = -1 cannot raise: the spectra are NaN.
    def pk(w0_fld, wa_fld):
        cosmo = Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), w0_fld=w0_fld, wa_fld=wa_fld, **FID)
        return cosmo.get_fourier().table(of='delta_m')[2]

    assert np.all(np.isnan(np.asarray(jax.jit(pk)(-0.75, -0.85))))
    assert np.all(np.isfinite(np.asarray(jax.jit(pk)(-0.9, 0.2))))


@requires_discoeb
def test_non_linear():
    fourier = Cosmology(engine='discoeb', non_linear='mead2020', extra_params=dict(FOURIER_EXTRA), **FID).get_fourier()
    linear, non_linear = (fourier.pk_interpolator(non_linear=non_linear)(np.array([1e-2, 1.]), z=0.) for non_linear in [False, True])
    assert np.isclose(non_linear[0], linear[0], rtol=2e-2) and 3. < non_linear[1] / linear[1] < 10.
    with pytest.raises(CosmologyInputError):
        Cosmology(engine='discoeb', extra_params=dict(FOURIER_EXTRA), **FID).get_fourier().table(non_linear=True)


@requires_discoeb
def test_harmonic():
    pytest.importorskip('discocmb')
    params = dict(FID, m_ncdm=0.06, tau_reio=0.0544, lensing=True, ellmax_cl=2000, non_linear='mead2020')
    harmonic = Cosmology(engine='discoeb', **params).get_harmonic()
    unlensed, lensed, potential = harmonic.unlensed_cl(), harmonic.lensed_cl(), harmonic.lens_potential_cl()
    assert all(table['ell'][-1] == 2000 for table in [unlensed, lensed, potential])
    assert len(harmonic.lensed_cl(ellmax=100)['tt']) == 101
    pytest.importorskip('pyclass')
    reference = Cosmology(engine='class', **(params | dict(ellmax_cl=3000))).get_harmonic()
    ell = np.arange(30, 2001)
    for table, reference_table, names in [(unlensed, reference.unlensed_cl(), ['tt', 'ee']), (lensed, reference.lensed_cl(), ['tt', 'ee', 'bb']),
                                          (potential, reference.lens_potential_cl(), ['pp'])]:
        for name in names:
            assert np.allclose(table[name][ell], reference_table[name][ell], rtol=1e-2), name
    with pytest.raises(CosmologyInputError):  # a curved universe
        Cosmology(engine='discoeb', **(params | dict(Omega_k=0.01))).get_harmonic()


@requires_discoeb
def test_harmonic_gradients():
    pytest.importorskip('discocmb')
    params = {name: value for name, value in FID.items() if name not in ['Omega_cdm', 'm_ncdm']} | dict(lensing=True, ellmax_cl=500)
    ell = np.array([50, 220, 500])

    def lensed_tt(Omega_cdm):
        return Cosmology(engine='discoeb', Omega_cdm=Omega_cdm, **params).get_harmonic().lensed_cl()['tt'][ell] * 1e12

    x, eps = FID['Omega_cdm'], 2e-3
    derivative = jax.jacfwd(lensed_tt)(x)
    assert np.allclose(derivative, (lensed_tt(x + eps) - lensed_tt(x - eps)) / (2 * eps), rtol=0.05)
    # The time steps of the solves, of tolerance 1e-4, differ between the two modes.
    assert np.allclose(jax.jit(jax.jacrev(lensed_tt))(x), derivative, rtol=1e-3)
