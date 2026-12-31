r"""
Engine for the differentiable Einstein-Boltzmann solver DISCO-EB (version 2), and DISCO-CMB for the spectra of the CMB.

DISCO-EB solves the linear perturbations of photons, massless and massive neutrinos, cold dark matter, baryons and a :math:`(w_{0}, w_{a})`
dark energy fluid, with a RECFAST thermal history. DISCO-CMB projects its sources to give the unlensed and lensed spectra of the CMB, and
that of the lensing potential. Non-linear corrections are those of HMcode-2020. All these quantities are differentiable with respect to
the cosmological parameters, in forward mode (``jax.jacfwd``) and in reverse mode (``jax.grad``). In reverse mode, ``jax.jit`` must sit
outside the derivative: ``jax.jit(jax.grad(f))``, not ``jax.grad(jax.jit(f))``.

The solves run in kernels that are compiled for NVIDIA GPUs, AMD GPUs or CPUs, according to the environment variable ``MODAX_TARGET``
('cuda', 'hip' or 'cpu'). The background and the primordial spectrum, which do not call DISCO-EB, run on any device.

References
----------
Hahn et al. 2024, https://arxiv.org/abs/2311.03291
https://github.com/cosmo-sims/DISCO-EB
https://github.com/cosmo-sims/DISCO-CMB
"""

import contextlib
import functools
import warnings

import numpy as np

from .cosmology import (BaseEngine, BaseSection, DefaultBackground, CosmologyInputError,
                        CosmologyComputationError, _compute_rs_cosmomc)
from .eisenstein_hu import Primordial
from .emulators.cosmology import _get_table
from .hmcode import hmcode2020_ratio_from_contrasts, interpolate_hmcode2020_ratio
from .interpolator import PowerSpectrumInterpolator2D
from . import constants, utils
from .jax import numpy as jnp
from .jax import jax, exception, use_jax, interp1d, Interpolator1D, Interpolator2D, Partial


# Atomic masses of H and He4, in atomic mass units, which convert the helium nucleon fraction to the mass fraction (as in camb.bbn).
_M_H = 1.00782503207
_M_HE4 = 4.00260325413

# The standard neutrino-to-photon temperature ratio, which DISCO-EB assumes.
_TNU_OVER_TCMB_STANDARD = (4. / 11.)**(1. / 3.)

# The offset of DISCO-EB's w_DE_0. Its dark energy fluid equations divide by 1 + w, which is zero for w0_fld = -1: the offset keeps the
# fluid away from it. It leaves the derivative with respect to w0_fld unchanged, and changes the matter power spectrum by about 5e-5. With
# a smaller offset (1e-6), the solve of this derivative runs out of steps at large k, and returns wrong values.
_ONE_PLUS_W_EPS = 1e-4

# The extra parameters that set DISCO-EB's model settings.
_MODEL_SETTINGS = {'lmaxg': 'LMAX_G', 'lmaxgp': 'LMAX_POL', 'lmaxr': 'LMAX_NR', 'lmaxnu': 'LMAX_NU', 'nqmax': 'NQMAX'}

# The extra parameters passed to DISCO-EB's solve_eb.
_SOLVER_SETTINGS = ['rtol', 'atol', 'first_step', 'max_steps', 'thermo_weight', 'split_derivatives']

# The quantities kept by the solve of the thermodynamics, on a fine grid of scale factors.
_THERMODYNAMICS_NAMES = ('tau', 'opacity', 'xe', 'Tmat', 'aH', 'rho_b', 'rho_g')

# The redshifts of the reionization, tabulated to find that of a given optical depth, and those of the integral that gives the optical depth.
_Z_REIO = np.linspace(0., 40., 161)
_Z_REIO_DEPTH = np.linspace(0., 60., 2401)

# The fiducial cosmology that shapes the grids of DISCO-CMB, close to Planck's.
_CMB_FIDUCIAL = dict(Omega_m=0.3144, Omega_b=0.04939, H_0=67.32, A_s=2.1e-9, n_s=0.966, T_cmb=2.7255, Y_He=0.2454, N_eff=3.046, z_re=7.7)

# The lensed spectra up to a multipole depend on the lensing potential at larger ones: the number of these.
_ELL_MARGIN = 3000

# The largest wavenumber of the lensing potential, and that above which it is extrapolated, in 1/Mpc, up to the last multipole of DISCO-CMB's
# default grid. They are proportionally larger for larger multipoles.
_K_MAX_LENSING, _K_MAX_LENSING_SOLVED = 20., 6.

# The redshift beyond which the non-linear corrections to the lensing potential are neglected.
_Z_MAX_LENSING_RATIO = 10.

# The redshift window in which the recombination and the baryon drag are searched for.
_Z_SEARCH = (100., 5000.)


def yhe_bbn(omega_b, N_eff=3.044, tau_neutron=880.3):
    r"""
    Return the primordial helium mass fraction from the PArthENoPE fit to Big Bang Nucleosynthesis of the Planck 2015 papers
    (as ``camb.bbn.BBN_fitting_parthenope``).

    Parameters
    ----------
    omega_b : float
        Physical baryon density :math:`\Omega_{b} h^{2}`.

    N_eff : float, default=3.044
        Effective number of relativistic species.

    tau_neutron : float, default=880.3
        Neutron lifetime, in seconds.

    Returns
    -------
    YHe : float
        Primordial helium mass fraction.
    """
    # The fit is written in Delta N_eff relative to 3.046.
    delta_neff = N_eff - 3.046
    Yp = (0.2311 + 0.9502 * omega_b - 11.27 * omega_b**2
          + delta_neff * (0.01356 + 0.008581 * omega_b - 0.1810 * omega_b**2)
          + delta_neff**2 * (-0.0009795 - 0.001370 * omega_b + 0.01746 * omega_b**2))
    Yp *= (tau_neutron / 880.3)**0.728
    # Yp is the helium nucleon fraction, converted here to the mass fraction.
    return -Yp * _M_HE4 / (-Yp * _M_HE4 + 4. * Yp * _M_H - 4. * _M_H)


def _import_discoeb():
    """Return the DISCO-EB (version 2) module."""
    try:
        import discoeb
        from discoeb import solve_eb  # noqa: F401, the version 2 interface
    except ImportError as exc:
        raise CosmologyInputError('Could not import DISCO-EB (version >= 2); install it with "pip install cosmoprimo[discoeb]", '
                                  f'and see doc/user/building.rst for the versions of CUDA. Original error: {exc}') from exc
    return discoeb


def _import_discocmb():
    """Return the DISCO-CMB module."""
    try:
        import discocmb
    except ImportError as exc:
        raise CosmologyInputError(f'Could not import DISCO-CMB; install it with "pip install cosmoprimo[discoeb]". Original error: {exc}') from exc
    return discocmb


def _get_reionization(z, z_reio, helium_fraction, xe=0.):
    r"""
    Return the electrons freed by reionization, per hydrogen nucleus, as in DISCO-EB and CAMB, for ``helium_fraction`` helium nuclei per hydrogen
    nucleus, and ``xe`` free electrons left by recombination.
    """

    def step(x):
        return 0.5 * (1. + jnp.tanh(x))

    first = step(((1. + z_reio)**1.5 - (1. + z)**1.5) / (0.75 * jnp.sqrt(1. + z_reio)))
    return ((1. + helium_fraction - xe) * first + helium_fraction * step((3.5 - z) / 0.5)) * jnp.clip(z_reio, 0., 1.)


@contextlib.contextmanager
def _extend_discocmb(ellmax):
    """
    Context in which the wavenumbers of DISCO-CMB, which are constants of its modules, are those that the spectra up to multipole ``ellmax`` need,
    and in which its projection tables take less memory. It gives the ratio of the largest wavenumber of the temperature and polarization to
    DISCO-CMB's default.
    """
    _import_discocmb()
    from discocmb.grids import _grids
    from discocmb.sources import _component
    # The projection onto multipole ell reads the wavenumbers up to (ell + 2500) / chi_star. The lensed spectra need the unlensed ones 900 multipoles further.
    factor = max((ellmax + 900. + 2500.) / (_grids.L_MAX + 2500.), 1.)
    kmax = factor * _component.K_MAX_CMB
    default_projection_tables = _grids.projection_tables

    def projection_tables(ells, k, tau, *args):
        # DISCO-CMB needs several times the size of the tables, tens of GB, to build them: we build them for a few multipoles at a time, in the memory of the host.
        bessel, bessel_e = np.empty((len(k), len(ells), 3, len(tau))), np.empty((len(k), len(ells), len(tau)))
        for start in range(0, len(ells), 16):
            index = slice(start, start + 16)
            bessel[:, index], bessel_e[:, index] = default_projection_tables(ells[index], k, tau, *args)
        return bessel, bessel_e

    values = {(_component, 'K_MAX_CMB'): kmax, (_grids, 'K_MAX_CMB'): kmax, (_grids, 'LENSING_MODES'): np.geomspace(kmax, factor * _K_MAX_LENSING, 32)[1:],
              (_grids, 'projection_tables'): projection_tables}
    defaults = {(module, name): getattr(module, name) for module, name in values}
    try:
        for (module, name), value in values.items():
            setattr(module, name, value)
        yield factor
    finally:
        for (module, name), value in defaults.items():
            setattr(module, name, value)


@functools.lru_cache(maxsize=4)
def _get_grid(ellmax, lensing, nk):
    """
    Return the wavenumbers, scale factors and projection tables of DISCO-CMB for spectra up to multipole ``ellmax``, lensed if ``lensing``.
    The steps in wavenumber are inversely proportional to ``nk``.
    """
    discoeb, discocmb = _import_discoeb(), _import_discocmb()
    from discocmb.grids import _grids
    # DISCO-CMB's default multipoles, in steps of 40 from 260 on, extended to ellmax. The larger ones only serve the lensing.
    ells = np.append(_grids.ELL_NODES[_grids.ELL_NODES < 2620], np.arange(2620, ellmax, 40))
    ell_last = ellmax
    if lensing:
        ell_last = ellmax + _ELL_MARGIN
        ells = np.append(ells, np.arange(max(ellmax, 2620), ell_last, 80))
    with _extend_discocmb(ellmax) as factor, jax.ensure_compile_time_eval():  # also when the engine is first called in a function that jax is tracing
        fiducial = discoeb.LCDM.from_density_parameters(**_CMB_FIDUCIAL)
        k = _grids.solve_modes(_grids.k_grid(fiducial, n=nk, mode='ode', k_min=_grids.K_MIN, k_max=_grids.K_MAX_CMB))
        # The steps of these wavenumbers increase in the damping tail, up to the period of the acoustic oscillations, 2 pi / r_s = 0.04 / Mpc: we limit them.
        step = 0.005 * 128 / nk
        start = np.flatnonzero((np.diff(k) > step) & (k[:-1] > 0.1))[0]
        k = np.append(k[:start], np.linspace(k[start], k[-1], int(np.ceil((k[-1] - k[start]) / step)) + 1))
        # Derivatives need double precision.
        return discocmb.Grid.from_fiducial(fiducial, k_values=k, ells=np.append(ells[ells < ell_last], ell_last),
                                           extrapolate_above=factor * _K_MAX_LENSING_SOLVED, dtype=jnp.float64)


def _get_spectra(sources, grid, cosmology, primordial, ratio, lensing):
    r"""
    Return the spectra of the CMB, without units, as dictionaries: unlensed, and lensed if ``lensing``.

    Parameters
    ----------
    sources : array of shape (1, 7, nk, na)
        Sources of DISCO-CMB, from DISCO-EB's solve.

    grid : discocmb.Grid
        Grid of the sources.

    cosmology : discoeb.Model
        Cosmology of DISCO-EB.

    primordial : dict
        ``A_s``, ``n_s``, ``alpha_s``, ``beta_s``, ``k_pivot`` (in :math:`\mathrm{Mpc}^{-1}`) and ``h``.

    ratio : Interpolator2D, default=None
        Ratio of the non-linear to the linear matter power spectrum, which multiplies the spectrum of the lensing potential where it is
        calculated with the Limber approximation.

    lensing : bool
        Whether to calculate the lensed spectra.
    """
    discocmb = _import_discocmb()

    def get_primordial(k):
        lnk = jnp.log(k / primordial['k_pivot'])
        return primordial['A_s'] * jnp.exp((primordial['n_s'] - 1. + primordial['alpha_s'] / 2. * lnk + primordial['beta_s'] / 6. * lnk**2) * lnk)

    transfers = discocmb.transfer_functions(sources, grid)
    if ratio is not None:
        # The redshift at each distance of the grid: the conformal time is the last of the sources.
        tau = sources[0, -1, 0]
        z = 1. / jnp.interp(tau[-1] - (grid.tau_save[-1] - grid.tau_save), tau, grid.a_save) - 1.
        transfers = transfers._replace(limber=transfers.limber * interpolate_hmcode2020_ratio(ratio, primordial['h'], grid.operators.k_chi, z))
    cl = discocmb.cmb_power_spectrum(transfers, cosmology, primordial=get_primordial)[0]
    unlensed = {name: getattr(cl, name)[0] for name in ['tt', 'te', 'ee', 'pp']}
    if not lensing:
        return unlensed, None
    cl = discocmb.lensed_spectra(cl, grid)
    return unlensed, {name: getattr(cl, name)[0].at[:2].set(0.) for name in ['tt', 'te', 'ee', 'bb']}


def _cumulative_simpson(values, step):
    """Return the cumulative integral of *values*, sampled with a uniform *step* on an odd number of nodes, at every other node."""
    increments = step / 3. * (values[:-2:2] + 4. * values[1:-1:2] + values[2::2])
    return jnp.concatenate([jnp.zeros(1, dtype=increments.dtype), jnp.cumsum(increments)])


def _depth_to_today(values, step):
    """
    Return the integral of *values* from each other node to the last one (today), sampled as in :func:`_cumulative_simpson`. It is
    accumulated from the last node, so that the late-time depths do not come from the difference of two large numbers.
    """
    increments = step / 3. * (values[:-2:2] + 4. * values[1:-1:2] + values[2::2])
    return jnp.concatenate([jnp.cumsum(increments[::-1])[::-1], jnp.zeros(1, dtype=increments.dtype)])


def _get_matter_contrasts(values):
    """Return the density contrasts of cold dark matter and baryons, and of all matter, from the quantities of DISCO-EB."""
    rho_cb = values['rho_c'] + values['rho_b']
    delta_rho_cb = values['rho_c'] * values['delta_c'] + values['rho_b'] * values['delta_b']
    delta_cb = delta_m = delta_rho_cb / rho_cb
    if 'rho_nu' in values:
        delta_m = (delta_rho_cb + values['delta_rho_nu']) / (rho_cb + values['rho_nu'])
    return {'delta_cb': delta_cb, 'delta_m': delta_m}


class DISCOEBEngine(BaseEngine):
    r"""
    Engine for the differentiable Einstein-Boltzmann solver DISCO-EB (version 2), and DISCO-CMB for the spectra of the CMB.

    It supports :math:`\Lambda\mathrm{CDM}` with a :math:`(w_{0}, w_{a})` dark energy fluid, spatial curvature and ``N_ncdm`` massive
    neutrinos of the same mass. A fluid is solved when ``w0_fld != -1`` or ``wa_fld != 0``, or when either is traced by jax. Its equation of
    state cannot cross :math:`w = -1`: such a cosmology raises a :class:`CosmologyInputError`, or gives NaN spectra when traced.

    Reionization is that of CAMB, for the optical depth ``tau_reio``. It is neglected in the matter power spectra. The only non-linear
    model is ``non_linear='mead2020'``.

    Its extra (precision) parameters are, e.g. ``Cosmology(engine='discoeb', extra_params=dict(nk=512))``:

    - ``nk`` (int, default=400): number of wavenumbers, log-spaced in :math:`\mathrm{Mpc}^{-1}`.
    - ``kmin``, ``kmax`` (float, default=1e-4 and ``kmax_pk``): wavenumber range, in :math:`h/\mathrm{Mpc}`, covered for any :math:`h` in
      ``h_range``.
    - ``h_range`` (tuple, default=(0.2, 1.)): the wavenumbers of DISCO-EB must be fixed numbers, in :math:`\mathrm{Mpc}^{-1}`, while
      :math:`h` may be traced: they range from ``kmin * h_range[0]`` to ``kmax * h_range[1]``.
    - ``z`` (array, default=``z_pk``): redshifts of the power spectrum, to which 0 is added.
    - ``num_thermo`` (int, default=2049): number of scale factors of the thermal history, log-spaced from DISCO-EB's start to today.
    - ``nk_cmb`` (int, default=128): sampling of the sources of the CMB, whose steps in wavenumber are inversely proportional to it.
    - ``rtol``, ``atol``, ``first_step``, ``max_steps``, ``thermo_weight``, ``split_derivatives`` (default=None, DISCO-EB's defaults):
      settings of the solve, see ``discoeb.solve_eb``.
    - ``lmaxg``, ``lmaxgp``, ``lmaxr``, ``lmaxnu``, ``nqmax`` (int, default=None, DISCO-EB's defaults): truncation of the photon
      temperature, photon polarization, massless neutrino and massive neutrino hierarchies, and number of momentum bins of the massive
      neutrinos.
    - ``YHe`` (float, default=None): primordial helium mass fraction. If ``None``, the cosmology's ``YHe`` (from BBN if 'BBN').

    The kernels are compiled when they are first used, which takes minutes, most of all for derivatives: one for each set of parameters
    that jax traces. Those for NVIDIA GPUs are kept on disk; those for CPUs, selected with the environment variable ``MODAX_TARGET=cpu``, are
    compiled again in each session. On a GPU, jax should not preallocate the memory, which the kernels also need: set
    ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` before jax starts.

    References
    ----------
    Hahn et al. 2024, https://arxiv.org/abs/2311.03291
    https://github.com/cosmo-sims/DISCO-EB
    """
    name = 'discoeb'

    _default_extra_params = dict(
        nk=400, kmin=1e-4, kmax=None, h_range=(0.2, 1.), z=None, num_thermo=2049, nk_cmb=128,
        rtol=None, atol=None, first_step=None, max_steps=None, thermo_weight=None, split_derivatives=None,
        lmaxg=None, lmaxgp=None, lmaxr=None, lmaxnu=None, nqmax=None, YHe=None)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._extra_params = extra = {**self._default_extra_params, **self._extra_params}
        # The settings are static: they key the compiled kernels.
        for name in ['nk', 'nk_cmb', 'num_thermo', 'max_steps'] + list(_MODEL_SETTINGS):
            if extra[name] is not None:
                extra[name] = int(extra[name])
        for name in ['kmin', 'rtol', 'atol', 'first_step', 'thermo_weight']:
            if extra[name] is not None:
                extra[name] = float(extra[name])
        if extra['split_derivatives'] is not None:
            extra['split_derivatives'] = bool(extra['split_derivatives'])
        extra['kmax'] = float(self['kmax_pk'] if extra['kmax'] is None else extra['kmax'])
        extra['h_range'] = tuple(float(value) for value in extra['h_range'])
        if extra['kmin'] >= extra['kmax']:
            raise CosmologyInputError(f'discoeb: kmin ({extra["kmin"]}) must be smaller than kmax ({extra["kmax"]})')
        if not 0. < extra['h_range'][0] < extra['h_range'][1]:
            raise CosmologyInputError(f'discoeb: h_range ({extra["h_range"]}) must be increasing and positive')
        # Simpson's rule takes an odd number of nodes.
        extra['num_thermo'] += 1 - extra['num_thermo'] % 2
        # non_linear is a string parameter, hence always concrete.
        if self['non_linear'] and self['non_linear'] != 'mead2020':
            raise CosmologyInputError(f"The non-linear model of engine discoeb is 'mead2020'; here {self['non_linear']!r}")

        def warn(N_ncdm, m_ncdm, T_ncdm_over_cmb, h):
            name = self.__class__.__name__
            if N_ncdm > 1 and not np.allclose(m_ncdm, m_ncdm[0], rtol=1e-3):
                warnings.warn(f'{name} treats the {N_ncdm} massive neutrinos as a single family of mean mass {np.mean(m_ncdm):.4g} eV '
                              f'(sum {np.sum(m_ncdm):.4g} eV); different masses are not supported.')
            if np.any(np.abs(np.asarray(T_ncdm_over_cmb) / _TNU_OVER_TCMB_STANDARD - 1.) > 0.02):
                warnings.warn(f'{name} assumes the standard neutrino temperature T_ncdm = (4/11)^(1/3) T_cmb; the requested '
                              f'T_ncdm_over_cmb={T_ncdm_over_cmb} departs from it.')
            if not extra['h_range'][0] <= h <= extra['h_range'][1]:
                warnings.warn(f'{name}: h={h} is outside h_range={extra["h_range"]}, so the power spectrum does not cover the wavenumbers '
                              f'from kmin={extra["kmin"]} to kmax={extra["kmax"]} h/Mpc; widen h_range.')

        exception(warn, self['N_ncdm'], self['m_ncdm'] if self['N_ncdm'] else [0.],
                  self['T_ncdm_over_cmb'] if self['N_ncdm'] else [_TNU_OVER_TCMB_STANDARD], self['h'])

        # The first guess of A_s is exact if sigma8 is given, since the spectrum is linear in A_s.
        self._A_s = self._get_A_s_fid()
        N_ncdm = int(self['N_ncdm'])
        YHe = extra['YHe']
        if YHe is None:
            YHe = self['YHe']
            if isinstance(YHe, str):  # 'BBN'
                YHe = yhe_bbn(self['omega_b'], N_eff=self['N_eff'])
        # The dark energy fluid is solved unless the cosmology is known to have a cosmological constant.
        w0_fld, wa_fld = self['w0_fld'], self['wa_fld']
        self._fluid = use_jax(w0_fld, wa_fld, tracer_only=True) or not (w0_fld == -1. and wa_fld == 0.)
        self._massive = N_ncdm > 0
        # DISCO-EB's parameters, kept as given (jax tracers included, which makes the spectra differentiable), for its
        # Model.from_density_parameters. Its Omega_m is cold dark matter + baryons (the massive neutrinos are N_mnu and m_nu) and its N_eff
        # the number of massless species (each massive species counts as one). The primordial spectrum, which the solve does not read, is
        # applied by the engine: A_s and n_s are placeholders, without derivative.
        self._discoeb_params = dict(Omega_m=self['Omega_cdm'] + self['Omega_b'], Omega_b=self['Omega_b'], H_0=self['H0'],
                                    Omega_k=self['Omega_k'], T_cmb=self['T_cmb'], Y_He=YHe, N_eff=self['N_eff'] - N_ncdm, A_s=1., n_s=1.)
        if self._massive:
            self._discoeb_params.update(N_mnu=float(N_ncdm), m_nu=self['m_ncdm_tot'] / N_ncdm)
        if self._fluid:
            self._discoeb_params.update(w_DE_0=w0_fld + _ONE_PLUS_W_EPS, w_DE_a=wa_fld, cs2_DE=self['cs2_fld'])
            # 1 + w runs linearly in a, from 1 + w_DE_0 + w_DE_a early on to 1 + w_DE_0 today: it must keep its sign.
            one_plus_w_today = 1. + self._discoeb_params['w_DE_0']
            self._crosses_minus_one = one_plus_w_today * (one_plus_w_today + wa_fld) <= 0.
            if not use_jax(self._crosses_minus_one, tracer_only=True) and self._crosses_minus_one:
                raise CosmologyInputError(f'{self.__class__.__name__} solves a single dark energy fluid, whose equation of state cannot '
                                          f'cross w = -1; w0_fld={w0_fld} and wa_fld={wa_fld} do. Use the class engine (PPF) for this '
                                          'cosmology.')

        # The redshifts of the power spectrum, ascending, with 0. A redshift array given by the user is stored as a list, so that the extra
        # parameters stay serialisable.
        if extra['z'] is not None:
            extra['z'] = np.asarray(extra['z'], dtype='f8').ravel().tolist()
        self._z_pk = np.unique(np.concatenate([[0.], np.asarray(self['z_pk'] if extra['z'] is None else extra['z'], dtype='f8')]))
        # The wavenumbers, in 1/Mpc, fixed numbers whatever h.
        self._kmodes = np.geomspace(extra['kmin'] * extra['h_range'][0], extra['kmax'] * extra['h_range'][1], extra['nk'])
        # The DISCO-EB solutions are computed when first needed.
        self._thermodynamics = None
        self._perturbations = None
        self._z_reio = None

    def _get_cosmology(self, **params):
        """Return the cosmology of DISCO-EB, with the additional parameters ``params``."""
        discoeb = _import_discoeb()
        model = {(False, False): discoeb.LCDM, (True, False): discoeb.LCDM_MNU,
                 (False, True): discoeb.W0WACDM, (True, True): discoeb.W0WACDM_MNU}[self._massive, self._fluid]
        extra = self._extra_params
        model_settings = {setting: extra[name] for name, setting in _MODEL_SETTINGS.items() if extra[name] is not None}
        # The massive neutrino settings are only those of a model with massive neutrinos.
        if not self._massive:
            model_settings = {name: value for name, value in model_settings.items() if name not in ['LMAX_NU', 'NQMAX']}
        try:
            return model.with_settings(**model_settings).from_density_parameters(**self._discoeb_params, **params)
        except ValueError as exc:
            raise CosmologyInputError(f'{self.__class__.__name__}: {exc}') from exc

    def _solve(self, cosmology, kmodes, a, names, **kwargs):
        """
        Return DISCO-EB's quantities *names*, of shape (len(names), nk, na), at the wavenumbers *kmodes* (1/Mpc) and increasing scale factors *a*.
        Other arguments are those of ``discoeb.solve_eb``.
        """
        from modax.device import target
        if target == 'cuda' and jax.default_backend() != 'gpu':
            raise CosmologyComputationError(f'DISCO-EB compiles its solves for an NVIDIA GPU, but jax runs on {jax.default_backend()}. To run them on '
                                            'the CPU, set the environment variable MODAX_TARGET=cpu before starting python.')
        settings = {name: self._extra_params[name] for name in _SOLVER_SETTINGS if self._extra_params[name] is not None}
        if self._fluid:
            # The velocity divergence of the fluid oscillates fast at large k, without effect on the other species: it does not set the time steps.
            kwargs['error_weights'] = {'theta_de': 0., **kwargs.get('error_weights', {})}
        values = _import_discoeb().solve_eb(cosmology, kmodes, a, keep=names, **settings, **kwargs)[0]
        if self._fluid:
            values = jnp.where(self._crosses_minus_one, jnp.nan, values)
        return values

    def _get_z_reio(self):
        r"""
        Return the redshift of reionization, computed once, such that the Thomson optical depth of the electrons that it frees is ``tau_reio``, and the
        number of helium nuclei per hydrogen nucleus.
        """
        if self._z_reio is None:
            from discoeb.components.recombination import AKTHOM_PER_OMEGAB, const_mHe_mH
            YHe, z = self._discoeb_params['Y_He'], _Z_REIO_DEPTH
            helium_fraction = YHe / (const_mHe_mH * (1. - YHe))
            # The optical depth per unit redshift of a fully ionized hydrogen, opacity / (dz / dtau), with the opacity and the Hubble rate in 1/Mpc.
            hubble = self.get_background().hubble_function(z) / (constants.c / 1e3)
            integrand = AKTHOM_PER_OMEGAB * (1. - YHe) * self['omega_b'] * (1. + z)**2 / hubble
            depth = jnp.trapezoid(integrand * _get_reionization(z, _Z_REIO[:, None], helium_fraction), z, axis=-1)

            def check(tau_reio, depth_max):
                if not 0. <= tau_reio <= depth_max:
                    raise CosmologyInputError(f'tau_reio must be between 0 and {depth_max:.3f}, that of a reionization at z = {_Z_REIO[-1]}; here {tau_reio}')

            exception(check, self['tau_reio'], depth[-1])
            self._z_reio = interp1d(self['tau_reio'], depth, _Z_REIO), helium_fraction
        return self._z_reio

    def _get_thermodynamics(self):
        r"""
        Return DISCO-EB's thermal history without reionization, computed once, from a solve of a single super-horizon mode.

        Returns
        -------
        lna : array of shape (num_thermo,)
            Natural logarithm of the scale factors, uniformly spaced from DISCO-EB's start to today.

        thermodynamics : dict
            Conformal time ``tau`` (Mpc), opacity ``opacity`` (1/Mpc), free electron fraction ``xe``, matter temperature ``Tmat`` (K),
            conformal Hubble rate ``aH`` (1/Mpc), baryon and photon densities ``rho_b``, ``rho_g`` (in units of :math:`\omega`), each of
            shape (num_thermo,).
        """
        if self._thermodynamics is None:
            discoeb = _import_discoeb()
            lna = np.linspace(np.log(discoeb.A_START), 0., self._extra_params['num_thermo'])
            # The first scale factor is exactly DISCO-EB's start, where the solve records its initial state.
            a = np.exp(lna)
            a[0], a[-1] = discoeb.A_START, 1.
            values = self._solve(self._get_cosmology(), self._kmodes[:1], a, _THERMODYNAMICS_NAMES)
            self._thermodynamics = (lna, dict(zip(_THERMODYNAMICS_NAMES, values[:, 0])))
        return self._thermodynamics

    def _get_perturbations(self):
        r"""
        Return DISCO-EB's perturbations, computed once.

        Returns
        -------
        kmodes : array of shape (nk,)
            Wavenumbers, in :math:`\mathrm{Mpc}^{-1}`.

        perturbations : dict
            Density contrasts ``delta_*`` (synchronous gauge) and velocity divergences ``theta_*`` (Newtonian gauge), divided by :math:`-a H`
            as in the other engines (on large scales, :math:`\theta = f \delta`), each of shape (nk, nz).

        z : array of shape (nz,)
            Redshifts, ascending.
        """
        if self._perturbations is None:
            names = ['delta_c', 'delta_b', 'theta_b', 'delta_g', 'theta_g', 'delta_rho_ur', 'delta_rho_streaming_ur', 'momentum_ur',
                     'rho_ur', 'rho_c', 'rho_b', 'alpha', 'aH']
            if self._massive:
                names += ['delta_rho_nu', 'momentum_nu', 'rho_nu', 'pressure_nu']
            if self._fluid:
                names += ['delta_de', 'theta_de']
            # DISCO-EB takes increasing scale factors (descending redshifts); the result is put back in ascending z.
            values = self._solve(self._get_cosmology(), self._kmodes, 1. / (1. + self._z_pk[::-1]), tuple(names))
            values = dict(zip(names, values[..., ::-1]))
            # The velocity divergences go from the synchronous to the Newtonian gauge (Ma & Bertschinger 1995, eq. 27b), as in CLASS.
            shift = values['alpha'] * self._kmodes[:, None]**2
            rho_cb = values['rho_c'] + values['rho_b']
            momentum_cb = values['rho_b'] * values['theta_b']
            perturbations = _get_matter_contrasts(values)
            perturbations.update(theta_cb=momentum_cb / rho_cb + shift,
                                 delta_cdm=values['delta_c'], theta_cdm=shift, delta_b=values['delta_b'], theta_b=values['theta_b'] + shift,
                                 delta_g=values['delta_g'], theta_g=values['theta_g'] + shift,
                                 delta_ur=(values['delta_rho_ur'] + values['delta_rho_streaming_ur']) / values['rho_ur'],
                                 theta_ur=values['momentum_ur'] / (4. / 3. * values['rho_ur']) + shift)
            if self._massive:
                rho_plus_p_ncdm = values['rho_nu'] + values['pressure_nu']
                perturbations.update(theta_m=(momentum_cb + values['momentum_nu']) / (rho_cb + rho_plus_p_ncdm) + shift,
                                     delta_ncdm=values['delta_rho_nu'] / values['rho_nu'],
                                     theta_ncdm=values['momentum_nu'] / rho_plus_p_ncdm + shift)
            else:
                perturbations['theta_m'] = perturbations['theta_cb']
            if self._fluid:
                perturbations.update(delta_fld=values['delta_de'], theta_fld=values['theta_de'] + shift)
            perturbations = {name: -value / values['aH'] if name.startswith('theta_') else value for name, value in perturbations.items()}
            self._perturbations = (self._kmodes, perturbations, self._z_pk)
        return self._perturbations


class Background(DefaultBackground):
    r"""
    Background quantities, from :class:`DefaultBackground`, which solves the same Friedmann equations as DISCO-EB
    (:math:`\Lambda\mathrm{CDM}` with :math:`(w_{0}, w_{a})` dark energy, curvature and massive neutrinos).
    """


@utils.addproperty('rs_drag', 'z_drag', 'z_star', 'rs_star', 'theta_star', 'YHe', 'tau_reio', 'z_reio')
class Thermodynamics(BaseSection):
    r"""
    Thermodynamics from DISCO-EB's RECFAST thermal history: the recombination redshift (Thomson optical depth of 1, with that of reionization,
    as for CLASS), the baryon drag redshift (drag depth of 1, without reionization), and the comoving sound horizon at them.
    """

    def __init__(self, engine):
        super().__init__(engine)
        self._h = engine['h']
        lna, thermodynamics = engine._get_thermodynamics()
        step = lna[1] - lna[0]
        aH, opacity, xe = (thermodynamics[name] for name in ['aH', 'opacity', 'xe'])
        # DISCO-EB's thermal history is without reionization, which is added here as DISCO-EB does for the CMB.
        self._z_reio, helium_fraction = engine._get_z_reio()
        self._tau_reio = engine['tau_reio']
        xe_total = xe + _get_reionization(np.expm1(-lna), self._z_reio, helium_fraction, xe=xe)
        # The acoustic sound speed is that of the baryon-photon fluid, c_s^2 = 1 / (3 (1 + R)) with R = 3 rho_b / (4 rho_g). DISCO-EB's
        # cs2 is the baryon thermal sound speed of the baryon Euler equation, a different quantity.
        R = 0.75 * thermodynamics['rho_b'] / thermodynamics['rho_g']
        cs = 1. / jnp.sqrt(3. * (1. + R))
        # The integrals are in ln a, d tau / d ln a = 1 / aH, on every other node. The comoving sound horizon (Mpc) starts from c_s tau at
        # DISCO-EB's start, deep in the radiation era. The Thomson optical depth and the drag depth (integral of opacity / R) are to today.
        self._lna_grid = lna[::2]
        self._rs_grid = (cs[0] * thermodynamics['tau'][0] + _cumulative_simpson(cs / aH, step)) * self._h
        self._kappa_grid = _depth_to_today(opacity * xe_total / xe / aH, step)
        self._kappa_drag_grid = _depth_to_today(opacity / (R * aH), step)
        self._lna_all, self._xe_grid, self._Tb_grid = lna, xe_total, thermodynamics['Tmat']
        # The depths decrease with a, strictly in the window around recombination, where log(depth) is smooth in ln a.
        z_grid = np.expm1(-self._lna_grid)
        window = (z_grid > _Z_SEARCH[0]) & (z_grid < _Z_SEARCH[1])
        kappa, kappa_drag = self._kappa_grid[window], self._kappa_drag_grid[window]

        def check(kappa_first, kappa_last, kappa_drag_first, kappa_drag_last):
            if not (kappa_first > 1. > kappa_last and kappa_drag_first > 1. > kappa_drag_last):
                raise CosmologyComputationError('Could not locate the recombination or the baryon drag (depth of 1) in the thermal '
                                                'history.')

        exception(check, kappa[0], kappa[-1], kappa_drag[0], kappa_drag[-1])
        lna_star, lna_drag = (interp1d(jnp.zeros(()), -jnp.log(depth), self._lna_grid[window]) for depth in (kappa, kappa_drag))
        self._z_star, self._z_drag = jnp.expm1(-lna_star), jnp.expm1(-lna_drag)
        self._rs_star, self._rs_drag = (interp1d(lna_at, self._lna_grid, self._rs_grid) for lna_at in (lna_star, lna_drag))
        ba = engine.get_background()
        self._theta_star = self._rs_star / ba.comoving_transverse_distance(self._z_star)
        self._YHe = engine._discoeb_params['Y_He']
        # The sound horizon angle of CosmoMC's approximation is computed once, so that the section holds no reference to the engine.
        rs_cosmomc, z_star_cosmomc = _compute_rs_cosmomc(ba.Omega0_b * ba.h**2, ba.Omega0_m * ba.h**2, ba.hubble_function)
        self._theta_cosmomc = rs_cosmomc * ba.h / ba.comoving_transverse_distance(z_star_cosmomc)

    @property
    def theta_cosmomc(self):
        r"""Sound horizon angle :math:`r_{s}/D_{M}(z_{*})` of CosmoMC's approximation, unitless."""
        return self._theta_cosmomc

    @utils.flatarray()
    def x_e(self, z):
        r"""Free electron fraction :math:`x_{e}` at redshift ``z``."""
        return jnp.interp(-jnp.log1p(z), self._lna_all, self._xe_grid)

    @utils.flatarray()
    def rs(self, z):
        r"""Comoving sound horizon at redshift ``z``, in :math:`\mathrm{Mpc}/h`."""
        return interp1d(-jnp.log1p(z), self._lna_grid, self._rs_grid)

    @utils.flatarray()
    def kappa(self, z):
        r"""Thomson optical depth from ``z`` to today, unitless."""
        return jnp.interp(-jnp.log1p(z), self._lna_grid, self._kappa_grid)

    @utils.flatarray()
    def T_b(self, z):
        r"""Baryon temperature at redshift ``z``, in K, without the heating by reionization."""
        return jnp.interp(-jnp.log1p(z), self._lna_all, self._Tb_grid)


class Transfer(BaseSection):
    r"""
    Matter transfer function, from DISCO-EB's linear perturbations, normalised to unity on large scales as for the other engines:

    .. math::

        T(k) = \frac{\delta_{m}(k) / k^{2}}{\lim_{k \to 0} \delta_{m}(k) / k^{2}}
    """

    def __init__(self, engine):
        super().__init__(engine)
        self._h = engine['h']
        self._k_deb, perturbations, self._z = engine._get_perturbations()  # k in 1/Mpc, ascending
        self._delta_m = perturbations['delta_m']  # (nk, nz)
        # The normalisation is delta_m / k^2 at the smallest k (super-horizon), at each redshift.
        self._norm = self._delta_m[0, :] / self._k_deb[0]**2

    def transfer_k(self, k, z=0.):
        r"""
        Return the matter transfer function, normalised to unity on large scales.

        Parameters
        ----------
        k : array_like
            Wavenumbers, in :math:`h/\mathrm{Mpc}`.

        z : float, default=0
            Redshift, the nearest of the computed ones being taken.

        Returns
        -------
        transfer : array
            Matter transfer function.
        """
        k_deb = self._np.asarray(k, dtype='f8') * self._h
        iz = np.argmin(np.abs(self._z - z))
        # The logarithm of the transfer function is smooth in log(k), contrary to delta_m, which goes as k^2 on large scales.
        log_transfer = Interpolator1D(self._k_deb, self._np.log(self._delta_m[:, iz] / self._k_deb**2 / self._norm[iz]), interp_x='log', extrap=True)
        # The transfer function is 1 at k = 0; the inner where keeps the derivative finite there.
        positive = k_deb > 0.
        return self._np.where(positive, self._np.exp(log_transfer(self._np.where(positive, k_deb, 1.))), 1.)


class Fourier(BaseSection):
    r"""
    Fourier-space quantities, from DISCO-EB's linear perturbations: the power spectra of the density and velocity divergence of
    each species, and their cross-spectra, from which :math:`\sigma_{8}` and :math:`\sigma(r, z)` follow.
    """

    def __init__(self, engine):
        super().__init__(engine)
        self._engine = engine
        self._h = engine['h']
        self._k_deb, self._perturbations, self._z = engine._get_perturbations()  # k in 1/Mpc; each perturbation of shape (nk, nz)
        # The primordial factor 2 pi^2 P_R(k) / k^3, in (Mpc/h)^3, with the amplitude that gives sigma8, if it is an input.
        self._primordial_pk = 2. * np.pi**2 * engine.get_primordial().pk_k(self._k_deb / self._h) / self._k_deb**3
        self._pk_interpolators = {}
        self._non_linear_ratio = None

    def table(self, non_linear=False, of='delta_m'):
        r"""
        Return the power spectrum table, in :math:`(\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        non_linear : bool, default=False
            Whether to multiply the linear power spectrum by the ratio of HMcode-2020 for matter, if requested in parameters with
            ``non_linear='mead2020'``.

        of : string, tuple, default='delta_m'
            Perturbed quantity (or pair, for the cross-spectrum).

        Returns
        -------
        k : array
            Wavenumbers, in :math:`h/\mathrm{Mpc}`.

        z : array
            Redshifts.

        pk : array
            Power spectrum, of shape ``(len(k), len(z))``.
        """
        if non_linear and not self._engine['non_linear']:
            raise CosmologyInputError("For the non-linear power spectrum, set non_linear to 'mead2020'")
        of = [of] if isinstance(of, str) else list(of)
        for name in of:
            if name not in self._perturbations:
                raise CosmologyInputError(f'discoeb does not provide "{name}" for this cosmology; available quantities are '
                                          f'{sorted(self._perturbations)}')
        # The auto-spectrum of of[0], or the cross-spectrum of of[0] and of[1].
        first, second = (self._perturbations[name] for name in (of + of)[:2])
        k, pk = self._k_deb / self._h, self._primordial_pk[:, None] * first * second
        if non_linear:
            if self._non_linear_ratio is None:  # it is the same for all perturbed quantities
                # HMcode takes fixed wavenumbers in h/Mpc.
                k_hmcode = np.geomspace(self._engine._extra_params['kmin'], self._engine._extra_params['kmax'], 512)
                contrasts = {name: Interpolator1D(self._k_deb, self._perturbations[name], interp_x='log', extrap=True)(k_hmcode * self._h) for name in ['delta_m', 'delta_cb']}
                ratio = Interpolator1D(k_hmcode, hmcode2020_ratio_from_contrasts(k_hmcode, self._z, contrasts, self._engine), interp_x='log', extrap=True)
                self._non_linear_ratio = ratio(jnp.clip(k, k_hmcode[0], k_hmcode[-1]))
            pk = pk * self._non_linear_ratio
        return k, self._z, pk

    def pk_interpolator(self, non_linear=False, of='delta_m', **kwargs):
        r"""
        Return a :class:`PowerSpectrumInterpolator2D` instance.

        Parameters
        ----------
        non_linear : bool, default=False
            Whether to return the non-linear power spectrum, see :meth:`table`.

        of : string, tuple, default='delta_m'
            Perturbed quantity (or pair, for the cross-spectrum), e.g. ``delta_m``, ``delta_cb``, ``('delta_cb', 'theta_cb')``.

        kwargs : dict
            Arguments for :class:`PowerSpectrumInterpolator2D`.

        Returns
        -------
        PowerSpectrumInterpolator2D
        """
        key = (bool(non_linear), tuple([of] if isinstance(of, str) else of), tuple(sorted((name, str(value)) for name, value in kwargs.items())))
        if key not in self._pk_interpolators:
            ka, za, pka = self.table(non_linear=non_linear, of=of)
            # A table at a single redshift has no growth along z, and PowerSpectrumInterpolator2D then needs a growth_factor_sq: a constant
            # unit growth makes the evaluation at that redshift exact.
            if za.size == 1 and 'growth_factor_sq' not in kwargs:
                kwargs['growth_factor_sq'] = Partial(self._np.ones_like)
            # The absolute value is for the cross-spectra, as in the other engines.
            self._pk_interpolators[key] = PowerSpectrumInterpolator2D(ka, za, self._np.abs(pka), **kwargs)
        return self._pk_interpolators[key]

    def pk_kz(self, k, z, non_linear=False, of='delta_m'):
        r"""Return the power spectrum at ``k`` (in :math:`h/\mathrm{Mpc}`) and ``z``, in :math:`(\mathrm{Mpc}/h)^{3}`."""
        return self.pk_interpolator(non_linear=non_linear, of=of)(k, z=z)

    def sigma_rz(self, r, z, of='delta_m', **kwargs):
        r"""Return the r.m.s. of ``of`` perturbations in spheres of ``r`` (in :math:`\mathrm{Mpc}/h`)."""
        return self.pk_interpolator(non_linear=False, of=of, **kwargs).sigma_rz(r, z)

    def sigma8_z(self, z, of='delta_m'):
        r"""Return the r.m.s. of ``of`` perturbations in spheres of :math:`8\,\mathrm{Mpc}/h`."""
        return self.sigma_rz(8., z, of=of)

    @property
    def sigma8_m(self):
        r"""Current r.m.s. of matter perturbations in spheres of :math:`8\,\mathrm{Mpc}/h`."""
        return self.sigma8_z(0., of='delta_m')

    @property
    def sigma8_cb(self):
        r"""Current r.m.s. of cold dark matter + baryon perturbations in spheres of :math:`8\,\mathrm{Mpc}/h`."""
        return self.sigma8_z(0., of='delta_cb')


class Harmonic(BaseSection):
    r"""
    Power spectra of the CMB, without units, from DISCO-CMB, up to ``ellmax_cl``: dictionaries of arrays that start at :math:`\ell = 0`.
    The universe must be flat.

    The spectra of the lensing potential include the non-linear corrections of HMcode-2020 with ``non_linear='mead2020'``. Its cross-spectra with
    temperature and polarization, 'tp' and 'ep', are not calculated: they are 0.
    """

    def __init__(self, engine):
        super().__init__(engine)
        if set(engine['modes']) != {'s'}:
            raise CosmologyInputError(f'Engine discoeb only has scalar modes; here modes = {engine["modes"]}')
        if use_jax(engine['Omega_k'], tracer_only=True) or engine['Omega_k'] != 0.:
            raise CosmologyInputError('Engine discoeb assumes a flat universe for the spectra of the CMB')
        self.ellmax_cl, lensing = int(engine['ellmax_cl']), bool(engine['lensing'])
        discocmb = _import_discocmb()
        grid, cosmology = _get_grid(self.ellmax_cl, lensing, engine._extra_params['nk_cmb']), engine._get_cosmology(z_re=engine._get_z_reio()[0])
        names = sources = tuple(discocmb.LineOfSightSources.keep)
        if engine['non_linear']:
            names += ('delta_c', 'delta_b', 'rho_c', 'rho_b') + (('delta_rho_nu', 'rho_nu') if engine._massive else ())
        with _extend_discocmb(self.ellmax_cl):  # the tolerance of the solve depends on the wavenumbers
            values = engine._solve(cosmology, grid.k_values, grid.a_save, names, extra=(discocmb.LineOfSightSources,), error_weights=discocmb.error_weights(type(cosmology)))
        h, ratio = engine['h'], None
        if engine['non_linear']:
            # The ratio at the scale factors of the solve closest to 17 ones that are uniform in ln a.
            index = np.abs(np.log(grid.a_save) + np.linspace(0., np.log1p(_Z_MAX_LENSING_RATIO), 17)[:, None]).argmin(axis=-1)
            z, k = 1. / grid.a_save[index] - 1., np.geomspace(1e-4, grid.layout.k_lensing[-1], 320)  # in h/Mpc
            contrasts, lnk, nsolved = {}, np.log(grid.layout.k_lensing), len(grid.k_values)
            for name, value in _get_matter_contrasts(dict(zip(names, values))).items():
                value = value[:, index]
                # Beyond the wavenumbers of the solve, the contrasts are linear in ln k.
                slope = (value[-1] - value[-2]) / (lnk[nsolved - 1] - lnk[nsolved - 2])
                value = jnp.concatenate([value, value[-1] + slope * (lnk[nsolved:, None] - lnk[nsolved - 1])])
                contrasts[name] = Interpolator1D(grid.layout.k_lensing, value, interp_x='log', extrap=True)(k * h)
            ratio = Interpolator2D(k, 1. + z, hmcode2020_ratio_from_contrasts(k, z, contrasts, engine), interp_x='log', interp_y='log')
        primordial = {'A_s': engine.get_primordial().A_s, 'h': h} | {name: engine[name] for name in ['n_s', 'alpha_s', 'beta_s', 'k_pivot']}
        self._unlensed, self._lensed = jax.jit(_get_spectra, static_argnames='lensing')(values[None, :len(sources)], grid, cosmology, primordial, ratio, lensing=lensing)

    def unlensed_cl(self, ellmax=-1):
        r"""Return unlensed :math:`C_{\ell}` ['tt', 'ee', 'bb', 'te'], unitless."""
        return _get_table(self, self._unlensed, ['tt', 'ee', 'bb', 'te'], ellmax)

    def lens_potential_cl(self, ellmax=-1):
        r"""Return potential :math:`C_{\ell}` ['pp', 'tp', 'ep'], unitless; 'tp' and 'ep' are 0."""
        if self._lensed is None:
            raise CosmologyInputError('For the lensing potential, set lensing to True')
        return _get_table(self, self._unlensed, ['pp', 'tp', 'ep'], ellmax)

    def lensed_cl(self, ellmax=-1):
        r"""Return lensed :math:`C_{\ell}` ['tt', 'ee', 'bb', 'te'], unitless."""
        if self._lensed is None:
            raise CosmologyInputError('For the lensed spectra, set lensing to True')
        return _get_table(self, self._lensed, ['tt', 'ee', 'bb', 'te'], ellmax)
