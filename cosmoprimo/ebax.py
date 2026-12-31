r"""
Engine for the differentiable Einstein-Boltzmann solver ebax, which runs on CPU and GPU.

ebax solves the linear perturbations of photons, baryons, cold dark matter, massless and massive neutrinos, and :math:`(w_{0}, w_{a})` dark energy,
which may cross :math:`w = -1` (parameterized post-Friedmann prescription), with the thermal history of RECFAST. The engine provides the background, the
thermodynamics, the power spectra of densities and velocities, and those of the CMB. Non-linear corrections are those of HMcode-2020. It has no tensor modes.
All quantities can be batched with ``jax.vmap``, and differentiated once, in reverse mode (``jax.grad``, ``jax.jacrev``) or in forward mode (``jax.jacfwd``).

The universe can be curved, and other models are selected with the parameter ``ebax_model``, see :class:`EbaxEngine`.
"""

import dataclasses
import functools
import warnings

import numpy as np
import ebax
from ebax.background import Background as EbaxBackground
from ebax.grid import LNA
from ebax.harmonic import Sampling
from ebax.interpolation import extrapolate
from ebax.primordial import Primordial as EbaxPrimordial
from ebax.thermodynamics import helium_fraction

from .cosmology import BaseEngine, BaseSection, BaseBackground, CosmologyInputError, CosmologyComputationError, _compute_rs_cosmomc, _GROWTH_ZMAX
from .eisenstein_hu import Primordial
from .emulators.cosmology import _Table
from .hmcode import HMcode2020
from .interpolator import PowerSpectrumInterpolator2D
from . import constants, utils
from .jax import jax, exception, exception_or_nan, use_jax, Interpolator1D, Interpolator2D
from .jax import numpy as jnp


#: Models beyond massive neutrinos and (w0, wa) dark energy, with the default values of their parameters.
MODELS = {name: {parameter: value for parameter, value in model.params.items() if parameter not in ebax.MODELS['base'].params}
          for name, model in ebax.MODELS.items() if name not in ['minimal', 'base', 'curved']}

#: Models where the densities today are not those given by the parameters.
MODELS_WITH_BACKGROUND = ['interacting', 'interacting_thawing', 'decaying', 'early_dark_energy']

#: Models where the growth of matter differs from that of general relativity by the strength of gravity only, see :meth:`Background.gravity`.
MODELS_WITH_GRAVITY = ['propto_omega', 'hill_valley', 'mu_sigma', 'hu_sawicki', 'ndgp', 'bertschinger_zukin', 'bertschinger_zukin_mass', 'growth_index', 'binned']

#: Models where the density of cold dark matter does not decrease as the volume increases, or where dark energy drags it, see :meth:`Background.exchange`.
MODELS_WITH_EXCHANGE = ['interacting', 'interacting_thawing', 'decaying']


def get_wavenumbers(nk, kmin, kmax):
    r"""
    Return ``nk`` wavenumbers from ``kmin`` to ``kmax``, in :math:`\mathrm{Mpc}^{-1}`: uniform in :math:`\ln k`, except around the baryon acoustic
    oscillations, where they are up to 5 times denser.
    """
    lnk = np.linspace(np.log(kmin), np.log(kmax), 10000)
    density = 1. + 4. * np.exp(-0.5 * ((lnk - np.log(0.12)) / 1.2)**2)
    count = np.append(0., np.cumsum(0.5 * (density[1:] + density[:-1])))
    return np.exp(np.interp(np.linspace(0., count[-1], nk), count, lnk))


@functools.lru_cache(maxsize=16)
def _get_engine(model, nk, kmin, kmax, tolerance, precision, clip, ellmax=None, lensing=False, sampling=(), fiducial=(), variations=None):
    """
    Return the engine of ebax for one of its models, and its compiled functions: the solution without the CMB spectra, for cosmological parameters, and these spectra, for a solution.
    The time steps are chosen once, for ebax's fiducial cosmology and variations around it.
    """
    with jax.ensure_compile_time_eval():  # also when the engine is first called in a function that jax is tracing
        engine = ebax.EbaxEngine(dict(fiducial), k=get_wavenumbers(nk, kmin, kmax), ellmax=ellmax, model=model, tolerance=tolerance, precision=precision, clip=clip,
                                 variations=None if variations is None else [dict(variation) for variation in variations], lensing=lensing, sampling=Sampling(**dict(sampling)))
        return engine, jax.jit(functools.partial(engine, harmonic=False)), jax.jit(engine.get_harmonic)


def _interpolate_ratio(ratio, h, k, z):
    r"""
    Return the ratio of the non-linear to the linear power spectrum at wavenumbers ``k`` in :math:`\mathrm{Mpc}^{-1}`, 1 beyond its last redshift.
    The interpolator ``ratio`` is a function of wavenumber in :math:`h/\mathrm{Mpc}` and :math:`1 + z`.
    """
    values = ratio(jnp.clip(k / h, ratio.xmin, ratio.xmax), jnp.broadcast_to(1. + z, k.shape), grid=False)
    return jnp.where(1. + z > ratio.ymax, 1., values)


@functools.lru_cache(maxsize=16)
def _compile_background(model):
    """Return the compiled function that computes the background of ebax for one of its models."""
    return jax.jit(functools.partial(EbaxBackground.compute, model=model))


class EbaxEngine(BaseEngine):
    r"""
    Engine for the differentiable Einstein-Boltzmann solver ebax, on CPU and GPU.

    Cosmological parameters
    -----------------------
    - ``m_ncdm`` can be negative. The energy of neutrinos of mass :math:`-m` is then the opposite of that of neutrinos of mass :math:`m` (Elbers et al. 2024, arXiv:2407.10965),
      with more massless neutrinos such that ``N_eff`` is the same at early times: spectra are continuous through 0. Masses must all have the same sign.
    - ``m_e`` (default=1): mass of the electron at recombination, relative to its usual value.
    - ``ebax_model`` (str, default=''): one of :data:`MODELS`, with its own parameters, in a flat universe:

        - 'propto_omega' (``c_K``, ``c_B``, ``c_M``) and 'hill_valley' (``alpha_K``, ``c_M``, ``tau_M``, ``a_t``, ``braiding_ratio``): Horndeski gravity, with the signs of hi_class;
        - 'mu_sigma' (``mu0``, ``Sigma0``), 'hu_sawicki' (``fR0``, positive, and ``n_fR``) and 'ndgp' (``omega_rc``, that is :math:`c^2 h^2 / (2 r_c H_0)^2`): strengths of gravity that
          depend on time and scale;
        - 'bertschinger_zukin' (``beta_1``, ``lambda_1``, ``exp_s``), 'bertschinger_zukin_mass' (``mu_kinf_BZmass``, ``lambda_a_BZmass``, ``lambda_dS_BZmass``) and 'growth_index' (``gamma_0``,
          ``gamma_a``, ``t_k``): the same, with the parameters of engine isitgr and light deflected as in general relativity. Lengths are in :math:`\mathrm{Mpc}/h`;
        - 'binned' (``mu1`` to ``mu4``, ``Sigma1`` to ``Sigma4``): strengths of gravity in four bins of redshift, of the same width up to ``z_TGR``, with transitions of width ``z_tw``;
        - 'interacting': dark energy that scatters on cold dark matter (``xi_ds``, in b / GeV) and gives it an energy that is, per unit of :math:`\ln a`, the sum of ``dark_exchange`` times
          :math:`\rho_{DE}`, ``dark_exchange_cdm`` times :math:`\rho_{cdm}`, ``dark_exchange_mixed`` times :math:`\rho_{DE} \rho_{cdm} / (\rho_{DE} + \rho_{cdm})`, and of the same
          with ``dark_exchange_H0``, ``dark_exchange_cdm_H0`` and ``dark_exchange_mixed_H0``, times :math:`H_0 / H`. These are models 1, 2, 5, 3, 4 and 6 of isitide;
        - 'interacting_thawing': the same, with the equation of state :math:`w = -1 + (1 + w_0) a^p [(1 + b) / (1 + b a^{-3})]^{1 - p / 3}`, p and b being ``wp`` and ``wb``;
        - 'decaying': a fraction ``decay_fraction`` of cold dark matter decays to massless particles at the rate ``decay_rate``, and massive neutrinos at the rate ``decay_rate_ncdm``, in km/s/Mpc.
          ``omega_cdm`` is what its density would be today without decays, and ``cosmo['Omega_m']`` includes it: ``cosmo.get_background().Omega0_m`` is the actual one;
        - 'early_dark_energy': scalar field of largest fraction ``f_ede`` of the total density, at the redshift ``10**log10_z_c``, of initial value ``theta_i`` in the potential
          :math:`(1 - \cos\theta)^n`, with n = ``n_ede``.

    HMcode-2020 was not calibrated for these models. Growth factors and rates of the background follow the model, in the limit of small
    wavenumbers if the strength of gravity depends on them and none is given.
    The equation of growth is given by ``cosmo.get_background().gravity(z)`` or, for 'interacting', 'interacting_thawing' and 'decaying', by ``cosmo.get_background().exchange(z)``.

    For some values of their parameters, the perturbations of these models have no solution, as they would diverge: if gravity makes the potential :math:`\Phi` repulsive near the horizon,
    e.g. for ``mu0`` > 1 + 2 ``Sigma0``, if the scalar field of Horndeski gravity is unstable, if the density of cold dark matter was negative at early times, or if scattering on dark energy
    amplifies the velocity of cold dark matter, for ``xi_ds`` > 0 with a ``dark_exchange_cdm`` of the sign opposite to 1 + w. By how much a cosmology is outside the domain of validity of
    its model is given by :attr:`violations`, and what happens there is chosen with the extra parameter ``violation``.

    Precision parameters
    --------------------

    Its extra (precision) parameters are, e.g. ``Cosmology(engine='ebax', extra_params={'precision': 'double'})``:

    - ``nk`` (int, default=200): number of wavenumbers.
    - ``kmin``, ``kmax`` (float, default=1e-4 and ``kmax_pk``): range of wavenumbers, in :math:`h/\mathrm{Mpc}`, covered for any :math:`h` in ``h_range``.
    - ``h_range`` (tuple, default=(0.2, 1.)): the wavenumbers of ebax are the same for all cosmologies in :math:`\mathrm{Mpc}^{-1}`:
      they range from ``kmin * h_range[0]`` to ``kmax * h_range[1]``. For other values of :math:`h`, power spectra raise an error, or are nan when jax traces :math:`h`.
    - ``z`` (array, default=``z_pk``): redshifts of the power spectra, to which 0 is added.
    - ``tolerance`` (float, default=1e-3): relative tolerance on the perturbations.
    - ``precision`` (str, default='standard'): 'standard' for single precision, except in tight coupling, or 'double'.
    - ``sampling`` (dict, default={}): precision of the CMB spectra, see ``ebax.harmonic.Sampling``.
    - ``fiducial`` (dict, default={}), ``variations`` (list, default=None): cosmologies for which the time steps are chosen, as parameters of ebax, see ``ebax.EbaxEngine``.
      For most models, the default is enough for any cosmology.
    - ``violation`` (str, default='raise'): outside the domain of validity of the model, 'raise' an error, or give nan when jax traces the parameters; or 'clip', to give the spectra
      of another theory, inside the domain, for a caller that applies this limit itself, with :attr:`violations`.

    With ``lensing=True``, the perturbations are integrated once, for the wavenumbers of the CMB, and interpolated at the ``nk`` ones for the matter power spectra.
    Without it, they are integrated for these ones, and again for the CMB.

    If ``YHe`` is 'BBN', the helium fraction follows a fit to the predictions of nucleosynthesis.
    """
    name = 'ebax'
    _check_ignore = ['m_ncdm']
    _default_cosmological_parameters = dict(m_e=1.) | {name: None for parameters in MODELS.values() for name in parameters}
    _default_calculation_parameters = dict(ebax_model='')
    _default_extra_params = dict(nk=200, kmin=1e-4, kmax=None, h_range=(0.2, 1.), z=None, tolerance=1e-3, precision='standard', sampling={}, fiducial={}, variations=None,
                                 violation='raise')
    #: Wavenumbers [h/Mpc] where the ratio of HMcode-2020 is computed
    _k_hmcode = np.geomspace(1e-4, 100., 512)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        unknown = set(self._extra_params) - set(self._default_extra_params)
        if unknown:
            raise CosmologyInputError(f'Unknown extra parameters {sorted(unknown)} for engine ebax; expected some of {list(self._default_extra_params)}')
        self._extra_params = self._default_extra_params | self._extra_params
        if self._extra_params['violation'] not in ['raise', 'clip']:
            raise CosmologyInputError(f"violation must be 'raise' or 'clip'; here {self._extra_params['violation']!r}")
        if self['non_linear'] and self['non_linear'] != 'mead2020':
            raise CosmologyInputError(f"The non-linear model of engine ebax is 'mead2020'; here {self['non_linear']!r}")
        self._A_s = self._get_A_s_fid()
        N_ncdm = self['N_ncdm']
        params = {'h': self['h'], 'omega_b': self['omega_b'], 'omega_cdm': self['omega_cdm'], 'N_eff': self['N_eff'], 'T_cmb': self['T_cmb'],
                  'YHe': self['YHe'], 'tau_reio': self['tau_reio'], 'm_e': self['m_e']}
        if isinstance(params['YHe'], str):  # 'BBN'
            params['YHe'] = helium_fraction(params['omega_b'], params['N_eff'])
        w0_fld, wa_fld, model = self['w0_fld'], self['wa_fld'], self['ebax_model']
        if model and model not in MODELS:
            raise CosmologyInputError(f'Unknown ebax_model {model!r}; expected one of {list(MODELS)}')
        model_params = {name: self[name] for parameters in MODELS.values() for name in parameters if self[name] is not None}
        unknown = set(model_params) - set(MODELS.get(model, {}))
        if unknown:
            raise CosmologyInputError(f'Parameters {sorted(unknown)} are not those of ebax_model = {model!r}')
        for name in ['lambda_1', 'lambda_a_BZmass', 'lambda_dS_BZmass']:  # lengths, in Mpc for ebax and in Mpc/h here
            if name in model_params:
                model_params[name] = model_params[name] / self['h']
        if model == 'hu_sawicki' and self['fR0'] is not None and not use_jax(self['fR0'], tracer_only=True) and self['fR0'] <= 0.:
            raise CosmologyInputError(f"fR0 is the amplitude of the field, a positive number; here {self['fR0']}")
        # a cosmological constant and a flat universe are only assumed when they are known, i.e. when jax does not trace these parameters
        curved = use_jax(self['Omega_k'], tracer_only=True) or self['Omega_k'] != 0.
        if model and curved:
            raise CosmologyInputError(f'Engine ebax assumes a flat universe for ebax_model = {model!r}')
        minimal = not (N_ncdm or use_jax(w0_fld, wa_fld, tracer_only=True) or w0_fld != -1. or wa_fld != 0.)
        self._ebax_model = model or ('curved' if curved else 'minimal' if minimal else 'base')
        if self._ebax_model != 'minimal':
            params.update(N_ncdm=float(N_ncdm), w0_fld=w0_fld, **model_params)
            if 'wa_fld' in ebax.MODELS[self._ebax_model].params:
                params['wa_fld'] = wa_fld
            elif use_jax(wa_fld, tracer_only=True) or wa_fld != 0.:
                raise CosmologyInputError(f'wa_fld is not a parameter of ebax_model = {model!r}')
        if curved:
            params['omega_k'] = self['Omega_k'] * self['h']**2
        if N_ncdm:
            masses, temperatures = (jnp.asarray(self[name]) for name in ['m_ncdm', 'T_ncdm_over_cmb'])

            def warn(masses, temperatures):
                if not (np.allclose(masses, masses[0], rtol=1e-3) and np.allclose(temperatures, temperatures[0], rtol=1e-3)):
                    warnings.warn(f'Engine ebax gives all massive neutrinos their mean mass and temperature; here m_ncdm = {masses}, T_ncdm_over_cmb = {temperatures}')

            exception(warn, masses, temperatures, level='warning')
            mass = jnp.mean(masses)
            params.update(m_ncdm=jnp.abs(mass), N_ncdm=jnp.where(mass < 0., -1., 1.) * N_ncdm, T_ncdm_over_cmb=jnp.mean(temperatures))
        self._ebax_params = params
        self._solution = self._background = None

    @property
    def violations(self):
        """By how much this cosmology is outside the domain where the perturbations of its model have a solution, 0 inside: ``{'ebax_domain': value}``."""
        return {'ebax_domain': self._get_background().diagnostics.get('violation', jnp.zeros(()))}

    def _get_background(self):
        """Return ebax's background, computed once: that of the solution, if there is one."""
        if self._background is None:
            if self._solution is not None:
                self._background = self._solution.background
            else:
                self._background = _compile_background(self._ebax_model)(ebax.MODELS[self._ebax_model].params | self._ebax_params)
        return self._background

    def _get_solution(self, cmb=False):
        """Return ebax's solution, computed once. With ``cmb``, it includes the wavenumbers of the CMB."""
        if self._solution is None or (cmb and self._solution.interpolator is None):
            extra = self._extra_params
            h_min, h_max = extra['h_range']
            kmax = self['kmax_pk'] if extra['kmax'] is None else extra['kmax']
            options = {'fiducial': tuple(sorted(extra['fiducial'].items()))}
            if extra['variations'] is not None:
                options['variations'] = tuple(tuple(sorted(variation.items())) for variation in extra['variations'])
            if cmb or self['lensing']:
                options |= {'ellmax': int(self['ellmax_cl']), 'lensing': bool(self['lensing']), 'sampling': tuple(sorted(extra['sampling'].items()))}
            self._ebax_engine, solve, self._get_harmonic = _get_engine(self._ebax_model, int(extra['nk']), float(extra['kmin'] * h_min), float(kmax * h_max),
                                                                       float(extra['tolerance']), extra['precision'], extra['violation'] == 'clip', **options)
            self._solution = solve(self._ebax_params)
            if extra['violation'] == 'raise':

                def error(violation):
                    parameters = {name: self[name] for name in MODELS[self['ebax_model']]}
                    raise CosmologyComputationError(f"The perturbations of ebax_model = {self['ebax_model']!r} have no solution for {parameters}: outside its domain by {violation}")

                violation = self.violations['ebax_domain']
                exception_or_nan(violation, violation > 0., error)  # ebax gives nan when jax traces the parameters
        return self._solution

    def _get_hmcode_ratio(self, contrasts, z):
        """
        Return the ratio of the non-linear to the linear matter power spectrum of HMcode-2020, of shape ``(len(self._k_hmcode), len(z))``,
        from the density contrasts 'delta_m' and 'delta_cb', for a unit curvature perturbation, of the same shape.
        """
        factor = (2. * np.pi**2 * self.get_primordial().pk_k(self._k_hmcode) / (self._k_hmcode * self['h'])**3)[:, None]
        pk, pk_cb = (factor * contrasts[name]**2 for name in ['delta_m', 'delta_cb'])
        return HMcode2020(self)(self._k_hmcode, z, pk, pk_cb=pk_cb) / pk


def _get_density(background, name, z):
    """Return the comoving density of the species ``name`` of ebax at redshift ``z``, from the tables of the section ``background``."""
    return background._background.at_z(z, background._densities[name])


class Background(BaseBackground):
    r"""
    Background quantities, from ebax. All massive neutrinos have their mean mass. Massless particles emitted by decays are part of ``rho_ur``, and early dark energy of ``rho_de``.
    """
    def __init__(self, engine):
        super().__init__(engine)
        self._model, self._background = engine['ebax_model'], engine._get_background()
        densities, neutrinos = self._background.densities, self._background.massive_neutrinos
        rho_ncdm, p_ncdm = (neutrinos.density, neutrinos.pressure) if neutrinos is not None else np.zeros((2, len(LNA)))
        # from 4 pi G a^2 rho, in 1/Mpc^2, to comoving densities
        unit = np.exp(LNA) * 2. / 3. / (1e5 / constants.c)**2 / self._h**2 * constants.rho_crit_over_Msunph_per_Mpcph3
        self._densities = {'cdm': unit * densities['cdm'], 'ur': unit * (densities['ur'] + densities.get('dr', 0.)), 'de': unit * (densities['de'] + densities.get('scf', 0.)),
                           'ncdm': unit * rho_ncdm, 'pncdm': unit * p_ncdm}
        if self._model in MODELS_WITH_BACKGROUND:
            today = {name: values[-1] / constants.rho_crit_over_Msunph_per_Mpcph3 for name, values in self._densities.items()}
            self._Omega0_cdm, self._Omega0_ur, self._Omega0_de, self._Omega0_fld, self._Omega0_Lambda = today['cdm'], today['ur'], today['de'], today['de'], 0.
            self._Omega0_ncdm_tot, self._Omega0_pncdm_tot = today['ncdm'], 3. * today['pncdm']
            self._Omega0_ncdm, self._Omega0_pncdm = (jnp.full(self._N_ncdm, total / max(self._N_ncdm, 1)) for total in [self._Omega0_ncdm_tot, self._Omega0_pncdm_tot])
            self._Omega0_r = self._Omega0_g + self._Omega0_ur + self._Omega0_pncdm_tot
            self._Omega0_m = self._Omega0_cdm + self._Omega0_b + self._Omega0_ncdm_tot - self._Omega0_pncdm_tot

    def tree_flatten(self):
        children, aux_data = super().tree_flatten()
        aux_data['_model'] = children[0].pop('_model')
        return children, aux_data

    @utils.flatarray()
    def rho_cdm(self, z):
        return _get_density(self, 'cdm', z)

    @utils.flatarray()
    def rho_ur(self, z):
        return _get_density(self, 'ur', z)

    @utils.flatarray()
    def rho_de(self, z):
        return _get_density(self, 'de', z)

    @utils.flatarray()
    def rho_fld(self, z):
        return _get_density(self, 'de', z) if self._model in MODELS_WITH_BACKGROUND else super().rho_fld(z)

    @utils.flatarray()
    def rho_ncdm(self, z, species=None):
        rho = jnp.tile(_get_density(self, 'ncdm', z) / max(self.N_ncdm, 1), (self.N_ncdm, 1))
        return rho if species is None else rho[species]

    @utils.flatarray()
    def p_ncdm(self, z, species=None):
        p = jnp.tile(_get_density(self, 'pncdm', z) / max(self.N_ncdm, 1), (self.N_ncdm, 1))
        return p if species is None else p[species]

    @utils.flatarray()
    def efunc(self, z):
        return self._background.efunc(z)

    @utils.flatarray()
    def time(self, z):
        return self._background.time(z)

    @property
    def age(self):
        r"""The current age of the Universe, in :math:`\mathrm{Gy}`."""
        return self.time(0.)

    @utils.flatarray()
    def comoving_radial_distance(self, z):
        return self._background.comoving_radial_distance(z) * self._h

    @utils.flatarray()
    def angular_diameter_distance(self, z):
        return self._background.angular_diameter_distance(z) * self._h

    @utils.flatarray()
    def gravity(self, z):
        r"""
        Return the strength of gravity in the equation of growth, relative to general relativity, as the coefficients :math:`(h_{1}, D_{0}, N_{3}, N_{5})` of

        .. math:: \mu(k, z) = h_{1} \frac{D_{0} + N_{5} k^{2}}{D_{0} + N_{3} k^{2}}

        with :math:`k` in :math:`h/\mathrm{Mpc}`, in an array of shape ``(4, len(z))``. In general relativity, they are (1, 1, 0, 0). For 'propto_omega' and 'hill_valley', this is the
        limit where the scalar field does not oscillate, well inside its sound horizon.
        """
        if 'quasi_static' in self._background.diagnostics:
            h1, D0, N3, N5 = jax.vmap(functools.partial(self._background.at_z, z))(self._background.diagnostics['quasi_static'])
            return jnp.stack([h1, D0, N3 * self._h**2, N5 * self._h**2])  # from 1/Mpc to h/Mpc
        if self._model in MODELS_WITH_EXCHANGE:
            raise NotImplementedError(f'The growth of matter for ebax_model = {self._model!r} does not reduce to a strength of gravity: see exchange')
        return jnp.stack([jnp.ones_like(z), jnp.ones_like(z), jnp.zeros_like(z), jnp.zeros_like(z)])

    @utils.flatarray()
    def exchange(self, z):
        r"""
        Return the functions :math:`(E, A, g)` of the growth of cold dark matter and baryons, as a single fluid, when dark energy gives them energy or drags them, in an array of shape
        ``(3, len(z))``. Primes being derivatives with respect to :math:`\ln a`, and :math:`\theta` the divergence of their velocity divided by :math:`a H`:

        .. math:: \delta^{\prime} = -\theta - g \delta, \qquad \theta^{\prime} = -E \theta - A \delta.

        Without interaction, they are :math:`2 + H^{\prime} / H`, :math:`3 / 2 \, \Omega_{cb}(z)` and 0. The drag of cold dark matter, for ``xi_ds``, is multiplied by its fraction in the fluid.
        """
        if 'quasi_static' in self._background.diagnostics:
            raise NotImplementedError(f'The growth of matter for ebax_model = {self._model!r} does not reduce to an exchange with dark energy: see gravity')
        return jax.vmap(functools.partial(self._background.at_z, z))(self._background.growth_coefficients)

    @utils.flatarray()
    def growth_factor(self, z, mass='m', znorm=None, k=0.):
        r"""
        Return the growth factor of cold dark matter and baryons well inside the horizon, with the expansion, the interactions and the strength of gravity of the model.

        Parameters
        ----------
        z : float, array
            Redshift.

        mass : str, default='m'
            What attracts matter: 'cb' for cold dark matter and baryons, or 'm' to add massive neutrinos.

        znorm : float, default=None
            If provided, the growth factor is :math:`(1 + z_{\mathrm{norm}}) / (1 + z)` during the domination of matter. By default, it is 1 today.

        k : float, array, default=0
            Wavenumber, in :math:`h/\mathrm{Mpc}`, for theories of gravity whose strength depends on it. By default, the result is the limit of small wavenumbers.

        Returns
        -------
        growth_factor : array
            Of shape ``z.shape``, or ``k.shape + z.shape``.
        """
        options = {'k': jnp.asarray(k) * self._h, 'mass': mass}
        growth = self._background.growth_factor(z, **options)
        if znorm is None:
            return growth
        # the derivative of the growing mode with respect to ln(a) is proportional to a, also before radiation is negligible
        early = jnp.array([_GROWTH_ZMAX])
        return (1. + znorm) / (1. + early) * growth / (self._background.growth_factor(early, **options) * self._background.growth_rate(early, **options))

    @utils.flatarray()
    def growth_rate(self, z, mass='m', k=0.):
        r"""Return the growth rate :math:`d \ln D / d \ln a`: see :meth:`growth_factor`."""
        return self._background.growth_rate(z, k=jnp.asarray(k) * self._h, mass=mass)


@utils.addproperty('rs_drag', 'z_drag', 'rs_star', 'z_star', 'theta_star', 'theta_cosmomc', 'YHe', 'z_reio', 'tau_reio')
class Thermodynamics(BaseSection):
    r"""Redshifts at which photons and baryons decouple (optical depth and drag depth of 1), and the comoving sound horizon at these times."""

    def __init__(self, engine):
        super().__init__(engine)
        self._h = engine['h']
        thermodynamics, background = engine._get_solution().thermodynamics, engine.get_background()
        self._z_drag, self._z_star = thermodynamics.z_drag, thermodynamics.z_star
        self._rs_drag, self._rs_star = thermodynamics.rs_drag * self._h, thermodynamics.rs_star * self._h  # in Mpc/h
        self._theta_star = self._rs_star / background.comoving_transverse_distance(self._z_star)
        omega_b, omega_m = (Omega * background.h**2 for Omega in [background.Omega0_b, background.Omega0_m])
        rs_cosmomc, z_cosmomc = _compute_rs_cosmomc(omega_b, omega_m, background.hubble_function)
        self._theta_cosmomc = rs_cosmomc * background.h / background.comoving_transverse_distance(z_cosmomc)
        self._YHe, self._tau_reio = engine._ebax_params['YHe'], engine['tau_reio']
        self._z_reio = thermodynamics.z_reio


class Fourier(BaseSection):
    r"""
    Power spectra of density contrasts (``delta_``) and velocity divergences (``theta_``) of each species, from ebax. The latter are divided by :math:`-a H`:
    they have the sign of density contrasts that grow.
    """

    def __init__(self, engine):
        super().__init__(engine)
        self._engine = engine
        self._h = engine['h']
        solution = engine._get_solution()
        z = engine['z_pk'] if engine._extra_params['z'] is None else np.asarray(engine._extra_params['z'], dtype='f8')
        self._z = np.unique(np.append(0., z))
        self._k = solution.k / self._h
        # the divergences of ebax are divided by a H, and those of the other engines by - a H
        self._contrasts = {name: -values if name.startswith('theta_') else values for name, values in solution.fourier.transfer_functions(z=self._z).items()}
        self._primordial_pk = engine.get_primordial().pk_k(self._k)  # with the amplitude that gives sigma8, if it is an input
        h_min, h_max = engine._extra_params['h_range']

        def error(pk):
            raise CosmologyInputError(f"The wavenumbers of the power spectra cover those requested for h between {h_min} and {h_max}, see the extra parameter 'h_range'; here h = {self._h}")

        outside = (self._h < (1. - 1e-6) * h_min) | (self._h > (1. + 1e-6) * h_max)  # except for rounding errors
        self._primordial_pk = exception_or_nan(self._primordial_pk, outside, error)
        self._non_linear_ratio = None

    def table(self, non_linear=False, of='delta_m'):
        r"""
        Return the power spectrum table, in :math:`(\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        non_linear : bool, default=False
            Whether to multiply the linear power spectrum by the ratio of HMcode-2020 for matter, if requested in parameters with ``non_linear='mead2020'``.

        of : string, tuple, default='delta_m'
            Perturbed quantity: 'delta_m', 'delta_cb', 'delta_cdm', 'delta_b', 'delta_ncdm', 'theta_cb', 'theta_cdm', 'theta_b'.
            Provide a tuple, e.g. ('delta_cb', 'theta_cb'), for the cross-spectrum.

        Returns
        -------
        k : array
            Wavenumbers, in :math:`h/\mathrm{Mpc}`.

        z : array
            Redshifts.

        pk : array
            Power spectrum array of shape ``(len(k), len(z))``.
        """
        if non_linear and not self._engine['non_linear']:
            raise CosmologyInputError("For the non-linear power spectrum, set non_linear to 'mead2020'")
        of = [of] if isinstance(of, str) else list(of)
        for name in of:
            if name not in self._contrasts:
                raise CosmologyInputError(f'Engine ebax does not provide {name} for this cosmology; available: {list(self._contrasts)}')
        first, second = (self._contrasts[name] for name in (of + of)[:2])
        # pk_k is the primordial spectrum times h^3; k^3 is in (h/Mpc)^3
        pk = (2. * np.pi**2 * self._primordial_pk / (self._k * self._h)**3)[:, None] * first * second
        if non_linear:
            if self._non_linear_ratio is None:  # it is the same for all perturbed quantities
                # density contrasts at the wavenumbers of HMcode, continued beyond those of ebax
                k_hmcode, k_ebax, contrasts = self._engine._k_hmcode * self._h, self._engine._ebax_engine.k, {}  # in 1/Mpc
                for name in ['delta_m', 'delta_cb']:
                    inside = Interpolator1D(k_ebax, self._contrasts[name], interp_x='log', extrap=True)(k_hmcode)
                    beyond = extrapolate(k_hmcode, k_ebax, self._contrasts[name].T).T
                    contrasts[name] = jnp.where(k_hmcode[:, None] > k_ebax[-1], beyond, inside)
                ratio = Interpolator1D(self._engine._k_hmcode, self._engine._get_hmcode_ratio(contrasts, self._z), interp_x='log', extrap=True)
                self._non_linear_ratio = ratio(jnp.clip(self._k, ratio.xmin, ratio.xmax))
            pk = pk * self._non_linear_ratio
        return self._k, self._z, pk

    def pk_interpolator(self, non_linear=False, of='delta_m', **kwargs):
        r"""
        Return :class:`PowerSpectrumInterpolator2D` instance.

        Parameters
        ----------
        non_linear : bool, default=False
            Whether to return the non-linear power spectrum, see :meth:`table`.

        of : string, tuple, default='delta_m'
            Perturbed quantities, see :meth:`table`.

        kwargs : dict
            Arguments for :class:`PowerSpectrumInterpolator2D`.
        """
        # The local cubic spline: the other one solves a linear system for each cosmology, as the wavenumbers in h/Mpc depend on h. On an A100, that was 2 s
        # of the 2.7 s of the gradient of 64 DESI DR2 posteriors. Errors on delta_cb: 1.5e-4 at most, instead of 9e-5, for 1e-3 < k < 5 h/Mpc.
        kwargs = {'interp_order_k': 'cubic', 'interp_order_z': 'cubic'} | kwargs
        k, z, pk = self.table(non_linear=non_linear, of=of)
        return PowerSpectrumInterpolator2D(k, z, jnp.abs(pk), **kwargs)  # the cross-spectra can be negative

    def sigma_rz(self, r, z, of='delta_m', **kwargs):
        r"""Return the r.m.s. of ``of`` perturbations in spheres of ``r`` (in :math:`\mathrm{Mpc}/h`) at redshift ``z``, of shape ``(len(r), len(z))``."""
        return self.pk_interpolator(of=of, **kwargs).sigma_rz(r, z)

    def sigma8_z(self, z, of='delta_m'):
        r"""Return the r.m.s. of ``of`` perturbations in spheres of :math:`8\,\mathrm{Mpc}/h` at redshift ``z``."""
        return self.sigma_rz(8., z, of=of)

    @property
    def sigma8_m(self):
        r"""Current r.m.s. of matter perturbations in spheres of :math:`8\,\mathrm{Mpc}/h`."""
        return self.sigma8_z(0., of='delta_m')

    @property
    def sigma8_cb(self):
        r"""Current r.m.s. of cold dark matter and baryon perturbations in spheres of :math:`8\,\mathrm{Mpc}/h`."""
        return self.sigma8_z(0., of='delta_cb')


def _get_table(harmonic, spectra, names, ellmax):
    r"""Return the table of the spectra ``names`` of the section ``harmonic`` up to ``ellmax``, relative to ``ellmax_cl`` if negative; those that are not in ``spectra`` are 0."""
    if ellmax < 0:
        ellmax = harmonic.ellmax_cl + 1 + ellmax
    if ellmax > harmonic.ellmax_cl:
        raise CosmologyInputError(f'Spectra are calculated up to ellmax_cl = {harmonic.ellmax_cl}; here ellmax = {ellmax}')
    return _Table({'ell': np.arange(ellmax + 1)} | {name: spectra[name][:ellmax + 1] if name in spectra else jnp.zeros(ellmax + 1) for name in names})


class Harmonic(BaseSection):
    r"""
    Power spectra of the CMB, without units, from ebax, up to ``ellmax_cl``: dictionaries of arrays that start at :math:`\ell = 0`.

    The spectra of the lensing potential include the non-linear corrections of HMcode-2020 with ``non_linear='mead2020'``. Its cross-spectra with
    temperature and polarization, 'tp' and 'ep', are not calculated: they are 0.
    """

    def __init__(self, engine):
        super().__init__(engine)
        if set(engine['modes']) != {'s'}:
            raise CosmologyInputError(f'Engine ebax only has scalar modes; here modes = {engine["modes"]}')
        self.ellmax_cl = int(engine['ellmax_cl'])
        solution, primordial = engine._get_solution(cmb=True), engine.get_primordial()  # with the amplitude that gives sigma8, if it is an input
        solution = dataclasses.replace(solution, primordial=EbaxPrimordial(A_s=primordial.A_s, **{name: engine[name] for name in ['n_s', 'alpha_s', 'beta_s', 'k_pivot']}))
        boost = None
        if engine['non_linear']:
            z = np.geomspace(1., 11., 17) - 1.  # non-linear corrections are neglected beyond z = 10
            contrasts = solution.fourier.transfer_functions(engine._k_hmcode * engine['h'], z)
            ratio = Interpolator2D(engine._k_hmcode, 1. + z, engine._get_hmcode_ratio(contrasts, z), interp_x='log', interp_y='log')
            boost = jax.tree_util.Partial(_interpolate_ratio, ratio, engine['h'])  # function of wavenumbers in 1/Mpc and redshifts
        self._spectra = engine._get_harmonic(solution, boost=boost)

    def unlensed_cl(self, ellmax=-1):
        r"""Return unlensed :math:`C_{\ell}` ['tt', 'ee', 'bb', 'te'], unitless."""
        return _get_table(self, self._spectra.unlensed_cl, ['tt', 'ee', 'bb', 'te'], ellmax)

    def lens_potential_cl(self, ellmax=-1):
        r"""Return potential :math:`C_{\ell}` ['pp', 'tp', 'ep'], unitless; 'tp' and 'ep' are 0."""
        if self._spectra.lensed_cl is None:
            raise CosmologyInputError('For the lensing potential, set lensing to True')
        return _get_table(self, self._spectra.lens_potential_cl, ['pp', 'tp', 'ep'], ellmax)

    def lensed_cl(self, ellmax=-1):
        r"""Return lensed :math:`C_{\ell}` ['tt', 'ee', 'bb', 'te'], unitless."""
        if self._spectra.lensed_cl is None:
            raise CosmologyInputError('For the lensed spectra, set lensing to True')
        return _get_table(self, self._spectra.lensed_cl, ['tt', 'ee', 'bb', 'te'], ellmax)
