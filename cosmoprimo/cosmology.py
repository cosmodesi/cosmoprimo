"""Cosmology class"""

import os
import sys

import numpy as np

from .utils import BaseClass
from .jax import numpy_jax, register_pytree_node_class, Interpolator1D, odeint
from .jax import cumulative_quad, use_jax
from . import utils, constants

_Sections = ['Background', 'Thermodynamics', 'Primordial',
             'Perturbations', 'Transfer', 'Harmonic', 'Fourier']

#: Newton steps allowed to :meth:`Cosmology._compile_params`'s neutrino mass solve. The iteration
#: tests convergence inside a fixed-length loop body (so that it stays reverse-mode
#: differentiable), which means it always runs its full length: every step costs, whether it is
#: needed or not, and on a GPU each one is a kernel launch. Measured over
#: 1e-5 <= omega_ncdm <= 0.1 and 0.716 <= T_ncdm/T_cmb <= 1, the mass is converged to 1e-15 in
#: 2 to 4 steps and the answer at any cut-off above 4 is identical to the last bit. The exception
#: is a nearly relativistic species (omega_ncdm <~ 1e-5 at T_ncdm = T_cmb), where the absolute
#: 1e-15 tolerance is unreachable and the iterate wanders indefinitely -- there no bound converges,
#: 1000 steps included, so a large one buys nothing. It was 1000, which cost 31 ms per evaluation
#: on an A100.
_NCDM_SOLVE_MAXITER = 16

#: How far back :meth:`DefaultBackground.growth_factor` integrates, as a redshift. The growth
#: equation is solved on a fixed grid in :math:`\ln a`, so this is where that grid starts, and
#: above it the growth is nan while the distances are still fine -- which is worse than a coarser
#: solve, since anything dividing one by the other then has a nan region rather than a slightly
#: less accurate one. Starting deeper is more accurate where it starts, since `D = D' = a` is
#: imposed there: against CLASS at z = 400, the growth factor is 4.2e-2 off starting at 402,
#: 3.4e-2 at 500 and 2.1e-2 at 1000, and the growth rate 7.8e-2, 5.8e-2 and 2.3e-2. Below
#: z ~ 100 the three agree (1.2e-2 at z = 100, 7e-4 at z = 0.5, exact at z = 0), so the choice is
#: about the far end alone -- where what a background emulator wants is a divisor that is finite
#: and smooth rather than one that is accurate, since the fit takes the ratio either way.
_GROWTH_ZMAX = 500.


class class_or_instancemethod(classmethod):

    def __get__(self, instance, type_):
        descr_get = super().__get__ if instance is None else self.__func__.__get__
        return descr_get(instance, type_)


def _deepeq(obj1, obj2):
    # Deep equality test
    if type(obj2) is type(obj1):
        if isinstance(obj1, dict):
            if obj2.keys() == obj1.keys():
                return all(_deepeq(obj1[name], obj2[name]) for name in obj1)
        elif isinstance(obj1, (tuple, list)):
            if len(obj2) == len(obj1):
                return all(_deepeq(o1, o2) for o1, o2 in zip(obj1, obj2))
        elif isinstance(obj1, np.ndarray):
            return np.all(obj2 == obj1)
        else:
            return obj2 == obj1
    return False


class CosmologyError(Exception):

    """Exception raised by :class:`Cosmology`."""


class CosmologyInputError(CosmologyError):

    """Exception raised when error in the value of input parameters."""


class CosmologyComputationError(CosmologyError):

    """Exception raised when error in cosmology computation."""


class CosmologyParameterError(CosmologyError):

    """Exception raised when a parameter is neither input nor derivable.

    A subclass of :class:`CosmologyError`, so ``except CosmologyError`` still catches it, and
    distinct so that ``cosmo.get(name, default)`` can fall back on an unknown name without also
    swallowing a genuine computation failure -- deriving ``theta_cosmomc`` runs the background.
    """


def is_sequence(item):
    return isinstance(item, (tuple, list))


def _make_phase_space_integrand(jnp, out, exp_sign=1.):

    if out == 'rho':
        def phase_space_integrand(q, m_over_T2, m2_over_T2):
            return q**2 * jnp.sqrt(q**2 + m2_over_T2) / (1. + jnp.exp(exp_sign * q))
    elif out == 'drhodm':
        def phase_space_integrand(q, m_over_T2, m2_over_T2):
            return m_over_T2 * q**2 / jnp.sqrt(q**2 + m2_over_T2) / (1. + jnp.exp(exp_sign * q))
    elif out == 'p':
        def phase_space_integrand(q, m_over_T2, m2_over_T2):
            return 1. / 3. * q**4 / jnp.sqrt(q**2 + m2_over_T2) / (1. + jnp.exp(exp_sign * q))
    else:
        raise ValueError(f'Cannot compute ncdm momenta {out}; choices are ["rho", "drhodm", "p"]')

    return phase_space_integrand


def _compute_ncdm_momenta(T_eff, m, z, method='laguerre', epsabs=1e-7, epsrel=1e-7, out='rho'):
    r"""
    Return momenta of non-CDM components (massive neutrinos)
    by integrating over the phase-space distribution (frozen since CMB).

    Parameters
    ----------
    T_eff : float
        Effective temperature; typically T_cmb * T_ncdm_over_cmb.

    m : float
        Mass in :math:`\mathrm{eV}`.

    z : float, array
        Redshift.

    method : string, default='laguerre'
        Integration method, one of ['quad', 'laguerre'].

    epsabs : float, default=1e-7
        Absolute precision (for :meth:`scipy.integrate.quad` integration).

    epsrel : float, default=1e-7
        Relative precision (for :meth:`scipy.integrate.quad` integration).

    out : string, default='rho'
        If 'rho', return energy density.
        If 'drhodm', return derivative of energy density w.r.t. to mass ``m``.
        If 'p', return pressure.

    Returns
    -------
    out : float, array
        For each input redshift, required momentum, in units of
        :math:`10^{10} M_{\odot} / \mathrm{Mpc}^{3}` (/ :math:`\mathrm{eV}` if ``out`` is 'drhodm')

    Raises
    ------
    ValueError
        If ``out`` is not one of ['rho', 'drhodm', 'p'].
    """
    jnp = numpy_jax(T_eff, m, z)

    z = jnp.asarray(z)
    shape = z.shape
    z = z.ravel()
    a = 1. / (1. + z)
    over_T = constants.electronvolt_over_joule / (constants.Boltzmann * (T_eff / a))
    m2_over_T2 = (m * over_T) ** 2
    m_over_T2 = m * over_T ** 2

    if method == 'quad':
        # Upper bound of 100 enough (10^⁻16 error)
        limits = (0., 100.)
        phase_space_integrand = _make_phase_space_integrand(jnp, out, exp_sign=1.)

        #if use_jax(T_eff, m, z):
        #    from quadax import quadgk
        #    quad = lambda fun, args: quadgk(
        #       fun, limits, args=args, epsabs=epsabs, epsrel=epsrel
        #       )[0]
        #else:
        #    jnp = np
        from scipy import integrate
        def quad(fun, args):
                return integrate.quad(
                    fun, *limits, args=args, epsabs=epsabs, epsrel=epsrel
                    )[0]
        toret = jnp.array([quad(phase_space_integrand, (m_over_T2[iz], m2_over_T2[iz]))
                           for iz in range(len(z))])

    else:
        phase_space_integrand = _make_phase_space_integrand(jnp, out, exp_sign=-1.)

        # With Laguerre, \int e^{-x} f(x) = \sum f(ti) wi
        # Accuracy ~1e-12
        ti, wi = np.polynomial.laguerre.laggauss(100)[:2]
        toret = jnp.sum(phase_space_integrand(
            ti,  m_over_T2[:, None], m2_over_T2[:, None]) * wi, axis=-1
            )

    toret = 7. / 8. * 4 / constants.c**3 * constants.Stefan_Boltzmann * (T_eff / a)**4 *\
        toret / (7. * np.pi**4 / 120.) / (1e10 * constants.msun_over_kg) *\
            constants.megaparsec_over_m**3
    if not shape:
        toret = toret[0]
    return toret.reshape(shape)


#: Public name for the neutrino momenta: the direct quadrature.  A tabulated
#: interpolant over (m_ncdm, z) was tried and removed (it had been unreachable since
#: it was written): evaluating the 2d interpolation measured slower than recomputing
#: the integrals.
compute_ncdm_momenta = _compute_ncdm_momenta


def _compute_rs_cosmomc(omega_b, omega_m, hubble_function, epsabs=1e-7, epsrel=1e-7):

    r"""Return sound horizon in proper Mpc, and redshift of the last scattering surface
    in the CosmoMC approximation.

    Parameters
    ----------
    omega_b : float
        Physical baryon density :math:`\Omega_{b}h^{2}`.

    omega_m : float
        Physical matter density :math:`\Omega_{m}h^{2}`.

    hubble_function : callable
        Function returning H(z) in km/s/Mpc.

    epsabs : float, default=1e-7
        Absolute precision for integration.

    epsrel : float, default=1e-7
        Relative precision for integration.

    Returns
    -------
    rs : float
        Sound horizon in proper Mpc.
    zstar : float
        Redshift of the last scattering surface.

    Raises
    ------
    CosmologyComputationError
        If integration fails.
    """

    from .jax import romberg

    zstar = 1048 * (1 + 0.00124 * omega_b**(-0.738))\
            * (1 + (0.0783 * omega_b**(-0.238) / (1 + 39.5 * omega_b**0.763))\
            * omega_m**(0.560 / (1 + 21.1 * omega_b**1.81)))

    astart = 1e-8
    astar = 1. / (1 + zstar)

    def dtauda(a):
        return 1. / (a**2 * hubble_function(1 / a - 1.) / (constants.c / 1e3))

    def dsoundda_approx(a):
        # https://github.com/cmbant/CAMB/blob/758c6c2359764297e332ee2108df599506a754c3/fortran/results.f90#L1138
        R = 3e4 * a * omega_b
        cs = (3 * (1 + R))**(-0.5)
        return dtauda(a) * cs

    limits = (astart, astar)
    try:
        return romberg(dsoundda_approx, *limits, divmax=15, epsabs=epsabs, epsrel=epsrel), zstar
    except ValueError as exc:
        raise CosmologyComputationError from exc


class BaseCosmoParams(BaseClass):

    _default_cosmological_parameters = dict()
    _default_calculation_parameters = dict()
    _conflict_parameters = []

    def _set_jax(self):
        """setup jax usage"""
        if getattr(self.__class__, '_use_jax', None) and getattr(self.__class__, '_np', None):
            self._use_jax = self.__class__._use_jax
            self._np = self.__class__._np
            return
        from .jax import use_jax
        self._use_jax = use_jax(*self._params.values())
        if self._use_jax:
            from jax import numpy as np
        else:
            import numpy as np
        self._np = np

    @classmethod
    def get_default_params(cls, of=None, include_conflicts=True):
        """
        Return default input parameters.

        Parameters
        ----------
        of : string, default=None
            One of ['cosmology', 'calculation'].
            If ``None``, returns all parameters.

        include_conflicts : bool, default=True
            Whether to include conflicting parameters (then all accepted parameters).

        Returns
        -------
        params : dict
            Dictionary of default parameters.

        Raises
        ------
        CosmologyInputError
            If ``of`` is not one of ['cosmology', 'calculation'].
        """
        if of is None:
            toret = cls.get_default_params(of='cosmology', include_conflicts=include_conflicts)
            toret.update(cls.get_default_params(of='calculation',
                                                include_conflicts=include_conflicts))
            return toret

        def _include_conflicts(params):
            """
            Add in conflicting parameters to input ``params`` dictionay (in-place operation).

            Parameters
            ----------
            params : dict
                original dictionary with parameters
            """
            for name in list(params.keys()):
                for conf in find_conflicts(name, conflicts=cls._conflict_parameters):
                    params[conf] = params[name]

        if of == 'cosmology':
            toret = cls._default_cosmological_parameters.copy()
            if include_conflicts:
                _include_conflicts(toret)
            return toret
        if of == 'calculation':
            toret = cls._default_calculation_parameters.copy()
            if include_conflicts:
                _include_conflicts(toret)
            return toret
        raise CosmologyInputError('No default parameters for {}'.format(of))

    def get_params(self, of='base'):
        """
        Return parameters.

        Parameters
        ----------
        of : string, default='base'
            One of ['cosmology', 'calculation', 'base', 'derived', 'extra', 'all'].
            If ``all``, returns base, derived and extra parameters.

        Returns
        -------
        params : dict
            Dictionary of parameters.

        Raises
        ------
        CosmologyInputError
            If ``of`` is not one of
            ['cosmology', 'calculation', 'base', 'derived', 'extra', 'all'].
        """
        if of == 'derived':
            return dict(self._derived)
        if of == 'extra':
            return dict(self._extra_params)
        toret = dict(self._params)
        if of == 'base':
            return toret
        if of in ['cosmology', 'calculation']:
            params = self.get_default_params(of=of)
            toret = {name: toret.get(name, value) for name, value in params.items()}
            return toret
        if of == 'all':
            toret.update(self.get_params(of='derived'))
            toret.update(self.get_params(of='extra'))
            return toret
        raise CosmologyInputError('No parameters for {}'.format(of))

    @classmethod
    def _compile_params(cls, params):
        """
        Return input parameters in a standard basis.
        Used in BaseEngine to compile input parameters.

        Parameters
        ----------
        params : dict
            Input parameters with names as key, and values as parameter values.

        Returns
        -------
        params : dict
            Compiled parameters.
        """
        return dict(params)

    def __getitem__(self, name):
        """Return an input (or easily derived) parameter."""
        return self.get(name)

    def get(self, *args, **kwargs):
        """Return an input (or easily derived) parameter.

        A one-name wrapper over :meth:`_get_params`, which holds the derivations.
        """
        if len(args) == 1:
            name = args[0]
            has_default = 'default' in kwargs
            default = kwargs.get('default', None)
        else:
            name, default = args
            has_default = True
        try:
            return self._get_params(self, [name])[name]
        except CosmologyParameterError:
            if has_default:
                return default
            raise

    @classmethod
    def _get_params(cls, params, names, base=None):
        r"""
        Derive parameters ``names`` from input ``params``.

        The fundamental parameter accessor: every derivation lives here, and :meth:`get` (hence
        ``cosmo[name]``) is a one-name wrapper over it. Passing a :class:`Cosmology` as ``params``
        reuses it instead of building one, which is what makes that wrapper cheap.

        A dict is normalised and merged first, so no engine is instantiated -- the point of the
        classmethod form. The internal basis is :math:`h, \Omega_{i}` (:meth:`_compile_params`
        normalises ``omega`` to ``Omega``),
        but that is not always the basis one wants to work in: the CMB responds
        simply to the PHYSICAL densities :math:`\omega_{i} = \Omega_{i} h^{2}`, while a chain is
        usually run in :math:`\Omega_{m}`. Converting between them is not a rescaling -- it mixes
        in :math:`h`, and :math:`\Omega_{cdm}` also depends on the neutrino content -- so it has
        to go through the parameter compilation rather than being done by hand.

        Parameters
        ----------
        params : dict
            Input parameters, in any accepted basis.
        names : list
            Names to return, derived if need be, e.g. ``['omega_cdm', 'omega_b', 'h']``.
        base : dict, default=None
            Input parameters supplying everything ``params`` leaves unspecified, typically a
            fiducial cosmology's :attr:`_input_params`. Merged conflict-aware, so passing
            ``Omega_m`` against a base holding ``Omega_cdm`` replaces it rather than clashing.

        Returns
        -------
        params : dict
            ``params``, expressed in ``names``.

        >>> Cosmology._get_params({'Omega_m': 0.31, 'h': 0.68}, ['omega_cdm', 'omega_b', 'h'])
        {'omega_cdm': 0.1207, 'omega_b': 0.0227, 'h': 0.68}
        """
        if isinstance(params, BaseCosmoParams):
            # already a cosmology or an engine (this is how `get` calls in): deriving must not
            # rebuild one, since `get` is on the hot path and the derivations below recurse
            cosmo = params
        else:
            # the classmethod form. `get` never lands here; a dict of parameters is a statement
            # about a cosmology, and an engine class cannot be built from one, so resolve the
            # class rather than trusting `cls`
            cosmo_cls = cls if issubclass(cls, Cosmology) else Cosmology
            params = dict(params)
            check_params(params, conflicts=cosmo_cls._conflict_parameters)
            merged = merge_params(dict(base) if base is not None else {}, params,
                                  conflicts=cosmo_cls._conflict_parameters)
            cosmo = cosmo_cls(**merged)
        params = cosmo.get_params(of='base')
        # a copy, so the `derived[...] =` caches below live only as long as this call -- which is
        # still worth having, since one call may ask for several names off the same ncdm integral
        derived = cosmo.get_params(of='derived')

        def derive(name):
            """One name, or KeyError if something it is built from is missing."""
            if name in params:
                return params[name]
            if name in derived:
                return derived[name]
            if name.startswith('omega'):
                return derive('O' + name[1:]) * params['h']**2
            if name == 'H0':
                return params['h'] * 100
            if name == 'logA' or name in Cosmology._alias_parameters['logA']:
                # the alias table, not a second copy of it: the two drifting apart is silent
                return cosmo._np.log(1e10 * params['A_s'])
            # if name == 'rho_crit':
            #     return constants.rho_crit_Msunph_per_Mpcph3
            if name == 'Omega_g':
                rho = params['T_cmb']**4 * 4. /\
                constants.c**3 * constants.Stefan_Boltzmann  # density, kg/m^3
                return rho / (derive('h')**2 * constants.rho_crit_over_kgph_per_mph3)
            if name == 'T_ur':
                return params['T_cmb'] * (4. / 11.)**(1. / 3.)
            if name == 'T_ncdm':
                return cosmo._np.array(params['T_ncdm_over_cmb']) * params['T_cmb']
            if name == 'Omega_ur':
                rho = params['N_ur'] * 7. / 8. * derive('T_ur')**4 * 4. /\
                    constants.c**3 * constants.Stefan_Boltzmann  # density, kg/m^3
                return rho / (derive('h')**2 * constants.rho_crit_over_kgph_per_mph3)
            if name == 'Omega_r':
                rho = (params['T_cmb']**4 + params['N_ur'] * 7. / 8. * derive('T_ur')**4) * 4. /\
                    constants.c**3 * constants.Stefan_Boltzmann
                return rho / (derive('h')**2 * constants.rho_crit_over_kgph_per_mph3) +\
                        derive('Omega_pncdm_tot')
            if name == 'm_ncdm_tot':
                return sum(params['m_ncdm'])
            if name == 'Omega_ncdm':
                derived['Omega_ncdm'] = cosmo._get_ncdm(z=0, out='rho') /\
                    constants.rho_crit_over_Msunph_per_Mpcph3
                return derived['Omega_ncdm']
            if name == 'Omega_ncdm_tot':
                return sum(derive('Omega_ncdm'))
            if name == 'Omega_pncdm':
                derived['Omega_pncdm'] = 3. * cosmo._get_ncdm(z=0, out='p') /\
                    constants.rho_crit_over_Msunph_per_Mpcph3
                return derived['Omega_pncdm']
            if name == 'Omega_pncdm_tot':
                return sum(derive('Omega_pncdm'))
            if name == 'Omega_m':
                return derive('Omega_b') + derive('Omega_cdm') +\
                    derive('Omega_ncdm_tot') - derive('Omega_pncdm_tot')
            if name == 'Omega_de':
                return 1. - sum(derive(name)
                                for name in
                                ['Omega_cdm', 'Omega_b', 'Omega_g', 'Omega_ur',
                                 'Omega_ncdm_tot', 'Omega_k'])
            if name == 'Omega_Lambda':
                if cosmo._use_jax:
                    import jax
                    return jax.lax.cond(cosmo._has_fld, lambda: 0., lambda: derive('Omega_de'))
                if cosmo._has_fld:
                    return 0.
                return derive('Omega_de')
            if name == 'Omega_fld':
                if cosmo._use_jax:
                    import jax
                    return jax.lax.cond(cosmo._has_fld, lambda: derive('Omega_de'), lambda: 0.)
                if cosmo._has_fld: return derive('Omega_de')
                return 0.
            if name == 'K':
                return - 100.**2 / (constants.c / 1e3)**2 * params['Omega_k']  # in (h / Mpc)^2
            if name == 'N_ncdm':
                return len(params['m_ncdm'])
            #if name == 'N_ur':
            #    return params['N_eff'] - sum(T_ncdm_over_cmb**4 * (4. / 11.)**(-4. / 3.)
            #       for T_ncdm_over_cmb in params['T_ncdm_over_cmb'])
            if name == 'N_eff':
                jnp = numpy_jax(params['m_ncdm'])
                return sum(jnp.where(m < 0., -1., 1.) * T_ncdm_over_cmb**4 * (4. / 11.)**(-4. / 3.)
                           for m, T_ncdm_over_cmb in zip(params['m_ncdm'], params['T_ncdm_over_cmb'])) + params['N_ur']
            if name == 'theta_cosmomc':
                ba = cosmo.get_background()
                rs, zstar = _compute_rs_cosmomc(
                    derive('omega_b'), derive('omega_m'), ba.hubble_function
                    )
                derived['theta_cosmomc'] = rs * ba.h / ba.comoving_transverse_distance(zstar)
                return derived['theta_cosmomc']
            if name == 'theta_MC_100':
                return derive('theta_cosmomc') * 100.
            raise CosmologyParameterError('Parameter {} not found.'.format(name))

        toret = {}
        for name in names:
            try:
                toret[name] = derive(name)
            except KeyError as exc:
                # something `name` is built from is not an input parameter of this cosmology
                raise CosmologyParameterError('Parameter {} not found.'.format(name)) from exc
        return toret

    @property
    def _has_fld(self):
        #return (self._params['w0_fld'], self._params['wa_fld'],
        # self._params['cs2_fld']) != (-1, 0., 1.)
        return (self._params['w0_fld'] != -1) | (self._params['wa_fld'] != 0)\
            | (self._params['cs2_fld'] != 1.)  # for jax

    def _get_ncdm(self, z=0, species=None, out='rho'):
        r"""
        Return energy density of non-CDM components (massive neutrinos) for each species by
        integrating over the phase-space distribution (frozen since CMB), including
        non-relativistic (contributing to :math:``\Omega_{m}``) and relativistic
        (contributing to :math:``\Omega_{r}``) components. Usually close to
        :math:`\sum m/(93.14 h^{2})` by definition of T_ncdm_over_cmb.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        out : string, default='rho'
            If 'rho', return energy density.
            If 'drhodm', return derivative of energy density w.r.t. to mass ``m``.
            If 'p', return pressure.

        Note
        ----
        Densities and pressures are negative for negative masses: those of the opposite mass, times -1
        (`arXiv:2407.10965 <https://arxiv.org/abs/2407.10965>`_).

        Returns
        -------
        rho_ncdm : array
            Energy density, in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
            (/ :math:`\mathrm{eV} h^{2}` if ``out`` is 'drhodm')
        """
        h2 = self['h']**2
        T_cmb, T_ncdm_over_cmb, m_ncdm = self['T_cmb'], self['T_ncdm_over_cmb'], self['m_ncdm']
        jnp = numpy_jax(h2,  T_cmb, T_ncdm_over_cmb, m_ncdm, z)
        z = jnp.asarray(z)

        def compute(T_ncdm_over_cmb, m_ncdm):
            return jnp.where(m_ncdm < 0., -1., 1.) *\
                  compute_ncdm_momenta(T_cmb * T_ncdm_over_cmb, m_ncdm, z=z, out=out) /\
                  (1 + z)**3 / h2

        if species is None:
            species = list(range(len(m_ncdm)))

        if is_sequence(species):
            return jnp.array([compute(T_ncdm_over_cmb[s], m_ncdm[s]) for s in species])\
                .reshape((len(species),) + z.shape)

        return compute(T_ncdm_over_cmb[species], m_ncdm[species]).reshape(z.shape)

    def __eq__(self, other):
        r"""Is ``other`` same as ``self``?

        Parameters
        ----------
        other : :class:`Cosmology`
            Other cosmology class.

        Returns
        -------
        is_equal : bool
            Whether ``other`` is equal to ``self``.
        """
        return type(other) is type(self) and _deepeq(other._params, self._params) and \
        _deepeq(other._extra_params, self._extra_params)


class RegisteredEngine(type(BaseCosmoParams)):

    """Metaclass registering :class:`BaseEngine`-derived classes."""

    _registry = {}

    def __new__(meta, name, bases, class_dict):
        cls = register_pytree_node_class(super().__new__(meta, name, bases, class_dict))
        meta._registry[cls.name] = cls
        return cls


class BaseEngine(BaseCosmoParams, metaclass=RegisteredEngine):

    """Base engine for cosmological calculation."""
    name = 'base'
    _check_ignore = ()

    def __init__(self, cosmo, **extra_params):
        """
        Initialize engine.

        Parameters
        ----------
        cosmo : :class:`Cosmology`
            Cosmology class.

        extra_params : dict, default=None
            Extra engine parameters, typically precision parameters.

        params : dict
            Engine parameters.
        """
        params = cosmo._params
        check_params(params, conflicts=self.__class__._conflict_parameters)
        self._derived = {}
        self._rsigma8 = None
        _input_params = merge_params(self.get_default_params(include_conflicts=False),
                                     params, conflicts=self.__class__._conflict_parameters)
        self._params = self._compile_params(_input_params)
        self._set_jax()
        self._extra_params = extra_params
        self._Sections = {}
        module = sys.modules[self.__class__.__module__]
        for name in _Sections:
            Section = getattr(module, name, None)
            if Section is not None:
                self._Sections[name.lower()] = Section
        self._sections = {}

    def _get_A_s_fid(self):
        r"""
        First guess for power spectrum amplitude :math:`A_{s}`
        (given input :math:`\sigma_{8}`).

        Returns
        -------
        A_s : float
            First guess for power spectrum amplitude :math:`A_{s}`.
            If directly given, return that value.
        """
        # https://github.com/lesgourg/class_public/blob/4724295b527448b00faa28bce973e306e0e82ef5/source/input.c#L1161
        if 'A_s' in self._params:
            return self._params['A_s']
        return 2.43e-9 * (self['sigma8'] / 0.87659)**2

    def _get_sigma8_fid(self):
        r"""
        First guess for power spectrum amplitude on a scale of 8h^-1Mpc :math:`\sigma_{8}`
        (given input :math:`A_s`).

        Returns
        -------
        sigma8 : float
            First guess for power spectrum amplitude on a scale of 8h^-1Mpc :math:`\sigma_{8}`.
            If directly given, return that value.
        """
        # https://github.com/lesgourg/class_public/blob/4724295b527448b00faa28bce973e306e0e82ef5/source/input.c#L1161
        if 'sigma8' in self._params:
            return self._params['sigma8']
        return (self['A_s'] / 2.43e-9)**0.5 * 0.87659

    def _rescale_sigma8(self):
        r"""
        Rescale perturbative quantities to match input sigma8.

        Note
        ----
        The rescaling factor is defined as
        :math:`\sigma_{8, \mathrm{input}} /\sigma_{8, \mathrm{computed}}`.
        \sigma_{8, \mathrm{computed}}` is computed with :func:`get_fourier().sigma8_m`
        from the given power spectrum.

        Returns
        -------
        _rsigma8 : float
            Rescaling factor
        """
        if getattr(self, '_rsigma8', None) is not None:
            return self._rsigma8
        self._rsigma8 = 1.
        if 'sigma8' in self._params:
            self._sections.clear()  # to remove fourier with potential _rsigma8 != 1
            #fo = self.get_fourier()
            self._rsigma8 = self._params['sigma8'] / self.get_fourier().sigma8_m
            self._sections.clear()  # to reinitialize fourier with correct _rsigma8
        return self._rsigma8

    def tree_flatten(self):
        # WARNING: does not preserve key orders in _params
        _numerical_param_names = getattr(self, '_numerical_param_names', None)

        if _numerical_param_names is None:
            self._numerical_param_names = _numerical_param_names = _filter_numerical_params(
                self._params)

        children = ({name: self._params[name] for name in _numerical_param_names},
                    {name: value for name, value in self.__dict__.items() if name not in \
                     ['_params', '_extra_params', '_Sections', '_np', '_use_jax',
                      '_numerical_param_names']})
        aux_data = {name: getattr(self, name) for name in ['_extra_params', '_Sections']}
        aux_data['_params'] = {name: value for name, value in self._params.items()\
                               if name not in children[0]}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.__dict__.update(aux_data)
        new._derived = {}
        new._params, di = children
        new.__dict__.update(di)
        new._numerical_param_names = list(new._params)
        new._params.update(aux_data['_params'])
        new._set_jax()
        return new


def _make_section_getter(section):

    def getter(self):
        name = section.lower()
        if name not in self._sections:
            self._sections[name] = self._Sections[name](self)
        return self._sections[name]

    getter.__doc__ = """Return :class:`{}` calculations.""".format(section)

    return getter


for section in _Sections:
    setattr(BaseEngine, 'get_{}'.format(section.lower()), _make_section_getter(section))


def get_engine(engine):
    """
    Return engine (class) for cosmological calculation.

    Parameters
    ----------
    engine : type, string
        Engine or one of ['class', 'camb', 'ebax', 'eisenstein_hu', 'eisenstein_hu_nowiggle',
        'eisenstein_hu_nowiggle_variants', 'bbks', 'discoeb'].

    Returns
    -------
    engine : BaseEngine

    Raises
    ------
    CosmologyInputError
        If engine is unknown.
    """
    if isinstance(engine, str):
        path = engine   # a file path must keep its case; only the engine NAME is case-insensitive
        engine = engine.lower()
        if engine in ['class', 'classy']:
            from . import classy
        #NEW: adding the engine here too (Rafaela)
        if engine in ['axiclass', 'axiclassy']:
            from . import axiclassy
        elif engine in ['mochiclass', 'mochiclassy']:
            from . import mochiclassy
        elif engine in ['negnuclass', 'negnuclassy']:
            from . import negnuclassy
        elif engine in ['decnuclass', 'decnuclassy']:
            from . import decnuclassy
        elif engine == 'camb':
            from . import camb
        elif engine == 'isitgr':
            from . import isitgr
        elif engine == 'heftcamb':
            from . import heftcamb
        elif engine == 'isitide':
            from . import isitide
        elif engine == 'dsclass':
            from . import dsclassy
        elif engine == 'mgcamb':
            from . import mgcamb
        elif engine == 'eisenstein_hu':
            from . import eisenstein_hu
        elif engine == 'eisenstein_hu_nowiggle':
            from . import eisenstein_hu_nowiggle
        elif engine == 'eisenstein_hu_nowiggle_variants':
            from . import eisenstein_hu_nowiggle_variants
        elif engine == 'bbks':
            from . import bbks
        elif engine == 'ebax':
            from . import ebax
        elif engine in ['discoeb', 'disco_eb', 'disco-eb']:
            from . import discoeb
            engine = 'discoeb'
        elif engine == 'astropy':
            from . import astropy
        elif engine == 'tabulated':
            from . import tabulated
        elif engine == 'ace':
            from .emulators import ace
        elif engine.endswith(('.h5', '.hdf5', '.npy', '.npz')) or os.path.exists(path):
            # a trained emulator, by path: Cosmology(engine='my_emulator.npy') should behave
            # exactly like Cosmology(engine='ace') -- a dictionary of arrays is a training
            # artifact, not a usable cosmology
            from cosmoprimo.emulators import read_engine

            return read_engine(path)

        try:
            engine = BaseEngine._registry[engine]
        except KeyError:
            raise CosmologyInputError('Unknown engine {}.'.format(engine))

    if isinstance(engine, BaseEngine):
        engine = engine.__class__

    return engine


def _get_cosmology_engine(cosmology, engine=None, set_engine=True, **extra_params):
    """
    Return engine for cosmological calculation.

    Parameters
    ----------
    cosmology : Cosmology
        Current cosmology.

    engine : BaseEngine, string, default=None
        Engine or one of ['class', 'camb', 'eisenstein_hu', 'eisenstein_hu_nowiggle', 'bbks', 'discoeb'].
        If ``None``, returns current :attr:`Cosmology.engine`.

    set_engine : bool, default=True
        Whether to attach returned engine to ``cosmology``.
        (Set ``False`` if e.g. you want to use this engine for a single calculation).

    extra_params : dict
        Extra engine parameters, typically precision parameters.

    Returns
    -------
    engine : BaseEngine

    Raises
    ------
    CosmologyInputError
        If no engine is provided to ``cosmology``.
    """
    if engine is None:
        if cosmology._engine is None:
            raise CosmologyInputError('Please provide an engine')
        engine = cosmology._engine
    elif not isinstance(engine, BaseEngine):
        engine = get_engine(engine)(cosmology, **extra_params)
    if set_engine:
        cosmology._engine = engine
    return engine


def _make_section_getter(section):

    def getter(cosmology, engine=None, set_engine=True, **extra_params):
        engine = _get_cosmology_engine(cosmology, engine=engine, set_engine=set_engine,
                                       **extra_params)
        return getattr(engine, 'get_{}'.format(section.lower()))()

    getter.__doc__ = """
    Return :class:`{}` calculations.

    Parameters
    ----------
    cosmology : Cosmology
        Current cosmology.

    engine : string, default=None
        Engine name, one of ['class', 'camb', 'eisenstein_hu', 'eisenstein_hu_nowiggle', 'bbks', 'discoeb'].
        If ``None``, returns current :attr:`Cosmology.engine`.

    set_engine : bool, default=True
        Whether to attach returned engine to ``cosmology``
        (Set ``False`` if e.g. you want to use this engine for a single calculation).

    extra_params : dict
        Extra engine parameters, typically precision parameters.

    Returns
    -------
    engine : BaseEngine
    """.format(section)

    return getter


for section in _Sections:
    globals()[section] = _make_section_getter(section)


def _filter_numerical_params(params):
    toret = []
    for name, value in params.items():
        if name in ['z_pk', 'kmax_pk', 'ellmax_cl']:
            continue
        if value is None:
            continue
        if (isinstance(value, (list, tuple, str, bool)) and not ('ncdm' in name or 'nu' in name)):
            continue
        toret.append(name)
    return toret


@register_pytree_node_class
@utils.addproperty('engine')
class Cosmology(BaseCosmoParams):

    """Cosmology, defined as a set of parameters (and possibly a current engine attached to it)."""

    _default_cosmological_parameters = dict(h=0.7, Omega_cdm=0.25, Omega_b=0.05, Omega_k=0.,
                                            sigma8=0.8, k_pivot=0.05, n_s=0.96, alpha_s=0.,
                                            beta_s=0., r=0., n_t='scc', alpha_t='scc',
                                            T_cmb=constants.TCMB, m_ncdm=None,
                                            neutrino_hierarchy=None,
                                            T_ncdm_over_cmb=constants.TNCDM_OVER_CMB,
                                            N_eff=constants.NEFF, tau_reio=0.06,
                                            reionization_width=0.5, A_L=1.0, w0_fld=-1., wa_fld=0.,
                                            cs2_fld=1.)
    _default_calculation_parameters = dict(non_linear='', modes='s', lensing=False, z_pk=None,
                                           kmax_pk=10., ellmax_cl=2500, YHe='BBN', use_ppf=True)
    _conflict_parameters_no_alias = [('h', 'H0'),
                                    ('T_cmb', 'Omega_g', 'omega_g'),
                                    ('Omega_b', 'omega_b'),
                                    ('Omega_cdm', 'omega_cdm', 'Omega_c',
                                     'omega_c', 'Omega_m', 'omega_m'),
                                    ('Omega_k', 'omega_k'),
                                    ('N_ur', 'Omega_ur', 'omega_ur', 'N_eff'),
                                    ('m_ncdm', 'Omega_ncdm', 'omega_ncdm'),
                                    ('A_s', 'logA', 'sigma8'),
                                    ('tau_reio', 'z_reio')]
    _alias_parameters = {'omega_b': ('ombh2',), 'omega_cdm': ('omch2',),
                         'Omega_k': ('omk', 'Omega0_k',),'m_ncdm': ('mnu',),
                         'N_eff': ('nnu',), 'n_s': ('ns',), 'alpha_s': ('nrun',),
                        'beta_s': ('nrunrun',), 'tau_reio': ('tau',),
                        'Omega_m': ('Omega0_m',), 'Omega_cdm': ('Omega0_cdm', 'Omega_c'),
                        'Omega_b': ('Omega0_b',),
                        'Omega_ur': ('Omega0_ur',), 'Omega_ncdm': ('Omega0_ncdm',),
                        'Omega_fld': ('Omega0_fld',), 'T_cmb': ('T0_cmb',),
                        'Omega_g': ('Omega0_g',),
                        'logA': ('ln10^10A_s', 'ln10^{10}A_s', 'ln_A_s_1e10'),
                        'w0_fld': ('w',), 'wa_fld': ('wa',)}

    def __init__(self, engine=None, extra_params=None, **params):
        r"""
        Initialize :class:`Cosmology`.

        Note
        ----
        If ``Omega_m`` (or ``omega_m``) is provided, ``Omega_cdm`` is infered by subtracting
        ``Omega_b`` and the non-relativistic part of ``Omega_ncdm`` from ``Omega_m``.
        Massive neutrinos can be provided e.g. through ``m_ncdm`` or ``Omega_ncdm``/``omega_ncdm``
        with their temperatures w.r.t. CMB ``T_ncdm_over_cmb``.
        In the case of ``Omega_ncdm``, the neutrino energy density
        (see :func:`_compute_ncdm_momenta`) will be inverted to recover ``m_ncdm``.
        If a single value for ``m_ncdm`` or ``Omega_ncdm`` is provided, ``neutrino_hierarchy``
        can be set to ``None`` (default, single massive neutrino) or 'normal', 'inverted',
        'degenerate' (all neutrinos with same mass), which will determine the masses of the 3
        neutrinos. If the number of relativistic species ``N_ur`` is not provided (or ``None``),
        it will be determined from the desired effective number of neutrinos ``N_eff``
        (typically kept at 3.044 for 3 neutrinos whatever ``m_ncdm`` or
        ``Omega_ncdm``/``omega_ncdm``) and the number of massless neutrinos
        (:math:`m \leq 0.00017 \; \mathrm{eV}`), which are then removed from the list ``m_ncdm``.
        Parameter ``Omega_ncdm``/``omega_ncdm``
        (accessed as ``cosmo['Omega_ncdm']``/``cosmo['omega_ncdm']``)
        will always provide the total energy density of neutrinos (single value).
        The pivot scale ``k_pivot`` is in :math:`\mathrm{Mpc}^{-1}`.
        If 'non_linear' is required, we recommend "mead2020" (HMcode-2020) for class and camb matching.

        Parameters
        ----------
        engine : string, default=None
            Engine name, one of ['class', 'camb', 'eisenstein_hu', 'eisenstein_hu_nowiggle',
            'bbks', 'discoeb'].
            If ``None``, no engine is set.

        extra_params : dict, default=None
            Extra engine parameters, typically precision parameters.

        params : dict
            Cosmological and calculation parameters which take priority over the default ones.
        """
        check_params(params, conflicts=self.__class__._conflict_parameters)
        self._derived = {}
        self._engine = None
        self._input_params = merge_params(self.get_default_params(include_conflicts=False),
                                          params, conflicts=self.__class__._conflict_parameters)
        self._params = self._compile_params(self._input_params, engine=engine)
        self._set_jax()
        self._extra_params = {}
        if engine is not None:
            self.set_engine(engine, **(extra_params or {}))

    def tree_flatten(self):
        # WARNING: does not preserve key orders in _input_params, _params
        _numerical_param_names, _numerical_input_param_names = (getattr(self, '_numerical_param_names', None),
                                                                getattr(self, '_numerical_input_param_names', None))

        if _numerical_param_names is None:
            self._numerical_param_names = _numerical_param_names =\
                _filter_numerical_params(self._params)
        if _numerical_input_param_names is None:
            self._numerical_input_param_names = _numerical_input_param_names =\
                _filter_numerical_params(self._input_params)

        children = ({name: self._input_params[name] for name in _numerical_input_param_names},
                    {name: self._params[name] for name in _numerical_param_names},
                    self._engine)
        aux_data = {name: getattr(self, name) for name in ['_extra_params']}
        aux_data['_input_params'] = {name: value for name, value in self._input_params.items()\
                                     if name not in children[0]}
        aux_data['_params'] = {name: value for name, value in self._params.items()\
                               if name not in children[1]}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.__dict__.update(aux_data)
        new._derived = {}
        new._input_params, new._params, new._engine = children
        new._numerical_input_param_names = list(new._input_params)
        new._numerical_param_names = list(new._params)
        new._input_params.update(aux_data['_input_params'])
        new._params.update(aux_data['_params'])
        new._set_jax()
        return new

    @class_or_instancemethod
    def get_default_params(cls, of=None, include_conflicts=True):
        """
        Return default input parameters.

        Parameters
        ----------
        of : string, default=None
            One of ['cosmology', 'calculation'].
            If ``None``, returns all parameters.

        include_conflicts : bool, default=True
            Whether to include conflicting parameters (then all accepted parameters).

        Returns
        -------
        params : dict
            Dictionary of default parameters.
        """
        toret = super().get_default_params(of=of, include_conflicts=include_conflicts)
        engine = getattr(cls, '_engine', None)
        if engine is not None:  # cls is self
            toret.update(engine.get_default_params(of=of, include_conflicts=include_conflicts))
        return toret

    @class_or_instancemethod
    def get_default_parameters(cls):
        import warnings
        warnings.warn('get_default_parameters is deprecated, use get_default_params')
        return cls.get_default_params()

    def get_params(self, of='base'):
        """
        Return parameters.

        Parameters
        ----------
        of : string, default='input'
            One of ['cosmology', 'calculation', 'base', 'derived', 'extra', 'all'].
            If ``all``, returns base, derived and extra parameters.

        Returns
        -------
        params : dict
            Dictionary of parameters.
        """
        toret = super().get_params(of=of)
        if self._engine is not None:
            toret.update(self._engine.get_params(of=of))
        return toret

    @classmethod
    def _compile_params(cls, args, engine=None):
        """
        Compile parameters ``args``:

        - normalise parameter names
        - perform immediate parameter derivations (e.g. omega => Omega)
        - set neutrino masses if relevant
        - if Omega_m provided, compute Omega_cdm from Omega_b and non-relativistic ncdm

        Parameters
        ----------
        args : dict
            Input parameter dictionary, without parameter conflicts.

        engine : string, default=None
            Engine name, one of ['class', 'camb', 'eisenstein_hu', 'eisenstein_hu_nowiggle',
            'bbks', 'discoeb'].
            If ``None``, set as :class:`BaseEngine`.

        Returns
        -------
        params : dict
            Normalised parameter dictionary.

        Raises
        ------
        CosmologyInputError
            If ``neutrino_hierarchy`` is not one of [None, 'normal', 'inverted', 'degenerate'].
            If ``neutrino_hierarchy`` is not ``None`` and ``m_ncdm`` is provided as a list.
            If ``neutrino_hierarchy`` is not ``None`` and ``m_ncdm`` is negative.
            If ``neutrino_hierarchy`` is 'normal' or 'inverted' and total mass is below minimum.
            If the sum of ``w0_fld`` and ``wa_fld`` is larger than 1/3.
            If one of ['Omega_cdm', 'Omega_b', 'T_cmb', 'h', 'A_s', 'sigma8',
            'm_ncdm', 'T_ncdm_over_cmb'] is negative.
            If ``YHe`` is not float and not 'BBN'.
            If ``n_t`` or ``alpha_t`` is not float and not 'SCC'.

        TypeError
            If ``Omega_ncdm`` and ``T_ncdm_over_cmb`` are of different lengths.
            If ``Omega_ncdm`` or ``T_ncdm_over_cmb`` are not list.

        ValueError
            If ``N_ncdm`` is not equal to length of ``m_ncdm``.

        References
        ----------
        https://github.com/bccp/nbodykit/blob/master/nbodykit/cosmology/cosmology.py
        for neutrino mass hierarchies:
            https://github.com/LSSTDESC/CCL/blob/66397c7b53e785ae6ee38a688a741bb88d50706b/pyccl/core.py#L461
            https://arxiv.org/pdf/1907.12598.pdf
        for calling 'z_pk':
        https://github.com/LSSTDESC/CCL/blob/d2a5630a229378f64468d050de948b91f4480d41/src/ccl_core.c
        for defining `n_t` and `alpha_t` as 'SCC':
            https://github.com/cmbant/CAMB/blob/master/camb/initialpower.py
        """
        params = {}
        params.update(args)

        if engine is not None:
            engine = get_engine(engine)
        else:
            engine = BaseEngine

        from .jax import use_jax, exception_or_nan

        from .jax import for_cond_loop_numpy

        uses_jax = use_jax(*params.values())
        if uses_jax:
            from jax import numpy as jnp
            from .jax import for_cond_loop_jax as for_cond_loop
            from jax.lax import cond
        else:
            from .jax import for_cond_loop_numpy as for_cond_loop
            from .jax import cond_numpy as cond
            jnp = np

        def _make_float(value):
            # constants stay constants: in a function that jax compiles, an array of jax.numpy would be traced, and e.g. the universe not known to be flat
            return numpy_jax(*(value if isinstance(value, (tuple, list)) else [value])).array(value, dtype='f8')

        if 'H0' in params:
            params['h'] = params.pop('H0') / 100.

        def set_alias(params_name, aliases):
            for alias in aliases:
                if alias not in params:
                    continue
                # pop because we copied everything
                assert params_name not in params, 'found both {} and {},\
                must be added to _conflict_parameters'.format(alias, params_name)
                params[params_name] = params.pop(alias)

        omegas = ['omega_b', 'omega_cdm', 'omega_m']
        for name in omegas:
            set_alias(name, cls._alias_parameters.get(name, ()))

        h = params['h']
        # the physical densities as given, kept alongside the reduced ones: the neutrino mass solve
        # below wants a density that does not carry h, and `Omega * h**2` is not that -- it is a
        # round trip through a traced h, so the solve ends up depending on a parameter its answer
        # does not, and jax cannot fold a loop whose input is traced
        input_omegas = {}
        for name, value in list(params.items()):
            # the engine reads its own parameters under the name that it declares
            if name.startswith('omega') and name not in engine._default_cosmological_parameters:
                omega = params.pop(name)
                Omega = _make_float(omega)  # array to cope with tuple, lists for e.g. omega_ncdm
                if use_jax(Omega) or np.any(Omega != 0.):  # 0 does not depend on h
                    Omega = Omega / h**2
                params_name = name.replace('omega', 'Omega')
                assert params_name not in params, 'found both {} and {},\
                    must be added to _conflict_parameters'.format(name, params_name)
                params[params_name] = Omega
                input_omegas[params_name] = omega

        for name, aliases in cls._alias_parameters.items():
            if name in omegas:
                continue
            set_alias(name, aliases)

        if 'logA' in params:
            params['A_s'] = jnp.exp(params.pop('logA')) * 10**(-10)

        if 'Omega_g' in params:
            params['T_cmb'] = (params.pop('Omega_g') * h**2 *constants.rho_crit_over_kgph_per_mph3\
                               / (4. / constants.c**3 * constants.Stefan_Boltzmann))**(0.25)

        def _make_list(li, name):
            if isinstance(li, (tuple, list, np.ndarray)) or use_jax(li):
                return list(li)
            raise TypeError('{} must be a list'.format(name))

        T_ncdm_over_cmb = params.get('T_ncdm_over_cmb', None)

        def prepare_T_ncdm_over_cmb(T_ncdm_over_cmb, N_ncdm):
            if T_ncdm_over_cmb is None:
                T_ncdm_over_cmb = constants.TNCDM_OVER_CMB
            if np.ndim(T_ncdm_over_cmb) == 0:
                T_ncdm_over_cmb = [T_ncdm_over_cmb] * N_ncdm
            T_ncdm_over_cmb = _make_list(T_ncdm_over_cmb, 'T_ncdm_over_cmb')
            if N_ncdm and not len(T_ncdm_over_cmb):
                T_ncdm_over_cmb = [constants.TNCDM_OVER_CMB]
            if len(T_ncdm_over_cmb) != N_ncdm:
                raise TypeError('T_ncdm_over_cmb and m_ncdm must be of same length, '
                                f'found {len(T_ncdm_over_cmb)} != {N_ncdm}')
            return T_ncdm_over_cmb

        if 'm_ncdm' in params:
            m_ncdm = params.pop('m_ncdm')
            Omega_ncdm = None
        else:
            if 'Omega_ncdm' in params:
                Omega_ncdm = params.pop('Omega_ncdm')
                single_ncdm = False
                if Omega_ncdm is None:
                    Omega_ncdm = []
                else:
                    single_ncdm = np.ndim(Omega_ncdm) == 0
                if single_ncdm:  # a single massive neutrino
                    Omega_ncdm = [Omega_ncdm]
                Omega_ncdm = _make_list(Omega_ncdm, 'Omega_ncdm')
                T_ncdm_over_cmb = prepare_T_ncdm_over_cmb(T_ncdm_over_cmb, len(Omega_ncdm))
                m_ncdm = []
                h = params['h']

                def solve_newton(omega_ncdm, m, T_eff, loop):
                    # m is a starting guess
                    omega_check = compute_ncdm_momenta(T_eff, m, z=0, out='rho')\
                        / constants.rho_crit_over_Msunph_per_Mpcph3

                    def body_fun(i, args):
                        m, omega_check = args
                        domegadm = compute_ncdm_momenta(T_eff, m, z=0, out='drhodm')\
                            / constants.rho_crit_over_Msunph_per_Mpcph3
                        m = m + (omega_ncdm - omega_check) / domegadm
                        omega_check = compute_ncdm_momenta(T_eff, m, z=0, out='rho')\
                            / constants.rho_crit_over_Msunph_per_Mpcph3
                        return m, omega_check

                    def cond_fun(i, args):
                        m, omega_check = args
                        # dispatching, since the solve runs in numpy whenever its own inputs are
                        # numpy, whatever the rest of the cosmology is doing
                        xnp = numpy_jax(omega_ncdm, omega_check)
                        return xnp.abs(omega_ncdm - omega_check) > 1e-15

                    m, omega_check = loop(0, _NCDM_SOLVE_MAXITER, cond_fun, body_fun, (m, omega_check))

                    return m

                # the physical density as the caller gave it, one entry per species however it was
                # spelled (`omega_ncdm=0.0006` and `omega_ncdm=[0.0006]` are the same cosmology).
                # `Omega_ncdm * h**2` would be the same number, but it is a round trip through a
                # traced `h`, and that is what used to put this solve -- whose answer does not
                # depend on `h` at all -- inside the trace at every evaluation.
                omega_ncdm = input_omegas.get('Omega_ncdm', None)
                if omega_ncdm is not None:
                    omega_ncdm = (jnp if use_jax(omega_ncdm) else np).ravel(omega_ncdm)
                for index, (Omega, T) in enumerate(zip(Omega_ncdm, T_ncdm_over_cmb)):
                    omega = Omega * h**2 if omega_ncdm is None else omega_ncdm[index]
                    T_eff = params['T_cmb'] * T
                    if use_jax(omega, T_eff, tracer_only=True):
                        m_ncdm.append(cond(omega == 0., lambda: 0.,
                                           lambda: solve_newton(omega, omega * 93.14, T_eff,
                                                                for_cond_loop)))
                    else:
                        # nothing the solve reads is traced, so it is arithmetic done once at
                        # tracing time and no loop reaches the trace: on a GPU that is the
                        # difference between 16 kernel launches per evaluation and none. The
                        # numpy loop also stops as soon as it has converged, which is 2 to 4 steps.
                        m_ncdm.append(0. if omega == 0. else
                                      solve_newton(omega, omega * 93.14, T_eff,
                                                   for_cond_loop_numpy))

                if single_ncdm:
                    m_ncdm = m_ncdm[0]

            else:
                m_ncdm = []

        single_ncdm = False
        if m_ncdm is None:
            m_ncdm = []
        else:
            single_ncdm = np.ndim(m_ncdm) == 0
        if single_ncdm:  # a single massive neutrino
            m_ncdm = [m_ncdm]

        m_ncdm = _make_list(m_ncdm, 'm_ncdm')
        T_ncdm_over_cmb = prepare_T_ncdm_over_cmb(T_ncdm_over_cmb, len(m_ncdm))

        if 'neutrino_hierarchy' in params:
            neutrino_hierarchy = params.pop('neutrino_hierarchy')
            # Taken from https://github.com/LSSTDESC/CCL/blob/66397c7b53e785ae6ee38a688a741bb88d50706b/pyccl/core.py#L461
            # Sum changes in the lower bounds...
            if neutrino_hierarchy is not None:
                if not single_ncdm:
                    raise CosmologyInputError(
                'neutrino_hierarchy {} cannot be passed with a list for m_ncdm, only with a sum.'\
                    .format(neutrino_hierarchy))
                sum_ncdm = m_ncdm[0]

                if 'm_ncdm' not in engine._check_ignore:

                    def error(value):
                        raise CosmologyInputError('Parameter {} should be positive,\
                                                  found {}'.format('m_ncdm', value))

                    sum_ncdm = exception_or_nan(sum_ncdm, sum_ncdm < 0., error)

                # Lesgourges & Pastor 2012, arXiv:1212.6154
                #deltam21sq = 7.62e-5
                # https://arxiv.org/pdf/1907.12598.pdf
                deltam21sq = 7.39e-5

                def solve_newton(sum_ncdm, m_ncdm, deltam21sq, deltam31sq):

                    # This is the Newton's method, solving s = m1 + m2 + m3,
                    # with dm2/dm1 = dsqrt(deltam21^2 + m1^2) / dm1 = m1/m2, similarly for m3
                    def body_fun(i, args):
                        m_ncdm, sum_check = args
                        dsdm1 = 1. + m_ncdm[0] / m_ncdm[1] + m_ncdm[0] / m_ncdm[2]
                        m_ncdm[0] = m_ncdm[0] + (sum_ncdm - sum_check) / dsdm1
                        m_ncdm[1] = jnp.sqrt(m_ncdm[0]**2 + deltam21sq)
                        m_ncdm[2] = jnp.sqrt(m_ncdm[0]**2 + deltam31sq)
                        return m_ncdm, sum(m_ncdm)

                    def cond_fun(i, args):
                        m_ncdm, sum_check = args
                        return jnp.abs(sum_ncdm - sum_check) > 1e-15

                    # m_ncdm is a starting guess
                    m_ncdm, sum_check = for_cond_loop(0, 1000, cond_fun, body_fun,
                                                      (m_ncdm, sum(m_ncdm)))

                    return m_ncdm

                if (neutrino_hierarchy == 'normal'):
                    #deltam31sq = 2.55e-3
                    deltam31sq = 2.525e-3

                    def error(value):
                        raise CosmologyInputError("If neutrino_hierarchy is normal, we are using"+\
                                                " the normal hierarchy and so m_ncdm must be" +\
                                                "greater than (~)0.0592, "+\
                                                "\nfound {:.2f}".format(value))

                    sum_ncdm = exception_or_nan(sum_ncdm, sum_ncdm**2 <\
                                                deltam21sq + deltam31sq, error)

                    # Split the sum into 3 masses under normal hierarchy, m3 > m2 > m1
                    m_ncdm = [0., deltam21sq, deltam31sq]
                    m_ncdm = solve_newton(sum_ncdm, m_ncdm, deltam21sq, deltam31sq)

                elif (neutrino_hierarchy == 'inverted'):
                    #deltam31sq = -2.43e-3
                    deltam32sq = -2.512e-3
                    deltam31sq = deltam32sq + deltam21sq

                    def error(value):
                        raise CosmologyInputError('If neutrino_hierarchy is inverted, we are' +\
                                                  'using the inverted hierarchy and so m_ncdm' +\
                                                  'must be greater than (~)0.0978, \nfound {:.2f}'\
                                                  .format(value))

                    sum_ncdm = exception_or_nan(sum_ncdm, sum_ncdm**2 <\
                                                -deltam31sq - deltam32sq, error)
                    # Split the sum into 3 masses under inverted hierarchy,
                    # m2 > m1 > m3, here ordered as m1, m2, m3
                    m_ncdm = [jnp.sqrt(-deltam31sq), jnp.sqrt(-deltam32sq), 1e-5]
                    m_ncdm = solve_newton(sum_ncdm, m_ncdm, deltam21sq, deltam31sq)

                elif (neutrino_hierarchy == 'degenerate'):
                    m_ncdm = [sum_ncdm / 3.] * 3

                else:
                    raise CosmologyInputError('Unkown neutrino mass type {}'\
                                              .format(neutrino_hierarchy))

                T_ncdm_over_cmb = [T_ncdm_over_cmb[0]] * 3

        N_ur = params.pop('N_ur', None)

        if 'Omega_ur' in params:
            T_ur = params['T_cmb'] * (4. / 11.)**(1. / 3.)
            rho = 7. / 8. * 4. / constants.c**3 *\
                constants.Stefan_Boltzmann * T_ur**4  # density, kg/m^3
            N_ur = params.pop('Omega_ur') / (rho / (h**2 * constants.rho_crit_over_kgph_per_mph3))

        m_ncdm = _make_float(m_ncdm)
        T_ncdm_over_cmb = _make_float(T_ncdm_over_cmb)
        # Check which of the neutrino species are non-relativistic today
        #m_massive = 0.00017  # Lesgourges et al. 2012
        m_massive = -np.inf  # best to keep same N_ncdm for sampling / emulating
        mask_m = m_ncdm > m_massive
        if not uses_jax:
            # Fill an array with the non-relativistic neutrino masses
            m_ncdm = m_ncdm[mask_m]#.tolist()
            T_ncdm_over_cmb = T_ncdm_over_cmb[mask_m]#.tolist()
        # arxiv: 1812.05995 eq. 84
        N_eff = params.pop('N_eff', constants.NEFF)
        # We remove massive neutrinos
        if N_ur is None:
            # and those of negative mass count negatively, hence spectra are continuous through 0
            N_ur = N_eff - sum(numpy_jax(m).where(m < 0., -1., 1.) * T_ncdm_over_cmb**4 * (4. / 11.)**(-4. / 3.)
                               for m, T_ncdm_over_cmb in zip(m_ncdm, T_ncdm_over_cmb))
            # Which is just the high-redshift limit of what is below; leaving it there for clarity
            # N_eff = (rho_r / rho_g - 1) / (7. / 8. * (4. / 11.)**(4. / 3.))  # as defined in
            # class_public https://github.com/lesgourg/class_public/blob/aa92943e4ab86b56970953589b4897adf2bd0f99/source/background.c#L2051
            # with rho_r = rho_g + rho_ur + 3. * pncdm and rho_ur = 7. / 8. *\
            #               (4. / 11.)**(4. / 3.) * N_ur * rho_g
            # so N_ur = N_eff - 3 * pncdm / rho_g / (7. / 8. * (4. / 11.)**(4. / 3.))
            # z = 1e10
            # pncdm = sum(_compute_ncdm_momenta(params['T_cmb'] * T, m, z=z, out='p')\
            # for T, m in zip(T_ncdm_over_cmb, m_ncdm))
            # rho_g = params['T_cmb']**4 * (1. + z)**4 * 4. / constants.c**3 *\
            # constants.Stefan_Boltzmann * constants.megaparsec_over_m**3 /\
            # (1e10 * constants.msun_over_kg)
            # N_ur = N_eff - 3. * pncdm / rho_g / (7. / 8. * (4. / 11.)**(4. / 3.))
        #if N_ur < 0.:  # camb can handle it, so remove for now
        #    raise ValueError('N_ur and m_ncdm must result in a number of relativistic\
        # neutrino species greater than or equal to zero.')
        params['N_ur'] = _make_float(N_ur)
        # params['N_eff'] = N_ur + sum(T_ncdm_over_cmb**4 * (4. / 11.)**(-4. / 3.)
        #                               for T_ncdm_over_cmb in T_ncdm_over_cmb)
        # number of massive neutrino species
        params['m_ncdm'] = m_ncdm
        params['T_ncdm_over_cmb'] = T_ncdm_over_cmb
        if params.get('N_ncdm', None) is not None:
            if params['N_ncdm'] != len(params['m_ncdm']):
                raise ValueError(('provided N_ncdm = {:d} does not match len(m_ncdm) = {:d}. Do '
                                 'not provide N_ncdm, but rather a list of m_ncdm of the correct'
                                 ' length, or neutrino_hierarchy.').format(params['N_ncdm'],
                                                                           len(params['m_ncdm'])))
            del params['N_ncdm']

        if params.get('z_pk', None) is None:
            # Same as pyccl, https://github.com/LSSTDESC/CCL/blob/d2a5630a229378f64468d050de948b91f4480d41/src/ccl_core.c
            from . import interpolator
            params['z_pk'] = interpolator.get_default_z_callable()
        if params.get('modes', None) is None:
            params['modes'] = ['s']
        for name in ['modes', 'z_pk']:
            if np.ndim(params[name]) == 0:
                params[name] = [params[name]]
        params['z_pk'] = np.sort(params['z_pk'])  # jax not needed
        if 0. not in params['z_pk']:
            params['z_pk'] = np.insert(params['z_pk'], 0, 0.)  # in order to normalise CAMB
                                                               # power spectrum with sigma8

        if 'Omega_m' in params:
            nonrelativistic_ncdm = (sum(BaseEngine._get_ncdm(params, z=0, out='rho')) - 3 *\
                                    sum(BaseEngine._get_ncdm(params, z=0, out='p'))) /\
                                        constants.rho_crit_over_Msunph_per_Mpcph3
            params['Omega_cdm'] = params.pop('Omega_m') - params['Omega_b'] - nonrelativistic_ncdm

        defaults = {'w0_fld': -1., 'wa_fld': 0., 'cs2_fld': 1.}
        for name, default in defaults.items():
            params[name] = _make_float(params.get(name, default))

        def error(value):
            raise CosmologyInputError('w(a -> 0) = w0_fld + wa_fld > 1 / 3 (found {:.2f}),\
                                       violates radiation domination at early time'.format(value))

        # 'interacting_thawing' of ebax has no wa: w(a) is built from w0, wp and wb, with w -> -1 at early times for any w0.
        # The w0 + wa limit below is a w0wa-parametrisation condition that does not apply to it.
        if params.get('ebax_model', '') != 'interacting_thawing':
            value = params['w0_fld'] + params['wa_fld']
            value = exception_or_nan(value, value >= 1. / 3., error)
            for name in ['w0_fld', 'wa_fld']:
                params[name] = jnp.where(jnp.isnan(value), jnp.nan, params[name])

        params['use_ppf'] = bool(params.get('use_ppf', True))

        from functools import partial
        def error(basename, value):
            raise CosmologyInputError('Parameter {} should be positive, found {}'\
                                      .format(basename, value))

        for basename in ['Omega_cdm', 'Omega_b', 'T_cmb', 'h', 'A_s', 'sigma8', 'm_ncdm',\
                         'T_ncdm_over_cmb']:
            if basename in params:
                value = _make_float(params[basename])
                if basename in engine._check_ignore:
                    pass
                else:
                    value = exception_or_nan(value, (value < 0.).any(), partial(error, basename))
                params[basename] = value

        def is_str(name, default_string, allowed_strings):
            value = params[name]
            if value is None:
                value = default_string
            if isinstance(value, str):
                value = value.upper()
                if value not in allowed_strings:
                    raise CosmologyInputError('Parameter {} should be either a float or one of {}'\
                                              .format(name, allowed_strings))
                params[name] = value
                return True
            params[name] = _make_float(value)
            return False

        is_str('YHe', 'BBN', allowed_strings=('BBN',))
        is_str('n_t', 'SCC', allowed_strings=('SCC',))
        is_str('alpha_t', 'SCC', allowed_strings=('SCC',))
        r, n_s = params['r'], params['n_s']
        # e.g. https://github.com/cmbant/CAMB/blob/master/camb/initialpower.py
        if params['n_t'] == 'SCC':
            params['n_t'] = - r / 8.0 * (2.0 - n_s - r / 8.0)
        if params['alpha_t'] == 'SCC':
            params['alpha_t'] = r / 8.0 * (r / 8.0 + n_s - 1)

        return params

    def set_engine(self, engine, set_engine=True, **extra_params):
        """
        Set engine for cosmological calculation.

        Parameters
        ----------
        engine : string
            Engine name, one of ['class', 'camb', 'eisenstein_hu', 'eisenstein_hu_nowiggle',
                'bbks', 'discoeb'].

        set_engine : bool, default=True
            Whether to attach returned engine to ``cosmology``.
            (Set ``False`` if e.g. you want to use this engine for a single calculation).

        extra_params : dict
            Extra engine parameters, typically precision parameters.
        """
        self._engine = _get_cosmology_engine(self, engine, set_engine=set_engine, **extra_params)

    def clone(self, base='input', engine=None, extra_params=None, **params):
        r"""
        Clone current cosmology instance, optionally updating engine and parameters.

        Parameters
        ----------
        base : string, default='input'
            If 'internal' or ``None``, update parameters in the internal
            :math:`h, \Omega, m_{cdm}` basis.
            If, e.g. input parameters are :math:`h, \omega_{b}, \omega_{cdm}`,
            ``clone(base='internal', h=0.7)`` returns the same cosmology,
            but with :math:`h = 0.7`; since :math:`\Omega_{b}, \Omega_{cdm}` are kept fixed,
            :math:`\omega_{b}, \omega_{cdm}` are modified.
            If 'input', update input parameters.
            With ``clone(base='input', h=0.7)`` :math:`\omega_{b}, \omega_{cdm}`
            are left unchanged, but :math:`\Omega_{b}, \Omega_{cdm}` are modified.

        engine : string, default=None
            Engine name, one of ['class', 'camb', 'eisenstein_hu', 'eisenstein_hu_nowiggle',
            'bbks', 'discoeb'].
            If ``None``, use same engine (class) as current instance.

        extra_params : dict, default=None
            Extra engine parameters, typically precision parameters.
            If ``None``, and engine class is kept unchanged, re-use current ones.

        params : dict
            Cosmological and calculation parameters which take priority over the current ones.

        Returns
        -------
        new : Cosmology
            Copy of current instance, with updated engine and parameters.

        Raises
        ------
        CosmologyInputError
            If ``base`` is not one of ['input', 'internal', None].
        """
        new = self.copy()
        check_params(params, conflicts=new.__class__._conflict_parameters)
        new._derived = {}
        if base == 'input':
            base_params = self._input_params.copy()
        elif base in ['internal', None]:
            base_params = self._params.copy()
        else:
            raise CosmologyInputError('Unknown parameter base {}'.format(base))
        new._input_params = merge_params(base_params, params,
                                         conflicts=new.__class__._conflict_parameters)
        if engine is None and self._engine is not None:
            engine = self._engine.__class__
        engine = get_engine(engine)
        new._params = new._compile_params(new._input_params, engine=engine)
        new._set_jax()
        if engine is not None:
            if extra_params is None:
                if engine.name == getattr(self._engine, 'name', None):
                    extra_params = getattr(self._engine, '_extra_params', {})
                else:
                    extra_params = {}
            new.set_engine(engine, **extra_params)
        return new


    def solve(self, param, func, target=0., limits=None, init=None, xtol=1e-6, maxiter=25):
        r"""
        Return cosmology ``cosmo`` that verifies ``func(cosmo) == target``,
        by varying parameter ``param``.
        TODO: implement multi-dimensional matching.

        Parameters
        ----------
        param : string
            Input parameter name, e.g. 'h'.

        func : callable, string
            Function that takes a :class:`Cosmology` instance (clone of ``self``)
            and returns a value,
            e.g. ``lambda cosmo: cosmo.get_thermodynamics().theta_star``.
            If 'theta_MC_100', match ``100 * cosmo['theta_cosmomc']`` to ``target``
            (and engine should be defined).

        target : float, default=0.
            Target value.

        limits : tuple, list, default=None
            Limits for ``param``. An error (or nan with JAX) will be raised if a root cannot be
            found within limits.

        init : float, tuple, default=None
            Initial value x0 to bracket the solution.
            One can provide the tuple (x0, dx) = (initial value, typical variation).

        xtol : float, default=1e-6
            Absolute tolerance on the value of ``param``.

        maxiter : int, default=25
            If convergence is not achieved in ``maxiter`` iterations, an error is raised.
            Must be >= 0.

        Returns
        -------
        new : Cosmology
            New cosmology instance with updated ``param`` value.

        Raises
        ------
        CosmologyInputError
            If ``func`` is not provided.
            If ``limits`` cannot be found within ``maxiter``.
            If solving for ``param`` fails within provided ``limits``.

        ValueError
            If ``limits`` is not provided and ``init`` is not a tuple (x0, dx).
            If ``func(cosmo)`` raises ``CosmologyError`` for some ``param`` value.
        """
        default_delta = {'h': [0.6, 0.8], 'H0': [60., 80.]}
        default_tol = {'h': 1e-6, 'H0': 1e-4}

        def f(value):
            try:
                new = self.clone(base='input', **{param: value})
                toret = func(new) - target
            except CosmologyError:
                raise ValueError
            return toret

        if func == 'theta_MC_100':
            def func(cosmo):
                return cosmo['theta_MC_100']
            if init is None and param in ['h', 'H0']:
                # From class_public
                init = 3.54 * target**2 - 5.455 * target + 2.548
                f1 = f(init)
                init = (init, f1, f1 * (2 * 3.54 * target - 5.455))
                if param == 'H0':
                    init = (100 * init[0], init[1], 100 * init[2])
        if func is None:
            raise CosmologyInputError('Provide func')
        if init is None:
            init = self[param]
        if not is_sequence(init):
            delta = default_delta.get(param, None)
            if delta is not None:
                dx = (delta[1] - delta[0]) / 2.
                f1 = f(init)
                dfdx = f(init + dx) - f1
                init = (init, f1 / dfdx, f1)
            elif limits is None:
                raise ValueError('provide either init tuple (x0, dx) = (initial value, typical \
                                 variation), or parameter limits')
        if xtol is None:
            xtol = default_tol.get(param, 1e-6)

        value = self[param]

        from .jax import bracket, bisect
        if init is not None:
            try:
                limits = bracket(f, init=init, maxiter=maxiter)
            except ValueError as exc:
                raise CosmologyInputError(
                    'Could not find proper {} value in the interval that matches target = {:.4f} \
                        with [f({:.3f}), f({:.3f})] = [{:.4f}, {:.4f}]'.\
                            format(param, target, *limits, *[f(x) + target for x in limits]))\
                                from exc

        try:
            value = bisect(f, limits=limits, xtol=xtol, maxiter=maxiter)
        except ValueError as exc:
            raise CosmologyInputError(
                'Could not find proper {} value in the interval that matches target = {:.4f} with \
                    [f({:.3f}), f({:.3f})] = [{:.4f}, {:.4f}]'\
                    .format(param, target, *limits, *[f(x) + target for x in limits])) from exc

        return self.clone(base='input', **{param: value})

    def __setstate__(self, state):
        """
        Set the class state dictionary.

        Parameters
        ----------
        state : dict
             State dictionary.
        """
        for name in ['params', 'input_params', 'derived']:
            setattr(self, '_{}'.format(name), state.get(name, {}))
        # Backward-compatibility
        #if 'N_eff' not in self._params:
        #    self._params['N_eff'] = self._params['N_ur'] + sum(T_ncdm_over_cmb**4 * \
        # (4. / 11.)**(-4. / 3.) for T_ncdm_over_cmb in self._params['T_ncdm_over_cmb'])
        #    del self._params['N_ur']
        self._set_jax()
        if state.get('engine', None) is not None:
            self.set_engine(state['engine']['name'], **state['engine']['extra_params'])

    def __getstate__(self):
        """
        Return this class state dictionary.

        Returns
        -------
        state : dict
            State dictionary.
        """
        state = {'engine': None}
        for name in ['params', 'input_params', 'derived']:
            state[name] = getattr(self, '_{}'.format(name))
        if getattr(self, '_engine', None) is not None:
            state['engine'] = {'name': self._engine.name,
                               'extra_params': self._engine._extra_params}
        return state

    @classmethod
    def from_state(cls, state):
        """
        Instantiate and initalise class with state dictionary.

        Parameters
        ----------
        state : dict
            State dictionary.

        Returns
        -------
        new : Cosmology
            New Cosmology instance.
        """
        new = cls.__new__(cls)
        new.__setstate__(state)
        return new

    @classmethod
    def read(cls, filename):
        """
        Read class from disk.

        Parameters
        ----------
        filename : string
            Filename with parameters.

        Returns
        -------
        new : Cosmology
            Cosmology instance loaded from disk.
        """
        import json
        filename = str(filename)
        if filename.endswith('.json'):
            with open(filename, 'r') as f:
                state = utils._restore_from_json(json.load(f))
        else:
            state = np.load(filename, allow_pickle=True)[()]
        return cls.from_state(state)

    @classmethod
    def load(cls, filename):
        """Deprecated. Use :meth:`read`."""
        import warnings
        warnings.warn('load() is deprecated, use read() instead.', DeprecationWarning, stacklevel=2)
        return cls.read(filename)

    def write(self, filename):
        """
        Write class to disk.

        Parameters
        ----------
        filename : string
            Filename to write parameters to.
        """
        import json
        filename = str(filename)
        utils.mkdir(os.path.dirname(filename))
        if filename.endswith('.json'):
            with open(filename, 'w') as f:
                json.dump(utils._prepare_for_json(self.__getstate__()), f)
        else:
            np.save(filename, self.__getstate__())

    def save(self, filename):
        """Deprecated. Use :meth:`write`."""
        import warnings
        warnings.warn('save() is deprecated, use write() instead.', DeprecationWarning, stacklevel=2)
        return self.write(filename)

    def __dir__(self):
        """
        List of non-duplicate members from all sections.
        Adapted from https://github.com/bccp/nbodykit/blob/master/nbodykit/cosmology/cosmology.py.

        Returns
        -------
        toret : list
            List of member names.
        """
        toret = super(Cosmology, self).__dir__()
        if self._engine is None:
            return toret
        for Section in self._engine._Sections.values():
            section_dir = dir(Section)
            for item in section_dir:
                if item in toret:
                    toret.remove(item)
                else:
                    toret.append(item)
        return toret

    def __getattr__(self, name):
        """
        Find the proper section, initialize it, and return its attribute.
        For example, calling ``cosmo.comoving_radial_distance`` will actually return
        ``cosmo.get_background().comoving_radial_distance``.
        Adapted from https://github.com/bccp/nbodykit/blob/master/nbodykit/cosmology/cosmology.py.

        Parameters
        ----------
        name : string
            Attribute name.

        Returns
        -------
        getattr : object
            Attribute value.


        Raises
        ------
        AttributeError
            If engine is not set
            If attribute is not found in any of engine's sections
        """
        if self._engine is None:
            raise AttributeError('Attribute {} not found; try setting an engine ("set_engine")?'\
                                 .format(name))
        # Resolving a name from the sections : cosmo.Omega0_m => cosmo.get_background().Omega0_m
        Sections = self._engine._Sections
        for section_name, Section in Sections.items():
            if hasattr(Section, name) and not any(
                hasattr(OtherSection, name) for OtherSection in Sections.values() if
                OtherSection is not Section):  # keep only single elements
                section = getattr(self._engine, 'get_{}'.format(section_name))()
                return getattr(section, name)
        raise AttributeError("Attribute {} not found in any of {} engine's products \
                             (rejecting duplicates)".format(
                                 name, self.engine.__class__.__name__))

    def __eq__(self, other):
        r"""
        Is ``other`` same as ``self``?

        Parameters
        ----------
        other : :class:`Cosmology`
            Other cosmology class.

        Returns
        -------
        is_equal : bool
            Whether ``other`` is equal to ``self``.
        """
        return type(other) is type(self) and _deepeq(other._params, self._params) and \
        other._engine == self._engine


class MetaSection(type(object)):

    """Metaclass registering :class:`BaseEngine`-derived classes."""

    _registry = {}

    def __new__(meta, name, bases, class_dict):
        return register_pytree_node_class(super().__new__(meta, name, bases, class_dict))


@utils.addproperty('engine')
class BaseSection(object, metaclass=MetaSection):

    """Base section."""

    def __init__(self, engine):
        self._np = engine._np

    def tree_flatten(self):
        return ({name: value for name, value in self.__dict__.items() if name not in
                 ['_engine', '_np']},), {'_np': self._np}

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.__dict__.update(aux_data)
        di, = children
        new.__dict__.update(di)
        return new


def _make_section_getter(section):

    def getter(self, engine=None, set_engine=True, **extra_params):
        engine = _get_cosmology_engine(self, engine=engine, set_engine=set_engine, **extra_params)
        toret = getattr(engine, 'get_{}'.format(section), None)
        if toret is None:
            raise CosmologyInputError(
                'Engine {} does not provide {}'.format(engine.__class__.__name__, section)
                )
        return toret()

    getter.__doc__ = """
    Get {}.

    Parameters
    ----------
    engine : string, default=None
        Engine name, one of ['class', 'camb', 'eisenstein_hu', 'eisenstein_hu_nowiggle',
        'eisenstein_hu_variants', 'bbks', 'discoeb'].
        If ``None``, returns current :attr:`Cosmology.engine`.

    set_engine : bool, default=True
        Whether to attach returned engine to ``cosmology``.
        (Set ``False`` if e.g. you want to use this engine for a single calculation).

    extra_params : dict
        Extra engine parameters, typically precision parameters.
    """.format(section)

    return getter


for section in _Sections:
    setattr(Cosmology, 'get_{}'.format(section.lower()), _make_section_getter(section.lower()))


def _get_all_conflicts(conflict_parameters_no_alias, alias_parameters):
    toret = []
    for conflicts in conflict_parameters_no_alias:
        conflicts = list(conflicts)
        for name in conflicts:
            for alias in alias_parameters.get(name, []):
                if alias not in conflicts:
                    conflicts.append(alias)
        toret.append(tuple(conflicts))
    for name, aliases in alias_parameters.items():
        if not any(name in conflicts for conflicts in conflict_parameters_no_alias):
            toret.append((name,) + tuple(aliases))
    return toret


Cosmology._conflict_parameters = _get_all_conflicts(Cosmology._conflict_parameters_no_alias,
                                                    Cosmology._alias_parameters)


def merge_params(args, moreargs, **kwargs):
    """
    Merge ``moreargs`` parameters into ``args``.
    ``moreargs`` parameters take priority over those defined in ``args``.

    Note
    ----
    ``args`` is modified in-place.

    Parameters
    ----------
    args : dict
        Base parameter dictionary.

    moreargs : dict
        Parameter dictionary to be merged into ``args``.

    **kwargs
        Extra arguments to be passed to :func:`find_conflicts`
        when looking for conflicting parameters to be popped from ``args``:
            - name : string
                Parameter name.

            - conflicts : list of strings, tuple of strings, list of tuples, default=tuple()
                List of conflicting parameter names.

    Returns
    -------
    args : dict
        Merged parameter dictionary.
    """
    for name in moreargs.keys():
        # pop those conflicting with me from the old pars
        for eq in find_conflicts(name, **kwargs):
            if eq in args:
                args.pop(eq)

    args.update(moreargs)
    return args


def check_params(args, **kwargs):
    """
    Check for conflicting parameters in ``args`` parameter dictionary.

    Parameters
    ----------
    args : dict
        Parameter dictionary.

    **kwargs
        Extra arguments to be passed to :func:`find_conflicts`
        when looking for conflicting parameters to be popped from ``args``:
            - name : string
                Parameter name.

            - conflicts : list of strings, tuple of strings, list of tuples, default=tuple()
                List of conflicting parameter names.

    Raises
    ------
    CosmologyInputError
        If conflicting parameters are both present in ``args``.
    """
    conf = {}
    for name in args:
        conf[name] = []
        for eq in find_conflicts(name, **kwargs):
            if eq == name:
                continue
            if eq in args:
                conf[name].append(eq)

    for name in conf:
        if conf[name]:
            raise CosmologyInputError(
                'Conflicting parameters are given: {}'.format([name] + conf[name])
                )


def find_conflicts(name, conflicts=tuple()):
    """
    Return conflicts corresponding to input parameter name.

    Parameters
    ---------
    name : string
        Parameter name.

    conflicts : list of strings, tuple of strings, list of tuples, default=tuple()
        List of conflicting parameter names.

    Returns
    -------
    conf : string, tuple
        Conflicting parameter names if name is in conflicts, else empty tuple.
    """
    # dict that defines input parameters that conflict with each other
    for conf in conflicts:
        if name in conf:
            return conf
    return ()


def _get_transverse_distance(distance, K):
    r"""Return the comoving transverse distance for the comoving radial distance ``distance``, in :math:`\mathrm{Mpc}/h`, and the curvature ``K``, in :math:`(h/\mathrm{Mpc})^{2}`."""
    from .jax import select, switch
    jnp = numpy_jax(distance, K)
    # When flat, sqrt(|K|) takes a placeholder value that keeps sqrt(|K|) distance << 1. Under jax.vmap the switch evaluates every branch,
    # and a 0 / 0 or an overflowing sinh in an unused branch would make the gradient NaN.
    sqrt_abs_K = jnp.sqrt(jnp.where(K == 0, 1e-20, jnp.abs(K)))

    def flat(distance): return distance
    def closed(distance): return jnp.sin(sqrt_abs_K * distance) / sqrt_abs_K
    def open(distance): return jnp.sinh(sqrt_abs_K * distance) / sqrt_abs_K

    return switch(select(K == 0, 0, select(K > 0, 1, 2)), [flat, closed, open], distance)


@utils.addproperty('H0', 'h', 'N_ur', 'N_ncdm', 'm_ncdm', 'm_ncdm_tot', 'N_eff', 'T0_cmb',
                   'T0_ncdm', 'w0_fld', 'wa_fld', 'cs2_fld',
                   'Omega0_cdm', 'Omega0_b', 'Omega0_k', 'K', 'Omega0_g', 'Omega0_ur', 'Omega0_r',
                   'Omega0_pncdm', 'Omega0_pncdm_tot', 'Omega0_ncdm', 'Omega0_ncdm_tot',
                   'Omega0_m', 'Omega0_Lambda', 'Omega0_fld', 'Omega0_de')
class BaseBackground(BaseSection):

    """Base background engine, including a few definitions."""

    def __init__(self, engine):
        super().__init__(engine)
        for name in ['H0', 'h', 'N_ur', 'N_ncdm', 'm_ncdm', 'm_ncdm_tot', 'N_eff', 'w0_fld',
                     'wa_fld', 'cs2_fld', 'K']:
            setattr(self, '_{}'.format(name), engine[name])
        self._T0_cmb = engine['T_cmb']
        self._T0_ncdm = self._np.array(engine['T_ncdm_over_cmb']) * self._T0_cmb
        for name in ['cdm', 'b', 'k', 'g', 'ur', 'r', 'ncdm', 'ncdm_tot', 'pncdm', 'pncdm_tot',
                     'm', 'Lambda', 'fld', 'de']:
            setattr(self, '_Omega0_{}'.format(name), engine['Omega_{}'.format(name)])
        for name in ['_m_ncdm', '_Omega0_pncdm', '_Omega0_ncdm']:
            setattr(self, name, self._np.array(getattr(self, name), dtype='f8'))

    def tree_flatten(self):
        children, aux_data = super().tree_flatten()
        aux_data['_N_ncdm'] = children[0].pop('_N_ncdm')
        return children, aux_data

    @utils.flatarray()
    def rho_ncdm(self, z, species=None):
        r"""
        Comoving density of non-relativistic part of massive neutrinos for each species,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        If ``species`` is ``None`` returned shape is (N_ncdm,) if ``z`` is a scalar,
        else (N_ncdm, len(z)).
        Else if ``species`` is between 0 and N_ncdm, return density for this species.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        Returns
        -------
        rho_ncdm : array
            Energy density of given ``species`` at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        params = {'h': self._h, 'T_cmb': self._T0_cmb, 'T_ncdm_over_cmb': self._T0_ncdm /\
                  self._T0_cmb, 'm_ncdm': self._m_ncdm}
        return BaseEngine._get_ncdm(params, z=z, species=species, out='rho')

    def rho_ncdm_tot(self, z):
        r"""
        Total comoving density of non-relativistic part of massive neutrinos,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_ncdm_tot : float, array
            Total energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self._np.sum(self.rho_ncdm(z, species=None), axis=0)

    @utils.flatarray()
    def p_ncdm(self, z, species=None):
        r"""
        Pressure of non-relativistic part of massive neutrinos for each species,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        If ``species`` is ``None`` returned shape is (N_ncdm,) if ``z`` is a scalar,
        else (N_ncdm, len(z)).
        Else if ``species`` is between 0 and N_ncdm, return pressure for this species.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        Returns
        -------
        p_ncdm : array
            Pressure at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        params = {'h': self._h, 'T_cmb': self._T0_cmb, 'T_ncdm_over_cmb': self._T0_ncdm /\
                self._T0_cmb, 'm_ncdm': self._m_ncdm}
        return BaseEngine._get_ncdm(params, z=z, species=species, out='p')

    def p_ncdm_tot(self, z):
        r"""
        Total pressure of non-relativistic part of massive neutrinos,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        p_ncdm_tot : float, array
            Total non-relativistic part of massive neutrino pressure at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self._np.sum(self.p_ncdm(z, species=None), axis=0)

    @utils.flatarray()
    def rho_g(self, z):
        r"""
        Comoving density of photons :math:`\rho_{g}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_g : float, array
            Comoving photon energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.Omega0_g * (1 + z) * constants.rho_crit_over_Msunph_per_Mpcph3

    @utils.flatarray()
    def rho_b(self, z):
        r"""
        Comoving density of baryons :math:`\rho_{b}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_b : float, array
            Comoving baryon energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.Omega0_b * self._np.ones_like(z) * constants.rho_crit_over_Msunph_per_Mpcph3

    @utils.flatarray()
    def rho_ur(self, z):
        r"""
        Comoving density of massless neutrinos :math:`\rho_{ur}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_ur : float, array
            Comoving massless neutrino energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.Omega0_ur * (1 + z) * constants.rho_crit_over_Msunph_per_Mpcph3

    def rho_r(self, z):
        r"""
        Comoving density of radiation :math:`\rho_{r}`,
        including photons and relativistic part of massive and massless neutrinos,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_r : float, array
            Comoving radiation energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.rho_g(z) + self.rho_ur(z) + 3. * self.p_ncdm_tot(z)

    @utils.flatarray()
    def rho_cdm(self, z):
        r"""
        Comoving density of cold dark matter :math:`\rho_{cdm}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_cdm : float, array
            Comoving cold dark matter energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.Omega0_cdm * self._np.ones_like(z) * constants.rho_crit_over_Msunph_per_Mpcph3

    @utils.flatarray()
    def rho_m(self, z):
        r"""
        Comoving density of matter :math:`\rho_{m}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_m : float, array
            Comoving matter energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
            rho_cdm + rho_b + rho_ncdm_tot - 3 * p_ncdm_tot
        """
        return self.rho_cdm(z) + self.rho_b(z) + self.rho_ncdm_tot(z) - 3. * self.p_ncdm_tot(z)

    @property
    def a_eq(self):
        r"""
        Scale factor at matter-radiation equality, :math:`\rho_{b} + \rho_{cdm} = \rho_{r}`, with all neutrinos counted as massless in :math:`\rho_{r}`.

        This is the convention of CAMB's ``zeq``. CLASS's ``z_eq`` splits massive neutrinos between matter and radiation instead:
        ``a_eq`` is then lower by 0.03% for a neutrino mass of 0.06 eV, but by 2.4% for 0.6 eV.

        Returns
        -------
        a_eq : float
            Scale factor at matter-radiation equality, unitless.
        """
        radiation_over_photons = 1. + 7. / 8. * (4. / 11.)**(4. / 3.) * self.N_eff
        a_eq = 3e-4
        # Fixed point: the first step is exact if cold dark matter dilutes as a^-3, the next ones are for dark matter that interacts or decays.
        for _ in range(5):
            z = 1. / a_eq - 1.
            a_eq = a_eq * radiation_over_photons * self.rho_g(z) / (self.rho_b(z) + self.rho_cdm(z))
        return a_eq

    @utils.flatarray()
    def rho_k(self, z):
        r"""
        Comoving density of curvature :math:`\rho_{k}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_k : float, array
            Comoving curvature energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.Omega0_k / (1 + z) * constants.rho_crit_over_Msunph_per_Mpcph3

    @utils.flatarray()
    def rho_Lambda(self, z):
        r"""
        Comoving density of cosmological constant :math:`\rho_{\Lambda}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_Lambda : float, array
            Comoving cosmological constant energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.Omega0_Lambda / (1 + z)**3 * constants.rho_crit_over_Msunph_per_Mpcph3

    @utils.flatarray()
    def rho_fld(self, z):
        r"""
        Comoving density of dark energy fluid :math:`\rho_{\mathrm{fld}}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_fld : float, array
            Comoving dark energy fluid energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`
        """
        return self.Omega0_fld * (1 + z) ** (3. * (1 + self.w0_fld + self.wa_fld)) *\
            self._np.exp(3. * self.wa_fld * (1. / (1 + z) - 1)) *\
                constants.rho_crit_over_Msunph_per_Mpcph3 / (1 + z)**3

    @utils.flatarray()
    def rho_de(self, z):
        r"""
        Total comoving density of dark energy :math:`\rho_{\mathrm{de}}`
        (fluid + cosmological constant),
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_de : float, array
            Comoving dark energy density (fluid + cosmological constant) at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`
        """
        # return self.rho_fld(z) + self.rho_Lambda(z)
        # Omega0_de for autodiff
        return self.Omega0_de * (1 + z) ** (3. * (self.w0_fld + self.wa_fld)) *\
            self._np.exp(3. * self.wa_fld * (1. / (1 + z) - 1)) *\
                constants.rho_crit_over_Msunph_per_Mpcph3

    @utils.flatarray()
    def rho_tot(self, z):
        r"""
        Comoving total density :math:`\rho_{\mathrm{tot}}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_tot : float, array
            Comoving total energy density at ``z``,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`
            rho_cdm + rho_b + rho_ncdm_tot + rho_g + rho_ur + rho_de
        """
        m = self.rho_cdm(z) + self.rho_b(z) + self.rho_ncdm_tot(z)  # - 3 * self.p_ncdm_tot(z)
        r = self.rho_g(z) + self.rho_ur(z)  # + 3 * self.p_ncdm_tot(z)
        de = self.rho_de(z)
        return m + r + de

    @utils.flatarray()
    def rho_crit(self, z):
        r"""
        Comoving critical density :math:`\rho_{c}`,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.

        This is defined as:

        .. math::

              \rho_{\mathrm{crit}}(z) = \frac{3 H(z)^{2}}{8 \pi G}.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        rho_c : float, array
            Comoving critical energy density,
            in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        return self.rho_tot(z) + self.rho_k(z)

    @utils.flatarray()
    def efunc(self, z):
        r"""
        Function giving :math:`E(z)`, where the Hubble parameter is defined as
        :math:`H(z) = H_{0} E(z)`, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        E_z : float, array
            H(z) / H0
        """
        return self._np.sqrt(self.rho_crit(z) * (1 + z)**3 /\
        constants.rho_crit_over_Msunph_per_Mpcph3)

    @utils.flatarray()
    def hubble_function(self, z):
        r"""
        Hubble function ``ba.index_bg_H``, in :math:`\mathrm{km}/\mathrm{s}/\mathrm{Mpc}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        H_z : float, array
            Hubble constant at ``z``.
        """
        return self.efunc(z) * self.H0

    @utils.flatarray()
    def T_cmb(self, z):
        r"""
        The CMB temperature, in :math:`K`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        T_cmb : float, array
            The CMB temperature, at ``z``.
        """
        return self.T0_cmb * (1 + z)

    @utils.flatarray()
    def T_ncdm(self, z, species=None):
        r"""
        Return the ncdm temperature (massive neutrinos), in :math:`K`.
        Returned shape is (N_ncdm,) if ``z`` is a scalar, else (N_ncdm, len(z)).

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        Returns
        -------
        T0_ncdm : float, array
            Temperature of ncdm for the given ``species`` at ``z``.
        """
        return self.T0_ncdm[species if species is not None else Ellipsis, None] * (1 + z)

    @utils.flatarray()
    def Omega_cdm(self, z):
        r"""
        Density parameter of cold dark matter, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_cdm : float, array
            Density parameter of cold dark matter at ``z``.
        """
        return self.rho_cdm(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_b(self, z):
        r"""
        Density parameter of baryons, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_b : float, array
            Density parameter of baryons at ``z``.
        """
        return self.rho_b(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_k(self, z):
        r"""
        Density parameter of curvature, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_k : float, array
            Density parameter of curvature at ``z``.
        """
        return self.rho_k(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_g(self, z):
        r"""
        Density parameter of photons, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_g : float, array
            Density parameter of photons at ``z``.
        """
        return self.rho_g(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_ur(self, z):
        r"""
        Density parameter of massless neutrinos, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_ur : float, array
            Density parameter of massless neutrinos at ``z``.
        """
        return self.rho_ur(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_r(self, z):
        r"""
        Density parameter of radiation, including photons and
        relativistic part of massive and massless neutrinos, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_r : float, array
            Density parameter of radiation at ``z``.
        """
        return self.rho_r(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_m(self, z):
        r"""
        Density parameter of non-relativistic (matter-like) component, including
        non-relativistic part of massive neutrino, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_m : float, array
            Density parameter of non-relativistic (matter-like) component at ``z``.
        """
        return self.rho_m(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_ncdm(self, z, species=None):
        r"""
        Density parameter of massive neutrinos, unitless.
        If ``species`` is ``None`` returned shape is (N_ncdm,) if ``z`` is a scalar,
        else (N_ncdm, len(z)).
        Else if ``species`` is between 0 and N_ncdm, return density for this species.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        Returns
        -------
        Omega_ncdm : float, array
            Density parameter of non-relativistic (matter-like) component at ``z``, unitless.
        """
        return self.rho_ncdm(z, species=species) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_ncdm_tot(self, z):
        r"""
        Total density parameter of massive neutrinos at ``z``, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_ncdm_tot : float, array
            Density parameter of total massive neutrino component at ``z``, unitless.
        """
        return self.rho_ncdm_tot(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_pncdm(self, z, species=None):
        r"""
        Density parameter of pressure of non-relativistic part of massive neutrinos at ``z``,
        unitless. If ``species`` is ``None`` returned shape is (N_ncdm,) if ``z`` is a scalar,
        else (N_ncdm, len(z)).
        Else if ``species`` is between 0 and N_ncdm, return density for this species.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        Returns
        -------
        Omega_pncdm : float, array
            Density parameter of pressure of non-relativistic part of massive neutrinos at ``z``
            for given ``species``, unitless.
        """
        return 3 * self.p_ncdm(z, species=species) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_pncdm_tot(self, z):
        r"""
        Total density parameter of pressure of non-relativistic part of massive neutrinos,
        unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_pncdm_tot : float, array
            Total density parameter of pressure of non-relativistic part of massive neutrinos
            at ``z``, unitless.
        """
        return 3 * self.p_ncdm_tot(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_Lambda(self, z):
        r"""
        Density of cosmological constant, unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_Lambda : float, array
            Density parameter of cosmological constant at ``z``.
        """
        return self.rho_Lambda(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_fld(self, z):
        r"""
        Density of dark energy fluid, unitless

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_fld : float, array
            Density of dark energy fluid at ``z``.
        """
        return self.rho_fld(z) / self.rho_crit(z)

    @utils.flatarray()
    def Omega_de(self, z):
        r"""
        Density of total dark energy (fluid + cosmological constant), unitless.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        Omega_de : float, array
            Density of total dark energy at ``z``.
        """
        return self.rho_de(z) / self.rho_crit(z)

    @utils.flatarray()
    def angular_diameter_distance(self, z):
        r"""
        Proper angular diameter distance, in :math:`\mathrm{Mpc}/h`.

        See eq. 18 of `astro-ph/9905116 <https://arxiv.org/abs/astro-ph/9905116>`_
        for :math:`D_{A}(z)`.

        Parameters
        ----------
        z : float, array
            Redshift.

        Returns
        -------
        angular_diameter_distance : float, array
            angular diameter distance to ``z``, in :math:`\mathrm{Mpc}/h`.
        """
        return _get_transverse_distance(self.comoving_radial_distance(z), self.K) / (1 + z)

    @utils.flatarray(iargs=[0, 1])
    def angular_diameter_distance_2(self, z1, z2):
        r"""
        Angular diameter distance of object at :math:`z_{2}` as seen by observer at :math:`z_{1}`,
        that is, :math:`S_{K}((\chi(z_{2}) - \chi(z_{1})) \sqrt{|K|}) / \sqrt{|K|} / (1 + z_{2})`,
        where :math:`S_{K}` is the identity if :math:`K = 0`, :math:`\sin` if :math:`K < 0`
        and :math:`\sinh` if :math:`K > 0`.
        camb's ``angular_diameter_distance2(z1, z2)`` is not used as it returns 0 when z2 < z1.

        Parameters
        ----------
        z1 : float, array
            Redshift of observer.

        z2 : float, array
            Redshift of object.

        Returns
        -------
        angular_diameter_distance_2 : float, array
            Angular diameter distance of object at :math:`z_{2}` as seen by observer at
            :math:`z_{1}`, in :math:`\mathrm{Mpc}/h`.
        """
        from .jax import exception

        def warn(z1, z2):
            if np.any(z2 < z1):
                import warnings
                warnings.warn(
                    f"Second redshift(s) z2 ({z2}) is less than first redshift(s) z1 ({z1})."
                    )

        exception(warn, z1, z2, level='warning')
        return _get_transverse_distance(self.comoving_radial_distance(z2) - self.comoving_radial_distance(z1), self.K) / (1 + z2)

    @utils.flatarray()
    def comoving_transverse_distance(self, z):
        r"""
        Comoving transverse distance, in :math:`\mathrm{Mpc}/h`.
        Can also use with :func:`comoving_angular_distance`

        See eq. 16 of `astro-ph/9905116 <https://arxiv.org/abs/astro-ph/9905116>`_
        for :math:`D_{M}(z)`.

        Parameters
        ----------
        z : float, array
            Redshift

        Returns
        -------
        comoving_transverse_distance : float, array
            comoving distance to redshift ``z``, in :math:`\mathrm{Mpc}/h`.
        """
        return self.angular_diameter_distance(z) * (1. + z)

    comoving_angular_distance = comoving_transverse_distance  # backward-compatibility

    @utils.flatarray()
    def luminosity_distance(self, z):
        r"""
        Luminosity distance, in :math:`\mathrm{Mpc}/h`.

        See eq. 21 of `astro-ph/9905116 <https://arxiv.org/abs/astro-ph/9905116>`_
        for :math:`D_{L}(z)`.

        Parameters
        ----------
        z : float, array
            Redshift

        Returns
        -------
        comoving_transverse_distance : float, array
            comoving distance to redshift ``z``, in :math:`\mathrm{Mpc}/h`.
        """
        return self.angular_diameter_distance(z) * (1. + z)**2

    def rs(self, z):
        from .jax import romberg

        astart = 1e-8
        astar = 1. / (1 + z)

        def dtauda(a):
            return 1. / (a**2 * self.hubble_function(1 / a - 1.) / (constants.c / 1e3))

        def dsoundda(a):
            # https://github.com/cmbant/CAMB/blob/758c6c2359764297e332ee2108df599506a754c3/fortran/results.f90#L1138
            R = 3 / 4. * a * self.Omega0_b / self.Omega0_g
            cs = (3 * (1 + R))**(-0.5)
            return dtauda(a) * cs

        limits = (astart, astar)
        try:
            return romberg(dsoundda, *limits, divmax=15, epsabs=1e-7, epsrel=1e-7) * self.h
        except ValueError as exc:
            raise CosmologyComputationError from exc


def get_default_z_interp(name):
    if name in ['rho_ncdm', 'p_ncdm']:
        zm = 1.
        return np.concatenate([np.linspace(0., zm, 20)[:-1], 1. /
        np.geomspace(1e-8, 1. / (1 + zm), 100)[::-1] - 1.])
        #return 1. / np.logspace(-8, 0., 120)[::-1] - 1.  # enough for 1e-6 relative precision
    elif name in ['time', 'age']:
        return 1. / np.logspace(-8, 0., 400)[::-1] - 1.
    elif name in ['comoving_radial_distance']:
        zm = 0.3
        return np.concatenate([np.linspace(0., zm, 20)[:-1], 1. /
        np.geomspace(1e-4, 1. / (1 + zm), 100)[::-1] - 1.])
    else:
        raise ValueError('No default z interpolation grid for {}'.format(name))


class DefaultBackground(BaseBackground):

    def __init__(self, engine):
        super().__init__(engine)
        self._cache = {}

    @utils.flatarray()
    def rho_ncdm(self, z, species=None):
        r"""
        Comoving density of non-relativistic part of massive neutrinos for each species,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        If ``species`` is ``None`` returned shape is (N_ncdm,) if ``z`` is a scalar,
        else (N_ncdm, len(z)).
        Else if ``species`` is between 0 and N_ncdm, return density for this species.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        Returns
        -------
        rho_ncdm : float, array
            Comoving density of non-relativistic part of massive neutrinos for each ``species``
            at ``z``, in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        name = 'rho_ncdm'
        if self.N_ncdm == 0:
            return np.zeros((0, z.size), dtype=z.dtype)
        func = getattr(BaseBackground, name)
        if species is None:
            species = np.arange(self.N_ncdm)

        if name not in self._cache:
            zc = get_default_z_interp(name)
            self._cache[name] = Interpolator1D(zc, func(self, zc).T)  # interpolation along axis = 0

        return self._cache[name](z).T[species]

    @utils.flatarray()
    def p_ncdm(self, z, species=None):
        r"""
        Pressure of non-relativistic part of massive neutrinos for each species,
        in :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        If ``species`` is ``None`` returned shape is (N_ncdm,) if ``z`` is a scalar,
        else (N_ncdm, len(z)).
        Else if ``species`` is between 0 and N_ncdm, return pressure for this species.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        species : list, int, default=None
            Species index (0-based). If ``None``, return all species.

        Returns
        -------
        p_ncdm : float, array
            Comoving pressure of non-relativistic part of massive neutrinos for each ``species``
            at ``z``, in units of :math:`10^{10} M_{\odot}/h / (\mathrm{Mpc}/h)^{3}`.
        """
        name = 'p_ncdm'
        if self.N_ncdm == 0:
            return np.zeros((0, z.size), dtype=z.dtype)
        func = getattr(BaseBackground, name)
        if species is None:
            species = np.arange(self.N_ncdm)

        if name not in self._cache:
            zc = get_default_z_interp(name)
            self._cache[name] = Interpolator1D(zc, func(self, zc).T)  # interpolation along axis = 0

        return self._cache[name](z).T[species]

    @utils.flatarray()
    def time(self, z):
        r"""
        Proper time (age of universe), in :math:`\mathrm{Gy}`.

        Parameters
        ----------
        z : float, array, default=0
            Redshift.

        Returns
        -------
        time : float, array
            Proper time (age of universe) at ``z``, in :math:`\mathrm{Gy}`.
        """
        name = 'time'
        if name not in self._cache:
            def integrand(z):
                return constants.c / 1e3 / (1. + z) / (100. * self.efunc(z))

            zc = 1. / np.logspace(-8, 0., 400)[::-1] - 1.
            # y-independent integrand: cumulative Simpson == the RK4 solve, one vectorised
            # evaluation instead of four per step (see jax.cumulative_quad).
            tmp = cumulative_quad(integrand, zc)
            self._cache[name] = Interpolator1D(zc, (tmp[-1] - tmp) / self.h /\
                                               constants.gigayear_over_megaparsec)
        return self._cache[name](z)

    @property
    def age(self):
        r"""
        The current age of the Universe, in :math:`\mathrm{Gy}`.

        Returns
        -------
        age : float
            The current age of the Universe, in :math:`\mathrm{Gy}`.
        """
        # Faster to not instiante Interpolator1D
        name = 'age'
        if name not in self._cache:
            def integrand(z):
                return constants.c / 1e3 / (1. + z) / (100. * self.efunc(z))

            zc = get_default_z_interp(name)
            tmp = cumulative_quad(integrand, zc)
            self._cache[name] = (tmp[-1] - tmp[0]) / self.h / constants.gigayear_over_megaparsec
        return self._cache[name]

    @utils.flatarray()
    def comoving_radial_distance(self, z):
        r"""
        Comoving radial distance, in :math:`mathrm{Mpc}/h`.

        See eq. 15 of `astro-ph/9905116 <https://arxiv.org/abs/astro-ph/9905116>`_
        for :math:`D_C(z)`.

        Parameters
        ----------
        z : float, array
            Redshift.

        Returns
        -------
        comoving_radial_distance : float, array
            Comoving radial distance to ``z``, in :math:`\mathrm{Mpc}/h`.
        """
        name = 'comoving_radial_distance'
        if name not in self._cache:
            def integrand(z):
                return constants.c / 1e3 / (100. * self.efunc(z))

            zc = get_default_z_interp(name)
            # y-independent integrand: cumulative Simpson == the RK4 solve exactly, with one
            # vectorised efunc evaluation instead of four per step (see jax.cumulative_quad).
            tmp = cumulative_quad(integrand, zc)
            self._cache[name] = Interpolator1D(zc, tmp)  # cubic interpolation takes a lot of time,
                                                         # but is very efficient
        return self._cache[name](z)

    @utils.flatarray()
    def growth_factor(self, z, mass='m', znorm=None):
        """
        Linear growth factor.

        Parameters
        ----------
        z : float, array
            Redshift.

        mass : str, default='m'
            The source of the growth.
            Can be 'm' for Omega_m, or 'cb' for Omega_cdm + Omega_b.

        znorm : float, default=None
            Redshift to normalize the growth factor to 1.

        Returns
        -------
        growth_factor : float, array
            Linear growth factor at ``z``. Normalized to 1 at ``znorm``.

        Raises
        ------
        ValueError
            If ``mass`` is not one of ['m', 'cb'].
        """
        name_factor = 'growth_factor_{}'.format(mass)
        name_rate = 'growth_rate_{}'.format(mass)
        if name_factor not in self._cache:

            if mass == 'm':
                Omega_mass = self.Omega_m
            elif mass == 'cb':
                def Omega_mass(z):
                    return self.Omega_cdm(z) + self.Omega_b(z)
            else:
                raise ValueError("mass must be one of ['m', 'cb']")

            def f1(eta):
                z = self._np.exp(- eta) - 1.
                w_fld = self.w0_fld + z / (1. + z) * self.wa_fld
                adotdot_over_a_over_H2 = -1. / 2. * (
                    1. - self.Omega_k(z) + self.Omega_r(z) + 3 * w_fld * self.Omega_de(z))
                return  - 1. - adotdot_over_a_over_H2

            def f2(eta):
                z = self._np.exp(- eta) - 1.
                return 3. / 2. * Omega_mass(z)

            # a hair beyond, so that `_GROWTH_ZMAX` itself is inside the solved range rather
            # than exactly on its edge, where rounding puts it out and returns a nan
            eta = np.linspace(-np.log(1. + _GROWTH_ZMAX) - 1e-6, 0., 201)
            zc = self._np.exp(- eta) - 1.
            Df_p0 = Df0 = self._np.exp(eta[0])

            # f1 and f2 depend on eta only (the equation is linear in (D, D') with
            # time-dependent coefficients), so evaluate them ONCE, vectorised, at every
            # abscissa the RK4 stepper visits -- the grid points and the midpoints --
            # instead of calling the Omega_* accessors four times per step inside the scan.
            # Each such call costs several spline evaluations (rho_ncdm and friends are
            # interpolator-backed), which dominated the solve.  Same stepper, same grid,
            # same result to round-off.
            eta_prev = np.concatenate([eta[:1], eta[:-1]])
            eta_mid = (eta_prev + eta) / 2.
            eta_all = np.concatenate([eta_prev, eta_mid, eta])
            f1_all, f2_all = f1(eta_all), f2(eta_all)
            nsteps = len(eta)
            coeffs = self._np.stack([eta - eta_prev,
                                     f1_all[:nsteps], f2_all[:nsteps],
                                     f1_all[nsteps:2 * nsteps], f2_all[nsteps:2 * nsteps],
                                     f1_all[2 * nsteps:], f2_all[2 * nsteps:]], axis=-1)

            # The equation is LINEAR in y = (D, D'), so one RK4 step is a fixed 2x2 matrix
            # map y_{n+1} = M_n y_n.  Building the M_n vectorised and taking their cumulative
            # product with an associative scan replaces a 201-step SEQUENTIAL scan (whose cost
            # is per-iteration dispatch overhead, not arithmetic) by batched 2x2 products of
            # log depth.  Same RK4 map, so the same result up to floating-point reassociation.
            nplus = self._np
            h = coeffs[..., 0]
            f1a, f2a, f1m, f2m, f1b, f2b = (coeffs[..., idx] for idx in range(1, 7))
            zeros, ones = nplus.zeros_like(h), nplus.ones_like(h)

            def amatrix(f1v, f2v):
                # y' = A y with A = [[0, 1], [f2, f1]]
                return nplus.stack([nplus.stack([zeros, ones], axis=-1),
                                    nplus.stack([f2v, f1v], axis=-1)], axis=-2)

            eye = nplus.stack([nplus.stack([ones, zeros], axis=-1),
                               nplus.stack([zeros, ones], axis=-1)], axis=-2)
            amat_a, amat_m, amat_b = amatrix(f1a, f2a), amatrix(f1m, f2m), amatrix(f1b, f2b)
            hh = h[..., None, None]
        # k1 = A_a y ; k2 = A_m (I + h/2 A_a) y ; k3 = A_m (I + h/2 K2) y ; k4 = A_b (I + h K3) y
            kmat1 = amat_a
            kmat2 = amat_m @ (eye + hh / 2. * kmat1)
            kmat3 = amat_m @ (eye + hh / 2. * kmat2)
            kmat4 = amat_b @ (eye + hh * kmat3)
            steps = eye + hh / 6. * (kmat1 + 2. * kmat2 + 2. * kmat3 + kmat4)

            y0 = self._np.array([Df0, Df_p0])
            if use_jax(steps):
                import jax
                # combine(a, b) = b @ a: later steps multiply on the left.
                cumulated = jax.lax.associative_scan(lambda a, b: b @ a, steps)
            else:
                cumulated = np.empty_like(steps)
                current = np.eye(2)
                for index in range(len(steps)):
                    current = steps[index] @ current
                    cumulated[index] = current
            Dplus, Dplusp = (cumulated @ y0).T
            # ONE spline build for both quantities: Interpolator1D interpolates along axis 0,
            # so factor and rate travel as two columns and share the knot setup (two separate
            # builds were ~half the cost of the whole growth call once the ODE was vectorised).
            both = self._np.stack([Dplus, Dplusp / Dplus], axis=-1)
            self._cache[name_factor + '_rate'] = Interpolator1D(zc[::-1], both[::-1])
            self._cache[name_factor] = lambda z, \
                _interp=self._cache[name_factor + '_rate']: _interp(z)[..., 0]
            self._cache[name_rate] = lambda z, \
                _interp=self._cache[name_factor + '_rate']: _interp(z)[..., 1]

        growthz = self._cache[name_factor](z)
        if znorm is not None:
            return (1. + znorm) * growthz
        return growthz / self._cache[name_factor](0.)

    @utils.flatarray()
    def growth_rate(self, z, mass='m'):
        r"""
        Linear growth rate :math:`f = d \ln D / d \ln a`.

        Parameters
        ----------
        z : float, array
            Redshift.

        mass : str, default='m'
            The source of the growth. Can be 'm' for Omega_m, or 'cb' for Omega_cdm + Omega_b.

        Returns
        -------
        growth_rate : float, array
            Linear growth rate at ``z``.
        """
        name_rate = 'growth_rate_{}'.format(mass)
        if name_rate not in self._cache:
            self.growth_factor(z=0., mass=mass)
        return self._cache[name_rate](z)
