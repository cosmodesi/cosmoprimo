"""Cosmological calculation with the Boltzmann code CLASS."""

import warnings

import numpy as np
from pyclass import base

from .cosmology import BaseBackground, BaseEngine, CosmologyInputError, CosmologyComputationError
from .interpolator import PowerSpectrumInterpolator1D, PowerSpectrumInterpolator2D


def get_class_version():
    """
    Return the version of CLASS wrapped by pyclass.

    Returns
    -------
    version : tuple
        (major, minor); (0, 0) if unknown.
    """
    try:
        from pyclass.base._version import class_version
        return tuple(int(number) for number in class_version.split('.')[:2])
    except Exception:
        return (0, 0)


class ClassEngine(BaseEngine):

    """Engine for the Boltzmann code CLASS."""
    name = 'class'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        params = self._params.copy()
        extra_params = self._extra_params.copy()
        params = extra_params | params
        lensing = params.pop('lensing')
        params['lensing'] = 'yes' if lensing else 'no'
        params['modes'] = ','.join(params['modes'])
        if 't' not in params['modes']: del params['r']
        params.setdefault('z_max_pk', max(params.pop('z_pk')))
        params.setdefault('P_k_max_h/Mpc', params.pop('kmax_pk'))
        params.setdefault('l_max_scalars', params.pop('ellmax_cl'))
        # 'mead2020': HMcode2020 of cosmoprimo.hmcode on CLASS's linear spectra, at any redshift (CLASS's own HMcode stops where nothing has
        # collapsed at its smallest mass: z ~ 1.6 at low amplitude). hmcode extrapolates the linear spectrum from 100 h/Mpc, so the table
        # reaches 200 h/Mpc, the last points of a table being its least accurate: with 100, CLASS's boost was 1.6-4% off CAMB's at z >= 3.5
        # (DESI fiducial), with 200 within 9e-4. CLASS's own HMcode2020 still runs when lensing is requested, for the lensed C_ell.
        self._hmcode = params['non_linear'] == 'mead2020'
        if self._hmcode:
            params['P_k_max_h/Mpc'] = max(params['P_k_max_h/Mpc'], 200.)
            if not lensing:
                params['non_linear'] = ''
                for name in ['hmcode_version', 'hmcode_min_k_max']:
                    params.pop(name, None)
        if params['non_linear']:
            # Seems fixed
            #params['z_max_pk'] = min(params['z_max_pk'], 2.)  # otherwise error
            non_linear = params['non_linear']
            # CLASS reads halofit_min_k_max / hmcode_min_k_max in 1/Mpc (they set precision parameter nonlinear_min_k_max)
            k_max_mpc = params['P_k_max_h/Mpc'] * self['h']
            # HMcode version, with the same names as the camb engine: 'mead' / 'hmcode' = HMcode2016 there.
            # CLASS >= 3.3 defaults to HMcode2020, so set the version explicitly, unless hmcode_version is given in extra_params.
            hmcode_versions = {'mead': '2016', 'hmcode': '2016', 'mead2016': '2016', 'mead2015': '2016',
                               'mead2020': '2020', 'mead2020_feedback': '2020_baryonic_feedback'}
            if non_linear in hmcode_versions:
                params['non_linear'] = 'hmcode'
                if get_class_version() >= (3, 3):  # hmcode_version does not exist (unread) in CLASS < 3.3
                    params.setdefault('hmcode_version', hmcode_versions[non_linear])
                elif hmcode_versions[non_linear] != '2016':  # CLASS < 3.3 runs HMcode2016 whatever is asked
                    warnings.warn(f'non_linear={non_linear!r} with engine \'class\': pyclass wraps CLASS {".".join(map(str, get_class_version()))}, '
                                  'which has no hmcode_version -- CLASS\'s own non-linear power (that of the lensed C_ell and C_L^pp) is HMcode2016, '
                                  'not HMcode2020 (C_L^pp 0.1-0.4% apart at L < 800); CLASS >= 3.3 is needed')
                params.setdefault('hmcode_min_k_max', k_max_mpc)
            elif non_linear in ['halofit']:
                params['non_linear'] = 'halofit'
                params.setdefault('halofit_min_k_max', k_max_mpc)
            else:
                raise CosmologyInputError('Unknown non-linear code {}'.format(non_linear))
            # As we cannot rescale sigma8 for the non-linear power spectrum
            # we rely on class's sigma8 matching
        else:
            params['A_s'] = BaseEngine._get_A_s_fid(self)
            if 'sigma8' in params: del params['sigma8']
            del params['non_linear']
        params['N_ncdm'] = self['N_ncdm']
        params['T_ncdm'] = params.pop('T_ncdm_over_cmb')
        if not params['N_ncdm']:
            params.pop('m_ncdm')
            params.pop('T_ncdm')
        params['use_ppf'] = 'yes' if params['use_ppf'] else 'no'
        params.setdefault('fluid_equation_of_state', 'CLP')
        if self._has_fld:
            params['Omega_Lambda'] = 0.  # will force non-zero Omega_fld
        else:
            for name in ['w0_fld', 'wa_fld', 'cs2_fld', 'use_ppf', 'fluid_equation_of_state']: del params[name]
        if 't' not in params['modes']:
            del params['n_t'], params['alpha_t']
        if params['beta_s']:
            raise CosmologyInputError('class does not take beta_s')
        else:
            del params['beta_s']
        #params.update(k_step_sub=0.015, k_step_super=0.0001, k_step_super_reduction=0.1)
        params.setdefault('k_per_decade_for_bao', 100)  # default is 70 (precisions.h)
        params.setdefault('k_per_decade_for_pk', 20)  # default is 10
        for name, value in params.items():
            if name in ['N_ncdm', 'hmcode_version']: continue  # keep hmcode_version a string ('2020', not '2020.0')
            try: params[name] = float(value)
            except: continue
        #for name in ['theta_s_100']:
        #    if name in params: params.pop('h')
        self._set_classy(params=params)

    def _set_classy(self, params):

        class _ClassEngine(base.ClassEngine):

            def compute(self, tasks):
                try:
                    return super(_ClassEngine, self).compute(tasks)
                except base.ClassInputError as exc:
                    raise CosmologyInputError from exc
                except base.ClassComputationError as exc:
                    raise CosmologyComputationError from exc

        self.classy = _ClassEngine(params=params)


class BaseClassBackground(object):

    def __init__(self, engine):
        super(BaseClassBackground, self).__init__(engine.classy)

    a_eq = BaseBackground.a_eq


class BaseClassThermodynamics(object):

    def __init__(self, engine):
        super(BaseClassThermodynamics, self).__init__(engine.classy)
        self.ba = engine.get_background()

    @property
    def theta_cosmomc(self):
        from .cosmology import _compute_rs_cosmomc
        rs, zstar = _compute_rs_cosmomc(self.ba.Omega0_b * self.ba.h**2, self.ba.Omega0_m * self.ba.h**2, self.ba.hubble_function)
        return rs * self.ba.h / self.ba.comoving_transverse_distance(zstar)

    @property
    def z_star_noreion(self):
        r"""Redshift at which the optical depth *excluding reionization* crosses one, unitless.

        Derived from the CLASS thermodynamics table by finding the redshift where
        the total optical depth equals ``1 + tau_reio``, i.e.
        :math:`-\ln[\exp(-\kappa)](z) = 1 + \tau_\mathrm{reio}`.
        This matches CAMB's definition of ``zstar``.
        """
        if not hasattr(self, '_z_star_noreion'):
            from scipy.interpolate import interp1d
            from scipy.optimize import brentq
            data = self.table()
            z = data['z']
            ekappa = data['exp(-kappa)']
            mask = (z > 100.) & (ekappa > 0.)
            z_m = z[mask]
            kappa_m = -np.log(ekappa[mask])
            mono = np.concatenate(([True], np.diff(kappa_m) > 0))
            z_m, kappa_m = z_m[mono], kappa_m[mono]
            kappa_of_z = interp1d(z_m, kappa_m, kind='cubic')
            target = 1. + self.tau_reio
            self._z_star_noreion = float(brentq(lambda zz: kappa_of_z(zz) - target, z_m[0], z_m[-1]))
        return self._z_star_noreion

    @property
    def rs_star_noreion(self):
        r"""Comoving sound horizon at :attr:`z_star_noreion`, in :math:`\mathrm{Mpc}/h`."""
        if not hasattr(self, '_rs_star_noreion'):
            self._rs_star_noreion = self.ba.comoving_sound_horizon(self.z_star_noreion)
        return self._rs_star_noreion

    @property
    def theta_star_noreion(self):
        r"""Sound horizon angle at :attr:`z_star_noreion`, equal to :math:`r_s / D_\mathrm{A}`, in radians."""
        if not hasattr(self, '_theta_star_noreion'):
            z = self.z_star_noreion
            self._theta_star_noreion = self.ba.comoving_sound_horizon(z) / self.ba.comoving_transverse_distance(z)
        return self._theta_star_noreion


class BaseClassPrimordial(object):

    def __init__(self, engine):
        super(BaseClassPrimordial, self).__init__(engine.classy)
        self._rsigma8 = engine._rescale_sigma8()

    @property
    def A_s(self):
        r"""Scalar amplitude of the primordial power spectrum at :math:`k_\mathrm{pivot}`, unitless."""
        return super(BaseClassPrimordial, self).A_s * self._rsigma8**2

    @property
    def ln_1e10_A_s(self):
        r""":math:`\ln(10^{10}A_s)`, unitless."""
        return np.log(1e10 * self.A_s)

    def pk_k(self, k, mode='scalar'):
        r"""
        The primordial spectrum of curvature perturbations at ``k``, generated by inflation, in :math:`(\mathrm{Mpc}/h)^{3}`.
        For scalar perturbations this is e.g. defined as:

        .. math::

            \mathcal{P_R}(k) = A_s \left (\frac{k}{k_\mathrm{pivot}} \right )^{n_s - 1 + 1/2 \alpha_s \ln(k/k_\mathrm{pivot})}

        See also: eq. 2 of `this reference <https://arxiv.org/abs/1303.5076>`_.

        Parameters
        ----------
        k : array_like
            Wavenumbers, in :math:`h/\mathrm{Mpc}`.

        mode : string, default='scalar'
            'scalar', 'vector' or 'tensor' mode.

        Returns
        -------
        pk : array, dict
            The primordial power spectrum if only one type of initial conditions (typically adiabatic),
            else dictionary of primordial power spectra corresponding to the tuples of initial conditions.
        """
        toret = super(BaseClassPrimordial, self).pk_k(k, mode=mode)
        if isinstance(toret, dict):
            for key, value in toret.items():
                toret[key] = value * self._rsigma8**2
        else:
            toret *= self._rsigma8**2
        return toret

    def pk_interpolator(self, mode='scalar'):
        """
        Return power spectrum interpolator.

        Parameters
        ----------
        mode : string, default='scalar'
            'scalar', 'vector' or 'tensor' mode.

        Returns
        -------
        interp : PowerSpectrumInterpolator1D, dict
            :class:`PowerSpectrumInterpolator1D` instance if only one type of initial conditions (typically adiabatic),
            else dictionary of class:`PowerSpectrumInterpolator1D` corresponding to the tuples of initial conditions.
        """
        toret = self.pk_k(1e-3, mode=mode)
        if isinstance(toret, dict):
            return {ic: PowerSpectrumInterpolator1D.from_callable(pk_callable=lambda k: self.pk_k(k, mode=mode)[ic]) for ic in toret}
        return PowerSpectrumInterpolator1D.from_callable(pk_callable=lambda k: self.pk_k(k, mode=mode))

    def table(self):
        r"""
        Return primordial table.

        Returns
        -------
        data : array
            Structured array containing primordial data.
        """
        table = super(BaseClassPrimordial, self).table()
        for name in table.dtype.names:
            if not name.startswith('k'):
                table[name] *= self._rsigma8**2


class BaseClassPerturbations(object):

    def __init__(self, engine):
        super(BaseClassPerturbations, self).__init__(engine.classy)


class BaseClassTransfer(object):

    def __init__(self, engine):
        super(BaseClassTransfer, self).__init__(engine.classy)


class BaseClassHarmonic(object):

    def __init__(self, engine):
        super(BaseClassHarmonic, self).__init__(engine.classy)
        self._rsigma8 = engine._rescale_sigma8()

    def unlensed_table(self, ellmax=-1, of=None):
        r"""
        Return table of unlensed :math:`C_{\ell}` (i.e. CMB power spectra without lensing and lensing potentials), unitless.

        Parameters
        ----------
        ellmax : int, default=-1
            Maximum :math:`\ell` desired. If negative, is relative to the requested maximum :math:`\ell`.

        of : list, default=None
            List of outputs, ['tt', 'ee', 'bb', 'te', 'pp', 'tp', 'ep']. If ``None``, return all computed outputs.

        Returns
        -------
        cell : array
            Structured array.

        Note
        ----
        Normalisation is :math:`C_{\ell}` rather than :math:`\ell(\ell+1)C_{\ell}/(2\pi)` (or :math:`\ell^{2}(\ell+1)^{2}/(2\pi)` in the case of
        the lensing potential ``pp`` spectrum).
        Usually multiplied by CMB temperature in :math:`\mu K`.
        """
        table = super(BaseClassHarmonic, self).unlensed_table(ellmax=ellmax, of=of)
        for name in table.dtype.names:
            if not name.startswith('ell'):
                table[name] *= self._rsigma8**2
        return table

    def lensed_table(self, ellmax=-1, of=None):
        r"""
        Return table of lensed :math:`C_{\ell}`, unitless.

        Parameters
        ----------
        ellmax : int, default=-1
            Maximum :math:`\ell` desired. If negative, is relative to the requested maximum :math:`\ell`.

        of : list, default=None
            List of outputs, ['tt', 'ee', 'bb', 'pp', 'te', 'tp']. If ``None``, return all computed outputs.

        Returns
        -------
        cell : array
            Structured array.
        """
        table = super(BaseClassHarmonic, self).lensed_table(ellmax=ellmax, of=of)

        for name in table.dtype.names:
            if not name.startswith('ell'):
                table[name] *= self._rsigma8**2
        return table


class BaseClassFourier(object):

    def __init__(self, engine):
        super(BaseClassFourier, self).__init__(engine.classy)
        self._rsigma8 = engine._rescale_sigma8()
        # non_linear='mead2020': the non-linear spectra are the linear ones times cosmoprimo.hmcode's matter ratio
        self._hmcode_engine = engine if getattr(engine, '_hmcode', False) else None
        self._hmcode_ratio = None

    def _get_hmcode_ratio(self, k, z):
        # cached with the (k, z) grid it was computed on: a later computation (e.g. the lensed C_ell) can resample CLASS's tables
        cached = self._hmcode_ratio
        if cached is None or cached[0].shape != k.shape or cached[1].shape != z.shape or not (np.array_equal(cached[0], k) and np.array_equal(cached[1], z)):
            from .hmcode import hmcode2020_ratio
            self._hmcode_ratio = cached = (k, z, hmcode2020_ratio(self, self._hmcode_engine))
        return cached[2]

    @property
    def sigma8_m(self):
        r"""Current r.m.s. of matter perturbations in a sphere of :math:`8 \mathrm{Mpc}/h`, unitless."""
        return super(BaseClassFourier, self).sigma8_m * self._rsigma8

    @property
    def sigma8_cb(self):
        r"""Current r.m.s. of cold dark matter + baryons perturbations in a sphere of :math:`8 \mathrm{Mpc}/h` unitless."""
        return super(BaseClassFourier, self).sigma8_cb * self._rsigma8

    def sigma_rz(self, r, z, of='delta_m', **kwargs):
        r"""Return the r.m.s. of `of` perturbations in sphere of :math:`r \mathrm{Mpc}/h`."""
        return self.pk_interpolator(non_linear=False, of=of, **kwargs).sigma_rz(r, z)

    def sigma8_z(self, z, of='delta_m'):
        r"""Return the r.m.s. of `of` perturbations in sphere of :math:`8 \mathrm{Mpc}/h`."""
        return self.sigma_rz(8., z, of=of)

    def pk_kz(self, k, z, non_linear=False, of='m'):
        r"""
        Return power spectrum, in :math:`(\mathrm{Mpc}/h)^{3}`, using original CLASS routine.

        Parameters
        ----------
        k : array_like
            Wavenumbers, in :math:`h/\mathrm{Mpc}`.

        z : array_like
            Redshifts.

        non_linear : bool, default=False
            Whether to return the non_linear power spectrum (if requested in parameters, with 'non_linear': 'halofit' or 'mead').

        of : string, default='delta_m'
            Perturbed quantities.
            Either 'delta_m' for matter perturbations or 'delta_cb' for cold dark matter + baryons perturbations.

        Returns
        -------
        pk : array
            Power spectrum array of shape (len(k), len(z)).
        """
        if non_linear and self._hmcode_engine is not None:
            return self.pk_interpolator(non_linear=True, of=of)(k, z)
        return super(BaseClassFourier, self).pk_kz(k, z, non_linear=non_linear, of=of) * self._rsigma8**2

    def table(self, non_linear=False, of='delta_m'):
        r"""
        Return power spectrum table, in :math:`(\mathrm{Mpc}/h)^{3}`.

        Parameters
        ----------
        non_linear : bool, default=False
            Whether to return the non_linear power spectrum (if requested in parameters, with 'non_linear': 'halofit' or 'mead').
            Computed only for ``of == 'delta_m'`` or 'delta_cb'.

        of : string, tuple, default='delta_m'
            Perturbed quantities.
            Either 'delta_m' for matter perturbations or 'delta_cb' for cold dark matter + baryons perturbations will use precomputed spectra.
            Else, e.g. ('delta_m', 'theta_cb') for the cross matter density - cold dark matter + baryons velocity power spectra, are computed on-the-fly.

        Returns
        -------
        k : array
            Wavenumbers.

        z : array
            Redshifts.

        pk : array
            Power spectrum array of shape (len(k), len(z)).
        """
        if non_linear and self._hmcode_engine is not None:
            k, z, pk = self.table(non_linear=False, of=of)
            return k, z, pk * self._get_hmcode_ratio(k, z)
        k, z, pk = super(BaseClassFourier, self).table(non_linear=non_linear, of=of)
        pk *= self._rsigma8**2
        return k, z, pk

    def pk_interpolator(self, non_linear=False, of='delta_m', **kwargs):
        """
        Return :class:`PowerSpectrumInterpolator2D` instance.

        Parameters
        ----------
        non_linear : bool, default=False
            Whether to return the non_linear power spectrum (if requested in parameters, with 'non_linear': 'halofit' or 'mead').
            Computed only for ``of == 'delta_m'`` or 'delta_cb'.

        of : string, tuple, default='delta_m'
            Perturbed quantities.
            Either 'delta_m' for matter perturbations or 'delta_cb' for cold dark matter + baryons perturbations will use precomputed spectra.
            Else, e.g. ('delta_m', 'theta_cb') for the cross matter density - cold dark matter + baryons velocity power spectra, are computed on-the-fly.

        kwargs : dict
            Arguments for :class:`PowerSpectrumInterpolator2D`.
        """
        ka, za, pka = self.table(non_linear=non_linear, of=of)
        return PowerSpectrumInterpolator2D(ka, za, np.abs(pka), **kwargs)  # abs for delta_m, phi_plus_psi


class Background(BaseClassBackground, base.Background):

    pass


class Transfer(BaseClassTransfer, base.Transfer):

    pass


class Perturbations(BaseClassPerturbations, base.Perturbations):

    pass


class Thermodynamics(BaseClassThermodynamics, base.Thermodynamics):

    pass


class Primordial(BaseClassPrimordial, base.Primordial):

    pass


class Harmonic(BaseClassHarmonic, base.Harmonic):

    pass


class Fourier(BaseClassFourier, base.Fourier):

    pass