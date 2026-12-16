"""Tests of cosmoprimo.hmcode."""

import numpy as np


def test_hmcode_traced_cosmology():
    """HMcode2020 with a cosmology traced by jax (inside jit, the background parameters as inputs) gives the numpy result.

    Regression test: the halo radii, which follow Omega_m, were concatenated with numpy, failing under tracing."""
    import jax
    from cosmoprimo.fiducial import DESI
    from cosmoprimo.hmcode import HMcode2020

    jax.config.update('jax_enable_x64', True)
    cosmo = DESI(engine='eisenstein_hu')
    k = np.geomspace(1e-3, 10., 200)
    z = np.array([0., 1.])
    pk = cosmo.get_fourier().pk_interpolator(of='delta_m')(k, z=z)  # (nk, nz)
    names = ['Omega_m', 'Omega_b', 'Omega_cdm', 'Omega_de', 'h', 'n_s', 'w0_fld', 'wa_fld']
    background = {name: float(cosmo[name]) for name in names} | {'T_cmb': float(cosmo['T_cmb']), 'm_ncdm': cosmo['m_ncdm']}
    reference = HMcode2020(background)(k, z, pk)

    def nonlinear(values):
        return HMcode2020(background | dict(zip(names, values)))(k, z, pk)

    traced = jax.jit(nonlinear)(np.array([background[name] for name in names]))
    assert np.all(np.isfinite(reference)) and np.all(reference[k > 0.5] > pk[k > 0.5])  # the one-halo boost
    np.testing.assert_allclose(np.asarray(traced), reference, rtol=1e-8)
