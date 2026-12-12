"""Regression checks for the optional B-P engine against its cosmology parameter API."""
import numpy as np
import pytest

from cosmoprimo import Cosmology
from cosmoprimo.cosmology import CosmologyInputError

pytest.importorskip('pyclass.bpnuclass')


def test_split_masses():
    cosmo = Cosmology(engine='bpnuclass', m_ncdm=0.15, neutrino_hierarchy='degenerate',
                      A_s=2.1e-9, kmax_pk=0.5, z_pk=[0., 0.7],
                      extra_params=dict(output='mPk,dTk,vTk,nCl', number_count_contributions='rsd'))
    moved = cosmo.clone(m_ncdm_pert_tot=0.30)
    heavier = moved.clone(m_ncdm=0.24)
    equal = cosmo.clone(m_ncdm=0.24)
    for trial, background, motion in [(cosmo, .15, .15), (moved, .15, .30),
                                       (heavier, .24, .30), (equal, .24, .24)]:
        params = trial.engine.classy.get_params()
        assert int(params['N_ncdm']) == 1
        assert int(params['deg_ncdm']) == 3
        np.testing.assert_allclose(float(params['m_ncdm_backg']), background / 3.)
        np.testing.assert_allclose(float(params['m_ncdm_pert']), motion / 3.)
        np.testing.assert_allclose(trial['m_ncdm_tot'], background)
    np.testing.assert_allclose(cosmo.get_background().comoving_transverse_distance(.7),
                               moved.get_background().comoving_transverse_distance(.7))
    np.testing.assert_allclose(cosmo.get_thermodynamics().rs_drag, moved.get_thermodynamics().rs_drag)
    for field in ['delta_cb', 'theta_cb']:
        def power(trial):
            return trial.get_fourier().pk_interpolator(of=field)(.12, .7)
        assert not np.isclose(power(cosmo), power(moved), rtol=1e-6)
    with pytest.raises(CosmologyInputError):
        cosmo.clone(m_ncdm=[.01, .02, .03], neutrino_hierarchy=None)
