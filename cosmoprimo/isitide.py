"""Cosmological calculation with the Boltzmann code CAMB adapted for isitIDE."""


import warnings

import numpy as np

from .camb import CambEngine, Background as CambBackground, Thermodynamics, Primordial, Transfer, Harmonic, Fourier
from .cosmology import CosmologyInputError
from . import utils, constants


np.int = int

class Background(CambBackground):

    """Implementing functions for IDE growth rates"""

    @utils.flatarray(dtype=np.float64)
    def growth_rate(self, z):
        r"""IDE growth rate :math:`f_Q = f + g` (:math:`f = d\ln D / d\ln a` of
        :math:`\delta_{cb}`), from isitide's linear growth ODE (background only).
        """
        try:
            return self.ba.get_fQ_growth_rate_from_ODE(z)
        except self._engine.camb.baseconfig.CAMBError as exc:
            raise CosmologyInputError from exc

    @utils.flatarray(dtype=np.float64)
    def growth_factor(self, z):
        r"""Growth factor :math:`D(z)` of :math:`\delta_{cb}`, normalized to D(0)=1, from isitide's
        linear growth ODE."""
        try:
            return self.ba.get_growth_factor_from_ODE(z)
        except self._engine.camb.baseconfig.CAMBError as exc:
            raise CosmologyInputError from exc


class IsitideEngine(CambEngine):

    """Engine for the isitide version of the Boltzmann code CAMB."""
    name = 'isitide'
    _default_cosmological_parameters = dict(w=-1.0, wa=0.0)
    _default_calculation_parameters = dict(dark_energy_model='IDEModel1')
    # IDE MOD: isitide's own HMcode2020 (IDE growth), not cosmoprimo.hmcode (uncoupled growth, kmax 200 h/Mpc, where isitide's HMcode times out)
    _cosmoprimo_hmcode = False

    def _set_camb(self):
        import isitide
        self.camb = isitide
