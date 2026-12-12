"""B–P split-neutrino CLASS engine, using the optional pyclass.bpnuclass binding."""
import numpy as np

from pyclass import bpnuclass
from . import classy
from .cosmology import CosmologyComputationError, CosmologyInputError


class BpnuClassEngine(classy.ClassEngine):
    """Split the background and perturbation masses of degenerate neutrinos.

    Use the usual `m_ncdm` and `neutrino_hierarchy='degenerate'` for a sum
    over three states. `m_ncdm_pert_tot` is the motion mass sum in eV and,
    when omitted, follows the background mass. Both are cosmology inputs.
    Use a nonnegative background sum, consistent with cosmoprimo's density
    conversion. The motion mass may be signed in the full hierarchy.
    """

    name = 'bpnuclass'
    _default_cosmological_parameters = dict(m_ncdm_pert_tot=None)

    def _set_classy(self, params):
        masses = np.atleast_1d(params.pop('m_ncdm', []))
        temperatures = np.atleast_1d(params.pop('T_ncdm', []))
        motion = params.pop('m_ncdm_pert_tot')
        # cosmoprimo tracks individual states; CLASS evolves a single
        # representative with the same mass and temperature and a degeneracy.
        if any(key in self._extra_params for key in ('m_ncdm_backg', 'm_ncdm_pert', 'm_ncdm_pert_tot', 'deg_ncdm')):
            raise CosmologyInputError('Set m_ncdm and m_ncdm_pert_tot as cosmology parameters')
        if motion is None:
            motion = sum(masses)
        if np.ndim(motion) or not np.isfinite(motion) or not np.all(np.isfinite(masses)):
            raise CosmologyInputError('Background and motion masses must be finite, with a scalar motion mass sum')
        if masses.size:
            if not np.all(masses == masses[0]) or not np.all(temperatures == temperatures[0]):
                raise CosmologyInputError('bpnuclass requires degenerate neutrino states of equal temperature')
            # Use the full hierarchy and direct pressure prescription of the
            # validated split solver. Explicit CLASS precision settings win.
            for key, value in dict(gauge='newtonian', evolver=0, ncdm_fluid_approximation=3,
                                   ncdm_split_fluid_approximation=0, ncdm_split_pressure_node_policy=0,
                                   ncdm_split_ceff_denominator_tol=0., ncdm_split_ceff_range_guard=0,
                                   ncdm_split_buffer_strength=0., ncdm_exact_thermal_derivative=1).items():
                params.setdefault(key, value)
            params.update(N_ncdm=1, deg_ncdm=masses.size, T_ncdm=temperatures[0],
                          m_ncdm_backg=masses[0], m_ncdm_pert=motion / masses.size)
        elif motion:
            raise CosmologyInputError('A motion mass requires massive species; for zero background mass pass m_ncdm=0')

        class _ClassEngine(bpnuclass.ClassEngine):
            def compute(self, tasks):
                try:
                    return super().compute(tasks)
                except bpnuclass.ClassInputError as exc:
                    raise CosmologyInputError(str(exc)) from exc
                except bpnuclass.ClassComputationError as exc:
                    raise CosmologyComputationError(str(exc)) from exc

        try:
            self.classy = _ClassEngine(params=params)
        except bpnuclass.ClassInputError as exc:
            raise CosmologyInputError(str(exc)) from exc


class Background(classy.BaseClassBackground, bpnuclass.Background):
    # CLASS 3.2.2 calls this transverse comoving distance "angular".
    comoving_transverse_distance = bpnuclass.Background.comoving_angular_distance


class Thermodynamics(classy.BaseClassThermodynamics, bpnuclass.Thermodynamics):
    pass


class Primordial(classy.BaseClassPrimordial, bpnuclass.Primordial):
    pass


class Perturbations(classy.BaseClassPerturbations, bpnuclass.Perturbations):
    pass


class Transfer(classy.BaseClassTransfer, bpnuclass.Transfer):
    pass


class Harmonic(classy.BaseClassHarmonic, bpnuclass.Harmonic):
    pass


class Fourier(classy.BaseClassFourier, bpnuclass.Fourier):
    pass
