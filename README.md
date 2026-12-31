# cosmoprimo

**cosmoprimo** is a Python package for primordial cosmology, i.e. background and perturbation quantities typically predicted by Boltzmann codes.

- It provides the same interface (and parameter names!) to [CLASS](https://github.com/lesgourg/class_public), [CAMB](https://github.com/cmbant/CAMB), many of their extensions, JAX codes, emulators and fitting formulae,
  with the same units and definitions (e.g. fsigma8 as the amplitude of velocity perturbations in spheres of 8 Mpc/h).
- It has routines to manipulate these results: sigma8 rescaling, interpolators of power spectra and correlation functions, sigma(r, z), FFTLog, and filters that remove the BAO from them.
- It is JAX-friendly: most of it, apart from CLASS, CAMB and their extensions, can be compiled, batched and differentiated.
- It can train emulators of any engine, and comes with fiducial cosmologies (DESI, Planck, AbacusSummit...) and bindings to Cobaya and CosmoSIS.

## Quick start

```python
from cosmoprimo import Cosmology

cosmo = Cosmology(h=0.67, omega_cdm=0.12, omega_b=0.0224, logA=3.05, n_s=0.965, m_ncdm=0.06, engine='class', lensing=True)

cosmo.comoving_radial_distance(1.)                # in Mpc/h
cosmo.get_background().growth_rate(1.)
cosmo.get_thermodynamics().rs_drag                # sound horizon, in Mpc/h
pk = cosmo.get_fourier().pk_interpolator()        # linear matter power spectrum, in (Mpc/h)^3
pk(0.1, z=1.)                                     # wavenumbers are in h/Mpc
cosmo.get_fourier().sigma8_z(1., of='theta_cb')   # fsigma8
cosmo.get_harmonic().lensed_cl()['tt']            # C_l of the CMB, without unit
```

The notebooks go further:

- [examples.ipynb](nb/examples.ipynb): cosmoprimo basics;
- [differentiable.ipynb](nb/differentiable.ipynb): the JAX-friendly codes ebax, DISCO-EB and ace;
- [emulators.ipynb](nb/emulators.ipynb): how to use emulators, and to train yours;
- [bindings.ipynb](nb/bindings.ipynb): how to use cosmoprimo in Cobaya and CosmoSIS.

The API is described in the [documentation](https://cosmoprimo.readthedocs.io/).

## Engines

Select one with e.g. `Cosmology(engine='camb')`. Each needs its own package, see [Installation](#installation).

| `engine` | Code | JAX |
|---|---|---|
| `'class'` | [CLASS](https://github.com/lesgourg/class_public) | |
| `'camb'` | [CAMB](https://github.com/cmbant/CAMB) | |
| `'ebax'` | [ebax](https://github.com/adematti/ebax), Einstein-Boltzmann solver on CPU and GPU, with modified gravity, interacting and early dark energy, decaying dark matter... | yes |
| `'discoeb'` | [DISCO-EB](https://github.com/cosmo-sims/DISCO-EB) and [DISCO-CMB](https://github.com/cosmo-sims/DISCO-CMB), Einstein-Boltzmann solver on GPU, with curvature, dark energy and massive neutrinos | yes |
| `'ace'` | [emulators](https://github.com/CosmologicalEmulators) of the sound horizon, the matter power spectrum, and the CMB in LCDM | yes |
| path to a file | your own emulator, trained with `cosmoprimo.emulators` | yes |
| `'eisenstein_hu'`, `'eisenstein_hu_nowiggle'`, `'eisenstein_hu_nowiggle_variants'` | fitting formulae of [Eisenstein & Hu 1998](https://arxiv.org/abs/astro-ph/9709112), with and without BAO | yes |
| `'bbks'` | fitting formula of [BBKS](https://ui.adsabs.harvard.edu/abs/1986ApJ...304...15B/abstract) | yes |
| `'axiclass'` | [AxiCLASS](https://github.com/PoulinV/AxiCLASS): early dark energy | |
| `'mochiclass'` | [mochi_class](https://github.com/mcataneo/mochi_class_public): Horndeski gravity | |
| `'negnuclass'`, `'decnuclass'` | versions of CLASS with neutrinos of [negative mass](https://github.com/wullm/class_negnu), and neutrinos that decay | |
| `'dsclass'` | [DS-CLASS](https://github.com/PedroCarrilho/class_public): dark matter that scatters on dark energy | |
| `'isitgr'`, `'mgcamb'`, `'heftcamb'` | [ISiTGR](https://github.com/mishakb/ISiTGR), [MGCAMB](https://github.com/adematti/MGCAMB) and Horndeski [EFTCAMB](https://github.com/EFTCAMB/EFTCAMB): modified gravity | |
| `'isitide'` | version of CAMB with interacting dark energy | |
| `'astropy'`, `'tabulated'` | background only: astropy, or the distances and expansion rates of a table | |

## Derivatives

Differentiate a function that takes the parameters and creates the cosmology:

```python
import jax
from cosmoprimo import Cosmology

# Derivatives of an array, for a few parameters
derivatives = jax.jacfwd(lambda params: Cosmology(**params, engine='bbks').comoving_radial_distance([0.5, 1.]))(dict(omega_cdm=0.12, h=0.67))
# Derivatives of a number, for any number of parameters
gradient = jax.grad(lambda params: Cosmology(**params, engine='ebax').get_fourier().sigma8_m)(dict(omega_cdm=0.12, h=0.67, logA=3.05))
```

When imported, cosmoprimo turns on double precision in JAX, which accurate results need, unless the environment variable `JAX_ENABLE_X64` is set.
Apple GPUs do not support double precision: on a Mac, run JAX on the CPU, with `export JAX_PLATFORMS=cpu`.

## Installation

```bash
python -m pip install git+https://github.com/cosmodesi/cosmoprimo
```

The only strict requirements are numpy and scipy. Install the others as needed:

```bash
python -m pip install "cosmoprimo[class,camb,jax] @ git+https://github.com/cosmodesi/cosmoprimo"
```

| Extra | For |
|---|---|
| `class` | [pyclass](https://github.com/adematti/pyclass): CLASS, and its extensions axiclass, mochiclass, negnuclass, decnuclass and dsclass |
| `camb`, `isitgr`, `mgcamb` | the engines of the same names |
| `jax` | compilation, batches and derivatives |
| `discoeb` | DISCO-EB version 2 and DISCO-CMB |
| `extras` | [pyfftw](https://github.com/pyFFTW/pyFFTW), for a faster FFTLog |
| `astropy`, `plotting` | the engine astropy, and matplotlib |

DISCO-EB is made for GPUs and runs on Linux only (its solvers have no package for macOS): install `"disco-cmb[cuda13]"` too, with the version of JAX for CUDA 13; for CUDA 12, see [the installation page](doc/user/building.rst).
The spectra of the CMB take a few GB of GPU memory. DISCO-EB also runs on CPU, with `"disco-cmb[cpu]"` and `export MODAX_TARGET=cpu`, but then compiles for several minutes in each session.

ebax compiles its solvers, for up to an hour and a half: see [its README](https://github.com/adematti/ebax#installation) to build only what you need. The engine ace needs [jaxace](https://github.com/CosmologicalEmulators/jaxace),
[jaxmapse](https://github.com/CosmologicalEmulators/jaxmapse) and [jaxcapse](https://github.com/CosmologicalEmulators/jaxcapse).

## Acknowledgments

Much inspired by [pyccl](https://github.com/LSSTDESC/CCL/tree/master/pyccl) and [nbodykit's cosmology class](https://github.com/bccp/nbodykit/blob/master/nbodykit/cosmology/cosmology.py).
Help from [mcfit](https://github.com/eelregit/mcfit), [hankl](https://github.com/minaskar/hankl), [barry](https://github.com/Samreay/Barry).
Stephen Chen and Samuel Brieden for wallish2018 and brieden2022 BAO filters.
Rafaela Gsponer for typos.

## License

**cosmoprimo** is free software distributed under a BSD3 license. For details see the [LICENSE](https://github.com/cosmodesi/cosmoprimo/blob/main/LICENSE).
