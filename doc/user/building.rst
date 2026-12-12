.. _user-building:

Building
========

Requirements
------------
Only strict requirements are:

  - numpy
  - scipy

Extra requirements are:

  - `pyclass <https://github.com/adematti/pyclass>`_ (for CLASS)
  - `CAMB <https://github.com/cmbant/CAMB>`_ (for CAMB)
  - `pyfftw <https://github.com/pyFFTW/pyFFTW>`_ (for faster FFTs)

pip
---
To install **cosmoprimo**, simply run::

  python -m pip install git+https://github.com/cosmodesi/cosmoprimo

If you want to install extra requirements as well (pyclass, CAMB, astropy, pyfftw), run::

  python -m pip install git+https://github.com/cosmodesi/cosmoprimo#egg=cosmoprimo[class,camb,astropy,extras]

pyclass can be installed independently through::

  python -m pip install git+https://github.com/adematti/pyclass

B–P split neutrinos
-------------------

To use the optional ``bpnuclass`` engine, install a backend that provides
``pyclass.bpnuclass``. With three degenerate states, both inputs below are
mass sums in eV::

  from cosmoprimo import Cosmology

  equal = Cosmology(engine='bpnuclass', m_ncdm=0.15,
                    neutrino_hierarchy='degenerate', m_ncdm_pert_tot=0.15)
  split = equal.clone(m_ncdm_pert_tot=0.30)
  pk_cb = split.get_fourier().pk_interpolator(of='delta_cb')

Omitting ``m_ncdm_pert_tot`` ties it to the background mass. Supplying it
explicitly keeps it independent when cloning or fitting ``m_ncdm``.
Use a nonnegative background sum. A signed background requires a corresponding
radiation and density conversion before it can be supported by this interface.
