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
  - `ebax <https://github.com/adematti/ebax>`_ (for a differentiable Einstein-Boltzmann solver, in compiled CPU and CUDA code)
  - `DISCO-EB <https://github.com/cosmo-sims/DISCO-EB>`_ and `DISCO-CMB <https://github.com/cosmo-sims/DISCO-CMB>`_ (for a differentiable
    Einstein-Boltzmann solver, on GPU)
  - `pyfftw <https://github.com/pyFFTW/pyFFTW>`_ (for faster FFTs)

pip
---
To install **cosmoprimo**, simply run::

  python -m pip install git+https://github.com/cosmodesi/cosmoprimo

If you want to install extra requirements as well (pyclass, CAMB, astropy, pyfftw), run::

  python -m pip install git+https://github.com/cosmodesi/cosmoprimo#egg=cosmoprimo[class,camb,astropy,extras]

pyclass can be installed independently through::

  python -m pip install git+https://github.com/adematti/pyclass

ebax can be installed through::

  python -m pip install git+https://github.com/adematti/ebax

It compiles its solvers, for up to an hour and a half: see `its README <https://github.com/adematti/ebax#installation>`_ to build only what you need.

DISCO-EB (version 2) and DISCO-CMB can be installed through::

  python -m pip install "disco-cmb[cuda13]"

They run on Linux, on NVIDIA GPUs with the extra ``cuda13`` and the version of JAX for CUDA 13, on AMD GPUs with ``hip``, and on CPUs with ``cpu`` and the environment variable ``MODAX_TARGET=cpu``.
They need numba 0.61 on CPU, thus numpy < 2.3. Their solvers are compiled when first used, which takes minutes. Those for NVIDIA GPUs are kept on disk, but a program that uses several of them may compile some again the next times. The spectra of the CMB take a few GB of GPU memory.

With the version of JAX for CUDA 12, all the libraries of CUDA must be of version 12.9, as the linker cannot be older than the compiler. Install them first, then the solvers without their dependencies, which are for CUDA 13::

  python -m pip install nvidia-nvjitlink-cu12==12.9.86 nvidia-cuda-nvcc-cu12==12.9.86 cuda-bindings==12.9.11 cuda-core==1.3.1
  python -m pip install --no-deps disco-cmb==1.1.2 disco-eb==2.8.1 modax-solvers==0.11.0 numzyme==0.5.0 numba-cuda-mlir==0.5.2 cvxopt==1.3.3
