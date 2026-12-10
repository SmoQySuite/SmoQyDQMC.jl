```@meta
CurrentModule = SmoQyDQMC
```

# SmoQyDQMC

Documentation for [SmoQyDQMC.jl](https://github.com/SmoQySuite/SmoQyDQMC.jl).
This package implements the determinant quantum Monte Carlo (DQMC) method for Hubbard
and electron-phonon interactions, including both Holstein and Su-Schrieffer-Heeger (SSH) style
electron-phonon coupling.

## Funding

Initial development of the v1.0 version of this package was supported by the U.S. Department of Energy, Office of Science, Basic Energy Sciences, under Award Number DE-SC0022311.
Further development of the v2.0 version of this package was supported by the National Science Foundation under grant No. OAC-2410280
and the Simons Foundation under a [Scientific Software Research Faculty award](https://www.simonsfoundation.org/2025/09/02/announcing-the-first-scientific-software-research-faculty-fellows/).

## Installation

To install [SmoQyDQMC.jl](https://github.com/SmoQySuite/SmoQyDQMC.jl),
simply open the Julia REPL and run the commands
```
julia> ]
pkg> add SmoQyDQMC
```
or equivalently via `Pkg` do
```
julia> using Pkg; Pkg.add("SmoQyDQMC")
```

### Updating

To update [SmoQyDQMC.jl](https://github.com/SmoQySuite/SmoQyDQMC.jl) try the following:
```
julia> ]
pkg> update SmoQyDQMC
```
However, sometimes this fails to update required dependencies.
If issues arise, we recommend first removing and then reinstalling [SmoQyDQMC.jl](https://github.com/SmoQySuite/SmoQyDQMC.jl):
```
julia> ]
pkg> remove SmoQyDQMC
pkg> add SmoQyDQMC
```

## Publication List

This section lists some of the publications that report results generated
using the [SmoQyDQMC.jl](https://github.com/SmoQySuite/SmoQyDQMC.jl) package.

```@bibliography
*
```

## Notable Package Dependencies

This section reviews some notable package dependencies.

### Re-exported Packages

The [SmoQyDQMC.jl](https://github.com/SmoQySuite/SmoQyDQMC.jl) package re-exports certain packages using
the [`Reexport.jl`](https://github.com/simonster/Reexport.jl.git) package in order to simplify the installation process.

- [`LatticeUtilities.jl`](https://github.com/SmoQySuite/LatticeUtilities.jl.git): Used to represent arbitrary lattice geometries.
- [`JDQMCFramework.jl`](https://github.com/SmoQySuite/JDQMCFramework.jl.git): Implements and exports the basic framework for running a DQMC simulation.
- [`JDQMCMeasurements.jl`](https://github.com/SmoQySuite/JDQMCMeasurements.jl.git): Implements various global, local and correlation measurements for a DQMC simulation.
- [`MuTuner.jl`](https://github.com/cohensbw/MuTuner.jl.git): Implements and exports an algorithm for tuning the chemical potential to achieve a target density in grand canonical Monte Carlo simulations.

### External Dependencies

- [`StableLinearAlgebra.jl`](https://github.com/SmoQySuite/StableLinearAlgebra.jl.git): Implements optimized numerical stabilization methods required by DQMC simulations.
- [`Checkerboard.jl`](https://github.com/SmoQySuite/Checkerboard.jl.git): Implements and exports the checkerboard method for approximating exponentiated hopping matrices by a sparse matrix.
- [`JLD2.jl`](https://github.com/JuliaIO/JLD2.jl.git): Package used to write data to binary files in an HDF5 compatible format. It is also recommended this package be used at the scripting level to implement checkpointing in a simulation.

## Citation

If you found this library to be useful in the course of academic work, please consider citing us:

```bibtex
@article{SciPostPhysCodeb.29-v2.0,
	title = {SmoQyDQMC.jl: A flexible implementation of determinant quantum Monte Carlo for Hubbard and electron-phonon interactions (version 2.0 release)},
	pages = {29-v2.0},
	author = {Cohen-Stead, Benjamin and Agarwal, Shruti and Costa, Sohan Malkaruge and Neuhaus, James and Ly, Andy Tanjaroon and Zhang, Yutan and Scalettar, Richard and Barros, Kipton and Johnston, Steven},
	journal = {SciPost Phys. Codebases},
	year = {2026},
	publisher = {SciPost},
	doi = {10.21468/SciPostPhysCodeb.29-v2.0},
	url = {https://scipost.org/10.21468/SciPostPhysCodeb.29-v2.0}
}

@article{SciPostPhysCodeb.29-r2.0,
	title = {Codebase release r2.0 for SmoQyDQMC.jl},
	pages = {29-r2.0},
	author = {Cohen-Stead, Benjamin and Agarwal, Shruti and Costa, Sohan Malkaruge and Neuhaus, James and Ly, Andy Tanjaroon and Zhang, Yutan and Scalettar, Richard and Barros, Kipton and Johnston, Steven},
	journal = {SciPost Phys. Codebases},
	year = {2026},
	publisher = {SciPost},
	doi = {10.21468/SciPostPhysCodeb.29-r2.0},
	url = {https://scipost.org/10.21468/SciPostPhysCodeb.29-r2.0}
}
```

## Contact Us

For questions and comments regarding this package, please email either Dr. Benjamin Cohen-Stead at [bcohenst@utk.edu](mailto:bcohenst@utk.edu) or Professor Steven Johnston at [sjohn145@utk.edu](mailto:sjohn145@utk.edu).