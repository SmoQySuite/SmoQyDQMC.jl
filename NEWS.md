# SmoQyDQMC.jl Release Notes

This file records the notable changes in each release of SmoQyDQMC.jl, starting with v2.1.0.
Release notes for earlier versions are available on the
[GitHub releases page](https://github.com/SmoQySuite/SmoQyDQMC.jl/releases).

## v2.1.1

This release removes unnecessary memory allocations during simulations by requiring a newer version of JDQMCFramework. Results are unchanged.

### Requirements

- The minimum JDQMCFramework version is now 1.3.1 (previously 1.3). In JDQMCFramework 1.3.0, the element-type check in each propagator multiplication method allocated memory on every call. Since these methods are called on every imaginary-time slice, every sweep allocated memory, which slowed simulations down and increased garbage-collection overhead.

## v2.1.0

This release adds support for propagators that combine the checkerboard approximation with exact exponentiation, and fixes a large number of bugs, several of which affect measured values. Please read the sections on behaviour changes and on fixes that change measurement results before upgrading existing simulations.

### Requirements

- Julia 1.10 or newer is now required (previously Julia 1.8).
- Updated minimum versions of the dependencies: JDQMCFramework 1.3, JDQMCMeasurements 1.10, Checkerboard 1.3.1, LatticeUtilities 2.1, MuTuner 1.3 and StableLinearAlgebra 1.6.

### New features

- `initialize_propagators` now accepts a vector of hopping IDs for the `checkerboard` keyword. Those hoppings use the checkerboard approximation and the rest are exponentiated exactly. `checkerboard = true` and `checkerboard = false` work as before. The EFA-HMC fermionic action derivative supports the new mixed propagators.
- `swap_update!` and `reflection_update!` no longer recalculate the propagators and Green's functions when the updated phonon modes do not couple to the electrons.
- `reg = Inf` in EFA-HMC updates now gives standard HMC without Fourier acceleration. Previously it froze all phonons.
- Bin files now record `BETA`, `DELTA_TAU`, `L_TAU` and `N_ORBITALS`, so bins can be merged even when the first bin file is not bin 1.
- The pIDs processed by `process_measurements`, `compute_function_of_correlations`, `compute_function_of_measurements` and the export functions are found from the merged bin file names, so they no longer need to be contiguous.

### Changes that may affect existing scripts

- **Each type of correlation measurement can now only be initialized once.** Pass all ID pairs in a single call to `initialize_correlation_measurements!`. Previously, initializing the same correlation in more than one call could silently drop data, because only the first call decided whether time-displaced data was written. A second call now throws an `ArgumentError`.
- **Invalid input now throws an `ArgumentError`.** Previously, such input was silently accepted, failed an `@assert`, or crashed later. This covers:
  - `TightBindingModel`, `HubbardModel`, `HubbardParameters` and `ExtendedHubbardModel`. Mismatched lengths, duplicate orbitals or bonds, and orbital IDs outside the unit cell are now rejected. Previously, invalid orbital IDs could silently put U on the wrong sites.
  - The electron-phonon model constructors and `add_*` functions, including SSH phonon IDs.
  - Correlation and composite correlation measurement initialization. Duplicate ID pairs, reused names, and out-of-bounds orbital and bond IDs are now rejected.
  - Invalid phonon IDs, types and pairs in `swap_update!`, `radial_update!` and `reflection_update!`.
  - `make_measurements!` without the tight-binding parameters.
  - `model_summary` without a tight-binding model, or with different spin-up and spin-down chemical potentials.
  - `write_measurements!` with a missing or zero measurement number. Previously it silently wrote bin 0 on every call.
  - `merge_bins` with no bins.
  - Invalid numbers of bins or pIDs when processing measurements.
- `rename_complete_simulation` throws an `ArgumentError` if the completed simulation's directory already exists. Previously it deleted that directory.
- The default `reflection_update!` and `swap_update!` methods for HSTs that do not implement them now throw a clear error. Previously they returned a value that caused a `BoundsError`.
- Spin-symmetric `local_updates!` with a tuple of HSTs returns the acceptance rates as a tuple.
- In `update_stabilization_frequency!`, the returned `updated` flag is now `true` when `n_stab` is incremented, and `n_stab` is never increased beyond `Lτ`.
- The keys of the binned correlation CSV files count displacements and imaginary-time slices from zero, matching the stats CSV files.

### Fixes that change measurement results

Results from earlier versions for the following quantities may be wrong and should be recomputed.

- **Phonon dispersion:** models with two or more phonon modes coupled the wrong phonons.
- **Dispersion energy:** `measure_dispersion_energy` had a spurious factor of 1/2.
- **Holstein couplings to frozen phonons:** the Holstein bosonic action and its derivative checked the mass of the wrong phonon, so couplings to frozen (infinite-mass) phonons were never skipped.
- **Extended Hubbard energy:** `measure_ext_hub_energy` omitted the same-spin exchange term.
- **Spin-down hopping measurements:**
  - The spin-down hopping energy, hopping amplitude and hopping inversion were measured using the spin-up hoppings.
  - The spin-averaged values ignored the spin-down hoppings.
- **Hopping inversion:** a hopping is now counted as inverted if `Re[conj(t0) * t] < 0`. Bonds with zero bare hopping were previously always counted as inverted.
- **Time-displaced current correlations:** the spin-resolved `current_updn` and `current_dnup` correlations, standard and composite, used the wrong spin's hoppings whenever the hoppings are spin dependent.
- **Holstein energy:** `measure_holstein_energy` dropped the imaginary part of the density, which biased it when there is a phase problem.
- **Stabilization error:** spin-symmetric `local_updates!` reported the stabilization error of the last time slice rather than the largest error over the sweep.
- **Exported correlation bins:** `export_correlation_bins_to_h5` wrote the data of the first pID for every pID.

### Other bug fixes

- **Crashes the first time a measurement was made:**
  - Several composite correlation measurements threw an `UndefVarError`: equal-time `current_upup`, `current_dndn` and `current_updn`, and time-displaced `density_dndn`, `greens_tautau` and `greens_tautau_dn`.
  - `measure_ssh_energy` threw a `MethodError` with a complex Green's function and real SSH coupling.
- **Crashes in HST updates:**
  - `HubbardSpinGaussHermiteHST` local updates always threw an `UndefVarError`.
  - `ExtHubSpinHirschHST` local updates swapped the spin-up and spin-down determinants, which reported spurious phase errors.
- **Exact Fourier acceleration:**
  - It gave NaN frequencies for zero-frequency phonon modes, so every HMC update was rejected.
  - The regularization could change for subsequent phonon modes.
- **Phonon updates:**
  - `swap_update!` could swap frozen phonon modes, and crashed on a single unit cell.
  - `radial_update!` could fill the phonon fields with NaN.
  - `reflection_update!` could loop forever when every requested phonon type was frozen.
- **NaN values:** a dispersion between two frozen phonon modes gave a NaN bosonic action and dispersion energy.
- **MPI measurement processing:**
  - It threw a `KeyError` with `process_global_measurements = false` or `process_local_measurements = false`.
  - It threw an `UndefVarError` on non-root processes with `parallelize_rebinning = false`.
- **Functions of measurements:** `compute_function_of_correlations` and `compute_function_of_measurements` had several problems:
  - They rejected any rebinning and valid imaginary times such as τ = 0.3 with Δτ = 0.1.
  - They always failed for global measurements.
  - They returned nothing when pID 0 was not on MPI rank 0.
- **Composite correlation names:** composite correlations are looked up by their exact name, rather than in lowercase, when computing and exporting results.
- **Small fixes:**
  - The complex-hopping `TightBindingModel` display.
  - The `VALUE_IMAG` column header.
  - `write_jld2_checkpoint` accepts any real number for its times.

### Performance

- `local_updates!` keeps the partially wrapped Green's function during the sweep. This halves the multiplications by `exp(-Δτ⋅K/2)` for symmetric propagators.
- `make_measurements!` no longer calculates the time-displaced fermion Green's functions when the phonon Green's function is the only time-displaced correlation measured. On an 8×8 lattice this saves about 1.5 sweeps per measurement.
- Serial measurement processing and CSV exports read the data one slice or dataset at a time, rather than one value at a time.

### Documentation

- Fixed the checkpoint and density tuning Hubbard tutorials for attractive interactions.
- Corrected the Hubbard-Holstein Hamiltonian and the honeycomb correlation ratio.
- Fixed many docstrings, comments and typos throughout the tutorials, examples and API documentation.
