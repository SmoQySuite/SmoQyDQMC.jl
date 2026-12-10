@doc raw"""
    EFAHMCUpdater{T<:Number, E<:AbstractFloat, PFFT, PIFFT}

Defines an Exact Fourier Acceleration Hamiltonian/Hybrid Monte Carlo (EFA-HMC) update
for the phonon degrees of freedom.

# Fields

- `Nt::Int`: Number of time-steps in HMC trajectory.
- `Δt::E`: Average time-step size used in HMC update.
- `δ::E`: Time-step used in EFA-HMC update is jittered by an amount `Δt = Δt * (1 + δ*(2*rand(rng)-1))`.
- `α::E`: Momentum persistence parameter `α ∈ [0.0, 1.0]`, with `α = 0.0` corresponding to full momentum refresh between EFA-HMC updates.
- `p::Matrix{E}`: Conjugate momentum in HMC dynamics.
- `x0::Matrix{E}`: For recording initial phonon fields at the start of HMC update.
- `p0::Matrix{E}`: For recording initial momentum at beginning of HMC update.
- `dSdx::Matrix{E}`: Stores the derivative of the action.
- `Gup′::Matrix{T}`: Intermediate spin-up Green's function matrix during HMC trajectory.
- `Gdn′::Matrix{T}`: Intermediate spin-down Green's function matrix during HMC trajectory.
- `efa::ExactFourierAccelerator{E,PFFT,PIFFT}`: Type to perform exact integration of equations of motion of quantum harmonic oscillator. 
"""
struct EFAHMCUpdater{T<:Number, E<:AbstractFloat, PFFT, PIFFT}

    # Number of time-step
    Nt::Int

    # Time-step
    Δt::E

    # Amount of disorder in HMC time-step.
    δ::E

    # Momentum refresh parameter
    α::E

    # momentum
    p::Matrix{E}

    # store initial positions
    x0::Matrix{E}

    # store initial momentum
    p0::Matrix{E}

    # action derivatives
    dSdx::Matrix{E}

    # matrix to contain intermediate spin up Green's function matrices
    Gup′::Matrix{T}

    # matrix to contain intermediate spin down Green's function matrices
    Gdn′::Matrix{T}

    # exact fourier accelerator
    efa::ExactFourierAccelerator{E,PFFT,PIFFT}
end

@doc raw"""
    EFAHMCUpdater(;
        # KEYWORD ARGUMENTS
        electron_phonon_parameters::ElectronPhononParameters{T,E},
        G::Matrix{T},
        Nt::Int,
        Δt::E = π/(2*Nt),
        reg::E = 0.0,
        δ::E = 0.05,
        α::E = 0.0,
        rng::AbstractRNG = Random.GLOBAL_RNG
    ) where {T<:Number, E<:AbstractFloat}

# Keyword Arguments

- `electron_phonon_parameters::ElectronPhononParameters{T,E}`: Defines electron-phonon model.
- `G::Matrix{T}`: Sample Green's function matrix.
- `Nt::Int`: Number of time-steps used in EFA-HMC update.
- `Δt::E = π/(2*Nt)`: Average step size used for HMC update.
- `reg::E = 0.0`: Regularization of the masses of the phonon Fourier modes used in the equations of motion. With `reg = 0` full Fourier acceleration is applied, so that all Fourier modes of a harmonic phonon mode evolve with the same frequency. Larger values interpolate towards standard HMC, with `reg = Inf` corresponding to standard HMC without Fourier acceleration.
- `δ::E = 0.05`: Amount of jitter added to time-step used in EFA-HMC update.
- `α::E = 0.0`: Momentum persistence parameter controlling how much of the momentum is refreshed between EFA-HMC updates.
- `rng::AbstractRNG = Random.GLOBAL_RNG`: Random number generator used to initialize momentum.
"""
function EFAHMCUpdater(;
    # KEYWORD ARGUMENTS
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    G::Matrix{T},
    Nt::Int,
    Δt::E = π/(2*Nt),
    reg::E = 0.0,
    δ::E = 0.05,
    α::E = 0.0,
    rng::AbstractRNG = Random.GLOBAL_RNG
) where {T<:Number, E<:AbstractFloat}

    0.0 ≤ α ≤ 1.0 || throw(ArgumentError("Momentum persistence α = $α must be in the interval [0, 1]."))
    0.0 ≤ δ < 1.0 || throw(ArgumentError("Time-step jitter δ = $δ must be in the interval [0, 1)."))
    reg ≥ 0.0 || throw(ArgumentError("Regularization reg = $reg must be non-negative."))
    (; β, Δτ, phonon_parameters, x) = electron_phonon_parameters
    (; Ω, M) = phonon_parameters
    p = zero(x)
    x0 = zero(x)
    p0 = zero(x)
    dSdx = zero(x)
    Gup′ = zero(G)
    Gdn′ = zero(G)

    # allocate and initialize ExactFourierAccelerator
    efa = ExactFourierAccelerator(Ω, M, β, Δτ, reg)

    # initialize momentum
    initialize_momentum!(p, efa, rng)
    copyto!(p0, p)

    return EFAHMCUpdater(Nt, Δt, δ, α, p, x0, p0, dSdx, Gup′, Gdn′, efa)
end

@doc raw"""
    hmc_update!(
        # ARGUMENTS
        Gup::Matrix{H}, logdetGup::R, sgndetGup::H,
        Gdn::Matrix{H}, logdetGdn::R, sgndetGdn::H,
        electron_phonon_parameters::ElectronPhononParameters{T,R},
        hmc_updater::EFAHMCUpdater{T,R};
        # KEYWORD ARGUMENTS
        fermion_path_integral_up::FermionPathIntegral{H,T},
        fermion_path_integral_dn::FermionPathIntegral{H,T},
        fermion_greens_calculator_up::FermionGreensCalculator{H,R},
        fermion_greens_calculator_dn::FermionGreensCalculator{H,R},
        fermion_greens_calculator_up_alt::FermionGreensCalculator{H,R},
        fermion_greens_calculator_dn_alt::FermionGreensCalculator{H,R},
        Bup::Vector{P}, Bdn::Vector{P},
        δG::R, δθ::R, rng::AbstractRNG, 
        update_stabilization_frequency::Bool = false,
        δG_max::R = 1e-5,
        δG_reject::R = 1e-2,
        recenter!::Function = identity,
        Nt::Int = hmc_updater.Nt,
        Δt::R = hmc_updater.Δt,
        δ::R = hmc_updater.δ,
        α::R = hmc_updater.α
    ) where {H<:Number, T<:Number, R<:Real, P<:AbstractPropagator{T}}

Perform EFA-HMC update to the phonon degrees of freedom.
This method returns `(accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ)`, where `accepted`
is a boolean field indicating whether the proposed HMC update was accepted or rejected.

# Arguments

- `Gup::Matrix{H}`: Green's function matrix for spin up.
- `logdetGup::R`: Log determinant of Green's function matrix for spin up.
- `sgndetGup::H`: Sign of determinant of Green's function matrix for spin up.
- `Gdn::Matrix{H}`: Green's function matrix for spin down.
- `logdetGdn::R`: Log determinant of Green's function matrix for spin down.
- `sgndetGdn::H`: Sign of determinant of Green's function matrix for spin down.
- `electron_phonon_parameters::ElectronPhononParameters{T,R}`: Electron-phonon model parameters.
- `hmc_updater::EFAHMCUpdater{T,R}`: EFA-HMC updater.

# Keyword Arguments

- `fermion_path_integral_up::FermionPathIntegral{H}`: Fermion path integral for spin up.
- `fermion_path_integral_dn::FermionPathIntegral{H}`: Fermion path integral for spin down.
- `fermion_greens_calculator_up::FermionGreensCalculator{H,R}`: Fermion Green's function calculator for spin up.
- `fermion_greens_calculator_dn::FermionGreensCalculator{H,R}`: Fermion Green's function calculator for spin down.
- `fermion_greens_calculator_up_alt::FermionGreensCalculator{H,R}`: Alternative fermion Green's function calculator for spin up.
- `fermion_greens_calculator_dn_alt::FermionGreensCalculator{H,R}`: Alternative fermion Green's function calculator for spin down.
- `Bup::Vector{P}`: Spin up propagators.
- `Bdn::Vector{P}`: Spin down propagators.
- `δG::R`: Numerical error in Green's function corrected by numerical stabilization.
- `δθ::R`: Numerical error in the phase of the determinant of the Green's function matrix corrected by numerical stabilization.
- `rng::AbstractRNG`: Random number generator.
- `update_stabilization_frequency::Bool = false`: Whether to update the stabilization frequency.
- `δG_max::R = 1e-5`: Maximum numerical error in Green's function corrected by numerical stabilization.
- `δG_reject::R = 1e-2`: Reject the update if the numerical error in Green's function corrected by numerical stabilization is greater than this value.
- `Nt::Int = hmc_updater.Nt`: Number of time-steps used in EFA-HMC update.
- `Δt::R = hmc_updater.Δt`: Average step size used for HMC update.
- `δ::R = hmc_updater.δ`: Amount of jitter added to time-step used in EFA-HMC update.
- `α::R = hmc_updater.α`: Momentum persistence parameter controlling how much of the momentum is refreshed between EFA-HMC updates.
"""
function hmc_update!(
    # ARGUMENTS
    Gup::Matrix{H}, logdetGup::R, sgndetGup::H,
    Gdn::Matrix{H}, logdetGdn::R, sgndetGdn::H,
    electron_phonon_parameters::ElectronPhononParameters{T,R},
    hmc_updater::EFAHMCUpdater{T,R};
    # KEYWORD ARGUMENTS
    fermion_path_integral_up::FermionPathIntegral{H,T},
    fermion_path_integral_dn::FermionPathIntegral{H,T},
    fermion_greens_calculator_up::FermionGreensCalculator{H,R},
    fermion_greens_calculator_dn::FermionGreensCalculator{H,R},
    fermion_greens_calculator_up_alt::FermionGreensCalculator{H,R},
    fermion_greens_calculator_dn_alt::FermionGreensCalculator{H,R},
    Bup::Vector{P}, Bdn::Vector{P},
    δG::R, δθ::R, rng::AbstractRNG, 
    update_stabilization_frequency::Bool = false,
    δG_max::R = 1e-5,
    δG_reject::R = 1e-2,
    recenter!::Function = identity,
    Nt::Int = hmc_updater.Nt,
    Δt::R = hmc_updater.Δt,
    δ::R = hmc_updater.δ,
    α::R = hmc_updater.α
) where {H<:Number, T<:Number, R<:Real, P<:AbstractPropagator{T}}

    @assert fermion_path_integral_up.Sb == fermion_path_integral_dn.Sb "$(fermion_path_integral_up.Sb) ≠ $(fermion_path_integral_dn.Sb)"
    @assert fermion_greens_calculator_up.forward == fermion_greens_calculator_dn.forward
    @assert fermion_greens_calculator_up.l == fermion_greens_calculator_dn.l
    0.0 ≤ δ < 1.0 || throw(ArgumentError("Time-step jitter δ = $δ must be in the interval [0, 1)."))
    0.0 ≤ α ≤ 1.0 || throw(ArgumentError("Momentum persistence α = $α must be in the interval [0, 1]."))

    (; p, x0, p0, dSdx, Gup′, Gdn′, efa) = hmc_updater
    Δτ = electron_phonon_parameters.Δτ
    holstein_parameters_up = electron_phonon_parameters.holstein_parameters_up
    holstein_parameters_dn = electron_phonon_parameters.holstein_parameters_dn
    ssh_parameters_up = electron_phonon_parameters.ssh_parameters_up
    ssh_parameters_dn = electron_phonon_parameters.ssh_parameters_dn
    phonon_parameters = electron_phonon_parameters.phonon_parameters
    dispersion_parameters = electron_phonon_parameters.dispersion_parameters

    # add a bit of noise to the time-step
    Δt = Δt * (1.0 + (2*rand(rng)-1)*δ)
    
    # whether the exponentiated on-site energy matrix needs to be updated with the phonon field,
    # true if there is a non-zero number of holstein couplings Nholstein
    calculate_exp_V = (holstein_parameters_up.Nholstein > 0) || (holstein_parameters_dn.Nholstein > 0)

    # whether the exponentiated hopping matrix needs to be updated with the phonon field,
    # true if there is a non-zero number of ssh couplings Nssh
    calculate_exp_K = (ssh_parameters_up.Nssh > 0) || (ssh_parameters_dn.Nssh > 0)

    # flag to indicate numerical stability
    numerically_stable = true

    # record initial phonon configuration
    x = electron_phonon_parameters.x
    copyto!(x0, x)

    # make sure stabilization frequencies match
    copyto!(fermion_greens_calculator_up_alt, fermion_greens_calculator_up)

    # make sure stabilization frequencies match
    copyto!(fermion_greens_calculator_dn_alt, fermion_greens_calculator_dn)

    # initialize fermion green's function matrices and their determinants determinants
    copyto!(Gup′, Gup)
    copyto!(Gdn′, Gdn)
    logdetGup′ = logdetGup
    sgndetGup′ = sgndetGup
    logdetGdn′ = logdetGdn
    sgndetGdn′ = sgndetGdn

    # sample new momentum and calculate corresponding kinetic energy
    K = initialize_momentum!(p0, efa, rng)

    # construct initial momentum using mixture new and old momentum
    @. p = α * p + sqrt(1 - α^2) * p0

    # if there is finite momentum persistence
    if α > 0.0

        # record initial momentum used in HMC update
        copyto!(p0, p)

        # calculate initial kinetic energy
        K = kinetic_energy(p, efa)
    end

    # calculate initial bosonic action
    Sb = bosonic_action(electron_phonon_parameters)

    # calculate initial fermionic action
    Sf = logdetGup + logdetGdn

    # record initial total action
    S = Sb + Sf

    # calculate the initial total energy
    E = S + K

    # initialize numerical error
    δG′ = δG
    δθ′ = δθ

    # evolve momentum and phonon fields according to bosonic action and update the
    # fermion path integrals to reflect the change in the phonon fields
    update!(fermion_path_integral_up, electron_phonon_parameters, x, -1, spin = +1)
    update!(fermion_path_integral_dn, electron_phonon_parameters, x, -1, spin = -1)
    evolve_eom!(x, p, Δt/2, efa)
    recenter!(x)
    update!(fermion_path_integral_up, electron_phonon_parameters, x, +1, spin = +1)
    update!(fermion_path_integral_dn, electron_phonon_parameters, x, +1, spin = -1)

    # iterate over HMC time-steps
    for t in 1:Nt

        # attempt to calculate derivative of fermionic action
        try

            # initialize derivative of action to zero
            fill!(dSdx, 0)

            # update the spin up and spin down propagators to reflect current phonon configuration
            calculate_propagators!(
                Bup, fermion_path_integral_up,
                calculate_exp_K = calculate_exp_K,
                calculate_exp_V = calculate_exp_V
            )
            calculate_propagators!(
                Bdn, fermion_path_integral_dn,
                calculate_exp_K = calculate_exp_K,
                calculate_exp_V = calculate_exp_V
            )

            # update the Green's function to reflect the new phonon configuration
            logdetGup′, sgndetGup′ = calculate_equaltime_greens!(Gup′, fermion_greens_calculator_up_alt, Bup)
            logdetGdn′, sgndetGdn′ = calculate_equaltime_greens!(Gdn′, fermion_greens_calculator_dn_alt, Bdn)

            # calculate derivative of fermionic action
            (logdetGup′, sgndetGup′, logdetGdn′, sgndetGdn′, δG′, δθ′) = fermionic_action_derivative!(
                dSdx,
                Gup′, logdetGup′, sgndetGup′,
                Gdn′, logdetGdn′, sgndetGdn′,
                δG′, δθ′,
                electron_phonon_parameters,
                fermion_greens_calculator_up_alt,
                fermion_greens_calculator_dn_alt,
                Bup, Bdn,
                fermion_path_integral_up,
                fermion_path_integral_dn
            )

        # if failed to calculate derivative of fermionic action
        catch e

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetGup′ logdetGdn′ δG logdetGup logdetGdn exception=(e, catch_backtrace())

            # record that numerically instability was encountered
            numerically_stable = false

            # terminate the HMC trajectory
            break
        end

        # detect numerical instability if occurred
        if notfinite(δG′) || notfinite(logdetGup′) || notfinite(logdetGdn′) || δG′ > δG_reject

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetGup′ logdetGdn′ δG logdetGup logdetGdn

            # record that numerically instability was encountered
            numerically_stable = false

            # terminate the HMC trajectory
            break
        end

        # calculate the anharmonic contribution to the action derivative
        eval_derivative_anharmonic_action!(dSdx, x, Δτ, phonon_parameters)

        # calculate the dispersive contribution to the action derivative
        eval_derivative_dispersive_action!(dSdx, x, Δτ, dispersion_parameters, phonon_parameters)

        # calculate the holstein contribution to the derivative of the bosonic action
        eval_derivative_holstein_action!(dSdx, x, Δτ, holstein_parameters_up, phonon_parameters)
        eval_derivative_holstein_action!(dSdx, x, Δτ, holstein_parameters_dn, phonon_parameters)

        # update momentum
        @. p = p - Δt * dSdx

        # evolve momentum and phonon fields according to bosonic action and update the
        # fermion path integrals to reflect the change in the phonon fields
        update!(fermion_path_integral_up, electron_phonon_parameters, x, -1, spin = +1)
        update!(fermion_path_integral_dn, electron_phonon_parameters, x, -1, spin = -1)
        Δt′ = (t==Nt) ? Δt/2 : Δt
        evolve_eom!(x, p, Δt′, efa)
        recenter!(x)
        update!(fermion_path_integral_up, electron_phonon_parameters, x, +1, spin = +1)
        update!(fermion_path_integral_dn, electron_phonon_parameters, x, +1, spin = -1)
    end

    # only do this if numerically stable
    if numerically_stable

        # update the spin up and spin down propagators to reflect current phonon configuration
        calculate_propagators!(
            Bup, fermion_path_integral_up,
            calculate_exp_K = calculate_exp_K,
            calculate_exp_V = calculate_exp_V
        )
        calculate_propagators!(
            Bdn, fermion_path_integral_dn,
            calculate_exp_K = calculate_exp_K,
            calculate_exp_V = calculate_exp_V
        )

        try
            # attempt to update the Green's function to reflect the new phonon configuration
            logdetGup′, sgndetGup′ = calculate_equaltime_greens!(Gup′, fermion_greens_calculator_up_alt, Bup)
            logdetGdn′, sgndetGdn′ = calculate_equaltime_greens!(Gdn′, fermion_greens_calculator_dn_alt, Bdn)
        catch e
            # record if a numerical instability is encountered
            numerically_stable = false

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetGup′ logdetGdn′ δG logdetGup logdetGdn exception=(e, catch_backtrace())
        end

        # detect numerical instability if occurred
        if notfinite(δG′) || notfinite(logdetGup′) || notfinite(logdetGdn′) || δG′ > δG_reject

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetGup′ logdetGdn′ δG logdetGup logdetGdn

            # record that numerically instability was encountered
            numerically_stable = false
        end
    end

    # if the simulation remained numerical stable
    if numerically_stable

        # calculate final kinetic energy
        K′ = kinetic_energy(p, efa)

        # calculate final bosonic action
        Sb′ = bosonic_action(electron_phonon_parameters)

        # calculate final fermionic action
        Sf′ = logdetGup′ + logdetGdn′

        # record final total action
        S′ = Sb′ + Sf′

        # calculate the initial total energy
        E′ = S′ + K′

        # calculate the change in energy
        ΔE = E′ - E

        # calculate the acceptance probability
        P_accept = min(1.0, exp(-ΔE))

    # if update went numerically unstable
    else

        # reject the proposed update
        P_accept = zero(R)
    end

    # determine if update accepted
    accepted = rand(rng) < P_accept

    # if update was accepted
    if accepted

        # record final green function matrices
        copyto!(Gup, Gup′)
        copyto!(Gdn, Gdn′)

        # record final green function determinant
        logdetGup = logdetGup′
        sgndetGup = sgndetGup′
        logdetGdn = logdetGdn′
        sgndetGdn = sgndetGdn′

        # update bosonic action
        ΔSb = Sb′ - Sb
        fermion_path_integral_up.Sb += ΔSb
        fermion_path_integral_dn.Sb += ΔSb

        # record the final state of the fermion greens calculator
        copyto!(fermion_greens_calculator_up, fermion_greens_calculator_up_alt)
        copyto!(fermion_greens_calculator_dn, fermion_greens_calculator_dn_alt)

        # record numerical error associated up hmc update
        δG = max(δG, δG′)
        δθ = max(δθ, δθ′)

        # update stabilization frequency if required
        (updated, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = update_stabilization_frequency!(
            Gup, logdetGup, sgndetGup,
            Gdn, logdetGdn, sgndetGdn,
            fermion_greens_calculator_up = fermion_greens_calculator_up,
            fermion_greens_calculator_dn = fermion_greens_calculator_dn,
            Bup = Bup, Bdn = Bdn, δG = δG, δθ = δθ, δG_max = δG_max,
            active = update_stabilization_frequency,
            info = "EFA-HMC update"
        )

    # if update is rejected
    else

        # update fermion path integrals to reflect initial phonon configuration
        update!(fermion_path_integral_up, fermion_path_integral_dn, electron_phonon_parameters, x0, x)

        # revert to initial phonon configuration
        copyto!(x, x0)

        # revert to initial momentum but reflected
        @. p = -p0

        # update the spin up and spin down propagators to reflect initial phonon configuration
        calculate_propagators!(
            Bup, fermion_path_integral_up,
            calculate_exp_K = calculate_exp_K,
            calculate_exp_V = calculate_exp_V
        )
        calculate_propagators!(
            Bdn, fermion_path_integral_dn,
            calculate_exp_K = calculate_exp_K,
            calculate_exp_V = calculate_exp_V
        )
    end

    return (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ)
end

@doc raw"""
    hmc_update!(
        # ARGUMENTS
        G::Matrix{H}, logdetG::R, sgndetG::H,
        electron_phonon_parameters::ElectronPhononParameters{T,R},
        hmc_updater::EFAHMCUpdater{T,R};
        # KEYWORD ARGUMENTS
        fermion_path_integral::FermionPathIntegral{H,T},
        fermion_greens_calculator::FermionGreensCalculator{H,R},
        fermion_greens_calculator_alt::FermionGreensCalculator{H,R},
        B::Vector{P},
        δG::R, δθ::R, rng::AbstractRNG,
        update_stabilization_frequency::Bool = false,
        δG_max::R = 1e-5,
        δG_reject::R = 1e-2,
        recenter!::Function = identity,
        Nt::Int = hmc_updater.Nt,
        Δt::R = hmc_updater.Δt,
        δ::R = hmc_updater.δ,
        α::R = hmc_updater.α
    ) where {H<:Number, T<:Number, R<:Real, P<:AbstractPropagator{T}}

Perform EFA-HMC update to the phonon degrees of freedom.
This method returns `(accepted, logdetG, sgndetG, δG, δθ)`, where `accepted`
is a boolean field indicating whether the proposed HMC update was accepted or rejected.

# Arguments

- `G::Matrix{H}`: Green's function matrix, which is the same for both spin species.
- `logdetG::R`: Log determinant of Green's function matrix.
- `sgndetG::H`: Sign of determinant of Green's function matrix.
- `electron_phonon_parameters::ElectronPhononParameters{T,R}`: Electron-phonon model parameters.
- `hmc_updater::EFAHMCUpdater{T,R}`: EFA-HMC updater.

# Keyword Arguments

- `fermion_path_integral::FermionPathIntegral{H}`: Fermion path integral.
- `fermion_greens_calculator::FermionGreensCalculator{H,R}`: Fermion Green's function calculator.
- `fermion_greens_calculator_alt::FermionGreensCalculator{H,R}`: Alternative fermion Green's function calculator.
- `B::Vector{P}`: Propagators, which are the same for both spin species.
- `δG::R`: Numerical error in Green's function corrected by numerical stabilization.
- `δθ::R`: Numerical error in the phase of the determinant of the Green's function matrix corrected by numerical stabilization.
- `rng::AbstractRNG`: Random number generator.
- `update_stabilization_frequency::Bool = false`: Whether to update the stabilization frequency.
- `δG_max::R = 1e-5`: Maximum numerical error in Green's function corrected by numerical stabilization.
- `δG_reject::R = 1e-2`: Reject the update if the numerical error in Green's function corrected by numerical stabilization is greater than this value.
- `Nt::Int = hmc_updater.Nt`: Number of time-steps used in EFA-HMC update.
- `Δt::R = hmc_updater.Δt`: Average step size used for HMC update.
- `δ::R = hmc_updater.δ`: Amount of jitter added to time-step used in EFA-HMC update.
- `α::R = hmc_updater.α`: Momentum persistence parameter controlling how much of the momentum is refreshed between EFA-HMC updates.
"""
function hmc_update!(
    # ARGUMENTS
    G::Matrix{H}, logdetG::R, sgndetG::H,
    electron_phonon_parameters::ElectronPhononParameters{T,R},
    hmc_updater::EFAHMCUpdater{T,R};
    # KEYWORD ARGUMENTS
    fermion_path_integral::FermionPathIntegral{H,T},
    fermion_greens_calculator::FermionGreensCalculator{H,R},
    fermion_greens_calculator_alt::FermionGreensCalculator{H,R},
    B::Vector{P},
    δG::R, δθ::R, rng::AbstractRNG,
    update_stabilization_frequency::Bool = false,
    δG_max::R = 1e-5,
    δG_reject::R = 1e-2,
    recenter!::Function = identity,
    Nt::Int = hmc_updater.Nt,
    Δt::R = hmc_updater.Δt,
    δ::R = hmc_updater.δ,
    α::R = hmc_updater.α
) where {H<:Number, T<:Number, R<:Real, P<:AbstractPropagator{T}}

    (; p, x0, p0,dSdx, efa) = hmc_updater
    G′ = hmc_updater.Gup′

    0.0 ≤ δ < 1.0 || throw(ArgumentError("Time-step jitter δ = $δ must be in the interval [0, 1)."))
    0.0 ≤ α ≤ 1.0 || throw(ArgumentError("Momentum persistence α = $α must be in the interval [0, 1]."))

    Δτ = electron_phonon_parameters.Δτ::R
    holstein_parameters = electron_phonon_parameters.holstein_parameters_up
    ssh_parameters = electron_phonon_parameters.ssh_parameters_up
    phonon_parameters = electron_phonon_parameters.phonon_parameters
    dispersion_parameters = electron_phonon_parameters.dispersion_parameters

    # add a bit of noise to the time-step
    Δt = Δt * (1.0 + (2*rand(rng)-1)*δ)
    
    # whether the exponentiated on-site energy matrix needs to be updated with the phonon field,
    # true if there is a non-zero number of holstein couplings Nholstein
    calculate_exp_V = (holstein_parameters.Nholstein > 0)

    # whether the exponentiated hopping matrix needs to be updated with the phonon field,
    # true if there is a non-zero number of ssh couplings Nssh
    calculate_exp_K = (ssh_parameters.Nssh > 0)

    # flag to indicate numerical stability
    numerically_stable = true

    # record initial phonon configuration
    x = electron_phonon_parameters.x
    copyto!(x0, x)

    # make sure stabilization frequencies match
    copyto!(fermion_greens_calculator_alt, fermion_greens_calculator)

    # initialize fermion green's function matrices and their determinants determinants
    copyto!(G′, G)
    logdetG′ = logdetG
    sgndetG′ = sgndetG

    # sample new momentum and calculate corresponding kinetic energy
    K = initialize_momentum!(p0, efa, rng)

    # construct initial momentum using mixture new and old momentum
    @. p = α * p + sqrt(1 - α^2) * p0

    # if there is finite momentum persistence
    if α > 0.0

        # record initial momentum used in HMC update
        copyto!(p0, p)

        # calculate initial kinetic energy
        K = kinetic_energy(p, efa)
    end

    # calculate initial bosonic action
    Sb = bosonic_action(electron_phonon_parameters)

    # calculate initial fermionic action
    Sf = 2*logdetG

    # record initial total action
    S = Sb + Sf

    # calculate the initial total energy
    E = S + K

    # initialize numerical error
    δG′ = δG
    δθ′ = δθ

    # evolve momentum and phonon fields according to bosonic action and update the
    # fermion path integrals to reflect the change in the phonon fields
    update!(fermion_path_integral, electron_phonon_parameters, x, -1)
    evolve_eom!(x, p, Δt/2, efa)
    recenter!(x)
    update!(fermion_path_integral, electron_phonon_parameters, x, +1)

    # iterate over HMC time-steps
    for t in 1:Nt

        # attempt to calculate the derivative of the fermionic action
        try

            # initialize derivative of action to zero
            fill!(dSdx, 0)

            # update the propagators to reflect current phonon configuration
            calculate_propagators!(
                B, fermion_path_integral,
                calculate_exp_K = calculate_exp_K,
                calculate_exp_V = calculate_exp_V
            )

            # update the Green's function to reflect the new phonon configuration
            logdetG′, sgndetG′ = calculate_equaltime_greens!(G′, fermion_greens_calculator_alt, B)

            # calculate derivative of fermionic action for a single spin species
            (logdetG′, sgndetG′, δG″, δθ″) = fermionic_action_derivative!(
                dSdx, G′, logdetG′, sgndetG′, δG′, δθ,
                electron_phonon_parameters,
                fermion_greens_calculator_alt, B,
                fermion_path_integral
            )

            # record max numerical error
            δG′ = max(δG′, δG″)
            δθ′ = max(δθ′, δθ″)
            
        # if failed to calculate fermionic determinant
        catch e

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetG′ δG logdetG exception=(e, catch_backtrace())

            # record that numerically instability was encountered
            numerically_stable = false

            # terminate the HMC trajectory
            break
        end

        # detect numerical instability if occurred
        if notfinite(δG′) || notfinite(logdetG′) || δG′ > δG_reject

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetG′ δG logdetG

            # record that numerically instability was encountered
            numerically_stable = false

            # terminate the HMC trajectory
            break
        end

        # calculate the holstein contribution to the derivative of the bosonic action
        eval_derivative_holstein_action!(dSdx, x, Δτ, holstein_parameters, phonon_parameters)

        # account for both spin species with the derivative
        @. dSdx = 2 * dSdx

        # calculate the anharmonic contribution to the action derivative
        eval_derivative_anharmonic_action!(dSdx, x, Δτ, phonon_parameters)

        # calculate the dispersive contribution to the action derivative
        eval_derivative_dispersive_action!(dSdx, x, Δτ, dispersion_parameters, phonon_parameters)

        # update momentum
        @. p = p - Δt * dSdx

        # evolve momentum and phonon fields according to bosonic action and update the
        # fermion path integrals to reflect the change in the phonon fields
        update!(fermion_path_integral, electron_phonon_parameters, x, -1)
        Δt′ = (t==Nt) ? Δt/2 : Δt
        evolve_eom!(x, p, Δt′, efa)
        recenter!(x)
        update!(fermion_path_integral, electron_phonon_parameters, x, +1)
    end

    # only do this if numerically stable
    if numerically_stable

        # update the spin up and spin down propagators to reflect current phonon configuration
        calculate_propagators!(
            B, fermion_path_integral,
            calculate_exp_K = calculate_exp_K,
            calculate_exp_V = calculate_exp_V
        )

        try
            # attempt to update the Green's function to reflect the new phonon configuration
            logdetG′, sgndetG′ = calculate_equaltime_greens!(G′, fermion_greens_calculator_alt, B)
        catch e
            # record if a numerical instability is encountered
            numerically_stable = false

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetG′ δG logdetG exception=(e, catch_backtrace())
        end

        # detect numerical instability if occurred
        if notfinite(δG′) || notfinite(logdetG′) || δG′ > δG_reject

            # numerical instability encountered in EFA-HMC update
            @warn "Numerical instability encountered during EFA-HMC trajectory." δG′ logdetG′ δG logdetG

            # record that numerically instability was encountered
            numerically_stable = false
        end
    end

    # if the simulation remained numerical stable
    if numerically_stable

        # calculate final kinetic energy
        K′ = kinetic_energy(p, efa)

        # calculate final bosonic action
        Sb′ = bosonic_action(electron_phonon_parameters)

        # calculate final fermionic action
        Sf′ = 2*logdetG′

        # record final total action
        S′ = Sb′ + Sf′

        # calculate the initial total energy
        E′ = S′ + K′

        # calculate the change in energy
        ΔE = E′ - E

        # calculate the acceptance probability
        P_accept = min(1.0, exp(-ΔE))

    # if update went numerically unstable
    else

        # reject the proposed update
        P_accept = zero(R)
    end

    # determine if update accepted
    accepted = rand(rng) < P_accept

    # if update was accepted
    if accepted

        # record final green function matrices
        copyto!(G, G′)

        # record final green function determinant
        logdetG = logdetG′
        sgndetG = sgndetG′

        # update bosonic action
        ΔSb = Sb′ - Sb
        fermion_path_integral.Sb += ΔSb

        # record the final state of the fermion greens calculator
        copyto!(fermion_greens_calculator, fermion_greens_calculator_alt)

        # record numerical error associated up hmc update
        δG = max(δG, δG′)
        δθ = max(δθ, δθ′)

        # update stabilization frequency if required
        (updated, logdetG, sgndetG, δG, δθ) = update_stabilization_frequency!(
            G, logdetG, sgndetG,
            fermion_greens_calculator = fermion_greens_calculator,
            B = B, δG = δG, δθ = δθ, δG_max = δG_max,
            active = update_stabilization_frequency,
            info = "EFA-HMC update"
        )

    # if update is rejected
    else

        # update fermion path integrals to reflect initial phonon configuration
        update!(fermion_path_integral, electron_phonon_parameters, x0, x)

        # revert to initial phonon configuration
        copyto!(x, x0)

        # revert to initial momentum but reflected
        @. p = -p0

        # update the spin up and spin down propagators to reflect initial phonon configuration
        calculate_propagators!(
            B, fermion_path_integral,
            calculate_exp_K = calculate_exp_K,
            calculate_exp_V = calculate_exp_V
        )
    end

    return (accepted, logdetG, sgndetG, δG, δθ)
end