@testsnippet ElectronPhononSetup begin

    import SmoQyDQMC.LatticeUtilities as lu
    using Random

    # periodic chain of L unit cells, where each unit cell contains n_orbitals orbitals
    function chain(L, n_orbitals)
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0] for _ in 1:n_orbitals])
        lattice = lu.Lattice(L = [L], periodic = [true])
        return ModelGeometry(unit_cell, lattice)
    end

    # nearest-neighbor hopping between orbital 1 in neighboring unit cells
    function chain_tight_binding_model(model_geometry, bond)
        n_orbitals = model_geometry.unit_cell.n
        return TightBindingModel(
            model_geometry = model_geometry, μ = 0.0, ϵ_mean = zeros(n_orbitals),
            t_bonds = [bond], t_mean = [1.0]
        )
    end

    # index of a phonon in the phonon field matrix x, which is ordered as Ncells*(mode-1) + cell
    phonon_index(mode, cell, Ncells) = Ncells * (mode - 1) + cell
end

@testitem "ElectronPhononModel input validation" tags=[:errors] setup=[ElectronPhononSetup] begin

    model_geometry = chain(4, 1)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = chain_tight_binding_model(model_geometry, bond)

    # a tight binding model must be given
    @test_throws ArgumentError ElectronPhononModel(model_geometry = model_geometry)

    # phonon modes need a positive mass and a non-negative frequency
    @test_throws ArgumentError PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = 0.0)
    @test_throws ArgumentError PhononMode(basis_vec = [0.0], Ω_mean = -1.0)
    @test PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = Inf).M == Inf

    # ζ must be ±1
    @test_throws ArgumentError PhononDispersion(
        model_geometry = model_geometry, phonon_ids = (1,1), displacement = [1], Ω_mean = 1.0, ζ = 2
    )

    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))

    # phonon dispersions may only couple phonon modes that exist
    @test_throws ArgumentError add_phonon_dispersion!(
        electron_phonon_model = epm, model_geometry = model_geometry,
        phonon_dispersion = PhononDispersion(model_geometry = model_geometry, phonon_ids = (1,2), displacement = [1], Ω_mean = 1.0)
    )

    # holstein couplings must be fully specified and refer to an existing phonon mode and orbital
    @test_throws ArgumentError add_holstein_coupling!(model_geometry = model_geometry, electron_phonon_model = epm)
    holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 1, orbital_id = 1, displacement = [0], α_mean = 1.0)
    @test_throws ArgumentError add_holstein_coupling!(
        model_geometry = model_geometry, electron_phonon_model = epm, holstein_coupling_up = holstein_coupling
    )
    @test_throws ArgumentError add_holstein_coupling!(
        model_geometry = model_geometry, electron_phonon_model = epm,
        holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 2, orbital_id = 1, displacement = [0], α_mean = 1.0)
    )
    @test_throws ArgumentError add_holstein_coupling!(
        model_geometry = model_geometry, electron_phonon_model = epm,
        holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 1, orbital_id = 2, displacement = [0], α_mean = 1.0)
    )

    # ssh couplings need a corresponding hopping and must refer to existing phonon modes
    other_bond = lu.Bond(orbitals = (1,1), displacement = [2])
    @test_throws ArgumentError SSHCoupling(
        model_geometry = model_geometry, tight_binding_model = tbm, phonon_ids = (1,1), bond = other_bond, α_mean = 1.0
    )
    @test_throws ArgumentError add_ssh_coupling!(
        electron_phonon_model = epm, tight_binding_model = tbm,
        ssh_coupling = SSHCoupling(model_geometry = model_geometry, tight_binding_model = tbm, phonon_ids = (1,2), bond = bond, α_mean = 1.0)
    )
    @test_throws ArgumentError add_ssh_coupling!(electron_phonon_model = epm, tight_binding_model = tbm)

    # nothing was added by the invalid calls above
    @test isempty(epm.phonon_dispersions)
    @test isempty(epm.holstein_couplings_up)
    @test isempty(epm.ssh_couplings_up)
end

@testitem "Phonon dispersion couples the correct phonon modes" tags=[:unit] setup=[ElectronPhononSetup] begin

    # two phonon modes per unit cell, where mode 1 in cell u is coupled to mode 2 in cell u+1
    L = 3
    model_geometry = chain(L, 1)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = chain_tight_binding_model(model_geometry, bond)
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = 2.0))
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.5, M = 3.0))
    Ω, Ω4, ζ = 0.7, 0.4, -1
    add_phonon_dispersion!(
        electron_phonon_model = epm, model_geometry = model_geometry,
        phonon_dispersion = PhononDispersion(
            model_geometry = model_geometry, phonon_ids = (1,2), displacement = [1], Ω_mean = Ω, Ω4_mean = Ω4, ζ = ζ
        )
    )
    epp = ElectronPhononParameters(
        β = 1.0, Δτ = 0.1, model_geometry = model_geometry, tight_binding_parameters = tbp,
        electron_phonon_model = epm, rng = Xoshiro(2)
    )
    (; x, Δτ, phonon_parameters, dispersion_parameters) = epp

    # check which phonons are coupled
    for u in 1:L
        @test dispersion_parameters.dispersion_to_phonon[1,u] == phonon_index(1, u, L)
        @test dispersion_parameters.dispersion_to_phonon[2,u] == phonon_index(2, mod1(u+1, L), L)
    end

    # the dispersive action written out by hand, with reduced mass M″ = M₁M₂/(M₁+M₂)
    function dispersive_action(x, Δτ, L, Ω, Ω4, ζ)
        M″ = 2.0 * 3.0 / (2.0 + 3.0)
        S = 0.0
        for l in axes(x,2), u in 1:L
            Δx = x[phonon_index(2, mod1(u+1, L), L), l] - ζ * x[phonon_index(1, u, L), l]
            S += Δτ * M″ * (Ω^2 * Δx^2 + Ω4^2 * Δx^4 / 12)
        end
        return S
    end
    S_disp = dispersive_action(x, Δτ, L, Ω, Ω4, ζ)
    @test SmoQyDQMC.eval_dispersive_action(x, Δτ, dispersion_parameters, phonon_parameters) ≈ S_disp

    # the measured dispersion energy is the same potential energy, averaged over unit cells and time slices
    Lτ = size(x, 2)
    @test measure_dispersion_energy(epp, 1) ≈ S_disp / (Δτ * Lτ * L)
end

@testitem "Holstein bosonic action only includes finite-mass phonon modes" tags=[:unit] setup=[ElectronPhononSetup] begin

    # Two orbitals per unit cell. Phonon mode 1 has a finite mass and couples to both orbitals,
    # while phonon mode 2 is frozen (infinite mass) and couples to orbital 1.
    L = 4
    model_geometry = chain(L, 2)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = chain_tight_binding_model(model_geometry, bond)
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = Inf))
    couplings = [(phonon_id = 1, orbital_id = 1, α = 0.5, α3 = 0.1),
                 (phonon_id = 1, orbital_id = 2, α = 0.8, α3 = 0.2),
                 (phonon_id = 2, orbital_id = 1, α = 1.3, α3 = 0.3)]
    for c in couplings
        add_holstein_coupling!(
            model_geometry = model_geometry, electron_phonon_model = epm,
            holstein_coupling = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = c.phonon_id, orbital_id = c.orbital_id,
                displacement = [0], α_mean = c.α, α3_mean = c.α3, ph_sym_form = true
            )
        )
    end
    epp = ElectronPhononParameters(
        β = 1.0, Δτ = 0.1, model_geometry = model_geometry, tight_binding_parameters = tbp,
        electron_phonon_model = epm, rng = Xoshiro(2)
    )
    (; Δτ, phonon_parameters, holstein_parameters_up) = epp

    # give every phonon, including the frozen ones, a nonzero position
    x = randn(Xoshiro(3), size(epp.x))

    # The particle-hole symmetric coupling (αX + α₃X³)(n - 1/2) contributes -Δτ(αX + α₃X³)/2 to the bosonic action,
    # but only for couplings to phonons with finite mass, which here are the first two couplings.
    function holstein_action_and_derivative(x, Δτ, L, finite_mass_couplings)
        S = 0.0
        dSdx = zeros(size(x))
        for l in axes(x,2), u in 1:L, c in finite_mass_couplings
            p = phonon_index(c.phonon_id, u, L)
            S -= Δτ * (c.α * x[p,l] + c.α3 * x[p,l]^3) / 2
            dSdx[p,l] -= Δτ * (c.α + 3 * c.α3 * x[p,l]^2) / 2
        end
        return S, dSdx
    end
    S_holstein, dSdx = holstein_action_and_derivative(x, Δτ, L, couplings[1:2])
    @test SmoQyDQMC.eval_holstein_action(x, Δτ, holstein_parameters_up, phonon_parameters) ≈ S_holstein

    dSdx_code = zeros(size(x))
    SmoQyDQMC.eval_derivative_holstein_action!(dSdx_code, x, Δτ, holstein_parameters_up, phonon_parameters)
    @test dSdx_code ≈ dSdx
end

@testitem "bosonic_action_derivative! matches finite differences" tags=[:unit] setup=[ElectronPhononSetup] begin

    # two phonon modes with finite masses, anharmonic terms, a dispersion and Holstein couplings
    L = 3
    model_geometry = chain(L, 1)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = chain_tight_binding_model(model_geometry, bond)
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, Ω4_mean = 0.5, M = 2.0))
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.5, M = 3.0))
    add_phonon_dispersion!(
        electron_phonon_model = epm, model_geometry = model_geometry,
        phonon_dispersion = PhononDispersion(model_geometry = model_geometry, phonon_ids = (1,2), displacement = [1], Ω_mean = 0.7, Ω4_mean = 0.4)
    )
    add_holstein_coupling!(
        model_geometry = model_geometry, electron_phonon_model = epm,
        holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 2, orbital_id = 1, displacement = [0], α_mean = 0.6, α3_mean = 0.2)
    )
    epp = ElectronPhononParameters(
        β = 1.0, Δτ = 0.1, model_geometry = model_geometry, tight_binding_parameters = tbp,
        electron_phonon_model = epm, rng = Xoshiro(2)
    )
    x = epp.x

    dSdx = zeros(size(x))
    SmoQyDQMC.bosonic_action_derivative!(dSdx, epp)

    # central finite difference of the bosonic action with respect to each phonon field
    function finite_difference(epp, p, l; h = 1e-5)
        x = epp.x
        x0 = x[p,l]
        x[p,l] = x0 + h
        S₊ = SmoQyDQMC.bosonic_action(epp)
        x[p,l] = x0 - h
        S₋ = SmoQyDQMC.bosonic_action(epp)
        x[p,l] = x0
        return (S₊ - S₋) / (2h)
    end
    dSdx_fd = [finite_difference(epp, p, l) for p in axes(x,1), l in axes(x,2)]
    @test dSdx ≈ dSdx_fd rtol = 1e-6
end

@testitem "Electron-phonon contributions to the fermion path integral" tags=[:unit] setup=[ElectronPhononSetup] begin

    # One phonon mode with spin-dependent Holstein couplings and a spin-symmetric SSH coupling.
    L = 4
    model_geometry = chain(L, 1)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = chain_tight_binding_model(model_geometry, bond)
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))
    α_up, α_dn, α_ssh = 0.5, 0.9, 0.3
    add_holstein_coupling!(
        model_geometry = model_geometry, electron_phonon_model = epm,
        holstein_coupling_up = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 1, orbital_id = 1, displacement = [0], α_mean = α_up),
        holstein_coupling_dn = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 1, orbital_id = 1, displacement = [0], α_mean = α_dn)
    )
    add_ssh_coupling!(
        electron_phonon_model = epm, tight_binding_model = tbm,
        ssh_coupling = SSHCoupling(model_geometry = model_geometry, tight_binding_model = tbm, phonon_ids = (1,1), bond = bond, α_mean = α_ssh)
    )
    β, Δτ = 1.0, 0.1
    epp = ElectronPhononParameters(
        β = β, Δτ = Δτ, model_geometry = model_geometry, tight_binding_parameters = tbp,
        electron_phonon_model = epm, rng = Xoshiro(2)
    )

    # path integrals for the initial phonon configuration
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    initialize!(fpi_up, fpi_dn, epp)
    @test fpi_up.Sb ≈ SmoQyDQMC.bosonic_action(epp)
    @test fpi_dn.Sb ≈ fpi_up.Sb

    # the Holstein coupling shifts the on-site energy of site i by α⋅x_i and
    # the SSH coupling shifts the hopping from site i to i+1 by -α⋅(x_{i+1} - x_i)
    x = epp.x
    fpi_bare = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    @test fpi_up.V - fpi_bare.V ≈ α_up * x
    @test fpi_dn.V - fpi_bare.V ≈ α_dn * x
    Δx = circshift(x, (-1, 0)) - x
    @test fpi_up.t - fpi_bare.t ≈ -α_ssh * Δx
    @test fpi_dn.t - fpi_bare.t ≈ -α_ssh * Δx

    # update to a new phonon configuration, then compare against path integrals built from scratch
    x_old = copy(x)
    x_new = x_old + randn(Xoshiro(3), size(x_old))
    update!(fpi_up, fpi_dn, epp, x_new, x_old)
    x .= x_new
    fpi_up_fresh = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    fpi_dn_fresh = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    initialize!(fpi_up_fresh, fpi_dn_fresh, epp)
    @test fpi_up.V ≈ fpi_up_fresh.V
    @test fpi_dn.V ≈ fpi_dn_fresh.V
    @test fpi_up.t ≈ fpi_up_fresh.t
    @test fpi_dn.t ≈ fpi_dn_fresh.t
end

@testsnippet HolsteinSSHChain begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    # A periodic chain with one orbital and one phonon mode per unit cell, with both a Holstein coupling
    # and an SSH coupling, including higher order terms in the phonon displacements.
    function holstein_ssh_chain(; L = 4, β = 1.0, Δτ = 0.1)
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
        lattice = lu.Lattice(L = [L], periodic = [true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond = lu.Bond(orbitals = (1,1), displacement = [1])
        tbm = TightBindingModel(model_geometry = model_geometry, μ = 0.2, ϵ_mean = [0.0], t_bonds = [bond], t_mean = [1.0])
        tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
        epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
        add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))
        add_holstein_coupling!(
            model_geometry = model_geometry, electron_phonon_model = epm,
            holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 1, orbital_id = 1, displacement = [0], α_mean = 0.6, α2_mean = 0.1)
        )
        add_ssh_coupling!(
            electron_phonon_model = epm, tight_binding_model = tbm,
            ssh_coupling = SSHCoupling(model_geometry = model_geometry, tight_binding_model = tbm, phonon_ids = (1,1), bond = bond, α_mean = 0.3, α2_mean = 0.05)
        )
        epp = ElectronPhononParameters(
            β = β, Δτ = Δτ, model_geometry = model_geometry, tight_binding_parameters = tbp,
            electron_phonon_model = epm, rng = Xoshiro(2)
        )
        return tbp, epp
    end

    # Calculate the Green's function for one spin species from scratch, for the current phonon fields.
    function greens_from_scratch(tbp, epp; symmetric, checkerboard)
        (; β, Δτ) = epp
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        initialize!(fpi, epp)
        B = initialize_propagators(fpi, symmetric = symmetric, checkerboard = checkerboard)
        fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, 5)
        G = zeros(size(B[1]))
        logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc, B)
        return (; G, logdetG, sgndetG, fpi, B, fgc)
    end

    # Compare the derivative of the fermionic action log|det G| for one spin species
    # against a central finite difference, returning the largest absolute error and
    # the largest absolute value of the finite difference derivative.
    function fermionic_derivative_error(tbp, epp; symmetric, checkerboard, h = 1e-5)
        (; G, logdetG, sgndetG, B, fgc, fpi) = greens_from_scratch(tbp, epp; symmetric, checkerboard)
        dSdx = zeros(size(epp.x))
        SmoQyDQMC.fermionic_action_derivative!(dSdx, G, logdetG, sgndetG, 0.0, 0.0, epp, fgc, B, fpi)
        dSdx_fd = zeros(size(epp.x))
        for i in eachindex(epp.x)
            x0 = epp.x[i]
            epp.x[i] = x0 + h
            S₊ = greens_from_scratch(tbp, epp; symmetric, checkerboard).logdetG
            epp.x[i] = x0 - h
            S₋ = greens_from_scratch(tbp, epp; symmetric, checkerboard).logdetG
            epp.x[i] = x0
            dSdx_fd[i] = (S₊ - S₋) / (2h)
        end
        return maximum(abs, dSdx - dSdx_fd), maximum(abs, dSdx_fd)
    end
end

@testitem "fermionic_action_derivative! matches finite differences" tags=[:unit] setup=[HolsteinSSHChain] begin

    tbp, epp = holstein_ssh_chain()

    # For checkerboard propagators the derivative is exact.
    error, scale = fermionic_derivative_error(tbp, epp; symmetric = false, checkerboard = true)
    @test error < 1e-8 * scale
    error, scale = fermionic_derivative_error(tbp, epp; symmetric = true, checkerboard = true)
    @test error < 1e-8 * scale

    # For dense propagators the SSH contribution uses ∂Γ/∂x⋅Γ⁻¹ ≈ -Δτ⋅∂K/∂x, which has corrections of order Δτ².
    error, scale = fermionic_derivative_error(tbp, epp; symmetric = false, checkerboard = false)
    @test error < 2e-3 * scale
    error, scale = fermionic_derivative_error(tbp, epp; symmetric = true, checkerboard = false)
    @test error < 2e-3 * scale
end

@testitem "ExactFourierAccelerator evolves harmonic phonons exactly" tags=[:unit] setup=[ElectronPhononSetup] begin

    # Two phonon modes, the first with zero bare frequency, which is allowed.
    L = 4
    model_geometry = chain(L, 1)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = chain_tight_binding_model(model_geometry, bond)
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 0.0, M = 1.5))
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = 2.0))
    β, Δτ = 1.0, 0.1
    epp = ElectronPhononParameters(
        β = β, Δτ = Δτ, model_geometry = model_geometry, tight_binding_parameters = tbp,
        electron_phonon_model = epm, rng = Xoshiro(2)
    )
    (; M, Ω) = epp.phonon_parameters

    # Evolve the phonon fields under the harmonic action for a time Δt, and return the change in phonon fields
    # and the change in the total energy, which is the kinetic energy plus the harmonic action.
    function evolve_harmonic(epp, reg, Δt)
        (; M, Ω) = epp.phonon_parameters
        efa = SmoQyDQMC.ExactFourierAccelerator(Ω, M, epp.β, epp.Δτ, reg)
        x = copy(epp.x)
        p = zeros(size(x))
        K = SmoQyDQMC.initialize_momentum!(p, efa, Xoshiro(3))
        E = K + SmoQyDQMC.eval_qho_action(x, epp.Δτ, epp.phonon_parameters)
        SmoQyDQMC.evolve_eom!(x, p, Δt, efa)
        E′ = SmoQyDQMC.kinetic_energy(p, efa) + SmoQyDQMC.eval_qho_action(x, epp.Δτ, epp.phonon_parameters)
        return maximum(abs, x - epp.x), E′ - E
    end

    # full fourier acceleration
    Δx, ΔE = evolve_harmonic(epp, 0.0, 0.7)
    @test Δx > 0.0
    @test abs(ΔE) < 1e-10

    # partial regularization
    Δx, ΔE = evolve_harmonic(epp, 1.0, 0.7)
    @test Δx > 0.0
    @test abs(ΔE) < 1e-10

    # no fourier acceleration
    Δx, ΔE = evolve_harmonic(epp, Inf, 0.7)
    @test Δx > 0.0
    @test abs(ΔE) < 1e-10

    # the fourier mode masses of a phonon mode do not depend on which other phonon modes are present
    efa_both = SmoQyDQMC.ExactFourierAccelerator([0.0, 1.0], [1.0, 1.0], β, Δτ, 0.0)
    efa_one = SmoQyDQMC.ExactFourierAccelerator([1.0], [1.0], β, Δτ, 0.0)
    @test efa_both.m[2,:] == efa_one.m[1,:]
    @test efa_both.η == 0.0
end

@testitem "Dispersion between frozen phonon modes gives a finite bosonic action" tags=[:unit] setup=[ElectronPhononSetup] begin

    model_geometry = chain(3, 1)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = chain_tight_binding_model(model_geometry, bond)
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = Inf))
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = Inf))
    add_phonon_dispersion!(
        electron_phonon_model = epm, model_geometry = model_geometry,
        phonon_dispersion = PhononDispersion(model_geometry = model_geometry, phonon_ids = (1,2), displacement = [0], Ω_mean = 0.5)
    )
    epp = ElectronPhononParameters(
        β = 1.0, Δτ = 0.1, model_geometry = model_geometry, tight_binding_parameters = tbp,
        electron_phonon_model = epm, rng = Xoshiro(2)
    )
    @test SmoQyDQMC.bosonic_action(epp) == 0.0
end

@testitem "EFA-HMC updates keep the state consistent (one spin species)" tags=[:unit] setup=[HolsteinSSHChain] begin

    # symmetric checkerboard propagators
    tbp, epp = holstein_ssh_chain()
    (; G, logdetG, sgndetG, fpi, B, fgc) = greens_from_scratch(tbp, epp; symmetric = true, checkerboard = true)
    fgc_alt = dqmcf.FermionGreensCalculator(fgc)
    rng = Xoshiro(4)
    hmc_updater = EFAHMCUpdater(electron_phonon_parameters = epp, G = G, Nt = 10, rng = rng)

    function hmc_updates!(G, logdetG, sgndetG, epp, hmc_updater, fpi, fgc, fgc_alt, B, rng, N_updates)
        N_accepted = 0
        δG, δθ = 0.0, 0.0
        for update in 1:N_updates
            (accepted, logdetG, sgndetG, δG, δθ) = hmc_update!(
                G, logdetG, sgndetG, epp, hmc_updater,
                fermion_path_integral = fpi, fermion_greens_calculator = fgc,
                fermion_greens_calculator_alt = fgc_alt, B = B, δG = δG, δθ = δθ, rng = rng
            )
            N_accepted += accepted
        end
        return logdetG, N_accepted
    end
    logdetG, N_accepted = hmc_updates!(G, logdetG, sgndetG, epp, hmc_updater, fpi, fgc, fgc_alt, B, rng, 5)
    @test N_accepted > 0

    # compare against the state calculated from scratch for the final phonon fields
    fresh = greens_from_scratch(tbp, epp; symmetric = true, checkerboard = true)
    @test fpi.V ≈ fresh.fpi.V
    @test fpi.t ≈ fresh.fpi.t
    @test fpi.Sb ≈ SmoQyDQMC.bosonic_action(epp)
    @test all(l -> B[l].expmΔτV ≈ fresh.B[l].expmΔτV, eachindex(B))
    @test G ≈ fresh.G
    @test logdetG ≈ fresh.logdetG
end

@testitem "EFA-HMC updates keep the state consistent (two spin species)" tags=[:unit] setup=[HolsteinSSHChain] begin

    # asymmetric dense propagators
    tbp, epp = holstein_ssh_chain()
    up = greens_from_scratch(tbp, epp; symmetric = false, checkerboard = false)
    dn = greens_from_scratch(tbp, epp; symmetric = false, checkerboard = false)
    # the two path integrals must be initialized together so that each records the total bosonic action once
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = epp.β, Δτ = epp.Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = epp.β, Δτ = epp.Δτ)
    initialize!(fpi_up, fpi_dn, epp)
    fgc_up_alt = dqmcf.FermionGreensCalculator(up.fgc)
    fgc_dn_alt = dqmcf.FermionGreensCalculator(dn.fgc)
    rng = Xoshiro(4)
    hmc_updater = EFAHMCUpdater(electron_phonon_parameters = epp, G = up.G, Nt = 10, rng = rng)

    function hmc_updates!(up, dn, epp, hmc_updater, fpi_up, fpi_dn, fgc_up_alt, fgc_dn_alt, rng, N_updates)
        (logdetGup, sgndetGup, logdetGdn, sgndetGdn) = (up.logdetG, up.sgndetG, dn.logdetG, dn.sgndetG)
        N_accepted = 0
        δG, δθ = 0.0, 0.0
        for update in 1:N_updates
            (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = hmc_update!(
                up.G, logdetGup, sgndetGup, dn.G, logdetGdn, sgndetGdn, epp, hmc_updater,
                fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
                fermion_greens_calculator_up = up.fgc, fermion_greens_calculator_dn = dn.fgc,
                fermion_greens_calculator_up_alt = fgc_up_alt, fermion_greens_calculator_dn_alt = fgc_dn_alt,
                Bup = up.B, Bdn = dn.B, δG = δG, δθ = δθ, rng = rng
            )
            N_accepted += accepted
        end
        return logdetGup, logdetGdn, N_accepted
    end
    logdetGup, logdetGdn, N_accepted = hmc_updates!(up, dn, epp, hmc_updater, fpi_up, fpi_dn, fgc_up_alt, fgc_dn_alt, rng, 5)
    @test N_accepted > 0

    # compare against the state calculated from scratch for the final phonon fields
    fresh = greens_from_scratch(tbp, epp; symmetric = false, checkerboard = false)
    @test fpi_up.V ≈ fresh.fpi.V
    @test fpi_dn.V ≈ fresh.fpi.V
    @test fpi_up.t ≈ fresh.fpi.t
    @test fpi_up.Sb ≈ SmoQyDQMC.bosonic_action(epp)
    @test fpi_dn.Sb ≈ fpi_up.Sb
    @test all(l -> up.B[l].expmΔτV ≈ fresh.B[l].expmΔτV, eachindex(up.B))
    @test up.G ≈ fresh.G
    @test dn.G ≈ fresh.G
    @test logdetGup ≈ fresh.logdetG
    @test logdetGdn ≈ fresh.logdetG
end

@testsnippet SingleCellPhonons begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    # A lattice with a single unit cell containing two orbitals, with one phonon mode per orbital
    # coupled to the orbital density. The masses of the two phonon modes are M1 and M2.
    # Returns everything needed to perform phonon updates for a single spin species.
    # If `couple_mode_2 = false`, then phonon mode 2 does not couple to the electrons.
    # The number of unit cells in the lattice is L.
    function single_cell_dqmc(; M1, M2, couple_mode_2 = true, L = 1, β = 1.0, Δτ = 0.1)
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0], [0.5]])
        lattice = lu.Lattice(L = [L], periodic = [true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond = lu.Bond(orbitals = (1,2), displacement = [0])
        tbm = TightBindingModel(model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0, 0.0], t_bonds = [bond], t_mean = [1.0])
        tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
        epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
        add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = M1))
        add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.5], Ω_mean = 1.0, M = M2))
        coupled_orbitals = couple_mode_2 ? (1:2) : (1:1)
        for orbital in coupled_orbitals
            add_holstein_coupling!(
                model_geometry = model_geometry, electron_phonon_model = epm,
                holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = orbital, orbital_id = orbital, displacement = [0], α_mean = 0.5)
            )
        end
        epp = ElectronPhononParameters(
            β = β, Δτ = Δτ, model_geometry = model_geometry, tight_binding_parameters = tbp,
            electron_phonon_model = epm, rng = Xoshiro(2)
        )
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        initialize!(fpi, epp)
        B = initialize_propagators(fpi, symmetric = false, checkerboard = false)
        fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, 5)
        fgc_alt = dqmcf.FermionGreensCalculator(fgc)
        G = zeros(2L, 2L)
        logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc)
        return (; epp, fpi, B, fgc, fgc_alt, G, logdetG, sgndetG)
    end
end

@testitem "Phonon updates reject phonon modes that cannot be updated" tags=[:errors] setup=[SingleCellPhonons] begin

    # phonon mode 1 has a finite mass, while phonon mode 2 is frozen
    sim = single_cell_dqmc(M1 = 1.0, M2 = Inf)
    (; epp, fpi, B, fgc, fgc_alt, G, logdetG, sgndetG) = sim
    rng = Xoshiro(3)
    kwargs = (fermion_path_integral = fpi, fermion_greens_calculator = fgc, fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng)

    # a swap may not involve a frozen phonon mode
    @test_throws ArgumentError swap_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_id_pairs = [(1,2)])
    # with a single unit cell, two phonon modes with the same phonon ID cannot be swapped
    @test_throws ArgumentError swap_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_id_pairs = [(1,1)])
    # so here there is no pair of phonon modes that can be swapped
    @test_throws ArgumentError swap_update!(G, logdetG, sgndetG, epp; kwargs...)

    # a radial update needs at least one phonon field with finite mass, and a valid phonon ID
    @test_throws ArgumentError radial_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_id = 2)
    @test_throws ArgumentError radial_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_id = 3)

    # a reflection update needs at least one phonon type with finite mass, and valid phonon types
    @test_throws ArgumentError reflection_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_types = [2])
    @test_throws ArgumentError reflection_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_types = [3])
end

@testitem "Reflection and radial updates leave frozen phonon modes unchanged" tags=[:unit] setup=[SingleCellPhonons] begin

    # phonon mode 1 has a finite mass, while phonon mode 2 is frozen
    sim = single_cell_dqmc(M1 = 1.0, M2 = Inf)
    (; epp, fpi, B, fgc, fgc_alt, G, logdetG, sgndetG) = sim
    rng = Xoshiro(3)
    kwargs = (fermion_path_integral = fpi, fermion_greens_calculator = fgc, fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng)

    # reflection and radial updates only change the phonon fields of the phonon mode with finite mass
    function valid_updates!(G, logdetG, sgndetG, epp, kwargs, N_updates)
        for update in 1:N_updates
            (_, logdetG, sgndetG) = reflection_update!(G, logdetG, sgndetG, epp; kwargs...)
            (_, logdetG, sgndetG) = radial_update!(G, logdetG, sgndetG, epp; kwargs...)
        end
        return logdetG
    end
    valid_updates!(G, logdetG, sgndetG, epp, kwargs, 10)
    @test all(isfinite, epp.x)
    @test all(iszero, epp.x[2,:])
end

@testitem "Swap updates work with a single unit cell" tags=[:unit] setup=[SingleCellPhonons] begin

    # both phonon modes have finite mass, so they can be swapped with each other,
    # but not with themselves, as there is only one unit cell
    sim = single_cell_dqmc(M1 = 1.0, M2 = 2.0)
    (; epp, fpi, B, fgc, fgc_alt, G, logdetG, sgndetG) = sim
    rng = Xoshiro(3)

    function swap_updates!(G, logdetG, sgndetG, epp, fpi, B, fgc, fgc_alt, rng, N_updates)
        for update in 1:N_updates
            (_, logdetG, sgndetG) = swap_update!(
                G, logdetG, sgndetG, epp,
                fermion_path_integral = fpi, fermion_greens_calculator = fgc,
                fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng
            )
        end
        return logdetG
    end
    logdetG = swap_updates!(G, logdetG, sgndetG, epp, fpi, B, fgc, fgc_alt, rng, 20)
    @test isfinite(logdetG)
end

@testitem "Reflection, swap and radial updates keep the state consistent (one spin species)" tags=[:unit] setup=[HolsteinSSHChain] begin

    # symmetric checkerboard propagators
    tbp, epp = holstein_ssh_chain()
    (; G, logdetG, sgndetG, fpi, B, fgc) = greens_from_scratch(tbp, epp; symmetric = true, checkerboard = true)
    fgc_alt = dqmcf.FermionGreensCalculator(fgc)
    rng = Xoshiro(4)

    function phonon_updates!(G, logdetG, sgndetG, epp, fpi, fgc, fgc_alt, B, rng, N_rounds)
        kwargs = (fermion_path_integral = fpi, fermion_greens_calculator = fgc, fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng)
        N_accepted = 0
        for round in 1:N_rounds
            (accepted, logdetG, sgndetG) = reflection_update!(G, logdetG, sgndetG, epp; kwargs...)
            N_accepted += accepted
            (accepted, logdetG, sgndetG) = swap_update!(G, logdetG, sgndetG, epp; kwargs...)
            N_accepted += accepted
            (accepted, logdetG, sgndetG) = radial_update!(G, logdetG, sgndetG, epp; kwargs...)
            N_accepted += accepted
        end
        return logdetG, N_accepted
    end
    logdetG, N_accepted = phonon_updates!(G, logdetG, sgndetG, epp, fpi, fgc, fgc_alt, B, rng, 10)
    @test N_accepted > 0

    # compare against the state calculated from scratch for the final phonon fields
    fresh = greens_from_scratch(tbp, epp; symmetric = true, checkerboard = true)
    @test fpi.V ≈ fresh.fpi.V
    @test fpi.t ≈ fresh.fpi.t
    @test fpi.Sb ≈ SmoQyDQMC.bosonic_action(epp)
    @test all(l -> B[l].expmΔτV ≈ fresh.B[l].expmΔτV, eachindex(B))
    @test G ≈ fresh.G
    @test logdetG ≈ fresh.logdetG
end

@testitem "Reflection, swap and radial updates keep the state consistent (two spin species)" tags=[:unit] setup=[HolsteinSSHChain] begin

    # asymmetric dense propagators
    tbp, epp = holstein_ssh_chain()
    up = greens_from_scratch(tbp, epp; symmetric = false, checkerboard = false)
    dn = greens_from_scratch(tbp, epp; symmetric = false, checkerboard = false)
    # the two path integrals must be initialized together so that each records the total bosonic action once
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = epp.β, Δτ = epp.Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = epp.β, Δτ = epp.Δτ)
    initialize!(fpi_up, fpi_dn, epp)
    fgc_up_alt = dqmcf.FermionGreensCalculator(up.fgc)
    fgc_dn_alt = dqmcf.FermionGreensCalculator(dn.fgc)
    rng = Xoshiro(4)

    function phonon_updates!(up, dn, epp, fpi_up, fpi_dn, fgc_up_alt, fgc_dn_alt, rng, N_rounds)
        kwargs = (
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = up.fgc, fermion_greens_calculator_dn = dn.fgc,
            fermion_greens_calculator_up_alt = fgc_up_alt, fermion_greens_calculator_dn_alt = fgc_dn_alt,
            Bup = up.B, Bdn = dn.B, rng = rng
        )
        (logdetGup, sgndetGup, logdetGdn, sgndetGdn) = (up.logdetG, up.sgndetG, dn.logdetG, dn.sgndetG)
        N_accepted = 0
        for round in 1:N_rounds
            (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = reflection_update!(
                up.G, logdetGup, sgndetGup, dn.G, logdetGdn, sgndetGdn, epp; kwargs...
            )
            N_accepted += accepted
            (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = swap_update!(
                up.G, logdetGup, sgndetGup, dn.G, logdetGdn, sgndetGdn, epp; kwargs...
            )
            N_accepted += accepted
            (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = radial_update!(
                up.G, logdetGup, sgndetGup, dn.G, logdetGdn, sgndetGdn, epp; kwargs...
            )
            N_accepted += accepted
        end
        return logdetGup, logdetGdn, N_accepted
    end
    logdetGup, logdetGdn, N_accepted = phonon_updates!(up, dn, epp, fpi_up, fpi_dn, fgc_up_alt, fgc_dn_alt, rng, 10)
    @test N_accepted > 0

    # compare against the state calculated from scratch for the final phonon fields
    fresh = greens_from_scratch(tbp, epp; symmetric = false, checkerboard = false)
    @test fpi_up.V ≈ fresh.fpi.V
    @test fpi_dn.V ≈ fresh.fpi.V
    @test fpi_up.t ≈ fresh.fpi.t
    @test fpi_up.Sb ≈ SmoQyDQMC.bosonic_action(epp)
    @test fpi_dn.Sb ≈ fpi_up.Sb
    @test all(l -> up.B[l].expmΔτV ≈ fresh.B[l].expmΔτV, eachindex(up.B))
    @test up.G ≈ fresh.G
    @test dn.G ≈ fresh.G
    @test logdetGup ≈ fresh.logdetG
    @test logdetGdn ≈ fresh.logdetG
end

@testitem "Updates of phonon modes that do not couple to the electrons leave the Green's function unchanged" tags=[:unit] setup=[SingleCellPhonons] begin

    # two unit cells, where phonon mode 2 has a finite mass but does not couple to the electrons
    sim = single_cell_dqmc(M1 = 1.0, M2 = 1.0, couple_mode_2 = false, L = 2)
    (; epp, fpi, B, fgc, fgc_alt, G, logdetG, sgndetG) = sim
    rng = Xoshiro(3)
    kwargs = (fermion_path_integral = fpi, fermion_greens_calculator = fgc, fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng)

    # record the initial state
    G_initial = copy(G)
    logdetG_initial = logdetG
    x_initial = copy(epp.x)

    # reflect and swap only phonon mode 2
    # The action of phonon mode 2 is unchanged by these updates, so they are always accepted, and the
    # phonon fields may return to their initial values. Therefore, record whether they changed after any update.
    function uncoupled_updates!(G, logdetG, sgndetG, epp, kwargs, x_initial, N_updates)
        N_accepted = 0
        x_changed = false
        for update in 1:N_updates
            (accepted, logdetG, sgndetG) = reflection_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_types = [2])
            N_accepted += accepted
            x_changed = x_changed || (epp.x != x_initial)
            (accepted, logdetG, sgndetG) = swap_update!(G, logdetG, sgndetG, epp; kwargs..., phonon_id_pairs = [(2,2)])
            N_accepted += accepted
            x_changed = x_changed || (epp.x != x_initial)
        end
        return logdetG, N_accepted, x_changed
    end
    logdetG, N_accepted, x_changed = uncoupled_updates!(G, logdetG, sgndetG, epp, kwargs, x_initial, 20)

    # the phonon fields of mode 2 changed, those of mode 1 did not
    @test N_accepted > 0
    @test x_changed
    @test epp.x[1:2,:] == x_initial[1:2,:]

    # the fermion determinant and Green's function are unchanged
    @test logdetG == logdetG_initial
    @test G == G_initial

    # the recorded bosonic action is consistent with the phonon fields
    @test fpi.Sb ≈ SmoQyDQMC.bosonic_action(epp)
end

@testsnippet ElectronPhononMeasurementChain begin

    import SmoQyDQMC.LatticeUtilities as lu
    using LinearAlgebra
    using Random

    # A periodic chain with one orbital and three phonon modes per unit cell:
    #   - mode 1 has an anharmonic potential and a particle-hole symmetric Holstein coupling (holstein_id = 1)
    #   - mode 2 has a Holstein coupling that is not particle-hole symmetric (holstein_id = 2)
    #   - mode 3 has an SSH coupling along the nearest-neighbor bond
    # Modes 1 and 2 in neighboring unit cells are coupled by a dispersion with an anharmonic term.
    # All couplings include higher order terms in the phonon displacements.
    # The phonon fields are set to random values.
    function electron_phonon_measurement_chain(; L = 4, β = 1.0, Δτ = 0.1)
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
        lattice = lu.Lattice(L = [L], periodic = [true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond = lu.Bond(orbitals = (1,1), displacement = [1])
        tbm = TightBindingModel(model_geometry = model_geometry, μ = 0.2, ϵ_mean = [0.1], t_bonds = [bond], t_mean = [1.0])
        tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
        epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
        add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0, M = 1.5, Ω4_mean = 0.5))
        add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 0.8, M = 2.0))
        add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.2))
        add_holstein_coupling!(
            model_geometry = model_geometry, electron_phonon_model = epm,
            holstein_coupling = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = 1, orbital_id = 1, displacement = [0],
                α_mean = 0.6, α2_mean = 0.1, α3_mean = 0.05, α4_mean = 0.02, ph_sym_form = true
            )
        )
        add_holstein_coupling!(
            model_geometry = model_geometry, electron_phonon_model = epm,
            holstein_coupling = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = 2, orbital_id = 1, displacement = [0],
                α_mean = 0.4, α2_mean = 0.08, α3_mean = 0.03, α4_mean = 0.01, ph_sym_form = false
            )
        )
        add_ssh_coupling!(
            electron_phonon_model = epm, tight_binding_model = tbm,
            ssh_coupling = SSHCoupling(
                model_geometry = model_geometry, tight_binding_model = tbm, phonon_ids = (3,3), bond = bond,
                α_mean = 0.3, α2_mean = 0.05, α3_mean = 0.02, α4_mean = 0.01
            )
        )
        add_phonon_dispersion!(
            electron_phonon_model = epm, model_geometry = model_geometry,
            phonon_dispersion = PhononDispersion(
                model_geometry = model_geometry, phonon_ids = (1,2), displacement = [1],
                Ω_mean = 0.5, Ω4_mean = 0.3, ζ = -1
            )
        )
        epp = ElectronPhononParameters(
            β = β, Δτ = Δτ, model_geometry = model_geometry, tight_binding_parameters = tbp,
            electron_phonon_model = epm, rng = Xoshiro(2)
        )
        epp.x .= randn(Xoshiro(3), size(epp.x))
        return tbp, epp
    end
end

@testitem "Phonon energy measurements are consistent with the bosonic action" tags=[:unit] setup=[ElectronPhononMeasurementChain] begin

    tbp, epp = electron_phonon_measurement_chain()
    (; x, Δτ) = epp
    Ncells = 4
    Lτ = size(x, 2)

    # The bosonic action, excluding the Holstein correction, is
    # Sb = Δτ⋅∑ₗ [∑ₚ ((M/2)⋅(xₚ[l+1]-xₚ[l])²/Δτ² + Uₚ[l]) + ∑_dispersions U_disp[l]],
    # where the kinetic energy measurement estimates 1/(2Δτ) - (M/2)⋅⟨(x[l+1]-x[l])²/Δτ²⟩.
    function action_from_measurements(epp, Ncells, Lτ)
        Sb = 0.0
        for mode in 1:3
            K = measure_phonon_kinetic_energy(epp, mode)
            U = measure_phonon_potential_energy(epp, mode)
            Sb += Ncells * Lτ * epp.Δτ * (1/(2*epp.Δτ) - K + U)
        end
        Sb += Ncells * Lτ * epp.Δτ * measure_dispersion_energy(epp, 1)
        return Sb
    end
    @test action_from_measurements(epp, Ncells, Lτ) ≈ SmoQyDQMC.bosonic_action(epp, holstein_correction = false)

    # moments of the phonon position, averaged over unit cells and imaginary time slices
    function position_moment(x, mode, m, Ncells)
        xm = 0.0
        for l in axes(x, 2)
            for cell in 1:Ncells
                xm += x[Ncells*(mode-1) + cell, l]^m
            end
        end
        return xm / (Ncells * size(x, 2))
    end
    for mode in 1:3
        for m in 1:4
            @test measure_phonon_position_moment(epp, mode, m) ≈ position_moment(x, mode, m, Ncells)
        end
    end
end

@testitem "Holstein energy measurement" tags=[:unit] setup=[ElectronPhononMeasurementChain] begin

    tbp, epp = electron_phonon_measurement_chain()
    (; x, Δτ) = epp
    holstein_parameters = epp.holstein_parameters_up
    Ncells = 4
    Lτ = size(x, 2)

    # The Holstein energy summed over couplings equals the phonon contribution to the
    # on-site energy, ∑ᵢ ΔVᵢ⋅nᵢ, plus the Holstein correction to the bosonic action divided by Δτ,
    # both on the last imaginary time slice, where the Green's function is measured.
    function holstein_energy_from_action(tbp, epp, G, Ncells)
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = epp.β, Δτ = epp.Δτ)
        initialize!(fpi, epp)
        Lτ = size(epp.x, 2)
        e = zero(eltype(G))
        for i in 1:Ncells
            ΔV = fpi.V[i, Lτ] - (tbp.ϵ[i] - tbp.μ)
            e += ΔV * (1 - G[i,i])
        end
        x_last = epp.x[:, Lτ:Lτ]
        e += SmoQyDQMC.eval_holstein_action(x_last, epp.Δτ, epp.holstein_parameters_up, epp.phonon_parameters) / epp.Δτ
        return e
    end
    G = rand(Xoshiro(4), Ncells, Ncells)
    total = Ncells * (measure_holstein_energy(holstein_parameters, G, x, 1) + measure_holstein_energy(holstein_parameters, G, x, 2))
    @test total ≈ holstein_energy_from_action(tbp, epp, G, Ncells)

    # with a complex Green's function, the full complex density must be used,
    # including its imaginary part
    function holstein_energy(x, G, Ncells, mode, α, α2, α3, α4, ph_sym)
        e = zero(eltype(G))
        for cell in 1:Ncells
            X = x[Ncells*(mode-1) + cell, end]
            n = 1 - G[cell, cell]
            if ph_sym
                e += (α*X + α3*X^3) * (n - 0.5) + (α2*X^2 + α4*X^4) * n
            else
                e += (α*X + α2*X^2 + α3*X^3 + α4*X^4) * n
            end
        end
        return e / Ncells
    end
    Gc = rand(Xoshiro(5), ComplexF64, Ncells, Ncells)
    expected_1 = holstein_energy(x, Gc, Ncells, 1, 0.6, 0.1, 0.05, 0.02, true)
    expected_2 = holstein_energy(x, Gc, Ncells, 2, 0.4, 0.08, 0.03, 0.01, false)
    @test measure_holstein_energy(holstein_parameters, Gc, x, 1) ≈ expected_1
    @test measure_holstein_energy(holstein_parameters, Gc, x, 2) ≈ expected_2
    @test !iszero(imag(expected_1))
end

@testitem "SSH energy measurement" tags=[:unit] setup=[ElectronPhononMeasurementChain] begin

    tbp, epp = electron_phonon_measurement_chain()
    (; x) = epp
    ssh_parameters = epp.ssh_parameters_up
    Ncells = 4

    # The SSH energy is the difference between the hopping energy with the phonon-modulated hoppings
    # on the last imaginary time slice, and the hopping energy with the bare hoppings.
    # There is one bond per unit cell.
    fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = epp.β, Δτ = epp.Δτ)
    initialize!(fpi, epp)
    G = rand(Xoshiro(4), Ncells, Ncells)
    expected = measure_hopping_energy(tbp, fpi, G, 1) - measure_bare_hopping_energy(tbp, G, 1)
    @test measure_ssh_energy(ssh_parameters, G, x, 1) ≈ expected

    # a complex Green's function can be used with a real SSH coupling,
    # and the measurement is linear in the Green's function
    Gr = rand(Xoshiro(5), Ncells, Ncells)
    Gi = rand(Xoshiro(6), Ncells, Ncells)
    Gc = Gr + im * Gi
    expected = measure_ssh_energy(ssh_parameters, Gr, x, 1) + im * measure_ssh_energy(ssh_parameters, Gi, x, 1)
    @test measure_ssh_energy(ssh_parameters, Gc, x, 1) ≈ expected
end
