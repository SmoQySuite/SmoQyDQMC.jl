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

@testitem "ElectronPhononModel input validation" setup=[ElectronPhononSetup] begin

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

@testitem "Phonon dispersion couples the correct phonon modes" setup=[ElectronPhononSetup] begin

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

@testitem "Holstein bosonic action only includes finite-mass phonon modes" setup=[ElectronPhononSetup] begin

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

@testitem "bosonic_action_derivative! matches finite differences" setup=[ElectronPhononSetup] begin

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

@testitem "Electron-phonon contributions to the fermion path integral" setup=[ElectronPhononSetup] begin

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
