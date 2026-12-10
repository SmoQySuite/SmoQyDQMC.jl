@testitem "Global and local density measurements agree with exact diagonalization" tags=[:unit] setup=[TwoOrbitalChain] begin

    # non-interacting spin-up and spin-down electrons with different chemical potentials
    model_geometry, tbm_up, tbp_up = two_orbital_chain(μ = 0.3, rng = Xoshiro(1))
    model_geometry, tbm_dn, tbp_dn = two_orbital_chain(μ = -0.4, rng = Xoshiro(2))
    β = 2.0
    h_up = single_particle_hamiltonian(tbp_up)
    h_dn = single_particle_hamiltonian(tbp_dn)
    Gup = greens_function(h_up, β)
    Gdn = greens_function(h_dn, β)
    N = size(Gup, 1)
    norbital = 2
    Ncells = N ÷ norbital

    # ⟨N⟩ and ⟨N²⟩ for one spin species, calculated by exact diagonalization of the many-body
    # Hamiltonian H = ∑ᵢⱼ h[i,j]⋅c⁺[i]⋅c[j], where N = ∑ᵢ c⁺[i]⋅c[i] is the number operator
    function exact_number_moments(h, β)
        N = size(h, 1)
        c = annihilation_operators(N)
        H = zeros(ComplexF64, 2^N, 2^N)
        number = zeros(2^N, 2^N)
        for i in 1:N
            number += c[i]' * c[i]
            for j in 1:N
                H += h[i,j] * c[i]' * c[j]
            end
        end
        ρ = exp(-β * Hermitian(H))
        ρ /= tr(ρ)
        return real(tr(ρ * number)), real(tr(ρ * number * number))
    end
    Nup, Nup² = exact_number_moments(h_up, β)
    Ndn, Ndn² = exact_number_moments(h_dn, β)
    nup = real(diag(exact_density_matrix(h_up, β)))
    ndn = real(diag(exact_density_matrix(h_dn, β)))

    # make global measurements with a sign of one
    measurement_container = initialize_measurement_container(model_geometry, β, 0.1)
    initialize_measurements!(measurement_container, tbm_up)
    (; global_measurements, local_measurements) = measurement_container
    sgn = one(ComplexF64)
    SmoQyDQMC.make_global_measurements!(
        global_measurements, tbp_up, tbp_dn, (),
        Gup, 0.0, sgn, Gdn, 0.0, sgn, sgn, zero(ComplexF64)
    )
    @test global_measurements["density_up"] ≈ Nup / N
    @test global_measurements["density_dn"] ≈ Ndn / N
    @test global_measurements["density"] ≈ (Nup + Ndn) / N
    # spin-up and spin-down electrons are independent, so ⟨n↑[i]⋅n↓[i]⟩ = ⟨n↑[i]⟩⋅⟨n↓[i]⟩
    @test global_measurements["double_occ"] ≈ sum(nup .* ndn) / N
    # ⟨(N↑ + N↓)²⟩ = ⟨N↑²⟩ + ⟨N↓²⟩ + 2⋅⟨N↑⟩⋅⟨N↓⟩ for independent spin species
    @test global_measurements["Nsqrd"] ≈ Nup² + Ndn² + 2 * Nup * Ndn

    # local measurements resolve the density and double occupancy by orbital
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp_up, β = β, Δτ = 0.1)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp_dn, β = β, Δτ = 0.1)
    SmoQyDQMC.make_local_measurements!(
        local_measurements, Gup, Gdn, sgn, model_geometry,
        tbp_up, tbp_dn, fpi_up, fpi_dn, ()
    )
    function orbital_average(values, orbital, norbital, Ncells)
        total = 0.0
        for cell in 1:Ncells
            total += values[(cell-1)*norbital + orbital]
        end
        return total / Ncells
    end
    for orbital in 1:norbital
        @test local_measurements["density_up"][orbital] ≈ orbital_average(nup, orbital, norbital, Ncells)
        @test local_measurements["density_dn"][orbital] ≈ orbital_average(ndn, orbital, norbital, Ncells)
        @test local_measurements["density"][orbital] ≈ orbital_average(nup .+ ndn, orbital, norbital, Ncells)
        @test local_measurements["double_occ"][orbital] ≈ orbital_average(nup .* ndn, orbital, norbital, Ncells)
    end
end

@testitem "Global measurements are weighted by the sign" tags=[:unit] setup=[TwoOrbitalChain] begin

    model_geometry, tbm, tbp = two_orbital_chain()
    β = 2.0
    G = greens_function(single_particle_hamiltonian(tbp), β)
    measurement_container = initialize_measurement_container(model_geometry, β, 0.1)
    initialize_measurements!(measurement_container, tbm)
    (; global_measurements) = measurement_container

    # a configuration with a complex phase
    sgndetGup = cis(0.3)
    sgndetGdn = cis(-0.7)
    logdetGup = 1.5
    logdetGdn = 2.5
    Sb = 0.8 + 0.4im
    sgn = sign(exp(-im * imag(Sb)) / (sgndetGup * sgndetGdn))
    SmoQyDQMC.make_global_measurements!(
        global_measurements, tbp, tbp, (),
        G, logdetGup, sgndetGup, G, logdetGdn, sgndetGdn, sgn, Sb
    )

    # measurements that are not reweighted by the sign
    @test global_measurements["sgn"] ≈ sgn
    @test global_measurements["sgndetGup"] ≈ sgndetGup
    @test global_measurements["sgndetGdn"] ≈ sgndetGdn
    @test global_measurements["logdetGup"] ≈ logdetGup
    @test global_measurements["action_fermionic"] ≈ logdetGup + logdetGdn
    @test global_measurements["action_bosonic"] ≈ real(Sb)
    @test global_measurements["action_total"] ≈ real(Sb) + logdetGup + logdetGdn
    @test global_measurements["chemical_potential"] ≈ tbp.μ

    # measurements that are reweighted by the sign
    n = tr(I - G) / size(G, 1)
    @test global_measurements["density_up"] ≈ sgn * n
    @test global_measurements["density"] ≈ sgn * 2n
end

@testitem "Time-displaced fermion Green's functions are only calculated when needed" tags=[:unit] begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    # Holstein chain with one orbital and one phonon mode per unit cell
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
    model_geometry = ModelGeometry(unit_cell, lu.Lattice(L = [4], periodic = [true]))
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = TightBindingModel(model_geometry = model_geometry, μ = 0.1, ϵ_mean = [0.0], t_bonds = [bond], t_mean = [1.0])
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
    add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))
    add_holstein_coupling!(
        model_geometry = model_geometry, electron_phonon_model = epm,
        holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 1, orbital_id = 1, displacement = [0], α_mean = 0.5)
    )
    β, Δτ = 1.0, 0.1
    epp = ElectronPhononParameters(
        β = β, Δτ = Δτ, model_geometry = model_geometry, tight_binding_parameters = tbp,
        electron_phonon_model = epm, rng = Xoshiro(2)
    )
    fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    initialize!(fpi, epp)
    B = initialize_propagators(fpi, symmetric = false, checkerboard = false)
    fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, 5)
    G = zeros(4, 4)
    logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc)

    # make measurements with the time-displaced phonon Green's function, and optionally the
    # time-displaced density correlation, returning the measurement container and the
    # time-displaced fermion Green's function G(τ,0) after the measurements
    function measure(time_displaced_density)
        measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
        initialize_measurements!(measurement_container, tbm)
        initialize_measurements!(measurement_container, epm)
        initialize_correlation_measurements!(
            measurement_container = measurement_container, model_geometry = model_geometry,
            correlation = "phonon_greens", pairs = [(1,1)], time_displaced = true
        )
        if time_displaced_density
            initialize_correlation_measurements!(
                measurement_container = measurement_container, model_geometry = model_geometry,
                correlation = "density", pairs = [(1,1)], time_displaced = true
            )
        end
        G_ττ = similar(G)
        G_τ0 = similar(G)
        G_0τ = similar(G)
        make_measurements!(
            measurement_container, logdetG, sgndetG, G, G_ττ, G_τ0, G_0τ;
            fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
            model_geometry = model_geometry, tight_binding_parameters = tbp,
            coupling_parameters = (epp,), δG = 0.0, δθ = 0.0
        )
        return measurement_container, G_τ0
    end

    # with only the phonon Green's function, G(τ,0) is left at its τ = 0 value G(0,0)
    container_phonon, G_τ0_phonon = measure(false)
    @test G_τ0_phonon == G

    # with the density correlation as well, G(τ,0) is propagated to τ = β
    container_both, G_τ0_both = measure(true)
    @test G_τ0_both != G

    # the phonon Green's function measurement is the same either way
    phonon_greens_phonon = only(container_phonon.time_displaced_correlations["phonon_greens"].correlations)
    phonon_greens_both = only(container_both.time_displaced_correlations["phonon_greens"].correlations)
    @test phonon_greens_phonon ≈ phonon_greens_both
    @test !iszero(phonon_greens_phonon)
end

@testitem "make_measurements! requires the tight-binding parameters" tags=[:errors] begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
    model_geometry = ModelGeometry(unit_cell, lu.Lattice(L = [4], periodic = [true]))
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    tbm = TightBindingModel(model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0], t_bonds = [bond], t_mean = [1.0])
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    β, Δτ = 1.0, 0.1
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    Bup = initialize_propagators(fpi_up, symmetric = false, checkerboard = false)
    Bdn = initialize_propagators(fpi_dn, symmetric = false, checkerboard = false)
    fgc_up = dqmcf.FermionGreensCalculator(Bup, β, Δτ, 5)
    fgc_dn = dqmcf.FermionGreensCalculator(Bdn, β, Δτ, 5)
    Gup = zeros(4, 4)
    Gdn = zeros(4, 4)
    logdetGup, sgndetGup = dqmcf.calculate_equaltime_greens!(Gup, fgc_up)
    logdetGdn, sgndetGdn = dqmcf.calculate_equaltime_greens!(Gdn, fgc_dn)
    measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
    initialize_measurements!(measurement_container, tbm)

    # only the spin-up tight-binding parameters are given
    @test_throws ArgumentError make_measurements!(
        measurement_container,
        logdetGup, sgndetGup, Gup, similar(Gup), similar(Gup), similar(Gup),
        logdetGdn, sgndetGdn, Gdn, similar(Gdn), similar(Gdn), similar(Gdn);
        fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
        fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
        Bup = Bup, Bdn = Bdn, model_geometry = model_geometry,
        tight_binding_parameters_up = tbp,
        coupling_parameters = (), δG = 0.0, δθ = 0.0
    )
end
