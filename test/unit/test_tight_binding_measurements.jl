@testsnippet TwoOrbitalChain begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using LinearAlgebra
    using Random

    # A periodic chain of L unit cells, each containing two orbitals, with an intra-cell hopping
    # (hopping_id = 1) and an inter-cell hopping (hopping_id = 2). The hoppings may be complex.
    function two_orbital_chain(; L = 2, μ = 0.3, t_mean = [1.0 + 0.4im, 0.7 - 0.2im], rng = Xoshiro(1))
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0], [0.5]])
        lattice = lu.Lattice(L = [L], periodic = [true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        intra_bond = lu.Bond(orbitals = (1,2), displacement = [0])
        inter_bond = lu.Bond(orbitals = (2,1), displacement = [1])
        tbm = TightBindingModel(
            model_geometry = model_geometry, μ = μ,
            ϵ_mean = [0.2, -0.1], ϵ_std = [0.3, 0.3],
            t_bonds = [intra_bond, inter_bond], t_mean = t_mean, t_std = [0.2, 0.2]
        )
        tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = rng)
        return model_geometry, tbm, tbp
    end

    # The single-particle Hamiltonian matrix h, such that H = ∑ᵢⱼ h[i,j]⋅c⁺[i]⋅c[j],
    # built the same way as the DQMC hopping matrix.
    function single_particle_hamiltonian(tbp)
        N = length(tbp.ϵ)
        h = zeros(ComplexF64, N, N)
        dqmcf.build_hopping_matrix!(h, tbp.neighbor_table, ComplexF64.(tbp.t))
        for i in 1:N
            h[i,i] += tbp.ϵ[i] - tbp.μ
        end
        return h
    end

    # The fermion annihilation operators c[i] for N orbitals, represented as 2ᴺ×2ᴺ matrices
    # using the Jordan-Wigner transformation. The basis state with index 1 + ∑ᵢ nᵢ⋅2^(i-1)
    # corresponds to the occupation numbers nᵢ.
    function annihilation_operators(N)
        a = [0.0 1.0; 0.0 0.0]  # single-orbital annihilation operator, basis (|0⟩, |1⟩)
        Z = [1.0 0.0; 0.0 -1.0] # Jordan-Wigner string, giving -1 for an occupied orbital
        Id = [1.0 0.0; 0.0 1.0]
        c = Matrix{Float64}[]
        for i in 1:N
            # orbital 1 is the rightmost factor in the Kronecker product
            factors = [j < i ? Z : (j == i ? a : Id) for j in 1:N]
            push!(c, foldl(kron, reverse(factors)))
        end
        return c
    end

    # The thermal expectation values ⟨c⁺[i]⋅c[j]⟩ calculated by exact diagonalization of the
    # many-body Hamiltonian H = ∑ᵢⱼ h[i,j]⋅c⁺[i]⋅c[j] at inverse temperature β.
    function exact_density_matrix(h, β)
        N = size(h, 1)
        c = annihilation_operators(N)
        H = zeros(ComplexF64, 2^N, 2^N)
        for i in 1:N
            for j in 1:N
                H += h[i,j] * c[i]' * c[j]
            end
        end
        ρ = exp(-β * Hermitian(H))
        ρ /= tr(ρ)
        ρ1 = zeros(ComplexF64, N, N)
        for i in 1:N
            for j in 1:N
                ρ1[i,j] = tr(ρ * c[i]' * c[j])
            end
        end
        return ρ1
    end

    # Green's function G[i,j] = ⟨c[i]⋅c⁺[j]⟩ for the non-interacting Hamiltonian h, as used in DQMC
    greens_function(h, β) = Matrix(inv(I + exp(-β * Hermitian(h))))
end

@testitem "Tight-binding energies agree with exact diagonalization" tags=[:unit] setup=[TwoOrbitalChain] begin

    model_geometry, tbm, tbp = two_orbital_chain()
    β = 2.0
    h = single_particle_hamiltonian(tbp)
    G = greens_function(h, β)

    # the Green's function agrees with the exact density matrix: G[i,j] = δᵢⱼ - ⟨c⁺[j]⋅c[i]⟩
    ρ1 = exact_density_matrix(h, β)
    @test G ≈ I - transpose(ρ1)

    Nunitcells = 2
    norbital = 2

    # on-site energy of each orbital, averaged over unit cells
    function exact_onsite_energy(tbp, ρ1, orbital)
        e = 0.0
        for u in 1:Nunitcells
            i = (u-1)*norbital + orbital
            e += (tbp.ϵ[i] - tbp.μ) * real(ρ1[i,i])
        end
        return e / Nunitcells
    end
    for orbital in 1:norbital
        @test measure_onsite_energy(tbp, G, orbital) ≈ exact_onsite_energy(tbp, ρ1, orbital)
    end

    # hopping energy of each type of hopping, averaged over bonds: the expectation value of the
    # terms h[j,i]⋅c⁺[j]⋅c[i] + h[i,j]⋅c⁺[i]⋅c[j] contributed to H by each bond
    function exact_hopping_energy(tbp, h, ρ1, hopping_id)
        bonds = tbp.hopping_slices[hopping_id]
        e = zero(ComplexF64)
        for n in bonds
            i = tbp.neighbor_table[1,n]
            j = tbp.neighbor_table[2,n]
            e += h[j,i] * ρ1[j,i] + h[i,j] * ρ1[i,j]
        end
        return e / length(bonds)
    end
    fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = 0.1)
    for hopping_id in 1:2
        expected = exact_hopping_energy(tbp, h, ρ1, hopping_id)
        @test measure_bare_hopping_energy(tbp, G, hopping_id) ≈ expected
        # without phonons, the modulated hopping energy equals the bare hopping energy
        @test measure_hopping_energy(tbp, fpi, G, hopping_id) ≈ expected
    end

    # the energies add up to the total energy ⟨H⟩
    E_exact = real(tr(transpose(h) * ρ1))
    E_measured = Nunitcells * sum(orbital -> measure_onsite_energy(tbp, G, orbital), 1:norbital)
    E_measured += Nunitcells * sum(hopping_id -> measure_bare_hopping_energy(tbp, G, hopping_id), 1:2)
    @test E_measured ≈ E_exact
end

@testitem "Hubbard energy agrees with exact diagonalization" tags=[:unit] setup=[TwoOrbitalChain] begin

    model_geometry, tbm, tbp_up = two_orbital_chain(μ = 0.3, rng = Xoshiro(1))
    model_geometry, tbm, tbp_dn = two_orbital_chain(μ = -0.4, rng = Xoshiro(2))
    β = 2.0
    h_up = single_particle_hamiltonian(tbp_up)
    h_dn = single_particle_hamiltonian(tbp_dn)
    Gup = greens_function(h_up, β)
    Gdn = greens_function(h_dn, β)

    # for non-interacting spin species, ⟨n↑[i]⋅n↓[i]⟩ = ⟨n↑[i]⟩⋅⟨n↓[i]⟩
    nup = real(diag(exact_density_matrix(h_up, β)))
    ndn = real(diag(exact_density_matrix(h_dn, β)))

    # Hubbard interaction on orbital 2 only, with disorder so each site has a different U
    for ph_sym_form in (false, true)
        hubbard_model = HubbardModel(ph_sym_form = ph_sym_form, U_orbital = [2], U_mean = [4.0], U_std = [1.0])
        hubbard_parameters = HubbardParameters(hubbard_model = hubbard_model, model_geometry = model_geometry, rng = Xoshiro(3))
        expected = 0.0
        for n in eachindex(hubbard_parameters.U)
            site = hubbard_parameters.sites[n]
            U = hubbard_parameters.U[n]
            if ph_sym_form
                expected += U * (nup[site] - 0.5) * (ndn[site] - 0.5)
            else
                expected += U * nup[site] * ndn[site]
            end
        end
        expected /= length(hubbard_parameters.U)
        @test measure_hubbard_energy(hubbard_parameters, Gup, Gdn, 1) ≈ expected
    end
end

@testitem "Two-spin hopping measurements use the hoppings of each spin species" tags=[:unit] setup=[TwoOrbitalChain] begin

    # spin-up and spin-down hoppings differ
    model_geometry, tbm_up, tbp_up = two_orbital_chain(t_mean = [1.0 + 0.0im, 0.5 + 0.0im])
    model_geometry, tbm_dn, tbp_dn = two_orbital_chain(t_mean = [2.0 + 0.0im, -0.5 + 0.0im])
    β = 2.0
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp_up, β = β, Δτ = 0.1)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp_dn, β = β, Δτ = 0.1)
    Gup = greens_function(single_particle_hamiltonian(tbp_up), β)
    Gdn = greens_function(single_particle_hamiltonian(tbp_dn), β)

    # local measurements, with one entry per orbital or per type of hopping
    local_measurements = Dict{String, Vector{ComplexF64}}()
    for name in ("onsite_energy", "bare_hopping_energy", "hopping_energy", "hopping_amplitude", "hopping_inversion")
        for suffix in ("", "_up", "_dn")
            local_measurements[name * suffix] = zeros(ComplexF64, 2)
        end
    end
    sgn = one(ComplexF64)
    SmoQyDQMC.make_local_measurements!(
        local_measurements, Gup, Gdn, sgn, model_geometry,
        tbp_up, tbp_dn, fpi_up, fpi_dn
    )

    for hopping_id in 1:2
        hup = measure_hopping_energy(tbp_up, fpi_up, Gup, hopping_id)
        hdn = measure_hopping_energy(tbp_dn, fpi_dn, Gdn, hopping_id)
        @test local_measurements["hopping_energy_dn"][hopping_id] ≈ hdn
        @test local_measurements["hopping_energy"][hopping_id] ≈ hup + hdn

        tup = measure_hopping_amplitude(tbp_up, fpi_up, hopping_id)
        tdn = measure_hopping_amplitude(tbp_dn, fpi_dn, hopping_id)
        @test local_measurements["hopping_amplitude_dn"][hopping_id] ≈ tdn
        @test local_measurements["hopping_amplitude"][hopping_id] ≈ (tup + tdn) / 2
    end

    # the spin-down inter-cell hopping is inverted relative to the spin-up one, so if the
    # spin-down measurement used the spin-up hoppings it would not be inverted
    fpi_dn.t[tbp_dn.hopping_slices[2], :] .*= -1
    for name in keys(local_measurements)
        fill!(local_measurements[name], 0)
    end
    SmoQyDQMC.make_local_measurements!(
        local_measurements, Gup, Gdn, sgn, model_geometry,
        tbp_up, tbp_dn, fpi_up, fpi_dn
    )
    @test local_measurements["hopping_inversion_up"][2] ≈ 0.0
    @test local_measurements["hopping_inversion_dn"][2] ≈ 1.0
    @test local_measurements["hopping_inversion"][2] ≈ 0.5
end

@testitem "Hopping inversion with zero and complex bare hoppings" tags=[:unit] setup=[TwoOrbitalChain] begin

    model_geometry, tbm, tbp = two_orbital_chain()
    # β/Δτ = 4 imaginary time slices
    fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = 1.0, Δτ = 0.25)
    bonds_1 = tbp.hopping_slices[1]
    bonds_2 = tbp.hopping_slices[2]

    # hopping_id = 1: a real bond whose sign flips on half the time slices,
    # and a bond with zero bare hopping, which is never considered inverted
    tbp.t[bonds_1[1]] = 1.0
    fpi.t[bonds_1[1], :] = [-0.5, 0.7, -0.2, 0.9]
    tbp.t[bonds_1[2]] = 0.0
    fpi.t[bonds_1[2], :] .= 0.3
    @test measure_hopping_inversion(tbp, fpi, 1) ≈ 0.25

    # hopping_id = 2: two complex bonds with phase close to π/2, where the real parts of the
    # bare and modulated hoppings may have opposite signs even if the hopping is not inverted.
    # The first bond is only slightly rotated, so it is never inverted, while the second bond
    # is reversed on half the time slices, so it is inverted half the time.
    tbp.t[bonds_2[1]] = 0.01 + 1.0im
    fpi.t[bonds_2[1], :] .= -0.01 + 0.9im
    tbp.t[bonds_2[2]] = 0.01 + 1.0im
    fpi.t[bonds_2[2], :] = [0.01 - 0.5im, 0.01 + 0.5im, 0.01 - 0.5im, 0.01 + 0.5im]
    @test measure_hopping_inversion(tbp, fpi, 2) ≈ 0.25
end

@testitem "model_summary input validation" tags=[:errors] setup=[TwoOrbitalChain] begin

    model_geometry, tbm_up, tbp_up = two_orbital_chain(μ = 0.3)
    model_geometry, tbm_dn, tbp_dn = two_orbital_chain(μ = -0.3)
    simulation_info = SimulationInfo(datafolder_prefix = "model_summary_test", filepath = mktempdir())
    initialize_datafolder(simulation_info)

    # a tight-binding model must be specified
    @test_throws ArgumentError model_summary(simulation_info = simulation_info, β = 1.0, Δτ = 0.1, model_geometry = model_geometry)
    @test_throws ArgumentError model_summary(
        simulation_info = simulation_info, β = 1.0, Δτ = 0.1, model_geometry = model_geometry,
        tight_binding_model_up = tbm_up
    )
    # the spin-up and spin-down chemical potentials must agree
    @test_throws ArgumentError model_summary(
        simulation_info = simulation_info, β = 1.0, Δτ = 0.1, model_geometry = model_geometry,
        tight_binding_model_up = tbm_up, tight_binding_model_dn = tbm_dn
    )
end

@testitem "model_summary writes the model summary" tags=[:unit] setup=[TwoOrbitalChain] begin

    model_geometry, tbm, tbp = two_orbital_chain(μ = 0.3)
    simulation_info = SimulationInfo(datafolder_prefix = "model_summary_test", filepath = mktempdir())
    initialize_datafolder(simulation_info)

    # a valid call writes the model summary
    model_summary(simulation_info = simulation_info, β = 1.0, Δτ = 0.1, model_geometry = model_geometry, tight_binding_model = tbm)
    @test isfile(joinpath(simulation_info.datafolder, "model_summary.toml"))
end
