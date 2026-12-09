@testsnippet SpinfulExactDiagonalization begin

    using LinearAlgebra

    # Many-body exact diagonalization for non-interacting spin-up and spin-down electrons, with
    # single-particle Hamiltonians h_up and h_dn on N sites. Spin-up site s corresponds to fermion
    # mode s and spin-down site s to fermion mode N + s, using the Jordan-Wigner annihilation
    # operators from the TwoOrbitalChain snippet. Returns the annihilation operators for each spin
    # species, a function that evaluates the thermal expectation value of an operator,
    # and the many-body Hamiltonian.
    function spinful_exact_diagonalization(h_up, h_dn, β)
        N = size(h_up, 1)
        c = annihilation_operators(2N)
        c_up = c[1:N]
        c_dn = c[N+1:2N]
        H = zeros(ComplexF64, 4^N, 4^N)
        for i in 1:N
            for j in 1:N
                H += h_up[i,j] * c_up[i]' * c_up[j]
                H += h_dn[i,j] * c_dn[i]' * c_dn[j]
            end
        end
        ρ = exp(-β * Hermitian(H))
        ρ /= tr(ρ)
        expectation(A) = tr(ρ * A)
        return c_up, c_dn, expectation, H
    end

    # index of the site for orbital `orbital` in unit cell `cell` of a periodic chain of L unit cells
    # with norbital orbitals per unit cell
    site_index(cell, orbital, norbital, L) = (mod1(cell, L) - 1) * norbital + orbital

    # The translation-averaged time-displaced correlation C[r+1] = (1/L)⋅∑ᵢ ⟨O_a(i+r,τ)⋅O_b(i,0)⟩,
    # where O_a(i+r,τ) = exp(τ⋅H)⋅O_a(i+r)⋅exp(-τ⋅H), for a periodic chain of L unit cells.
    function exact_time_displaced_correlation(expectation, H, τ, O_a, O_b, L)
        U = exp(τ * Hermitian(H))
        U⁻¹ = exp(-τ * Hermitian(H))
        C = zeros(ComplexF64, L)
        for r in 0:L-1
            for i in 1:L
                C[r+1] += expectation(U * O_a(i + r) * U⁻¹ * O_b(i))
            end
        end
        return C / L
    end

    # The translation-averaged correlation C[r+1] = (1/L)⋅∑ᵢ ⟨O_a(i+r)⋅O_b(i)⟩, where O_a(cell) and O_b(cell)
    # return the operators in a given unit cell, for a periodic chain of L unit cells.
    function exact_correlation(expectation, O_a, O_b, L)
        C = zeros(ComplexF64, L)
        for r in 0:L-1
            for i in 1:L
                C[r+1] += expectation(O_a(i + r) * O_b(i))
            end
        end
        return C / L
    end
end

@testitem "Equal-time correlations agree with exact diagonalization" setup=[TwoOrbitalChain, SpinfulExactDiagonalization] begin

    # spin-up and spin-down electrons on a chain with two unit cells and two orbitals per unit cell,
    # with complex hoppings and different chemical potentials for each spin species
    L = 2
    norbital = 2
    model_geometry, tbm_up, tbp_up = two_orbital_chain(L = L, μ = 0.3, rng = Xoshiro(1))
    model_geometry, tbm_dn, tbp_dn = two_orbital_chain(L = L, μ = -0.4, rng = Xoshiro(2))
    β, Δτ = 2.0, 0.1
    h_up = single_particle_hamiltonian(tbp_up)
    h_dn = single_particle_hamiltonian(tbp_dn)
    Gup = greens_function(h_up, β)
    Gdn = greens_function(h_dn, β)
    c_up, c_dn, expectation = spinful_exact_diagonalization(h_up, h_dn, β)
    site(cell, orbital) = site_index(cell, orbital, norbital, L)

    # orbital operators in a unit cell
    n_up(orbital) = cell -> c_up[site(cell, orbital)]' * c_up[site(cell, orbital)]
    n_dn(orbital) = cell -> c_dn[site(cell, orbital)]' * c_dn[site(cell, orbital)]
    n(orbital) = cell -> n_up(orbital)(cell) + n_dn(orbital)(cell)
    Sz(orbital) = cell -> (n_up(orbital)(cell) - n_dn(orbital)(cell)) / 2
    Sx(orbital) = cell -> (c_up[site(cell, orbital)]' * c_dn[site(cell, orbital)] + c_dn[site(cell, orbital)]' * c_up[site(cell, orbital)]) / 2

    # Bond operators in a unit cell, for a bond with orbitals (o₁, o₂) and displacement r,
    # connecting orbital o₁ in unit cell i to orbital o₂ in unit cell i + r:
    #   pairing  Δ⁺ = c⁺[↑, o₂, i+r]⋅c⁺[↓, o₁, i]
    #   bond     B_σ = c⁺[σ, o₂, i+r]⋅c[σ, o₁, i] + h.c.
    #   current  J_σ = -i⋅(t⋅c⁺[σ, o₂, i+r]⋅c[σ, o₁, i] - h.c.), where t is the hopping amplitude
    bond_sites(bond, cell) = (site(cell, bond.orbitals[1]), site(cell + bond.displacement[1], bond.orbitals[2]))
    function Δ⁺(bond)
        return cell -> begin
            (s₁, s₂) = bond_sites(bond, cell)
            c_up[s₂]' * c_dn[s₁]'
        end
    end
    Δ(bond) = cell -> Δ⁺(bond)(cell)'
    function B(bond, c)
        return cell -> begin
            (s₁, s₂) = bond_sites(bond, cell)
            c[s₂]' * c[s₁] + c[s₁]' * c[s₂]
        end
    end
    function J(bond, c, t)
        return cell -> begin
            (s₁, s₂) = bond_sites(bond, cell)
            hop = t[mod1(cell, L)] * c[s₂]' * c[s₁]
            -im * (hop - hop')
        end
    end

    # initialize the equal-time correlation measurements for asymmetric ID pairs,
    # so that swapping the order of an ID pair would be detected
    measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
    orbital_pairs = [(1,1), (1,2), (2,1), (2,2)]
    hopping_bond_ids = tbm_up.t_bond_ids
    # bond correlations require bonds connecting distinct sites, while pair correlations
    # can also use the on-site bonds (bond IDs 1 and 2) for local s-wave pairing
    bond_pairs = [(hopping_bond_ids[1], hopping_bond_ids[2]), (hopping_bond_ids[2], hopping_bond_ids[1]), (hopping_bond_ids[2], hopping_bond_ids[2])]
    pair_pairs = [(1,1), (1,2), (2, hopping_bond_ids[1]), (hopping_bond_ids[1], hopping_bond_ids[2])]
    hopping_pairs = [(1,2), (2,1), (2,2)]
    orbital_correlations = (
        "greens", "greens_up", "greens_dn",
        "density", "density_upup", "density_dndn", "density_updn", "density_dnup",
        "spin_x", "spin_z"
    )
    bond_correlations = ("bond", "bond_upup", "bond_dndn", "bond_updn", "bond_dnup")
    current_correlations = ("current", "current_upup", "current_dndn", "current_updn", "current_dnup")
    for (correlations, pairs) in ((orbital_correlations, orbital_pairs), (("pair",), pair_pairs), (bond_correlations, bond_pairs), (current_correlations, hopping_pairs))
        for correlation in correlations
            initialize_correlation_measurements!(
                measurement_container = measurement_container, model_geometry = model_geometry,
                correlation = correlation, pairs = pairs, time_displaced = false
            )
        end
    end

    # make the equal-time measurements, where for equal-time measurements
    # G(τ,0) = G(τ,τ) = G(0,0) and G(0,τ) = G(0,0) - I
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp_up, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp_dn, β = β, Δτ = Δτ)
    (; equaltime_correlations) = measurement_container
    SmoQyDQMC.make_equaltime_measurements!(
        equaltime_correlations, one(ComplexF64),
        Gup, Gup, Gup, Gup - I, Gdn, Gdn, Gdn, Gdn - I,
        model_geometry, tbp_up, tbp_dn, fpi_up, fpi_dn
    )
    measured(correlation, pair) = equaltime_correlations[correlation].correlations[findfirst(==(pair), equaltime_correlations[correlation].id_pairs)]

    # For an ID pair (ν, η), the correlation is (1/N)⋅∑ᵢ ⟨O_η(i+r)⋅O_ν(i)⟩
    bonds = model_geometry.bonds
    exact(O_η, O_ν) = exact_correlation(expectation, O_η, O_ν, L)
    for (ν, η) in orbital_pairs
        G_up = exact(cell -> c_up[site(cell, η)], cell -> c_up[site(cell, ν)]')
        G_dn = exact(cell -> c_dn[site(cell, η)], cell -> c_dn[site(cell, ν)]')
        @test measured("greens_up", (ν, η)) ≈ G_up
        @test measured("greens_dn", (ν, η)) ≈ G_dn
        @test measured("greens", (ν, η)) ≈ (G_up + G_dn) / 2
        @test measured("density", (ν, η)) ≈ exact(n(η), n(ν))
        @test measured("density_upup", (ν, η)) ≈ exact(n_up(η), n_up(ν))
        @test measured("density_dndn", (ν, η)) ≈ exact(n_dn(η), n_dn(ν))
        @test measured("density_updn", (ν, η)) ≈ exact(n_up(η), n_dn(ν))
        @test measured("density_dnup", (ν, η)) ≈ exact(n_dn(η), n_up(ν))
        @test measured("spin_z", (ν, η)) ≈ exact(Sz(η), Sz(ν))
        @test measured("spin_x", (ν, η)) ≈ exact(Sx(η), Sx(ν))
    end
    for (ν, η) in pair_pairs
        @test measured("pair", (ν, η)) ≈ exact(Δ(bonds[η]), Δ⁺(bonds[ν]))
    end
    for (ν, η) in bond_pairs
        bond_ν = bonds[ν]
        bond_η = bonds[η]
        B_η = cell -> B(bond_η, c_up)(cell) + B(bond_η, c_dn)(cell)
        B_ν = cell -> B(bond_ν, c_up)(cell) + B(bond_ν, c_dn)(cell)
        @test measured("bond", (ν, η)) ≈ exact(B_η, B_ν)
        @test measured("bond_upup", (ν, η)) ≈ exact(B(bond_η, c_up), B(bond_ν, c_up))
        @test measured("bond_dndn", (ν, η)) ≈ exact(B(bond_η, c_dn), B(bond_ν, c_dn))
        @test measured("bond_updn", (ν, η)) ≈ exact(B(bond_η, c_up), B(bond_ν, c_dn))
        @test measured("bond_dnup", (ν, η)) ≈ exact(B(bond_η, c_dn), B(bond_ν, c_up))
    end
    for (ν, η) in hopping_pairs
        bond_ν = bonds[tbp_up.bond_ids[ν]]
        bond_η = bonds[tbp_up.bond_ids[η]]
        t_up_ν = tbp_up.t[tbp_up.hopping_slices[ν]]
        t_up_η = tbp_up.t[tbp_up.hopping_slices[η]]
        t_dn_ν = tbp_dn.t[tbp_dn.hopping_slices[ν]]
        t_dn_η = tbp_dn.t[tbp_dn.hopping_slices[η]]
        J_up_η = J(bond_η, c_up, t_up_η)
        J_dn_η = J(bond_η, c_dn, t_dn_η)
        J_up_ν = J(bond_ν, c_up, t_up_ν)
        J_dn_ν = J(bond_ν, c_dn, t_dn_ν)
        @test measured("current", (ν, η)) ≈ exact(cell -> J_up_η(cell) + J_dn_η(cell), cell -> J_up_ν(cell) + J_dn_ν(cell))
        @test measured("current_upup", (ν, η)) ≈ exact(J_up_η, J_up_ν)
        @test measured("current_dndn", (ν, η)) ≈ exact(J_dn_η, J_dn_ν)
        @test measured("current_updn", (ν, η)) ≈ exact(J_up_η, J_dn_ν)
        @test measured("current_dnup", (ν, η)) ≈ exact(J_dn_η, J_up_ν)
    end
end

@testitem "Equal-time composite correlations" setup=[TwoOrbitalChain, SpinfulExactDiagonalization] begin

    L = 4
    norbital = 2
    model_geometry, tbm_up, tbp_up = two_orbital_chain(L = L, μ = 0.3, rng = Xoshiro(1))
    model_geometry, tbm_dn, tbp_dn = two_orbital_chain(L = L, μ = -0.4, rng = Xoshiro(2))
    β, Δτ = 2.0, 0.1
    Gup = greens_function(single_particle_hamiltonian(tbp_up), β)
    Gdn = greens_function(single_particle_hamiltonian(tbp_dn), β)
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp_up, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp_dn, β = β, Δτ = Δτ)

    # standard density correlations, and composite density correlations built from them
    measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
    kwargs = (measurement_container = measurement_container, model_geometry = model_geometry)
    initialize_correlation_measurements!(; kwargs..., correlation = "density", pairs = [(1,1), (1,2), (2,1), (2,2)], time_displaced = false)
    c1, c2 = 1.0 + 0.5im, -0.7
    d1, d2 = [0.3], [-0.2]
    initialize_composite_correlation_measurement!(;
        kwargs..., name = "from_pairs", correlation = "density",
        id_pairs = [(1,2), (2,1)], coefficients = [c1, c2], displacement_vecs = [d1, d2], time_displaced = false
    )
    r1, r2 = [0.0], [0.5]
    initialize_composite_correlation_measurement!(;
        kwargs..., name = "from_ids", correlation = "density",
        ids = [1, 2], coefficients = [c1, c2], displacement_vecs = [r1, r2], time_displaced = false
    )

    # make the equal-time measurements
    (; equaltime_correlations, equaltime_composite_correlations, a, pfft!) = measurement_container
    sgn = one(ComplexF64)
    Gs = (Gup, Gup, Gup, Gup - I, Gdn, Gdn, Gdn, Gdn - I)
    SmoQyDQMC.make_equaltime_measurements!(equaltime_correlations, sgn, Gs..., model_geometry, tbp_up, tbp_dn, fpi_up, fpi_dn)
    tmp = selectdim(a, ndims(a), 1)
    SmoQyDQMC.make_equaltime_composite_measurements!(equaltime_composite_correlations, sgn, Gs..., model_geometry, tbp_up, tbp_dn, fpi_up, fpi_dn, tmp, pfft!)
    density = equaltime_correlations["density"]
    C(pair) = density.correlations[findfirst(==(pair), density.id_pairs)]

    # S(q) = ∑ᵣ exp(-i⋅q⋅(r + d))⋅C(r), with q = 2π⋅k/L and lattice spacing 1
    function structure_factor(C, d, L)
        S = zeros(ComplexF64, L)
        for k in 0:L-1
            q = 2π * k / L
            for r in 0:L-1
                S[k+1] += exp(-im * q * (r + d[1])) * C[r+1]
            end
        end
        return S
    end

    # with `id_pairs`, the composite correlation is the linear combination of the standard correlations
    from_pairs = equaltime_composite_correlations["from_pairs"]
    @test from_pairs.correlations ≈ c1 * C((1,2)) + c2 * C((2,1))
    @test from_pairs.structure_factors ≈ c1 * structure_factor(C((1,2)), d1, L) + c2 * structure_factor(C((2,1)), d2, L)

    # with `ids`, the composite operator is Φ = c₁⋅n₁ + c₂⋅n₂, and the composite correlation is
    # (1/N)⋅∑ᵢ ⟨Φ⁺(i+r)⋅Φ(i)⟩ = ∑_{η,ν} conj(c_η)⋅c_ν⋅C^{η,ν}(r), where C^{η,ν} has ID pair (ν, η)
    coefficients = [c1, c2]
    displacements = [r1, r2]
    function composite_from_ids(C, coefficients, displacements, L)
        correlation = zeros(ComplexF64, L)
        structure = zeros(ComplexF64, L)
        for η in 1:2
            for ν in 1:2
                weight = conj(coefficients[η]) * coefficients[ν]
                correlation += weight * C((ν, η))
                structure += weight * structure_factor(C((ν, η)), displacements[η] - displacements[ν], L)
            end
        end
        return correlation, structure
    end
    expected_correlation, expected_structure = composite_from_ids(C, coefficients, displacements, L)
    from_ids = equaltime_composite_correlations["from_ids"]
    @test from_ids.correlations ≈ expected_correlation
    @test from_ids.structure_factors ≈ expected_structure
end

@testitem "Equal-time composite correlation agrees with exact diagonalization" setup=[TwoOrbitalChain, SpinfulExactDiagonalization] begin

    L = 2
    norbital = 2
    model_geometry, tbm_up, tbp_up = two_orbital_chain(L = L, μ = 0.3, rng = Xoshiro(1))
    model_geometry, tbm_dn, tbp_dn = two_orbital_chain(L = L, μ = -0.4, rng = Xoshiro(2))
    β, Δτ = 2.0, 0.1
    h_up = single_particle_hamiltonian(tbp_up)
    h_dn = single_particle_hamiltonian(tbp_dn)
    Gup = greens_function(h_up, β)
    Gdn = greens_function(h_dn, β)
    c_up, c_dn, expectation = spinful_exact_diagonalization(h_up, h_dn, β)
    site(cell, orbital) = site_index(cell, orbital, norbital, L)
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp_up, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp_dn, β = β, Δτ = Δτ)

    # composite spin operator Φ = c₁⋅S^z₁ + c₂⋅S^z₂, with complex coefficients
    c1, c2 = 1.0 + 0.5im, -0.7 + 0.2im
    measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
    initialize_composite_correlation_measurement!(
        measurement_container = measurement_container, model_geometry = model_geometry,
        name = "phi", correlation = "spin_z", ids = [1, 2], coefficients = [c1, c2], time_displaced = false
    )
    (; equaltime_composite_correlations, a, pfft!) = measurement_container
    tmp = selectdim(a, ndims(a), 1)
    SmoQyDQMC.make_equaltime_composite_measurements!(
        equaltime_composite_correlations, one(ComplexF64),
        Gup, Gup, Gup, Gup - I, Gdn, Gdn, Gdn, Gdn - I,
        model_geometry, tbp_up, tbp_dn, fpi_up, fpi_dn, tmp, pfft!
    )

    # (1/N)⋅∑ᵢ ⟨Φ⁺(i+r)⋅Φ(i)⟩ calculated by exact diagonalization
    Sz(orbital, cell) = (c_up[site(cell, orbital)]' * c_up[site(cell, orbital)] - c_dn[site(cell, orbital)]' * c_dn[site(cell, orbital)]) / 2
    Φ(cell) = c1 * Sz(1, cell) + c2 * Sz(2, cell)
    expected = exact_correlation(expectation, cell -> Φ(cell)', Φ, L)
    @test equaltime_composite_correlations["phi"].correlations ≈ expected
end

@testitem "Time-displaced correlations agree with exact diagonalization" setup=[TwoOrbitalChain, SpinfulExactDiagonalization] begin

    # spin-up and spin-down electrons on a chain with two unit cells and two orbitals per unit cell,
    # with complex hoppings that differ between the two spin species, due to disorder
    L = 2
    norbital = 2
    model_geometry, tbm_up, tbp_up = two_orbital_chain(L = L, μ = 0.3, rng = Xoshiro(1))
    model_geometry, tbm_dn, tbp_dn = two_orbital_chain(L = L, μ = -0.4, rng = Xoshiro(2))
    @test tbp_up.t != tbp_dn.t
    β, Δτ = 2.0, 0.1
    Lτ = 20
    h_up = single_particle_hamiltonian(tbp_up)
    h_dn = single_particle_hamiltonian(tbp_dn)
    c_up, c_dn, expectation, H = spinful_exact_diagonalization(h_up, h_dn, β)
    site(cell, orbital) = site_index(cell, orbital, norbital, L)

    # exact Green's functions of non-interacting electrons:
    # G(τ,0) = exp(-τ⋅h)⋅G, G(0,τ) = -(I - G)⋅exp(τ⋅h) and G(τ,τ) = G, where G = G(0,0)
    function time_displaced_greens(h, β, τ)
        G = greens_function(h, β)
        G_τ0 = exp(-τ * Hermitian(h)) * G
        G_0τ = -(I - G) * exp(τ * Hermitian(h))
        return G, G, G_τ0, G_0τ
    end

    # orbital operators in a unit cell
    n_up(orbital) = cell -> c_up[site(cell, orbital)]' * c_up[site(cell, orbital)]
    n_dn(orbital) = cell -> c_dn[site(cell, orbital)]' * c_dn[site(cell, orbital)]
    n(orbital) = cell -> n_up(orbital)(cell) + n_dn(orbital)(cell)
    Sz(orbital) = cell -> (n_up(orbital)(cell) - n_dn(orbital)(cell)) / 2
    Sx(orbital) = cell -> (c_up[site(cell, orbital)]' * c_dn[site(cell, orbital)] + c_dn[site(cell, orbital)]' * c_up[site(cell, orbital)]) / 2

    # bond operators, as defined in the equal-time correlation test
    bond_sites(bond, cell) = (site(cell, bond.orbitals[1]), site(cell + bond.displacement[1], bond.orbitals[2]))
    function Δ⁺(bond)
        return cell -> begin
            (s₁, s₂) = bond_sites(bond, cell)
            c_up[s₂]' * c_dn[s₁]'
        end
    end
    Δ(bond) = cell -> Δ⁺(bond)(cell)'
    function B(bond, c)
        return cell -> begin
            (s₁, s₂) = bond_sites(bond, cell)
            c[s₂]' * c[s₁] + c[s₁]' * c[s₂]
        end
    end
    function J(bond, c, t)
        return cell -> begin
            (s₁, s₂) = bond_sites(bond, cell)
            hop = t[mod1(cell, L)] * c[s₂]' * c[s₁]
            -im * (hop - hop')
        end
    end

    # initialize the time-displaced correlation measurements
    measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
    kwargs = (measurement_container = measurement_container, model_geometry = model_geometry)
    orbital_pairs = [(1,1), (1,2), (2,1), (2,2)]
    hopping_bond_ids = tbm_up.t_bond_ids
    bond_pairs = [(hopping_bond_ids[1], hopping_bond_ids[2]), (hopping_bond_ids[2], hopping_bond_ids[1]), (hopping_bond_ids[2], hopping_bond_ids[2])]
    pair_pairs = [(1,1), (1,2), (2, hopping_bond_ids[1]), (hopping_bond_ids[1], hopping_bond_ids[2])]
    hopping_pairs = [(1,2), (2,1), (2,2)]
    orbital_correlations = (
        "greens", "greens_up", "greens_dn", "greens_tautau", "greens_tautau_up", "greens_tautau_dn",
        "density", "density_upup", "density_dndn", "density_updn", "density_dnup",
        "spin_x", "spin_z"
    )
    bond_correlations = ("bond", "bond_upup", "bond_dndn", "bond_updn", "bond_dnup")
    current_correlations = ("current", "current_upup", "current_dndn", "current_updn", "current_dnup")
    for (correlations, pairs) in ((orbital_correlations, orbital_pairs), (("pair",), pair_pairs), (bond_correlations, bond_pairs), (current_correlations, hopping_pairs))
        for correlation in correlations
            initialize_correlation_measurements!(; kwargs..., correlation = correlation, pairs = pairs, time_displaced = true)
        end
    end
    # composite current correlations built from single ID pairs, which should equal the standard ones
    for correlation in current_correlations
        initialize_composite_correlation_measurement!(;
            kwargs..., name = "composite_" * correlation, correlation = correlation,
            id_pairs = [(1,2)], coefficients = [1.0], time_displaced = true
        )
    end
    (; time_displaced_correlations, time_displaced_composite_correlations, a, pfft!) = measurement_container
    tmp = selectdim(a, ndims(a), 1)

    # The hopping on imaginary time slice l is scaled by a factor of 1.3 in the path integral,
    # so that the current operator at τ = l⋅Δτ uses the hopping on time slice l, while the
    # current operator at τ = 0 uses the unscaled hopping on time slice Lτ. The Green's functions
    # remain those of the unscaled Hamiltonian, so only the current operators are affected.
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp_up, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp_dn, β = β, Δτ = Δτ)
    l_scaled = 3
    fpi_up.t[:, l_scaled] .*= 1.3
    fpi_dn.t[:, l_scaled] .*= 1.3

    # make time-displaced measurements for τ = 0 and τ = l_scaled⋅Δτ
    function measure!(l)
        τ = l * Δτ
        Gs_up = time_displaced_greens(h_up, β, τ)
        Gs_dn = time_displaced_greens(h_dn, β, τ)
        Gup = Gs_up[1]
        Gdn = Gs_dn[1]
        SmoQyDQMC.make_time_displaced_measurements!(
            time_displaced_correlations, l, one(ComplexF64),
            Gup, Gs_up[2], Gs_up[3], Gs_up[4], Gdn, Gs_dn[2], Gs_dn[3], Gs_dn[4],
            model_geometry, tbp_up, tbp_dn, fpi_up, fpi_dn
        )
        SmoQyDQMC.make_time_displaced_composite_measurements!(
            time_displaced_composite_correlations, l, one(ComplexF64),
            Gup, Gs_up[2], Gs_up[3], Gs_up[4], Gdn, Gs_dn[2], Gs_dn[3], Gs_dn[4],
            model_geometry, tbp_up, tbp_dn, fpi_up, fpi_dn, tmp, pfft!
        )
        return nothing
    end
    measure!(0)
    measure!(l_scaled)

    # the measured correlation for an ID pair at τ = l⋅Δτ
    function measured(correlation, pair, l)
        container = time_displaced_correlations[correlation]
        correlation_array = container.correlations[findfirst(==(pair), container.id_pairs)]
        return correlation_array[:, l+1]
    end

    # For an ID pair (ν, η), the correlation is (1/N)⋅∑ᵢ ⟨O_η(i+r,τ)⋅O_ν(i,0)⟩
    bonds = model_geometry.bonds
    function check_correlations(l)
        τ = l * Δτ
        scale = l == l_scaled ? 1.3 : 1.0
        exact(O_η, O_ν) = exact_time_displaced_correlation(expectation, H, τ, O_η, O_ν, L)
        for (ν, η) in orbital_pairs
            G_up = exact(cell -> c_up[site(cell, η)], cell -> c_up[site(cell, ν)]')
            G_dn = exact(cell -> c_dn[site(cell, η)], cell -> c_dn[site(cell, ν)]')
            @test measured("greens_up", (ν, η), l) ≈ G_up
            @test measured("greens_dn", (ν, η), l) ≈ G_dn
            @test measured("greens", (ν, η), l) ≈ (G_up + G_dn) / 2
            # G(τ,τ) is the equal-time Green's function
            Gττ_up = exact_correlation(expectation, cell -> c_up[site(cell, η)], cell -> c_up[site(cell, ν)]', L)
            Gττ_dn = exact_correlation(expectation, cell -> c_dn[site(cell, η)], cell -> c_dn[site(cell, ν)]', L)
            @test measured("greens_tautau_up", (ν, η), l) ≈ Gττ_up
            @test measured("greens_tautau_dn", (ν, η), l) ≈ Gττ_dn
            @test measured("greens_tautau", (ν, η), l) ≈ (Gττ_up + Gττ_dn) / 2
            @test measured("density", (ν, η), l) ≈ exact(n(η), n(ν))
            @test measured("density_upup", (ν, η), l) ≈ exact(n_up(η), n_up(ν))
            @test measured("density_dndn", (ν, η), l) ≈ exact(n_dn(η), n_dn(ν))
            @test measured("density_updn", (ν, η), l) ≈ exact(n_up(η), n_dn(ν))
            @test measured("density_dnup", (ν, η), l) ≈ exact(n_dn(η), n_up(ν))
            @test measured("spin_z", (ν, η), l) ≈ exact(Sz(η), Sz(ν))
            @test measured("spin_x", (ν, η), l) ≈ exact(Sx(η), Sx(ν))
        end
        for (ν, η) in pair_pairs
            @test measured("pair", (ν, η), l) ≈ exact(Δ(bonds[η]), Δ⁺(bonds[ν]))
        end
        for (ν, η) in bond_pairs
            bond_ν = bonds[ν]
            bond_η = bonds[η]
            B_η = cell -> B(bond_η, c_up)(cell) + B(bond_η, c_dn)(cell)
            B_ν = cell -> B(bond_ν, c_up)(cell) + B(bond_ν, c_dn)(cell)
            @test measured("bond", (ν, η), l) ≈ exact(B_η, B_ν)
            @test measured("bond_upup", (ν, η), l) ≈ exact(B(bond_η, c_up), B(bond_ν, c_up))
            @test measured("bond_dndn", (ν, η), l) ≈ exact(B(bond_η, c_dn), B(bond_ν, c_dn))
            @test measured("bond_updn", (ν, η), l) ≈ exact(B(bond_η, c_up), B(bond_ν, c_dn))
            @test measured("bond_dnup", (ν, η), l) ≈ exact(B(bond_η, c_dn), B(bond_ν, c_up))
        end
        for (ν, η) in hopping_pairs
            bond_ν = bonds[tbp_up.bond_ids[ν]]
            bond_η = bonds[tbp_up.bond_ids[η]]
            # the current operator at τ uses the (possibly scaled) hopping on time slice l
            J_up_η = J(bond_η, c_up, scale * tbp_up.t[tbp_up.hopping_slices[η]])
            J_dn_η = J(bond_η, c_dn, scale * tbp_dn.t[tbp_dn.hopping_slices[η]])
            # the current operator at τ = 0 uses the unscaled hopping on time slice Lτ
            J_up_ν = J(bond_ν, c_up, tbp_up.t[tbp_up.hopping_slices[ν]])
            J_dn_ν = J(bond_ν, c_dn, tbp_dn.t[tbp_dn.hopping_slices[ν]])
            @test measured("current", (ν, η), l) ≈ exact(cell -> J_up_η(cell) + J_dn_η(cell), cell -> J_up_ν(cell) + J_dn_ν(cell))
            @test measured("current_upup", (ν, η), l) ≈ exact(J_up_η, J_up_ν)
            @test measured("current_dndn", (ν, η), l) ≈ exact(J_dn_η, J_dn_ν)
            @test measured("current_updn", (ν, η), l) ≈ exact(J_up_η, J_dn_ν)
            @test measured("current_dnup", (ν, η), l) ≈ exact(J_dn_η, J_up_ν)
        end
        # the composite current correlations built from the single ID pair (1,2) equal the standard ones
        for correlation in current_correlations
            composite = time_displaced_composite_correlations["composite_" * correlation]
            @test composite.correlations[:, l+1] ≈ measured(correlation, (1,2), l)
        end
        return nothing
    end
    check_correlations(0)
    check_correlations(l_scaled)
end
