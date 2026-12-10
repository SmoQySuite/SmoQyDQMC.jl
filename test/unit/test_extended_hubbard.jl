@testitem "ExtendedHubbardModel input validation" tags=[:errors] setup=[HSTSetup] begin

    model_geometry, bond_x, bond_y = square_lattice()

    # V_mean and V_std must have one entry per bond in V_bond
    @test_throws ArgumentError ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x], V_mean = [1.0, 2.0]
    )
    @test_throws ArgumentError ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x], V_mean = [1.0], V_std = [0.1, 0.1]
    )

    # each bond may only appear once
    @test_throws ArgumentError ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x, bond_x], V_mean = [1.0, 1.0]
    )

    # a bond connecting an orbital to itself is not an extended Hubbard interaction
    on_site_bond = lu.Bond(orbitals = (1,1), displacement = [0,0])
    @test_throws ArgumentError ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [on_site_bond], V_mean = [1.0]
    )
end

@testitem "ExtendedHubbardModel records the bond IDs" tags=[:unit] setup=[HSTSetup] begin

    model_geometry, bond_x, bond_y = square_lattice()

    # a valid model
    ext_hub_model = ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x, bond_y], V_mean = [1.0, 0.5]
    )
    @test ext_hub_model.V_bond_ids == [get_bond_id(model_geometry, bond_x), get_bond_id(model_geometry, bond_y)]
end

@testitem "measure_ext_hub_energy matches exact diagonalization" tags=[:unit] begin

    import SmoQyDQMC.LatticeUtilities as lu
    using LinearAlgebra
    using Random

    # Exact diagonalization of spinless fermions on two sites with single-particle Hamiltonian h.
    # Returns the Green's function G[i,j] = ⟨cᵢ cⱼ†⟩ and the density-density correlation ⟨n₁ n₂⟩.
    function spinless_two_site_ed(h, β)
        # Fock basis |n₁ n₂⟩ ordered as 00, 01, 10, 11
        index(n1, n2) = 1 + 2*n1 + n2
        c1 = zeros(4, 4)
        c2 = zeros(4, 4)
        for n1 in 0:1, n2 in 0:1
            n1 == 1 && (c1[index(0, n2), index(1, n2)] = 1.0)
            n2 == 1 && (c2[index(n1, 0), index(n1, 1)] = (-1.0)^n1) # Jordan-Wigner sign
        end
        c = (c1, c2)
        H = sum(h[i,j] * c[i]' * c[j] for i in 1:2, j in 1:2)
        ρ = exp(-β * H)
        ρ /= tr(ρ)
        n1n2 = tr(ρ * c1' * c1 * c2' * c2)
        G = inv(I + exp(-β * h))
        return G, n1n2
    end

    # periodic two-site chain, so each unit cell has one bond and both bonds connect sites 1 and 2
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
    lattice = lu.Lattice(L = [2], periodic = [true])
    model_geometry = ModelGeometry(unit_cell, lattice)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])

    # different single-particle Hamiltonians for each spin species
    β, V = 1.7, 0.7
    Gup, n1n2_up = spinless_two_site_ed([0.3 -1.0; -1.0 -0.2], β)
    Gdn, n1n2_dn = spinless_two_site_ed([-0.1 -0.8; -0.8 0.4], β)
    n1_up, n2_up = 1 - Gup[1,1], 1 - Gup[2,2]
    n1_dn, n2_dn = 1 - Gdn[1,1], 1 - Gdn[2,2]

    # ⟨n₁ n₂⟩ with nᵢ = nᵢ↑ + nᵢ↓, where the spin species are independent
    n1n2 = n1n2_up + n1n2_dn + n1_up * n2_dn + n1_dn * n2_up
    n1 = n1_up + n1_dn
    n2 = n2_up + n2_dn

    # particle-hole asymmetric form V⋅n₁⋅n₂
    ext_hub_model = ExtendedHubbardModel(model_geometry = model_geometry, ph_sym_form = false, V_bond = [bond], V_mean = [V])
    ext_hub = ExtendedHubbardParameters(extended_hubbard_model = ext_hub_model, model_geometry = model_geometry, rng = Xoshiro(1))
    @test measure_ext_hub_energy(ext_hub, Gup, Gdn, 1) ≈ V * n1n2

    # particle-hole symmetric form V⋅(n₁-1)⋅(n₂-1)
    ext_hub_model = ExtendedHubbardModel(model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond], V_mean = [V])
    ext_hub = ExtendedHubbardParameters(extended_hubbard_model = ext_hub_model, model_geometry = model_geometry, rng = Xoshiro(1))
    @test measure_ext_hub_energy(ext_hub, Gup, Gdn, 1) ≈ V * (n1n2 - n1 - n2 + 1)
end

@testitem "ExtHubSpinHirschHST local updates keep the determinant signs correct" tags=[:unit] begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    # With n_stab = 1 the Green's function is recalculated from scratch at every time slice,
    # and the change in the sign of each determinant is recorded as δθ. If the spin-up and
    # spin-down log determinants and signs were mixed up during the local updates, then
    # δθ = π whenever the two signs differ.
    β, Δτ, n_stab = 4.0, 0.1, 1
    rng = Xoshiro(2)
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
    lattice = lu.Lattice(L = [4, 4], periodic = [true, true])
    model_geometry = ModelGeometry(unit_cell, lattice)
    bond_x = lu.Bond(orbitals = (1,1), displacement = [1,0])
    bond_y = lu.Bond(orbitals = (1,1), displacement = [0,1])
    tbm = TightBindingModel(
        model_geometry = model_geometry, μ = 0.3, ϵ_mean = [0.0],
        t_bonds = [bond_x, bond_y], t_mean = [1.0, 1.0]
    )
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = rng)
    ext_hub_model = ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x, bond_y], V_mean = [2.0, 2.0]
    )
    ext_hub = ExtendedHubbardParameters(extended_hubbard_model = ext_hub_model, model_geometry = model_geometry, rng = rng)
    hst = ExtHubSpinHirschHST(extended_hubbard_parameters = ext_hub, β = β, Δτ = Δτ, rng = rng)
    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
    initialize!(fpi_up, fpi_dn, ext_hub)
    initialize!(fpi_up, fpi_dn, hst)
    Bup = initialize_propagators(fpi_up, symmetric = false, checkerboard = false)
    Bdn = initialize_propagators(fpi_dn, symmetric = false, checkerboard = false)
    fgc_up = dqmcf.FermionGreensCalculator(Bup, β, Δτ, n_stab)
    fgc_dn = dqmcf.FermionGreensCalculator(Bdn, β, Δτ, n_stab)
    Gup = zeros(size(Bup[1]))
    Gdn = zeros(size(Bdn[1]))
    logdetGup, sgndetGup = dqmcf.calculate_equaltime_greens!(Gup, fgc_up)
    logdetGdn, sgndetGdn = dqmcf.calculate_equaltime_greens!(Gdn, fgc_dn)

    # perform sweeps and record the largest δθ
    function max_δθ(sweeps, Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn)
        largest = 0.0
        for sweep in 1:sweeps
            (_, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
                fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
                fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
                Bup = Bup, Bdn = Bdn, δG = 0.0, δθ = 0.0, rng = rng,
                update_stabilization_frequency = false
            )
            largest = max(largest, abs(δθ))
        end
        return largest
    end
    @test max_δθ(20, Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn) < 1e-8
end

@testitem "ExtHubDensityGaussHermiteHST updates keep the state consistent (one spin species)" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    ext_hub_model = ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x, bond_y], V_mean = [-0.5, -0.5]
    )
    ext_hub = ExtendedHubbardParameters(extended_hubbard_model = ext_hub_model, model_geometry = model_geometry, rng = rng)
    hst = ExtHubDensityGaussHermiteHST(extended_hubbard_parameters = ext_hub, β = β, Δτ = Δτ, rng = rng)
    sim = single_spin_dqmc(model_geometry, bond_x, bond_y, ext_hub, hst, rng; symmetric = true)
    logdetG = one_spin_update_rounds!(sim, hst, rng)
    check_state_one_spin(sim, logdetG, model_geometry, bond_x, bond_y, ext_hub, hst)
end

@testitem "ExtHubDensityGaussHermiteHST updates keep the state consistent (two spin species)" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    ext_hub_model = ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x, bond_y], V_mean = [-0.5, -0.5]
    )
    ext_hub = ExtendedHubbardParameters(extended_hubbard_model = ext_hub_model, model_geometry = model_geometry, rng = rng)
    hst = ExtHubDensityGaussHermiteHST(extended_hubbard_parameters = ext_hub, β = β, Δτ = Δτ, rng = rng)
    sim = two_spin_dqmc(model_geometry, bond_x, bond_y, ext_hub, hst, rng; symmetric = true)
    logdetGup, logdetGdn = two_spin_update_rounds!(sim, hst, rng)
    check_state_two_spin(sim, logdetGup, logdetGdn, model_geometry, bond_x, bond_y, ext_hub, hst)
end

@testitem "ExtHubSpinHirschHST local updates keep the state consistent" tags=[:unit] setup=[HSTSetup, HubbardConsistency] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    ext_hub_model = ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x, bond_y], V_mean = [0.5, 0.5]
    )
    ext_hub = ExtendedHubbardParameters(extended_hubbard_model = ext_hub_model, model_geometry = model_geometry, rng = rng)
    hst = ExtHubSpinHirschHST(extended_hubbard_parameters = ext_hub, β = β, Δτ = Δτ, rng = rng)
    sim = two_spin_dqmc(model_geometry, bond_x, bond_y, ext_hub, hst, rng; symmetric = true)

    # ExtHubSpinHirschHST does not implement reflection or swap updates, so only local updates are performed
    function local_update_rounds!(sim, rounds)
        (; Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, fpi_up, fpi_dn, fgc_up, fgc_dn, Bup, Bdn) = sim
        for round in 1:rounds
            (_, logdetGup, sgndetGup, logdetGdn, sgndetGdn, _, _) = local_updates!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
                fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
                fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
                Bup = Bup, Bdn = Bdn, δG = 0.0, δθ = 0.0, rng = rng,
                update_stabilization_frequency = false
            )
        end
        return logdetGup, logdetGdn
    end
    logdetGup, logdetGdn = local_update_rounds!(sim, 5)
    check_state_two_spin(sim, logdetGup, logdetGdn, model_geometry, bond_x, bond_y, ext_hub, hst)
end
