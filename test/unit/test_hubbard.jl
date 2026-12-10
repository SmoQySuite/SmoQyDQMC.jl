@testitem "HubbardModel input validation" tags=[:errors] setup=[HSTSetup] begin

    # U_mean and U_std must have one entry per orbital in U_orbital
    @test_throws ArgumentError HubbardModel(ph_sym_form = true, U_orbital = [1], U_mean = [4.0, 2.0])
    @test_throws ArgumentError HubbardModel(ph_sym_form = true, U_orbital = [1], U_mean = [4.0], U_std = [0.1, 0.1])

    # each orbital may only appear once, and orbital IDs start at 1
    @test_throws ArgumentError HubbardModel(ph_sym_form = true, U_orbital = [1, 1], U_mean = [4.0, 2.0])
    @test_throws ArgumentError HubbardModel(ph_sym_form = true, U_orbital = [0], U_mean = [4.0])

    # the orbital must exist in the unit cell, which only has one orbital here
    model_geometry, _, _ = square_lattice()
    hubbard_model = HubbardModel(ph_sym_form = true, U_orbital = [2], U_mean = [4.0])
    @test_throws ArgumentError HubbardParameters(hubbard_model = hubbard_model, model_geometry = model_geometry, rng = Xoshiro(1))
end

@testitem "HubbardParameters puts the interaction on every site" tags=[:unit] setup=[HSTSetup] begin

    model_geometry, _, _ = square_lattice()

    # a valid model puts the Hubbard interaction on every site of the 4×4 lattice
    hubbard_model = HubbardModel(ph_sym_form = true, U_orbital = [1], U_mean = [4.0])
    hubbard = HubbardParameters(hubbard_model = hubbard_model, model_geometry = model_geometry, rng = Xoshiro(1))
    @test hubbard.sites == 1:16
    @test all(==(4.0), hubbard.U)
end

@testsnippet HubbardConsistency begin

    # The updates change the HS fields and, to match, the on-site energies V, the bosonic action Sb,
    # the propagators B and the Green's function G. The functions below check that all of these
    # agree with a fermion path integral built from scratch from the current HS fields.
    # Symmetric propagators are used so the partially wrapped sweeps are exercised too.

    # check the state when only a single spin species is simulated
    function check_state_one_spin(sim, logdetG, model_geometry, bond_x, bond_y, hubbard, hst)
        tbp = tight_binding_parameters(model_geometry, bond_x, bond_y, Xoshiro(1))
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        initialize!(fpi, hubbard)
        initialize!(fpi, hst)
        check_path_integral(sim.fpi, sim.B, fpi)
        G_exact, logdetG_exact = greens_from_scratch(fpi; symmetric = true, checkerboard = false)
        @test maximum(abs, sim.G - G_exact) < 1e-8
        @test logdetG ≈ logdetG_exact
    end

    # check the state when both spin species are simulated
    function check_state_two_spin(sim, logdetGup, logdetGdn, model_geometry, bond_x, bond_y, hubbard, hst)
        tbp = tight_binding_parameters(model_geometry, bond_x, bond_y, Xoshiro(1))
        fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        initialize!(fpi_up, fpi_dn, hubbard)
        initialize!(fpi_up, fpi_dn, hst)
        check_path_integral(sim.fpi_up, sim.Bup, fpi_up)
        check_path_integral(sim.fpi_dn, sim.Bdn, fpi_dn)
        Gup_exact, logdetGup_exact = greens_from_scratch(fpi_up; symmetric = true, checkerboard = false)
        Gdn_exact, logdetGdn_exact = greens_from_scratch(fpi_dn; symmetric = true, checkerboard = false)
        @test maximum(abs, sim.Gup - Gup_exact) < 1e-8
        @test maximum(abs, sim.Gdn - Gdn_exact) < 1e-8
        @test logdetGup ≈ logdetGup_exact
        @test logdetGdn ≈ logdetGdn_exact
    end

    # compare an updated fermion path integral and its propagators to a fresh fermion path integral
    function check_path_integral(fpi, B, fpi_fresh)
        @test fpi.V ≈ fpi_fresh.V
        @test fpi.Sb ≈ fpi_fresh.Sb atol = 1e-10
        @test all(l -> B[l].expmΔτV ≈ exp.(-Δτ * fpi_fresh.V[:,l]), eachindex(B))
    end
end

@testsnippet UpdateRounds begin

    # Perform several rounds of reflection, swap and local updates with a single spin species simulated,
    # returning the final log determinant.
    function one_spin_update_rounds!(sim, hst, rng; rounds = 5)
        (; G, logdetG, sgndetG, fpi, fgc, fgc_alt, B) = sim
        kwargs = (
            fermion_path_integral = fpi, fermion_greens_calculator = fgc,
            fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng
        )
        for round in 1:rounds
            (_, logdetG, sgndetG) = reflection_update!(G, logdetG, sgndetG, hst; kwargs...)
            (_, logdetG, sgndetG) = swap_update!(G, logdetG, sgndetG, hst; kwargs...)
            (_, logdetG, sgndetG, _, _) = local_updates!(
                G, logdetG, sgndetG, hst;
                fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
                δG = 0.0, δθ = 0.0, rng = rng, update_stabilization_frequency = false
            )
        end
        return logdetG
    end

    # Perform several rounds of reflection, swap and local updates with both spin species simulated,
    # returning the final log determinants.
    function two_spin_update_rounds!(sim, hst, rng; rounds = 5)
        (; Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn,
           fpi_up, fpi_dn, fgc_up, fgc_dn, fgc_up_alt, fgc_dn_alt, Bup, Bdn) = sim
        kwargs = (
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
            fermion_greens_calculator_up_alt = fgc_up_alt, fermion_greens_calculator_dn_alt = fgc_dn_alt,
            Bup = Bup, Bdn = Bdn, rng = rng
        )
        for round in 1:rounds
            (_, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = reflection_update!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst; kwargs...
            )
            (_, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = swap_update!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst; kwargs...
            )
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
end

@testitem "HubbardDensityHirschHST updates keep the state consistent (one spin species)" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    hst = HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    sim = single_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng; symmetric = true)
    logdetG = one_spin_update_rounds!(sim, hst, rng)
    check_state_one_spin(sim, logdetG, model_geometry, bond_x, bond_y, hubbard, hst)
end

@testitem "HubbardDensityGaussHermiteHST updates keep the state consistent (one spin species)" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    hst = HubbardDensityGaussHermiteHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    sim = single_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng; symmetric = true)
    logdetG = one_spin_update_rounds!(sim, hst, rng)
    check_state_one_spin(sim, logdetG, model_geometry, bond_x, bond_y, hubbard, hst)
end

@testitem "HubbardDensityHirschHST updates keep the state consistent (two spin species)" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    hst = HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    sim = two_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng; symmetric = true)
    logdetGup, logdetGdn = two_spin_update_rounds!(sim, hst, rng)
    check_state_two_spin(sim, logdetGup, logdetGdn, model_geometry, bond_x, bond_y, hubbard, hst)
end

@testitem "HubbardDensityGaussHermiteHST updates keep the state consistent (two spin species)" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    hst = HubbardDensityGaussHermiteHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    sim = two_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng; symmetric = true)
    logdetGup, logdetGdn = two_spin_update_rounds!(sim, hst, rng)
    check_state_two_spin(sim, logdetGup, logdetGdn, model_geometry, bond_x, bond_y, hubbard, hst)
end

@testitem "HubbardSpinHirschHST updates keep the state consistent" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, 4.0, rng)
    hst = HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    sim = two_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng; symmetric = true)
    logdetGup, logdetGdn = two_spin_update_rounds!(sim, hst, rng)
    check_state_two_spin(sim, logdetGup, logdetGdn, model_geometry, bond_x, bond_y, hubbard, hst)
end

@testitem "HubbardSpinGaussHermiteHST updates keep the state consistent" tags=[:unit] setup=[HSTSetup, HubbardConsistency, UpdateRounds] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, 4.0, rng)
    hst = HubbardSpinGaussHermiteHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    sim = two_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng; symmetric = true)
    logdetGup, logdetGdn = two_spin_update_rounds!(sim, hst, rng)
    check_state_two_spin(sim, logdetGup, logdetGdn, model_geometry, bond_x, bond_y, hubbard, hst)
end
