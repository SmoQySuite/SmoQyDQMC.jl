@testsnippet HSTSetup begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    # simulation parameters shared by all tests
    const β = 2.0
    const Δτ = 0.1
    const n_stab = 5

    # 4×4 square lattice with nearest-neighbor bonds in the x and y directions
    function square_lattice()
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
        lattice = lu.Lattice(L = [4, 4], periodic = [true, true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond_x = lu.Bond(orbitals = (1,1), displacement = [1,0])
        bond_y = lu.Bond(orbitals = (1,1), displacement = [0,1])
        return model_geometry, bond_x, bond_y
    end

    # nearest-neighbor hopping t = 1 at half filling
    function tight_binding_parameters(model_geometry, bond_x, bond_y, rng)
        tbm = TightBindingModel(
            model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0],
            t_bonds = [bond_x, bond_y], t_mean = [1.0, 1.0]
        )
        return TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = rng)
    end

    function hubbard_parameters(model_geometry, U, rng)
        hubbard_model = HubbardModel(ph_sym_form = true, U_orbital = [1], U_mean = [U])
        return HubbardParameters(hubbard_model = hubbard_model, model_geometry = model_geometry, rng = rng)
    end

    # Everything needed to call the update functions when only a single spin species is simulated.
    # `interaction` is e.g. a HubbardParameters, and `hst` is a single HST or a tuple of HSTs.
    function single_spin_dqmc(model_geometry, bond_x, bond_y, interaction, hst, rng; symmetric = false, checkerboard = false)
        tbp = tight_binding_parameters(model_geometry, bond_x, bond_y, rng)
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        initialize!(fpi, interaction)
        initialize!(fpi, hst)
        B = initialize_propagators(fpi, symmetric = symmetric, checkerboard = checkerboard)
        fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, n_stab)
        fgc_alt = dqmcf.FermionGreensCalculator(fgc)
        G = zeros(eltype(B[1]), size(B[1]))
        logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc)
        return (; G, logdetG, sgndetG, fpi, fgc, fgc_alt, B)
    end

    # Everything needed to call the update functions when both spin species are simulated.
    function two_spin_dqmc(model_geometry, bond_x, bond_y, interaction, hst, rng; symmetric = false, checkerboard = false)
        tbp = tight_binding_parameters(model_geometry, bond_x, bond_y, rng)
        fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        initialize!(fpi_up, fpi_dn, interaction)
        initialize!(fpi_up, fpi_dn, hst)
        Bup = initialize_propagators(fpi_up, symmetric = symmetric, checkerboard = checkerboard)
        Bdn = initialize_propagators(fpi_dn, symmetric = symmetric, checkerboard = checkerboard)
        fgc_up = dqmcf.FermionGreensCalculator(Bup, β, Δτ, n_stab)
        fgc_dn = dqmcf.FermionGreensCalculator(Bdn, β, Δτ, n_stab)
        fgc_up_alt = dqmcf.FermionGreensCalculator(fgc_up)
        fgc_dn_alt = dqmcf.FermionGreensCalculator(fgc_dn)
        Gup = zeros(eltype(Bup[1]), size(Bup[1]))
        Gdn = zeros(eltype(Bdn[1]), size(Bdn[1]))
        logdetGup, sgndetGup = dqmcf.calculate_equaltime_greens!(Gup, fgc_up)
        logdetGdn, sgndetGdn = dqmcf.calculate_equaltime_greens!(Gdn, fgc_dn)
        return (; Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn,
                  fpi_up, fpi_dn, fgc_up, fgc_dn, fgc_up_alt, fgc_dn_alt, Bup, Bdn)
    end

    # Equal-time Green's function calculated from scratch, using new propagators built from
    # the current state of the fermion path integral.
    function greens_from_scratch(fpi; symmetric, checkerboard)
        B = initialize_propagators(fpi, symmetric = symmetric, checkerboard = checkerboard)
        fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, n_stab)
        G = zeros(eltype(B[1]), size(B[1]))
        logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc)
        return G, logdetG
    end
end

@testitem "local_updates! with one spin-symmetric HST" tags=[:unit] setup=[HSTSetup] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    hst = HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    (; G, logdetG, sgndetG, fpi, fgc, B) = single_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng)

    # The errors passed in are larger than any error the sweep will produce,
    # so they must be returned unchanged.
    (acceptance_rate, logdetG, sgndetG, δG, δθ) = local_updates!(
        G, logdetG, sgndetG, hst;
        fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
        δG = 0.5, δθ = 0.25, δG_max = 1.0, rng = rng
    )
    @test δG == 0.5
    @test δθ == 0.25
    @test acceptance_rate isa Float64
    @test 0 <= acceptance_rate <= 1

    # Starting from zero, the sweep records a small but non-zero error.
    (acceptance_rate, logdetG, sgndetG, δG, δθ) = local_updates!(
        G, logdetG, sgndetG, hst;
        fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
        δG = 0.0, δθ = 0.0, δG_max = 1.0, rng = rng
    )
    @test 0 < δG < 1e-6
end

@testitem "local_updates! with a tuple of spin-symmetric HSTs" tags=[:unit] setup=[HSTSetup] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    hst = (
        HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng),
        HubbardDensityGaussHermiteHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng),
    )
    (; G, logdetG, sgndetG, fpi, fgc, B) = single_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng)

    # The errors passed in must be returned unchanged, as in the single HST case.
    (acceptance_rates, logdetG, sgndetG, δG, δθ) = local_updates!(
        G, logdetG, sgndetG, hst;
        fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
        δG = 0.5, δθ = 0.25, δG_max = 1.0, rng = rng
    )
    @test δG == 0.5
    @test δθ == 0.25

    # One acceptance rate is returned for each HST, as a tuple.
    @test acceptance_rates isa NTuple{2, Float64}
    @test all(a -> 0 <= a <= 1, acceptance_rates)
end

@testitem "local_updates! rejects spin-asymmetric HSTs when one spin species is simulated" tags=[:errors] setup=[HSTSetup] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    density_hst = HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    (; G, logdetG, sgndetG, fpi, fgc, B) = single_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, density_hst, rng)

    # With only one spin species simulated, spin-asymmetric HSTs are not allowed.
    repulsive_hubbard = hubbard_parameters(model_geometry, 4.0, rng)
    spin_hst = HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = repulsive_hubbard, rng = rng)
    @test_throws AssertionError local_updates!(
        G, logdetG, sgndetG, (density_hst, spin_hst);
        fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
        δG = 0.0, δθ = 0.0, rng = rng
    )
end

@testitem "local_updates! with one spin-asymmetric HST" tags=[:unit] setup=[HSTSetup] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, 4.0, rng)
    hst = HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    (; Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn,
       fpi_up, fpi_dn, fgc_up, fgc_dn, Bup, Bdn) = two_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng)

    # The errors passed in are larger than any error the sweep will produce,
    # so they must be returned unchanged.
    (acceptance_rate, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
        Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
        fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
        fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
        Bup = Bup, Bdn = Bdn, δG = 0.5, δθ = 0.25, δG_max = 1.0, rng = rng
    )
    @test δG == 0.5
    @test δθ == 0.25
    @test acceptance_rate isa Float64
    @test 0 <= acceptance_rate <= 1

    # Starting from zero, the sweep records a small but non-zero error.
    (acceptance_rate, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
        Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
        fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
        fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
        Bup = Bup, Bdn = Bdn, δG = 0.0, δθ = 0.0, δG_max = 1.0, rng = rng
    )
    @test 0 < δG < 1e-6
end

@testitem "local_updates! with a tuple of spin-asymmetric HSTs" tags=[:unit] setup=[HSTSetup] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, 4.0, rng)
    hst = (
        HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng),
        HubbardSpinGaussHermiteHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng),
    )
    (; Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn,
       fpi_up, fpi_dn, fgc_up, fgc_dn, Bup, Bdn) = two_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng)

    # The errors passed in must be returned unchanged, as in the single HST case.
    (acceptance_rates, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
        Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
        fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
        fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
        Bup = Bup, Bdn = Bdn, δG = 0.5, δθ = 0.25, δG_max = 1.0, rng = rng
    )
    @test δG == 0.5
    @test δθ == 0.25

    # One acceptance rate is returned for each HST, as a tuple.
    @test acceptance_rates isa NTuple{2, Float64}
    @test all(a -> 0 <= a <= 1, acceptance_rates)
end

@testitem "local_updates! keeps G correct for every propagator type (one spin species)" tags=[:unit] setup=[HSTSetup] begin

    # The Green's function is recalculated from scratch at the end of every sweep, so a mistake
    # in how G is propagated or wrapped during the sweep shows up as a large error δG corrected
    # by numerical stabilization. Therefore δG must stay tiny (n_stab is held fixed, since otherwise
    # a large error would decrement n_stab and reset δG to zero), and after each sweep G must match
    # one calculated from scratch. Two sweeps are done so that both the forward and the reverse
    # direction through imaginary time are checked.
    function check_two_sweeps(; symmetric, checkerboard)
        rng = Xoshiro(1)
        model_geometry, bond_x, bond_y = square_lattice()
        hubbard = hubbard_parameters(model_geometry, -4.0, rng)
        hst = HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
        (; G, logdetG, sgndetG, fpi, fgc, B) = single_spin_dqmc(
            model_geometry, bond_x, bond_y, hubbard, hst, rng;
            symmetric = symmetric, checkerboard = checkerboard
        )
        for sweep in 1:2
            (acceptance_rate, logdetG, sgndetG, δG, δθ) = local_updates!(
                G, logdetG, sgndetG, hst;
                fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
                δG = 0.0, δθ = 0.0, rng = rng, update_stabilization_frequency = false
            )
            @test acceptance_rate > 0
            @test δG < 1e-8
            G_exact, logdetG_exact = greens_from_scratch(fpi; symmetric = symmetric, checkerboard = checkerboard)
            @test maximum(abs, G - G_exact) < 1e-8
            @test logdetG ≈ logdetG_exact
        end
    end

    check_two_sweeps(symmetric = false, checkerboard = false)
    check_two_sweeps(symmetric = true,  checkerboard = false)
    check_two_sweeps(symmetric = false, checkerboard = true)
    check_two_sweeps(symmetric = true,  checkerboard = true)
end

@testitem "local_updates! keeps G correct for every propagator type (two spin species)" tags=[:unit] setup=[HSTSetup] begin

    # Same as the one spin species test, using a spin-channel HST.
    function check_two_sweeps(; symmetric, checkerboard)
        rng = Xoshiro(1)
        model_geometry, bond_x, bond_y = square_lattice()
        hubbard = hubbard_parameters(model_geometry, 4.0, rng)
        hst = HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
        (; Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn,
           fpi_up, fpi_dn, fgc_up, fgc_dn, Bup, Bdn) = two_spin_dqmc(
            model_geometry, bond_x, bond_y, hubbard, hst, rng;
            symmetric = symmetric, checkerboard = checkerboard
        )
        for sweep in 1:2
            (acceptance_rate, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
                fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
                fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
                Bup = Bup, Bdn = Bdn, δG = 0.0, δθ = 0.0, rng = rng, update_stabilization_frequency = false
            )
            @test acceptance_rate > 0
            @test δG < 1e-8
            Gup_exact, logdetGup_exact = greens_from_scratch(fpi_up; symmetric = symmetric, checkerboard = checkerboard)
            Gdn_exact, logdetGdn_exact = greens_from_scratch(fpi_dn; symmetric = symmetric, checkerboard = checkerboard)
            @test maximum(abs, Gup - Gup_exact) < 1e-8
            @test maximum(abs, Gdn - Gdn_exact) < 1e-8
            @test logdetGup ≈ logdetGup_exact
            @test logdetGdn ≈ logdetGdn_exact
        end
    end

    check_two_sweeps(symmetric = false, checkerboard = false)
    check_two_sweeps(symmetric = true,  checkerboard = false)
    check_two_sweeps(symmetric = false, checkerboard = true)
    check_two_sweeps(symmetric = true,  checkerboard = true)
end

@testitem "reflection_update! and swap_update! with one spin-symmetric HST" tags=[:unit] setup=[HSTSetup] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, -4.0, rng)
    hst = HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    (; G, logdetG, sgndetG, fpi, fgc, fgc_alt, B) = single_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng)

    (accepted, logdetG, sgndetG) = reflection_update!(
        G, logdetG, sgndetG, hst;
        fermion_path_integral = fpi, fermion_greens_calculator = fgc,
        fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng
    )
    @test accepted isa Bool
    @test isfinite(logdetG)

    (accepted, logdetG, sgndetG) = swap_update!(
        G, logdetG, sgndetG, hst;
        fermion_path_integral = fpi, fermion_greens_calculator = fgc,
        fermion_greens_calculator_alt = fgc_alt, B = B, rng = rng
    )
    @test accepted isa Bool
    @test isfinite(logdetG)
end

@testitem "reflection_update! and swap_update! with one spin-asymmetric HST" tags=[:unit] setup=[HSTSetup] begin

    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    hubbard = hubbard_parameters(model_geometry, 4.0, rng)
    hst = HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
    (; Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn,
       fpi_up, fpi_dn, fgc_up, fgc_dn, fgc_up_alt, fgc_dn_alt, Bup, Bdn) = two_spin_dqmc(model_geometry, bond_x, bond_y, hubbard, hst, rng)

    (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = reflection_update!(
        Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
        fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
        fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
        fermion_greens_calculator_up_alt = fgc_up_alt, fermion_greens_calculator_dn_alt = fgc_dn_alt,
        Bup = Bup, Bdn = Bdn, rng = rng
    )
    @test accepted isa Bool
    @test isfinite(logdetGup) && isfinite(logdetGdn)

    (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = swap_update!(
        Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst;
        fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
        fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
        fermion_greens_calculator_up_alt = fgc_up_alt, fermion_greens_calculator_dn_alt = fgc_dn_alt,
        Bup = Bup, Bdn = Bdn, rng = rng
    )
    @test accepted isa Bool
    @test isfinite(logdetGup) && isfinite(logdetGdn)
end

@testitem "reflection_update! and swap_update! throw when not implemented" tags=[:errors] setup=[HSTSetup] begin

    # ExtHubSpinHirschHST does not implement reflection or swap updates.
    rng = Xoshiro(1)
    model_geometry, bond_x, bond_y = square_lattice()
    ext_hub_model = ExtendedHubbardModel(
        model_geometry = model_geometry, ph_sym_form = true, V_bond = [bond_x], V_mean = [1.0]
    )
    ext_hub = ExtendedHubbardParameters(extended_hubbard_model = ext_hub_model, model_geometry = model_geometry, rng = rng)
    hst = ExtHubSpinHirschHST(extended_hubbard_parameters = ext_hub, β = β, Δτ = Δτ, rng = rng)
    sim = two_spin_dqmc(model_geometry, bond_x, bond_y, ext_hub, hst, rng)

    @test_throws r"reflection_update!.*not implemented for .*ExtHubSpinHirschHST" reflection_update!(
        sim.Gup, sim.logdetGup, sim.sgndetGup, sim.Gdn, sim.logdetGdn, sim.sgndetGdn, hst;
        fermion_path_integral_up = sim.fpi_up, fermion_path_integral_dn = sim.fpi_dn,
        fermion_greens_calculator_up = sim.fgc_up, fermion_greens_calculator_dn = sim.fgc_dn,
        fermion_greens_calculator_up_alt = sim.fgc_up_alt, fermion_greens_calculator_dn_alt = sim.fgc_dn_alt,
        Bup = sim.Bup, Bdn = sim.Bdn, rng = rng
    )

    # swap_update! only calls the HST-specific method when there is more than one field (N > 1)
    @test hst.N > 1
    @test_throws r"swap_update!.*not implemented for .*ExtHubSpinHirschHST" swap_update!(
        sim.Gup, sim.logdetGup, sim.sgndetGup, sim.Gdn, sim.logdetGdn, sim.sgndetGdn, hst;
        fermion_path_integral_up = sim.fpi_up, fermion_path_integral_dn = sim.fpi_dn,
        fermion_greens_calculator_up = sim.fgc_up, fermion_greens_calculator_dn = sim.fgc_dn,
        fermion_greens_calculator_up_alt = sim.fgc_up_alt, fermion_greens_calculator_dn_alt = sim.fgc_dn_alt,
        Bup = sim.Bup, Bdn = sim.Bdn, rng = rng
    )
end
