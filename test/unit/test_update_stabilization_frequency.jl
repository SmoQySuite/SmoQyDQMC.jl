@testsnippet NonInteractingSquareDQMC begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    # Set up the propagators, Green's function calculator and equal-time Green's function
    # for a non-interacting square-lattice tight-binding model.
    function noninteracting_square_dqmc(; L = 4, β = 2.0, Δτ = 0.1, n_stab = 5, μ = 0.3)

        unit_cell = lu.UnitCell(
            lattice_vecs = [[1.0, 0.0], [0.0, 1.0]],
            basis_vecs = [[0.0, 0.0]]
        )
        lattice = lu.Lattice(L = [L, L], periodic = [true, true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond_px = lu.Bond(orbitals = (1,1), displacement = [1,0])
        bond_py = lu.Bond(orbitals = (1,1), displacement = [0,1])
        tbm = TightBindingModel(
            model_geometry = model_geometry, μ = μ, ϵ_mean = [0.0],
            t_bonds = [bond_px, bond_py], t_mean = [1.0, 1.0]
        )
        tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        B = initialize_propagators(fpi, symmetric = false, checkerboard = false)
        fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, n_stab)
        G = zeros(eltype(B[1]), size(B[1]))
        logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc)

        return (; G, logdetG, sgndetG, fgc, B)
    end

    # Green's function calculated from scratch with stabilization period n_stab,
    # used as a reference after n_stab is changed.
    function reference_greens(B, β, Δτ, n_stab)
        fgc = dqmcf.FermionGreensCalculator(B, β, Δτ, n_stab)
        G = zeros(eltype(B[1]), size(B[1]))
        logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc)
        return G, logdetG, sgndetG
    end
end

@testitem "update_stabilization_frequency! (single spin)" tags=[:unit] setup=[NonInteractingSquareDQMC] begin

    β, Δτ, n_stab = 2.0, 0.1, 5
    Lτ = round(Int, β/Δτ)

    # large error decrements n_stab and recomputes the Green's function
    (; G, logdetG, sgndetG, fgc, B) = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab)
    (updated, logdetG′, sgndetG′, δG′, δθ′) = @test_logs (:warn, r"n_stab will be decremented") update_stabilization_frequency!(
        G, logdetG, sgndetG;
        fermion_greens_calculator = fgc, B = B,
        δG = 1.0, δθ = 0.1, δG_max = 1e-6
    )
    @test updated
    @test fgc.n_stab == n_stab - 1
    @test δG′ == 0.0 && δθ′ == 0.0
    Gref, logdetGref, sgndetGref = reference_greens(B, β, Δτ, n_stab - 1)
    @test G ≈ Gref
    @test logdetG′ ≈ logdetGref
    @test sgndetG′ ≈ sgndetGref

    # small error with δG_min set increments n_stab
    (; G, logdetG, sgndetG, fgc, B) = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab)
    (updated, logdetG′, sgndetG′, δG′, δθ′) = @test_logs (:info, r"n_stab is being incremented") update_stabilization_frequency!(
        G, logdetG, sgndetG;
        fermion_greens_calculator = fgc, B = B,
        δG = 1e-12, δθ = 1e-12, δG_max = 1e-6, δG_min = 1e-10
    )
    @test updated
    @test fgc.n_stab == n_stab + 1
    @test δG′ == 0.0 && δθ′ == 0.0
    Gref, logdetGref, sgndetGref = reference_greens(B, β, Δτ, n_stab + 1)
    @test G ≈ Gref
    @test logdetG′ ≈ logdetGref

    # n_stab is never incremented beyond Lτ
    (; G, logdetG, sgndetG, fgc, B) = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = Lτ)
    (updated, logdetG′, sgndetG′, δG′, δθ′) = @test_logs update_stabilization_frequency!(
        G, logdetG, sgndetG;
        fermion_greens_calculator = fgc, B = B,
        δG = 1e-12, δθ = 1e-12, δG_max = 1e-6, δG_min = 1e-10
    )
    @test !updated
    @test fgc.n_stab == Lτ
    @test δG′ == 1e-12 && logdetG′ == logdetG

    # error within bounds leaves everything unchanged
    (; G, logdetG, sgndetG, fgc, B) = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab)
    (updated, logdetG′, sgndetG′, δG′, δθ′) = @test_logs update_stabilization_frequency!(
        G, logdetG, sgndetG;
        fermion_greens_calculator = fgc, B = B,
        δG = 1e-8, δθ = 1e-8, δG_max = 1e-6, δG_min = 1e-10
    )
    @test !updated
    @test fgc.n_stab == n_stab
    @test δG′ == 1e-8 && δθ′ == 1e-8

    # with active = false a large error only warns
    (; G, logdetG, sgndetG, fgc, B) = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab)
    (updated, logdetG′, sgndetG′, δG′, δθ′) = @test_logs (:warn, r"^Numerical instability encountered\.$") update_stabilization_frequency!(
        G, logdetG, sgndetG;
        fermion_greens_calculator = fgc, B = B,
        δG = 1.0, δθ = 0.1, δG_max = 1e-6, active = false
    )
    @test !updated
    @test fgc.n_stab == n_stab
    @test δG′ == 1.0

    # with n_stab = 1 it cannot be decremented further, so it only warns
    (; G, logdetG, sgndetG, fgc, B) = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = 1)
    (updated, logdetG′, sgndetG′, δG′, δθ′) = @test_logs (:warn, r"^Numerical instability encountered\.$") update_stabilization_frequency!(
        G, logdetG, sgndetG;
        fermion_greens_calculator = fgc, B = B,
        δG = 1.0, δθ = 0.1, δG_max = 1e-6
    )
    @test !updated
    @test fgc.n_stab == 1
end

@testitem "update_stabilization_frequency! (spin resolved)" tags=[:unit] setup=[NonInteractingSquareDQMC] begin

    β, Δτ, n_stab = 2.0, 0.1, 5
    Lτ = round(Int, β/Δτ)

    # set up independent spin-up and spin-down systems with different chemical potentials
    function spinful_system(n_stab)
        up = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab, μ = 0.3)
        dn = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab, μ = -0.2)
        return up, dn
    end

    call(up, dn; kwargs...) = update_stabilization_frequency!(
        up.G, up.logdetG, up.sgndetG,
        dn.G, dn.logdetG, dn.sgndetG;
        fermion_greens_calculator_up = up.fgc,
        fermion_greens_calculator_dn = dn.fgc,
        Bup = up.B, Bdn = dn.B,
        kwargs...
    )

    # large error decrements n_stab for both spin species
    up, dn = spinful_system(n_stab)
    (updated, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = @test_logs (:warn, r"n_stab will be decremented") call(
        up, dn; δG = 1.0, δθ = 0.1, δG_max = 1e-6
    )
    @test updated
    @test up.fgc.n_stab == n_stab - 1
    @test dn.fgc.n_stab == n_stab - 1
    @test δG == 0.0 && δθ == 0.0
    Gup_ref, logdetGup_ref, _ = reference_greens(up.B, β, Δτ, n_stab - 1)
    Gdn_ref, logdetGdn_ref, _ = reference_greens(dn.B, β, Δτ, n_stab - 1)
    @test up.G ≈ Gup_ref && logdetGup ≈ logdetGup_ref
    @test dn.G ≈ Gdn_ref && logdetGdn ≈ logdetGdn_ref

    # small error with δG_min set increments n_stab for both spin species
    up, dn = spinful_system(n_stab)
    (updated, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = @test_logs (:info, r"n_stab is being incremented") call(
        up, dn; δG = 1e-12, δθ = 1e-12, δG_max = 1e-6, δG_min = 1e-10
    )
    @test updated
    @test up.fgc.n_stab == n_stab + 1
    @test dn.fgc.n_stab == n_stab + 1
    Gup_ref, logdetGup_ref, _ = reference_greens(up.B, β, Δτ, n_stab + 1)
    Gdn_ref, logdetGdn_ref, _ = reference_greens(dn.B, β, Δτ, n_stab + 1)
    @test up.G ≈ Gup_ref && logdetGup ≈ logdetGup_ref
    @test dn.G ≈ Gdn_ref && logdetGdn ≈ logdetGdn_ref

    # n_stab is never incremented beyond Lτ
    up, dn = spinful_system(Lτ)
    (updated, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = @test_logs call(
        up, dn; δG = 1e-12, δθ = 1e-12, δG_max = 1e-6, δG_min = 1e-10
    )
    @test !updated
    @test up.fgc.n_stab == Lτ
    @test dn.fgc.n_stab == Lτ
end

@testitem "update_stabilization_frequency! rejects mismatched stabilization periods" tags=[:errors] setup=[NonInteractingSquareDQMC] begin

    β, Δτ, n_stab = 2.0, 0.1, 5

    # mismatched stabilization periods between spin species are rejected
    up = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab)
    dn = noninteracting_square_dqmc(β = β, Δτ = Δτ, n_stab = n_stab + 1)
    @test_throws AssertionError update_stabilization_frequency!(
        up.G, up.logdetG, up.sgndetG,
        dn.G, dn.logdetG, dn.sgndetG;
        fermion_greens_calculator_up = up.fgc,
        fermion_greens_calculator_dn = dn.fgc,
        Bup = up.B, Bdn = dn.B,
        δG = 1e-8, δθ = 1e-8, δG_max = 1e-6
    )
end
