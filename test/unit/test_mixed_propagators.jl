@testsnippet MixedPropagatorSetup begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using SmoQyDQMC.Checkerboard
    using LinearAlgebra
    using Random

    const Δτ = 0.1

    # A periodic chain of L = 6 sites with complex nearest-neighbor hoppings (hopping ID 1)
    # and real next-nearest-neighbor hoppings (hopping ID 2), so that both the checkerboard
    # and dense parts of a mixed propagator are non-trivial.
    function chain_path_integral()
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
        lattice = lu.Lattice(L = [6], periodic = [true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond_1 = lu.Bond(orbitals = (1,1), displacement = [1])
        bond_2 = lu.Bond(orbitals = (1,1), displacement = [2])
        tbm = TightBindingModel(
            model_geometry = model_geometry, μ = 0.2, ϵ_mean = [0.0],
            t_bonds = [bond_1, bond_2], t_mean = [1.0 + 0.3im, 0.4]
        )
        tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = 1.0, Δτ = Δτ)
        # make imaginary-time slice 3 different from the others
        fpi.t[:, 3] .*= 1.3
        fpi.V[:, 3] .= randn(Xoshiro(2), 6)
        return fpi
    end

    # The hopping matrix for imaginary-time slice l, including only the hoppings in the columns `neighbors` of the neighbor table.
    function hopping_matrix(fpi, neighbors, l)
        K = zeros(ComplexF64, fpi.N, fpi.N)
        for n in neighbors
            i, j = fpi.neighbor_table[:, n]
            K[j, i] += -fpi.t[n, l]
            K[i, j] += conj(-fpi.t[n, l])
        end
        return K
    end

    # The checkerboard approximation of exp(-Δτ′⋅K) for the hoppings in the columns `neighbors` of the neighbor table,
    # written as a dense matrix, along with its transpose.
    function checkerboard_matrix(fpi, neighbors, l, Δτ′)
        Γ = CheckerboardMatrix(fpi.neighbor_table[:, neighbors], fpi.t[neighbors, l], Δτ′, Nsites = fpi.N)
        Γ_dense = Matrix{ComplexF64}(I, fpi.N, fpi.N)
        lmul!(Γ, Γ_dense)
        Γᵀ_dense = Matrix{ComplexF64}(I, fpi.N, fpi.N)
        lmul!(adjoint(Γ), Γᵀ_dense)
        return Γ_dense, Γᵀ_dense
    end

    # The propagator B applied to the identity matrix.
    function propagator_matrix(B)
        A = Matrix{ComplexF64}(I, size(B))
        dqmcf.lmul!(B, A)
        return A
    end

    # The memory allocated when updating the propagator B for imaginary-time slice l, optionally after changing
    # one of the dense hoppings. This is measured inside a function, as global variables cause allocations.
    function allocations_per_update(B, fpi, l, dense_neighbors; change_dense_hopping)
        if change_dense_hopping
            fpi.t[dense_neighbors[1], l] *= 1.1
        end
        return @allocated calculate_propagator!(B, fpi, l, calculate_exp_K = true, calculate_exp_V = true)
    end

    # The dense exponentiated hopping matrix stored in a mixed propagator.
    dense_part(B::dqmcf.SymMixedPropagator) = B.expmΔτKo2d
    dense_part(B::dqmcf.AsymMixedPropagator) = B.expmΔτKd
end

@testitem "Mixed propagators match the explicitly multiplied factors" tags=[:unit] setup=[MixedPropagatorSetup] begin

    fpi = chain_path_integral()
    checkerboard_neighbors = collect(fpi.hopping_slices[1])
    dense_neighbors = collect(fpi.hopping_slices[2])
    l = 3
    Λ = Diagonal(exp.(-Δτ * fpi.V[:, l]))

    # symmetric: B = exp(-Δτ⋅Kd/2)⋅Γc⋅Λ⋅Γcᵀ⋅exp(-Δτ⋅Kd/2), with Γc the checkerboard approximation of exp(-Δτ⋅Kc/2)
    B = initialize_propagators(fpi, symmetric = true, checkerboard = [1])
    @test B[l] isa dqmcf.SymMixedPropagator
    Γc, Γcᵀ = checkerboard_matrix(fpi, checkerboard_neighbors, l, Δτ/2)
    Γd = exp(-Δτ/2 * hopping_matrix(fpi, dense_neighbors, l))
    @test propagator_matrix(B[l]) ≈ Γd * Γc * Λ * Γcᵀ * Γd

    # asymmetric: B = Λ⋅Γc⋅exp(-Δτ⋅Kd), with Γc the checkerboard approximation of exp(-Δτ⋅Kc)
    B = initialize_propagators(fpi, symmetric = false, checkerboard = [1])
    @test B[l] isa dqmcf.AsymMixedPropagator
    Γc, Γcᵀ = checkerboard_matrix(fpi, checkerboard_neighbors, l, Δτ)
    Γd = exp(-Δτ * hopping_matrix(fpi, dense_neighbors, l))
    @test propagator_matrix(B[l]) ≈ Λ * Γc * Γd

    # the mixed propagator differs from the exact propagator, as Kc and Kd do not commute
    K = hopping_matrix(fpi, axes(fpi.neighbor_table, 2), l)
    @test !(propagator_matrix(B[l]) ≈ Λ * exp(-Δτ * K))
end

@testitem "The checkerboard keyword selects the propagator type" tags=[:unit] setup=[MixedPropagatorSetup] begin

    fpi = chain_path_integral()

    # Bool values behave as before
    @test initialize_propagators(fpi, symmetric = true, checkerboard = false)[1] isa dqmcf.SymExactPropagator
    @test initialize_propagators(fpi, symmetric = false, checkerboard = true)[1] isa dqmcf.AsymChkbrdPropagator

    # a list of some of the hopping IDs gives mixed propagators
    @test initialize_propagators(fpi, symmetric = true, checkerboard = [2])[1] isa dqmcf.SymMixedPropagator
    @test fpi.checkerboard_neighbors == collect(fpi.hopping_slices[2])
    @test fpi.dense_neighbors == collect(fpi.hopping_slices[1])

    # no hopping IDs is the same as checkerboard = false, and all hopping IDs, in any order, is the same as checkerboard = true
    @test initialize_propagators(fpi, symmetric = true, checkerboard = Int[])[1] isa dqmcf.SymExactPropagator
    @test initialize_propagators(fpi, symmetric = false, checkerboard = [2, 1])[1] isa dqmcf.AsymChkbrdPropagator
end

@testitem "initialize_propagators rejects invalid hopping IDs" tags=[:errors] setup=[MixedPropagatorSetup] begin

    fpi = chain_path_integral()

    # hopping IDs that do not exist, or that are repeated, are rejected
    @test_throws ArgumentError initialize_propagators(fpi, symmetric = true, checkerboard = [3])
    @test_throws ArgumentError initialize_propagators(fpi, symmetric = true, checkerboard = [0])
    @test_throws ArgumentError initialize_propagators(fpi, symmetric = true, checkerboard = [1, 1])
end

@testitem "The dense part of a mixed propagator is only recalculated when its hoppings change" tags=[:unit] setup=[MixedPropagatorSetup] begin

    fpi = chain_path_integral()
    checkerboard_neighbors = collect(fpi.hopping_slices[1])
    dense_neighbors = collect(fpi.hopping_slices[2])
    l = 3

    for symmetric in (true, false)

        B = initialize_propagators(fpi, symmetric = symmetric, checkerboard = [1])
        Δτ′ = symmetric ? Δτ/2 : Δτ

        # Changing a checkerboard hopping updates the propagator, but leaves the dense part untouched.
        # Overwriting the dense part with zeros shows that it is not recalculated.
        fpi.t[checkerboard_neighbors[1], l] *= 1.1
        fill!(dense_part(B[l]), 0)
        calculate_propagator!(B[l], fpi, l, calculate_exp_K = true, calculate_exp_V = false)
        @test iszero(dense_part(B[l]))

        # changing a dense hopping recalculates the dense part
        fpi.t[dense_neighbors[1], l] *= 1.1
        calculate_propagator!(B[l], fpi, l, calculate_exp_K = true, calculate_exp_V = false)
        @test dense_part(B[l]) ≈ exp(-Δτ′ * hopping_matrix(fpi, dense_neighbors, l))

        # updating a mixed propagator does not allocate memory, whether or not the dense part is recalculated
        allocations_per_update(B[l], fpi, l, dense_neighbors, change_dense_hopping = false) # compile
        @test allocations_per_update(B[l], fpi, l, dense_neighbors, change_dense_hopping = false) == 0
        @test allocations_per_update(B[l], fpi, l, dense_neighbors, change_dense_hopping = true) == 0
    end
end

@testitem "local_updates! with mixed propagators" tags=[:unit] setup=[HSTSetup] begin

    # Sweep through imaginary time with local updates, using mixed propagators with the hoppings in the
    # x direction represented by the checkerboard approximation and those in the y direction exponentiated exactly.
    # The Green's function at the end of the sweep must agree with one calculated from scratch.
    for symmetric in (true, false)
        rng = Xoshiro(1)
        model_geometry, bond_x, bond_y = square_lattice()
        hubbard = hubbard_parameters(model_geometry, -4.0, rng)
        hst = HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard, rng = rng)
        (; G, logdetG, sgndetG, fpi, fgc, B) = single_spin_dqmc(
            model_geometry, bond_x, bond_y, hubbard, hst, rng; symmetric = symmetric, checkerboard = [1]
        )
        @test B[1] isa (symmetric ? dqmcf.SymMixedPropagator : dqmcf.AsymMixedPropagator)
        (acceptance_rate, logdetG, sgndetG, δG, δθ) = local_updates!(
            G, logdetG, sgndetG, hst;
            fermion_path_integral = fpi, fermion_greens_calculator = fgc, B = B,
            δG = 0.0, δθ = 0.0, δG_max = 1.0, rng = rng
        )
        @test 0 < acceptance_rate <= 1
        G_scratch, logdetG_scratch = greens_from_scratch(fpi; symmetric = symmetric, checkerboard = [1])
        @test G ≈ G_scratch atol = 1e-8
        @test logdetG ≈ logdetG_scratch
    end
end

@testitem "fermionic_action_derivative! with mixed propagators matches finite differences" tags=[:unit] begin

    import SmoQyDQMC.LatticeUtilities as lu
    import SmoQyDQMC.JDQMCFramework as dqmcf
    using Random

    # A periodic chain with a Holstein coupling, nearest-neighbor hoppings (hopping ID 1) with an SSH coupling,
    # and next-nearest-neighbor hoppings (hopping ID 2) with or without an SSH coupling.
    function holstein_ssh_chain(; ssh_on_hopping_2)
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
        lattice = lu.Lattice(L = [6], periodic = [true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond_1 = lu.Bond(orbitals = (1,1), displacement = [1])
        bond_2 = lu.Bond(orbitals = (1,1), displacement = [2])
        tbm = TightBindingModel(model_geometry = model_geometry, μ = 0.2, ϵ_mean = [0.0], t_bonds = [bond_1, bond_2], t_mean = [1.0, 0.35])
        tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
        epm = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tbm)
        add_phonon_mode!(electron_phonon_model = epm, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))
        add_holstein_coupling!(
            model_geometry = model_geometry, electron_phonon_model = epm,
            holstein_coupling = HolsteinCoupling(model_geometry = model_geometry, phonon_id = 1, orbital_id = 1, displacement = [0], α_mean = 0.6, α2_mean = 0.1)
        )
        add_ssh_coupling!(
            electron_phonon_model = epm, tight_binding_model = tbm,
            ssh_coupling = SSHCoupling(model_geometry = model_geometry, tight_binding_model = tbm, phonon_ids = (1,1), bond = bond_1, α_mean = 0.3, α2_mean = 0.05)
        )
        if ssh_on_hopping_2
            add_ssh_coupling!(
                electron_phonon_model = epm, tight_binding_model = tbm,
                ssh_coupling = SSHCoupling(model_geometry = model_geometry, tight_binding_model = tbm, phonon_ids = (1,1), bond = bond_2, α_mean = 0.2)
            )
        end
        epp = ElectronPhononParameters(
            β = 1.0, Δτ = 0.1, model_geometry = model_geometry, tight_binding_parameters = tbp,
            electron_phonon_model = epm, rng = Xoshiro(2)
        )
        return tbp, epp
    end

    # Calculate the Green's function for one spin species from scratch, for the current phonon fields.
    function greens_from_scratch(tbp, epp; symmetric, checkerboard)
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = epp.β, Δτ = epp.Δτ)
        initialize!(fpi, epp)
        B = initialize_propagators(fpi, symmetric = symmetric, checkerboard = checkerboard)
        fgc = dqmcf.FermionGreensCalculator(B, epp.β, epp.Δτ, 5)
        G = zeros(size(B[1]))
        logdetG, sgndetG = dqmcf.calculate_equaltime_greens!(G, fgc, B)
        return (; G, logdetG, sgndetG, fpi, B, fgc)
    end

    # The largest error of the derivative of the fermionic action log|det G| relative to a central finite difference,
    # divided by the largest absolute value of the finite difference derivative.
    function relative_derivative_error(tbp, epp; symmetric, checkerboard, h = 1e-5)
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
        return maximum(abs, dSdx - dSdx_fd) / maximum(abs, dSdx_fd)
    end

    # With the SSH-coupled hoppings represented by the checkerboard approximation, the derivative is exact.
    tbp, epp = holstein_ssh_chain(ssh_on_hopping_2 = false)
    @test relative_derivative_error(tbp, epp; symmetric = true, checkerboard = [1]) < 1e-8
    @test relative_derivative_error(tbp, epp; symmetric = false, checkerboard = [1]) < 1e-8

    # With an SSH-coupled hopping exponentiated as a dense matrix, the derivative uses ∂Γ/∂x⋅Γ⁻¹ ≈ -Δτ⋅∂K/∂x
    # for the dense part, as for exact propagators, which has corrections of order Δτ².
    @test relative_derivative_error(tbp, epp; symmetric = true, checkerboard = [2]) < 1e-2
    @test relative_derivative_error(tbp, epp; symmetric = false, checkerboard = [2]) < 1e-2
    tbp, epp = holstein_ssh_chain(ssh_on_hopping_2 = true)
    @test relative_derivative_error(tbp, epp; symmetric = true, checkerboard = [1]) < 1e-2
    @test relative_derivative_error(tbp, epp; symmetric = false, checkerboard = [1]) < 1e-2
end
