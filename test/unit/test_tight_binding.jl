@testsnippet SquareLatticeGeometry begin

    import SmoQyDQMC.LatticeUtilities as lu
    using Random

    # square lattice with a single orbital per unit cell
    function square_geometry(L)
        unit_cell = lu.UnitCell(
            lattice_vecs = [[1.0, 0.0], [0.0, 1.0]],
            basis_vecs = [[0.0, 0.0]]
        )
        lattice = lu.Lattice(L = [L, L], periodic = [true, true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond_px = lu.Bond(orbitals = (1,1), displacement = [1,0])
        bond_py = lu.Bond(orbitals = (1,1), displacement = [0,1])
        return model_geometry, bond_px, bond_py
    end
end

@testitem "TightBindingModel input validation" tags=[:errors] setup=[SquareLatticeGeometry] begin

    model_geometry, bond_px, bond_py = square_geometry(4)

    # t_mean must have one entry per hopping bond
    @test_throws ArgumentError TightBindingModel(
        model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0],
        t_bonds = [bond_px, bond_py], t_mean = [1.0]
    )

    # t_std must have one entry per hopping bond
    @test_throws ArgumentError TightBindingModel(
        model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0],
        t_bonds = [bond_px, bond_py], t_mean = [1.0, 1.0], t_std = [0.0]
    )

    # the twist angle must have one entry per spatial dimension
    @test_throws ArgumentError TightBindingModel(
        model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0],
        t_bonds = [bond_px, bond_py], t_mean = [1.0, 1.0], η = [0.1]
    )
end

@testitem "TightBindingModel default values" tags=[:unit] setup=[SquareLatticeGeometry] begin

    model_geometry, bond_px, bond_py = square_geometry(4)

    # a consistent definition succeeds, with no disorder and no twist angle by default
    tbm = TightBindingModel(
        model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0],
        t_bonds = [bond_px, bond_py], t_mean = [1.0, 1.0]
    )
    @test tbm isa TightBindingModel{Float64, Float64, 2}
    @test tbm.t_std == [0.0, 0.0]
    @test tbm.η == [0.0, 0.0]
end

@testitem "TightBindingModel twist angle and show" tags=[:unit] setup=[SquareLatticeGeometry] begin

    L = 4
    model_geometry, bond_px, bond_py = square_geometry(L)

    # real hopping without twist angle
    tbm = TightBindingModel(
        model_geometry = model_geometry, μ = 0.5,
        ϵ_mean = [0.1], ϵ_std = [0.3],
        t_bonds = [bond_px, bond_py], t_mean = [1.0, 1.0]
    )
    @test all(isone, tbm.expniϕ)
    s = sprint(show, MIME("text/plain"), tbm)
    @test occursin("e_mean = [0.1]", s)
    @test occursin("e_std  = [0.3]", s)
    @test occursin("relative_twist_angle", s)

    # a non-zero twist angle makes the hopping complex
    η = [0.25, 0.0]
    tbm = TightBindingModel(
        model_geometry = model_geometry, μ = 0.5,
        ϵ_mean = [0.1], ϵ_std = [0.3],
        t_bonds = [bond_px, bond_py], t_mean = [1.0, 1.0], η = η
    )
    @test tbm isa TightBindingModel{ComplexF64, Float64, 2}
    @test tbm.expniϕ[1] ≈ exp(-im * 2π * η[1] / L)
    @test tbm.expniϕ[2] ≈ 1.0
    s = sprint(show, MIME("text/plain"), tbm)
    @test occursin("e_mean = [0.1]", s)
    @test occursin("e_std  = [0.3]", s)
    @test occursin("relative_twist_angle = [0.25, 0.0]", s)
end

@testitem "TightBindingParameters construction" tags=[:unit] setup=[SquareLatticeGeometry] begin

    L = 4
    N = L^2
    model_geometry, bond_px, bond_py = square_geometry(L)

    # without disorder all parameters equal their mean values
    tbm = TightBindingModel(
        model_geometry = model_geometry, μ = 0.5,
        ϵ_mean = [0.1], t_bonds = [bond_px, bond_py], t_mean = [1.0, 0.7]
    )
    tbp = TightBindingParameters(
        tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1)
    )
    @test tbp.μ == 0.5
    @test tbp.norbital == 1
    @test length(tbp.ϵ) == N
    @test all(==(0.1), tbp.ϵ)
    @test size(tbp.neighbor_table) == (2, 2N)
    @test length(tbp.t) == 2N
    @test tbp.hopping_slices == [1:N, (N+1):2N]
    @test all(==(1.0), tbp.t[tbp.hopping_slices[1]])
    @test all(==(0.7), tbp.t[tbp.hopping_slices[2]])
    @test tbp.bond_ids == tbm.t_bond_ids

    # with disorder the parameters vary, and are reproducible for a given seed
    tbm = TightBindingModel(
        model_geometry = model_geometry, μ = 0.5,
        ϵ_mean = [0.1], ϵ_std = [0.2],
        t_bonds = [bond_px, bond_py], t_mean = [1.0, 0.7], t_std = [0.1, 0.1]
    )
    tbp1 = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    tbp2 = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    @test length(unique(tbp1.ϵ)) == N
    @test length(unique(tbp1.t)) == 2N
    @test tbp1.ϵ == tbp2.ϵ
    @test tbp1.t == tbp2.t

    # a model with no hoppings is allowed
    tbm = TightBindingModel(model_geometry = model_geometry, μ = 0.0, ϵ_mean = [0.0])
    tbp = TightBindingParameters(tight_binding_model = tbm, model_geometry = model_geometry, rng = Xoshiro(1))
    @test size(tbp.neighbor_table) == (2, 0)
    @test isempty(tbp.t)
end
