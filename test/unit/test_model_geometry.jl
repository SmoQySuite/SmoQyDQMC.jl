@testitem "ModelGeometry bond bookkeeping" tags=[:unit] begin

    import SmoQyDQMC.LatticeUtilities as lu

    unit_cell = lu.UnitCell(
        lattice_vecs = [[1.0, 0.0], [0.0, 1.0]],
        basis_vecs = [[0.0, 0.0], [0.5, 0.5]]
    )
    lattice = lu.Lattice(L = [4, 4], periodic = [true, true])
    model_geometry = ModelGeometry(unit_cell, lattice)

    # a trivial on-site bond is defined for each orbital in the unit cell
    @test length(model_geometry.bonds) == 2
    @test get_bond_id(model_geometry, lu.Bond(orbitals = (1,1), displacement = [0,0])) == 1
    @test get_bond_id(model_geometry, lu.Bond(orbitals = (2,2), displacement = [0,0])) == 2

    # an unrecorded bond has ID 0
    bond_px = lu.Bond(orbitals = (1,1), displacement = [1,0])
    @test get_bond_id(model_geometry, bond_px) == 0

    # adding a new bond appends it and returns its ID
    @test add_bond!(model_geometry, bond_px) == 3
    @test length(model_geometry.bonds) == 3

    # adding an equivalent bond again returns the existing ID without appending
    @test add_bond!(model_geometry, lu.Bond(orbitals = (1,1), displacement = [1,0])) == 3
    @test length(model_geometry.bonds) == 3

    # bonds differing in orbitals or displacement are distinct
    @test add_bond!(model_geometry, lu.Bond(orbitals = (1,2), displacement = [1,0])) == 4
    @test add_bond!(model_geometry, lu.Bond(orbitals = (1,1), displacement = [-1,0])) == 5
    @test get_bond_id(model_geometry, bond_px) == 3
end

@testitem "ModelGeometry requires a fully periodic lattice" tags=[:errors] begin

    import SmoQyDQMC.LatticeUtilities as lu

    unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])

    # only fully periodic lattices are supported
    @test_throws AssertionError ModelGeometry(unit_cell, lu.Lattice(L = [4, 4], periodic = [true, false]))
end
