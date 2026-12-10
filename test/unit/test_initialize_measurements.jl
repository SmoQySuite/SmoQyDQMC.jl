@testsnippet MeasurementContainerSetup begin

    import SmoQyDQMC.LatticeUtilities as lu

    # A chain of L = 4 unit cells, each containing two orbitals, with β = 1 and Δτ = 0.1,
    # so there are Lτ = 10 imaginary time slices. Returns the model geometry and
    # an empty measurement container.
    function chain_measurement_container()
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0], [0.5]])
        lattice = lu.Lattice(L = [4], periodic = [true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        measurement_container = initialize_measurement_container(model_geometry, 1.0, 0.1)
        return model_geometry, measurement_container
    end
end

@testitem "Correlation measurement arrays" tags=[:unit] setup=[MeasurementContainerSetup] begin

    model_geometry, measurement_container = chain_measurement_container()
    (; equaltime_correlations, time_displaced_correlations, integrated_correlations) = measurement_container

    # equal-time only
    initialize_correlation_measurements!(
        measurement_container = measurement_container, model_geometry = model_geometry,
        correlation = "greens", pairs = [(1,1), (2,1)], time_displaced = false
    )
    @test equaltime_correlations["greens"].id_pairs == [(1,1), (2,1)]
    @test all(c -> size(c) == (4,), equaltime_correlations["greens"].correlations)
    @test !haskey(time_displaced_correlations, "greens")
    @test !haskey(integrated_correlations, "greens")

    # equal-time and integrated, where the time-displaced data is used to calculate
    # the integrated correlation but is not written to file
    initialize_correlation_measurements!(
        measurement_container = measurement_container, model_geometry = model_geometry,
        correlation = "density", pairs = [(1,2)], time_displaced = false, integrated = true
    )
    @test equaltime_correlations["density"].id_pairs == [(1,2)]
    @test time_displaced_correlations["density"].id_pairs == [(1,2)]
    @test !time_displaced_correlations["density"].time_displaced
    @test size(only(time_displaced_correlations["density"].correlations)) == (4, 11)
    @test size(only(integrated_correlations["density"].correlations)) == (4,)

    # time-displaced, which also makes the integrated measurement
    initialize_correlation_measurements!(
        measurement_container = measurement_container, model_geometry = model_geometry,
        correlation = "spin_z", pairs = [(1,1), (2,2)], time_displaced = true
    )
    @test time_displaced_correlations["spin_z"].time_displaced
    @test time_displaced_correlations["spin_z"].id_pairs == [(1,1), (2,2)]
    @test all(c -> size(c) == (4, 11), time_displaced_correlations["spin_z"].correlations)
    @test integrated_correlations["spin_z"].id_pairs == [(1,1), (2,2)]
    @test !haskey(equaltime_correlations, "spin_z")
end

@testitem "Invalid correlation measurements are rejected" tags=[:errors] setup=[MeasurementContainerSetup] begin

    model_geometry, measurement_container = chain_measurement_container()
    kwargs = (measurement_container = measurement_container, model_geometry = model_geometry)

    initialize_correlation_measurements!(; kwargs..., correlation = "density", pairs = [(1,1)], time_displaced = false, integrated = true)

    # a type of correlation measurement can only be initialized once, whatever the settings
    @test_throws ArgumentError initialize_correlation_measurements!(; kwargs..., correlation = "density", pairs = [(2,2)], time_displaced = true)
    @test_throws ArgumentError initialize_correlation_measurements!(; kwargs..., correlation = "density", pairs = [(2,2)], time_displaced = false)
    @test_throws ArgumentError initialize_correlation_measurement!(; kwargs..., correlation = "density", pair = (2,2), time_displaced = false)

    # duplicate ID pairs
    @test_throws ArgumentError initialize_correlation_measurements!(; kwargs..., correlation = "greens", pairs = [(1,1), (1,1)], time_displaced = false)

    # unknown correlation
    @test_throws ArgumentError initialize_correlation_measurements!(; kwargs..., correlation = "not_a_correlation", pairs = [(1,1)], time_displaced = false)

    # out of bounds orbital IDs, as there are two orbitals per unit cell
    @test_throws ArgumentError initialize_correlation_measurements!(; kwargs..., correlation = "spin_z", pairs = [(1,3)], time_displaced = false)
    @test_throws ArgumentError initialize_correlation_measurements!(; kwargs..., correlation = "spin_z", pairs = [(0,1)], time_displaced = false)

    # out of bounds bond ID, as the model geometry only contains the two on-site bonds
    @test_throws ArgumentError initialize_correlation_measurements!(; kwargs..., correlation = "pair", pairs = [(1,3)], time_displaced = false)

    # a rejected request does not initialize anything
    @test !haskey(measurement_container.equaltime_correlations, "greens")
    @test !haskey(measurement_container.equaltime_correlations, "spin_z")
    @test !haskey(measurement_container.equaltime_correlations, "pair")
end

@testitem "Composite correlation measurement initialization" tags=[:unit] setup=[MeasurementContainerSetup] begin

    model_geometry, measurement_container = chain_measurement_container()
    kwargs = (measurement_container = measurement_container, model_geometry = model_geometry)

    # with `ids`, the composite operator is Φ = c₁⋅O₁ + c₂⋅O₂, so the correlation includes all
    # pairs (ν,η) with coefficient conj(c_η)⋅c_ν and displacement r_η - r_ν
    c1 = 1.0 + 0.5im
    c2 = -2.0
    r1 = [0.0]
    r2 = [0.5]
    initialize_composite_correlation_measurement!(;
        kwargs..., name = "phi", correlation = "density",
        ids = [1, 2], coefficients = [c1, c2], displacement_vecs = [r1, r2],
        time_displaced = true
    )
    container = measurement_container.time_displaced_composite_correlations["phi"]
    expected_pairs = [(1,1), (1,2), (2,1), (2,2)]
    expected_coefficients = [conj(c1)*c1, conj(c2)*c1, conj(c1)*c2, conj(c2)*c2]
    expected_displacements = [r1 - r1, r2 - r1, r1 - r2, r2 - r2]
    @test container.id_pairs == expected_pairs
    @test container.coefficients ≈ expected_coefficients
    @test [Vector(v) for v in container.displacement_vecs] ≈ expected_displacements
    @test container.time_displaced
    @test size(container.correlations) == (4, 11)
    @test size(measurement_container.integrated_composite_correlations["phi"].correlations) == (4,)
    @test !haskey(measurement_container.equaltime_composite_correlations, "phi")

    # with `id_pairs`, the pairs, coefficients and displacement vectors are used as given
    initialize_composite_correlation_measurement!(;
        kwargs..., name = "psi", correlation = "spin_z",
        id_pairs = [(1,2), (2,1)], coefficients = [1.0, -1.0], displacement_vecs = [[0.5], [-0.5]],
        time_displaced = false
    )
    container = measurement_container.equaltime_composite_correlations["psi"]
    @test container.id_pairs == [(1,2), (2,1)]
    @test container.coefficients ≈ [1.0, -1.0]
    @test [Vector(v) for v in container.displacement_vecs] ≈ [[0.5], [-0.5]]
    @test size(container.correlations) == (4,)
    @test !haskey(measurement_container.time_displaced_composite_correlations, "psi")
end

@testitem "Invalid composite correlation measurements are rejected" tags=[:errors] setup=[MeasurementContainerSetup] begin

    model_geometry, measurement_container = chain_measurement_container()
    kwargs = (measurement_container = measurement_container, model_geometry = model_geometry)

    initialize_composite_correlation_measurement!(;
        kwargs..., name = "cdw", correlation = "density", ids = [1, 2], coefficients = [1, -1], time_displaced = true
    )

    # a name can only be used once
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "cdw", correlation = "density", ids = [1, 2], coefficients = [1, 1], time_displaced = false
    )
    @test measurement_container.time_displaced_composite_correlations["cdw"].coefficients ≈ [1, -1, -1, 1]

    # unknown correlation
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "a", correlation = "not_a_correlation", ids = [1], coefficients = [1], time_displaced = false
    )
    # neither or both of `ids` and `id_pairs`
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "b", correlation = "density", coefficients = [1], time_displaced = false
    )
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "c", correlation = "density", ids = [1], id_pairs = [(1,1)], coefficients = [1], time_displaced = false
    )
    # mismatched lengths
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "d", correlation = "density", ids = [1, 2], coefficients = [1], time_displaced = false
    )
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "e", correlation = "density", ids = [1, 2], coefficients = [1, 1], displacement_vecs = [[0.0]], time_displaced = false
    )
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "f", correlation = "density", id_pairs = [(1,1), (2,2)], coefficients = [1], time_displaced = false
    )
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "g", correlation = "density", id_pairs = [(1,1)], coefficients = [1], displacement_vecs = [[0.0], [0.5]], time_displaced = false
    )
    # out of bounds orbital ID
    @test_throws ArgumentError initialize_composite_correlation_measurement!(;
        kwargs..., name = "h", correlation = "density", ids = [1, 3], coefficients = [1, 1], time_displaced = false
    )
end
