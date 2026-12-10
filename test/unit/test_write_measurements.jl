@testsnippet WriteMeasurementsSetup begin

    # HDF5 is loaded through SmoQyDQMC, as it is not a test dependency
    using SmoQyDQMC.HDF5
    using LinearAlgebra
    using Random
    import SmoQyDQMC.JDQMCMeasurements as jdqmcm

    # A measurement container for the two-orbital chain with a selection of standard and composite
    # correlation measurements, together with simulation info for writing bins to a temporary folder.
    function write_measurements_setup(; write_bins_concurrent, L = 4, β = 1.0, Δτ = 0.1)
        model_geometry, tbm, tbp = two_orbital_chain(L = L, μ = 0.3, rng = Xoshiro(1))
        simulation_info = SimulationInfo(
            datafolder_prefix = "write_measurements_test", filepath = mktempdir(),
            write_bins_concurrent = write_bins_concurrent
        )
        initialize_datafolder(simulation_info)
        measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
        initialize_measurements!(measurement_container, tbm)
        kwargs = (measurement_container = measurement_container, model_geometry = model_geometry)
        # equal-time and integrated, but not time-displaced
        initialize_correlation_measurements!(; kwargs..., correlation = "density", pairs = [(1,2), (2,1)], time_displaced = false, integrated = true)
        # time-displaced, and therefore also integrated
        initialize_correlation_measurements!(; kwargs..., correlation = "greens", pairs = [(1,2)], time_displaced = true)
        # equal-time correlation using hopping IDs
        initialize_correlation_measurements!(; kwargs..., correlation = "current", pairs = [(2,1)], time_displaced = false)
        # time-displaced, equal-time and integrated-only composite correlations
        initialize_composite_correlation_measurement!(; kwargs..., name = "density_difference", correlation = "density", ids = [1, 2], coefficients = [1.0, -1.0], time_displaced = true)
        initialize_composite_correlation_measurement!(; kwargs..., name = "spin_1", correlation = "spin_z", ids = [1], coefficients = [1.0], time_displaced = false)
        initialize_composite_correlation_measurement!(; kwargs..., name = "spin_2", correlation = "spin_z", ids = [2], coefficients = [1.0], time_displaced = false, integrated = true)
        return model_geometry, tbm, simulation_info, measurement_container
    end

    # set every accumulated measurement in the measurement container to random values
    function randomize_measurements!(measurement_container, rng)
        (; global_measurements, local_measurements) = measurement_container
        for key in keys(global_measurements)
            global_measurements[key] = randn(rng, ComplexF64)
        end
        for values in Base.values(local_measurements)
            values .= randn(rng, ComplexF64, size(values))
        end
        for correlations in (measurement_container.equaltime_correlations, measurement_container.time_displaced_correlations)
            for correlation_container in Base.values(correlations)
                for correlation in correlation_container.correlations
                    correlation .= randn(rng, ComplexF64, size(correlation))
                end
            end
        end
        for correlations in (measurement_container.equaltime_composite_correlations, measurement_container.time_displaced_composite_correlations)
            for correlation_container in Base.values(correlations)
                correlation_container.correlations .= randn(rng, ComplexF64, size(correlation_container.correlations))
                correlation_container.structure_factors .= randn(rng, ComplexF64, size(correlation_container.structure_factors))
            end
        end
        return nothing
    end

    # S(k) = ∑ᵣ exp(-i⋅q⋅(r + r_η - r_ν))⋅C(r), with q = 2π⋅k/L, for orbitals ν and η of the chain
    function orbital_fourier_transform(C, ν, η, model_geometry)
        L = length(C)
        r_η = model_geometry.unit_cell.basis_vecs[η][1]
        r_ν = model_geometry.unit_cell.basis_vecs[ν][1]
        S = zeros(ComplexF64, L)
        for k in 0:L-1
            q = 2π * k / L
            for r in 0:L-1
                S[k+1] += exp(-im * q * (r + r_η - r_ν)) * C[r+1]
            end
        end
        return S
    end

    # integrate a correlation over imaginary time, stored along the last dimension, using Simpson's rule
    function integrate_imaginary_time(C, Δτ)
        χ = zeros(ComplexF64, size(C, 1))
        jdqmcm.susceptibility!(χ, C, Δτ, 2)
        return χ
    end

    # path to the merged HDF5 bin file
    merged_bin_file(simulation_info) = joinpath(simulation_info.datafolder, "bins", "bins_pID-$(simulation_info.pID).h5")
end

@testitem "Write and merge binned measurements" tags=[:unit] setup=[TwoOrbitalChain, WriteMeasurementsSetup] begin

    # write two bins of two measurements each, where the measurements accumulated in each bin
    # are random values, and check the merged bin file against the expected normalized values
    function check_write_and_merge(write_bins_concurrent)
        β, Δτ = 1.0, 0.1
        model_geometry, tbm, simulation_info, measurement_container = write_measurements_setup(
            write_bins_concurrent = write_bins_concurrent, β = β, Δτ = Δτ
        )
        Lτ = measurement_container.Lτ
        bin_size = 2
        N_bins = 2
        rng = Xoshiro(5)
        accumulated = []
        for measurement in 1:(N_bins * bin_size)
            # accumulate random values at the start of each bin
            if isone(measurement % bin_size)
                randomize_measurements!(measurement_container, rng)
                push!(accumulated, deepcopy(measurement_container))
            end
            write_measurements!(
                measurement_container = measurement_container, simulation_info = simulation_info,
                model_geometry = model_geometry, Δτ = Δτ, bin_size = bin_size, measurement = measurement
            )
        end

        # the measurement container is reset after the last bin is written
        @test all(iszero, values(measurement_container.global_measurements))
        @test all(c -> all(iszero, c.correlations), values(measurement_container.time_displaced_composite_correlations))
        @test all(c -> all(iszero, c.correlations[1]), values(measurement_container.integrated_correlations))

        merge_bins(simulation_info)
        h5open(merged_bin_file(simulation_info), "r") do file
            @test read_attribute(file, "N_BINS") == N_bins
            @test read_attribute(file, "BETA") ≈ β
            @test read_attribute(file, "L_TAU") == Lτ
            correlations = file["CORRELATIONS"]
            for bin in 1:N_bins
                expected = accumulated[bin]

                # global and local measurements are normalized by the bin size
                for (key, value) in expected.global_measurements
                    @test read(file["GLOBAL"][key])[bin] ≈ value / bin_size
                end
                for (key, values) in expected.local_measurements
                    @test read(file["LOCAL"][key])[bin, :] ≈ values / bin_size
                end

                # standard equal-time density correlations in position and momentum space,
                # where the momentum-space phase uses r_η - r_ν for the ID pair (ν, η)
                density = expected.equaltime_correlations["density"]
                position = read(correlations["STANDARD/EQUAL-TIME/density/POSITION"])
                momentum = read(correlations["STANDARD/EQUAL-TIME/density/MOMENTUM"])
                for i in eachindex(density.id_pairs)
                    (ν, η) = density.id_pairs[i]
                    C = density.correlations[i] / bin_size
                    @test position[bin, :, i] ≈ C
                    @test momentum[bin, :, i] ≈ orbital_fourier_transform(C, ν, η, model_geometry)
                end

                # standard integrated density correlations, measured without writing the time-displaced correlations
                @test !haskey(correlations["STANDARD/TIME-DISPLACED"], "density")
                density_τ = expected.time_displaced_correlations["density"]
                integrated_position = read(correlations["STANDARD/INTEGRATED/density/POSITION"])
                integrated_momentum = read(correlations["STANDARD/INTEGRATED/density/MOMENTUM"])
                for i in eachindex(density_τ.id_pairs)
                    (ν, η) = density_τ.id_pairs[i]
                    C = density_τ.correlations[i] / bin_size
                    S = similar(C)
                    for l in 1:Lτ+1
                        S[:, l] = orbital_fourier_transform(C[:, l], ν, η, model_geometry)
                    end
                    @test integrated_position[bin, :, i] ≈ integrate_imaginary_time(C, Δτ)
                    @test integrated_momentum[bin, :, i] ≈ integrate_imaginary_time(S, Δτ)
                end

                # standard time-displaced Green's function
                greens = expected.time_displaced_correlations["greens"]
                @test read(correlations["STANDARD/TIME-DISPLACED/greens/POSITION"])[bin, :, :, 1] ≈ greens.correlations[1] / bin_size

                # current correlation for the hopping ID pair (2, 1), where the momentum-space phase
                # uses the first orbital of the bond associated with each hopping ID
                current = expected.equaltime_correlations["current"]
                ν = model_geometry.bonds[tbm.t_bond_ids[2]].orbitals[1]
                η = model_geometry.bonds[tbm.t_bond_ids[1]].orbitals[1]
                C = current.correlations[1] / bin_size
                @test read(correlations["STANDARD/EQUAL-TIME/current/MOMENTUM"])[bin, :, 1] ≈ orbital_fourier_transform(C, ν, η, model_geometry)

                # composite time-displaced and integrated correlations
                density_difference = expected.time_displaced_composite_correlations["density_difference"]
                @test read(correlations["COMPOSITE/TIME-DISPLACED/density_difference/POSITION"])[bin, :, :] ≈ density_difference.correlations / bin_size
                @test read(correlations["COMPOSITE/TIME-DISPLACED/density_difference/MOMENTUM"])[bin, :, :] ≈ density_difference.structure_factors / bin_size
                @test read(correlations["COMPOSITE/INTEGRATED/density_difference/MOMENTUM"])[bin, :] ≈ integrate_imaginary_time(density_difference.structure_factors / bin_size, Δτ)

                # composite equal-time correlation
                spin_1 = expected.equaltime_composite_correlations["spin_1"]
                @test read(correlations["COMPOSITE/EQUAL-TIME/spin_1/POSITION"])[bin, :] ≈ spin_1.correlations / bin_size

                # composite correlation that is equal-time and integrated, but not time-displaced
                @test !haskey(correlations["COMPOSITE/TIME-DISPLACED"], "spin_2")
                spin_2 = expected.time_displaced_composite_correlations["spin_2"]
                @test read(correlations["COMPOSITE/INTEGRATED/spin_2/POSITION"])[bin, :] ≈ integrate_imaginary_time(spin_2.correlations / bin_size, Δτ)
                @test haskey(correlations["COMPOSITE/EQUAL-TIME"], "spin_2")
            end
        end
        return nothing
    end

    # bin files written to disk during the simulation, and held in memory
    check_write_and_merge(true)
    check_write_and_merge(false)
end

@testitem "Writing and merging bins rejects invalid input" tags=[:errors] setup=[TwoOrbitalChain, WriteMeasurementsSetup] begin

    # a missing or zero measurement number is rejected
    Δτ = 0.1
    model_geometry, tbm, simulation_info, measurement_container = write_measurements_setup(write_bins_concurrent = false, Δτ = Δτ)
    @test_throws ArgumentError write_measurements!(
        measurement_container = measurement_container, simulation_info = simulation_info,
        model_geometry = model_geometry, Δτ = Δτ, bin_size = 2
    )
    @test isempty(simulation_info.bin_files)

    # merging bins before any are written is rejected
    @test_throws ArgumentError merge_bins(simulation_info)
end

@testitem "Bins that are not numbered from 1 can be merged" tags=[:unit] setup=[TwoOrbitalChain, WriteMeasurementsSetup] begin

    Δτ = 0.1
    model_geometry, tbm, simulation_info, measurement_container = write_measurements_setup(write_bins_concurrent = false, Δτ = Δτ)

    # bins numbered from 3 can be merged, as every bin file records the system info
    bin_size = 1
    for measurement in 1:2
        write_measurements!(
            measurement_container = measurement_container, simulation_info = simulation_info,
            model_geometry = model_geometry, Δτ = Δτ, bin_size = bin_size,
            measurement = measurement, bin = measurement + 2
        )
    end
    merge_bins(simulation_info)
    h5open(merged_bin_file(simulation_info), "r") do file
        @test read_attribute(file, "N_BINS") == 2
        @test read_attribute(file, "L_TAU") == measurement_container.Lτ
    end
end
