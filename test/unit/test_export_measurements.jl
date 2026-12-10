@testsnippet ExportMeasurementsSetup begin

    using SmoQyDQMC
    using Random
    # HDF5 is loaded through SmoQyDQMC, as it is not a test dependency
    using SmoQyDQMC.HDF5

    # Write merged bin files with 4 bins each for pIDs 0 and 2 to a temporary data folder,
    # for a one-dimensional lattice of L = 3 unit cells with L_τ = 3.
    # Returns the data folder and the binned data written for each pID.
    function write_bin_files()

        rng = Xoshiro(1)
        datafolder = mktempdir()
        mkdir(joinpath(datafolder, "bins"))

        # a file in the bins folder that is not a merged bin file, which should be ignored
        write(joinpath(datafolder, "bins", "notes.txt"), "not a bin file")

        data = Dict{Int,Any}()
        for pID in (0, 2)

            # binned data, with the bins along the first dimension
            bins = (
                sgn = 0.8 .+ 0.1 * randn(rng, 4) .+ 0im,
                density = randn(rng, ComplexF64, 4),
                local_density = randn(rng, ComplexF64, 4, 2),
                # time-displaced density correlation of shape (bins, L, L_τ+1, ID pairs)
                density_correlation = randn(rng, ComplexF64, 4, 3, 4, 2),
                # composite equal-time correlation of shape (bins, L)
                composite_correlation = randn(rng, ComplexF64, 4, 3),
            )
            data[pID] = bins

            h5open(joinpath(datafolder, "bins", "bins_pID-$(pID).h5"), "w") do file
                attributes(file)["N_BINS"] = 4
                file["GLOBAL/sgn"] = bins.sgn
                file["GLOBAL/density"] = bins.density
                file["LOCAL/density"] = bins.local_density
                attributes(file["LOCAL/density"])["ID_TYPE"] = "ORBITAL_ID"
                Correlation = create_group(file, "CORRELATIONS/STANDARD/TIME-DISPLACED/density")
                attributes(Correlation)["ID_TYPE"] = "ORBITAL_ID"
                attributes(Correlation)["ID_PAIRS"] = [(1, 2), (2, 1)]
                for space in ("POSITION", "MOMENTUM")
                    Correlation[space] = bins.density_correlation
                    attributes(Correlation[space])["DIM_LABELS"] = ["BIN", "R_1", "TAU", "ID_PAIR"]
                end
                Composite = create_group(file, "CORRELATIONS/COMPOSITE/EQUAL-TIME/AFM")
                for space in ("POSITION", "MOMENTUM")
                    Composite[space] = bins.composite_correlation
                    attributes(Composite[space])["DIM_LABELS"] = ["BIN", "R_1"]
                end
            end
        end

        return datafolder, data
    end

    # Read the rows of a CSV file written with the default delimiter, excluding the header.
    function read_csv_rows(filename)

        lines = readlines(filename)
        header = split(lines[1])
        rows = [split(line) for line in lines[2:end]]

        return header, rows
    end
end

@testitem "Exporting binned correlation data" tags=[:unit] setup=[ExportMeasurementsSetup] begin

    datafolder, data = write_bin_files()

    # HDF5 export of a standard correlation, where each pID has its own data, along with the ID pairs
    filename = export_correlation_bins_to_h5(
        datafolder = datafolder, correlation = "density", type = "time-displaced", space = "position"
    )
    h5open(filename, "r") do file
        @test read_attribute(file, "PIDS") == [0, 2]
        @test read(file["DATA"])[:, 1, :, :, :] == data[0].density_correlation
        @test read(file["DATA"])[:, 2, :, :, :] == data[2].density_correlation
        @test read_attribute(file, "ID_TYPE") == "ORBITAL_ID"
        @test [tuple(p...) for p in read_attribute(file, "ID_PAIRS")] == [(1, 2), (2, 1)]
    end

    # HDF5 export of a composite correlation, whose name is not lowercase
    filename = export_correlation_bins_to_h5(
        datafolder = datafolder, correlation = "AFM", type = "equal-time", space = "momentum"
    )
    h5open(filename, "r") do file
        @test read(file["DATA"])[:, 2, :] == data[2].composite_correlation
    end

    # CSV export of a standard correlation, together with the key to the INDEX column
    filename = export_correlation_bins_to_csv(
        datafolder = datafolder, correlation = "density", type = "time-displaced", space = "position"
    )
    header, rows = read_csv_rows(filename)
    key_filename = joinpath(dirname(filename), "density_position_time-displaced_index_key.csv")
    key_header, key_rows = read_csv_rows(key_filename)
    @test key_header == ["INDEX", "ORBITAL_ID_2", "ORBITAL_ID_1", "TAU", "R_1"]
    @test all(length(row) == length(key_header) for row in key_rows)

    # Check one row, for pID 2, bin 3, displacement r = 2, imaginary-time slice l = 1 and ID pair (2,1).
    # The index key counts displacements and imaginary-time slices from zero, as the stats CSV files do.
    index = LinearIndices((3, 4, 2))[2+1, 1+1, 2]
    @test key_rows[index] == [string(index), "1", "2", "1", "2"]
    row = only(filter(row -> row[1:3] == ["2", string(index), "3"], rows))
    value = data[2].density_correlation[3, 2+1, 1+1, 2]
    sign = data[2].sgn[3]
    @test parse.(Float64, row[4:7]) ≈ [real(value), imag(value), real(sign), imag(sign)] atol = 1e-6

    # the index key for a composite correlation has a value for every column
    filename = export_correlation_bins_to_csv(
        datafolder = datafolder, correlation = "AFM", type = "equal-time", space = "position"
    )
    key_header, key_rows = read_csv_rows(joinpath(dirname(filename), "AFM_position_equal-time_index_key.csv"))
    @test key_header == ["INDEX", "R_1"]
    @test key_rows == [["1", "0"], ["2", "1"], ["3", "2"]]
end

@testitem "Exporting binned global and local measurements" tags=[:unit] setup=[ExportMeasurementsSetup] begin

    datafolder, data = write_bin_files()

    # the passed list of global measurements is not modified, and the sign is always exported
    global_measurements = ["density"]
    filename = export_global_bins_to_h5(datafolder = datafolder, global_measurements = global_measurements)
    @test global_measurements == ["density"]
    h5open(filename, "r") do file
        @test read(file["GLOBAL/density"]) == hcat(data[0].density, data[2].density)
        @test read(file["GLOBAL/sgn"]) == hcat(data[0].sgn, data[2].sgn)
    end

    # global CSV export, checking the row for pID 2 and bin 4
    filename = export_global_bins_to_csv(datafolder = datafolder, global_measurements = global_measurements)
    header, rows = read_csv_rows(filename)
    row = only(filter(row -> row[1:3] == ["density", "2", "4"], rows))
    @test parse.(Float64, row[4:5]) ≈ [real(data[2].density[4]), imag(data[2].density[4])] atol = 1e-6

    # local HDF5 export
    filename = export_local_bins_to_h5(datafolder = datafolder)
    @test isfile(filename)
    h5open(filename, "r") do file
        @test read(file["LOCAL/density"])[:, 2, :] == data[2].local_density
        @test read(file["SIGN"])[:, 2] == data[2].sgn
    end

    # local CSV export, checking the row for pID 2, ID 1 and bin 2
    filename = export_local_bins_to_csv(datafolder = datafolder)
    header, rows = read_csv_rows(filename)
    @test header == ["MEASUREMENT", "ID_TYPE", "PID", "ID", "BIN", "VALUE_REAL", "VALUE_IMAG", "SIGN_REAL", "SIGN_IMAG"]
    row = only(filter(row -> row[[1, 3, 4, 5]] == ["density", "2", "1", "2"], rows))
    value = data[2].local_density[2, 1]
    sign = data[2].sgn[2]
    @test parse.(Float64, row[6:9]) ≈ [real(value), imag(value), real(sign), imag(sign)] atol = 1e-6
end

@testitem "Checkpointing and renaming a completed simulation" tags=[:unit] begin

    import SmoQyDQMC.LatticeUtilities as lu

    filepath = mktempdir()
    simulation_info = SimulationInfo(datafolder_prefix = "sim", filepath = filepath, sID = 1)
    mkpath(simulation_info.datafolder)

    # A checkpoint written with integer times can be read back. The measurement container only needs
    # the fields used to rebuild the FFT plan when the checkpoint is read.
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
    lattice = lu.Lattice(L = [2], periodic = [true])
    model_geometry = ModelGeometry(unit_cell, lattice)
    measurement_container = (a = zeros(ComplexF64, 2, 3), L = (2,))
    timestamp = write_jld2_checkpoint(
        simulation_info;
        model_geometry = model_geometry,
        measurement_container = measurement_container,
        checkpoint_freq = 0,
        n_updates = 7
    )
    @test timestamp > 0
    # writing a second checkpoint replaces the first one
    write_jld2_checkpoint(
        simulation_info;
        model_geometry = model_geometry,
        measurement_container = measurement_container,
        n_updates = 8
    )
    @test readdir(simulation_info.datafolder) == ["checkpoint_pID-0.jld2"]
    checkpoint, checkpoint_timestamp = read_jld2_checkpoint(simulation_info)
    @test checkpoint["n_updates"] == 8
    @test haskey(checkpoint["measurement_container"], :pfft!)

    # the data folder is renamed and the checkpoint files are deleted
    complete_datafolder = joinpath(filepath, "complete_sim-1")
    simulation_info_complete = rename_complete_simulation(simulation_info)
    @test simulation_info_complete.datafolder == complete_datafolder
    @test !isdir(simulation_info.datafolder)
    @test isempty(readdir(complete_datafolder))
end

@testitem "Renaming a completed simulation is refused when the new directory exists" tags=[:errors] begin

    filepath = mktempdir()
    simulation_info = SimulationInfo(datafolder_prefix = "sim", filepath = filepath, sID = 1)
    mkpath(simulation_info.datafolder)

    # an empty file standing in for a checkpoint file
    checkpoint_file = joinpath(simulation_info.datafolder, "checkpoint_pID-0.jld2")
    touch(checkpoint_file)

    # renaming is refused when the directory of the completed simulation already exists,
    # leaving both directories untouched
    complete_datafolder = joinpath(filepath, "complete_sim-1")
    mkpath(complete_datafolder)
    @test_throws ArgumentError rename_complete_simulation(simulation_info)
    @test isfile(checkpoint_file)
    @test isdir(complete_datafolder)
end
