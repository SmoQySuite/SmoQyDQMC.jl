@testsnippet ComputeMeasurementsSetup begin

    using SmoQyDQMC

    using Random
    using Statistics
    # HDF5 is loaded through SmoQyDQMC, as it is not a test dependency
    using SmoQyDQMC.HDF5

    # Write merged bin files with 4 bins each for pIDs 0 and 2 to a temporary data folder,
    # for a one-dimensional lattice of L = 3 unit cells with Δτ = 0.1 and L_τ = 3.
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
                logdetGup = randn(rng, 4) .+ 0im,
                local_density = randn(rng, ComplexF64, 4, 2),
                # time-displaced density correlation of shape (bins, L, L_τ+1, ID pairs)
                density_correlation = randn(rng, ComplexF64, 4, 3, 4, 2),
                # composite equal-time correlation of shape (bins, L)
                composite_correlation = randn(rng, ComplexF64, 4, 3),
            )
            data[pID] = bins

            h5open(joinpath(datafolder, "bins", "bins_pID-$(pID).h5"), "w") do file
                attributes(file)["N_BINS"] = 4
                attributes(file)["DELTA_TAU"] = 0.1
                file["GLOBAL/sgn"] = bins.sgn
                file["GLOBAL/density"] = bins.density
                file["GLOBAL/logdetGup"] = bins.logdetGup
                file["LOCAL/density"] = bins.local_density
                Correlation = create_group(file, "CORRELATIONS/STANDARD/TIME-DISPLACED/density")
                attributes(Correlation)["ID_PAIRS"] = [(1, 2), (2, 1)]
                Correlation["POSITION"] = bins.density_correlation
                Correlation["MOMENTUM"] = bins.density_correlation
                Composite = create_group(file, "CORRELATIONS/COMPOSITE/EQUAL-TIME/AFM")
                Composite["POSITION"] = bins.composite_correlation
                Composite["MOMENTUM"] = bins.composite_correlation
            end
        end

        return datafolder, data
    end

    # Concatenate the binned values of both pIDs, after rebinning each pID into n_bins bins.
    function concatenate_bins(data, n_bins, get_values)

        return vcat(SmoQyDQMC.rebin(get_values(data[0]), n_bins), SmoQyDQMC.rebin(get_values(data[2]), n_bins))
    end

    # Jackknife mean and error of g(x̄₁, x̄₂, ...), where each jackknife sample leaves out one bin.
    function jackknife_reference(g, xs...)

        N = length(xs[1])
        samples = [(sum(x) .- x) ./ (N - 1) for x in xs]
        g_samples = g.(samples...)
        mean_value = g((mean(x) for x in xs)...)
        error = sqrt((N - 1) * mean(abs2.(g_samples .- mean(g_samples))))

        return mean_value, error
    end
end

@testitem "Function of measurements matches the jackknife" tags=[:unit] setup=[ComputeMeasurementsSetup] begin

    datafolder, data = write_bin_files()
    s = concatenate_bins(data, 4, bins -> bins.sgn)

    # A time-displaced correlation at τ = 0.3, i.e. slice l = 3, given as an ordinary vector of
    # named tuples, with the sign divided out jointly in the jackknife.
    correlation = (name = "density", type = "TIME-DISPLACED", id_pair = (2, 1), K = (2,), τ = 0.3)
    C, ΔC = compute_function_of_correlations(f = x -> x, datafolder = datafolder, correlations = [correlation])
    x = concatenate_bins(data, 4, bins -> bins.density_correlation[:, 3, 4, 2])
    expected_C, expected_ΔC = jackknife_reference((s, x) -> x / s, s, x)
    @test C ≈ expected_C
    @test ΔC ≈ expected_ΔC

    # the same correlation using the imaginary-time slice instead of the imaginary time
    correlation = (name = "density", type = "TIME-DISPLACED", id_pair = (2, 1), K = (2,), l = 3)
    @test all(compute_function_of_correlations(f = x -> x, datafolder = datafolder, correlations = [correlation]) .≈ (C, ΔC))

    # rebinning each pID from 4 to 2 bins
    C, ΔC = compute_function_of_correlations(f = x -> x, datafolder = datafolder, correlations = [correlation], num_bins = 2)
    s2 = concatenate_bins(data, 2, bins -> bins.sgn)
    x2 = concatenate_bins(data, 2, bins -> bins.density_correlation[:, 3, 4, 2])
    expected_C, expected_ΔC = jackknife_reference((s, x) -> x / s, s2, x2)
    @test C ≈ expected_C
    @test ΔC ≈ expected_ΔC

    # A composite correlation, whose name is not lowercase, combined with a global measurement that
    # is weighted by the sign, a local measurement, and the log-determinant, which is not weighted by the sign.
    measurements = [
        (name = "AFM", type = "EQUAL-TIME", R = (1,)),
        (name = "density", type = "GLOBAL"),
        (name = "density", type = "LOCAL", id = 2),
        (name = "logdetGup", type = "GLOBAL"),
    ]
    f = (afm, n, n2, logdet) -> afm * n + n2 - logdet
    C, ΔC = compute_function_of_measurements(f = f, datafolder = datafolder, measurements = measurements)
    afm = concatenate_bins(data, 4, bins -> bins.composite_correlation[:, 2])
    n = concatenate_bins(data, 4, bins -> bins.density)
    n2 = concatenate_bins(data, 4, bins -> bins.local_density[:, 2])
    logdet = concatenate_bins(data, 4, bins -> bins.logdetGup)
    g = (s, afm, n, n2, logdet) -> (afm / s) * (n / s) + n2 / s - logdet
    expected_C, expected_ΔC = jackknife_reference(g, s, afm, n, n2, logdet)
    @test C ≈ expected_C
    @test ΔC ≈ expected_ΔC

    # the average sign is not divided by itself
    C, ΔC = compute_function_of_measurements(f = x -> x, datafolder = datafolder, measurements = [(name = "sgn", type = "GLOBAL")])
    @test C ≈ mean(s)
end

@testitem "Functions of measurements and correlation ratios reject invalid arguments" tags=[:errors] setup=[ComputeMeasurementsSetup] begin

    datafolder, data = write_bin_files()
    correlation = (name = "density", type = "TIME-DISPLACED", id_pair = (2, 1), K = (2,), l = 3)

    # an ID pair that was not measured
    missing_id_pair = (name = "density", type = "TIME-DISPLACED", id_pair = (1, 1), K = (2,), l = 3)
    @test_throws ArgumentError compute_function_of_correlations(f = x -> x, datafolder = datafolder, correlations = [missing_id_pair])

    # an imaginary time that is not a multiple of Δτ
    invalid_τ = (name = "density", type = "TIME-DISPLACED", id_pair = (2, 1), K = (2,), τ = 0.25)
    @test_throws ArgumentError compute_function_of_correlations(f = x -> x, datafolder = datafolder, correlations = [invalid_τ])

    # both a displacement vector and a momentum point
    both_R_and_K = (name = "density", type = "TIME-DISPLACED", id_pair = (2, 1), R = (0,), K = (2,), l = 3)
    @test_throws ArgumentError compute_function_of_correlations(f = x -> x, datafolder = datafolder, correlations = [both_R_and_K])

    # a number of bins that does not divide the 4 data bins
    @test_throws ArgumentError compute_function_of_correlations(f = x -> x, datafolder = datafolder, correlations = [correlation], num_bins = 3)

    # a correlation ratio for an ID pair that was not measured
    @test_throws ArgumentError compute_correlation_ratio(
        datafolder = datafolder, correlation = "density", type = "time-displaced",
        id_pairs = [(1, 1)], id_pair_coefficients = [1.0],
        q_point = (0,), q_neighbors = [(1,), (2,)]
    )
end

@testitem "Correlation ratios match the jackknife" tags=[:unit] setup=[ComputeMeasurementsSetup] begin

    datafolder, data = write_bin_files()

    # Standard correlation ratio at q = 0 using neighbors q = 1 and 2, for the linear combination of
    # ID pairs (1,2) and (2,1) with coefficients 1 and 0.5, using the equal-time slice l = 0.
    R, ΔR = compute_correlation_ratio(
        datafolder = datafolder, correlation = "density", type = "time-displaced",
        id_pairs = [(1, 2), (2, 1)], id_pair_coefficients = [1.0, 0.5],
        q_point = (0,), q_neighbors = [(1,), (2,)]
    )
    Sq = concatenate_bins(data, 4, bins -> bins.density_correlation[:, 1, 1, 1] + 0.5 * bins.density_correlation[:, 1, 1, 2])
    Sq1 = concatenate_bins(data, 4, bins -> bins.density_correlation[:, 2, 1, 1] + 0.5 * bins.density_correlation[:, 2, 1, 2])
    Sq2 = concatenate_bins(data, 4, bins -> bins.density_correlation[:, 3, 1, 1] + 0.5 * bins.density_correlation[:, 3, 1, 2])
    expected_R, expected_ΔR = jackknife_reference((Sq, Sq1, Sq2) -> 1 - (Sq1 + Sq2) / 2 / Sq, Sq, Sq1, Sq2)
    @test R ≈ expected_R
    @test ΔR ≈ expected_ΔR

    # composite correlation ratio at q = 1 using neighbors q = 0 and 2
    R, ΔR = compute_composite_correlation_ratio(
        datafolder = datafolder, name = "AFM", type = "equal-time",
        q_point = (1,), q_neighbors = [(0,), (2,)]
    )
    Sq = concatenate_bins(data, 4, bins -> bins.composite_correlation[:, 2])
    Sq0 = concatenate_bins(data, 4, bins -> bins.composite_correlation[:, 1])
    Sq2 = concatenate_bins(data, 4, bins -> bins.composite_correlation[:, 3])
    expected_R, expected_ΔR = jackknife_reference((Sq, Sq0, Sq2) -> 1 - (Sq0 + Sq2) / 2 / Sq, Sq, Sq0, Sq2)
    @test R ≈ expected_R
    @test ΔR ≈ expected_ΔR
end

@testitem "MPI function of measurements returns the result on the root process" tags=[:unit] setup=[ComputeMeasurementsSetup] begin

    using MPI
    MPI.Initialized() || MPI.Init()

    # With a single MPI process using pID 2, the root process is the one with rank 0, even though pID ≠ 0.
    datafolder, data = write_bin_files()
    correlation = (name = "density", type = "TIME-DISPLACED", id_pair = (2, 1), K = (2,), l = 3)
    C, ΔC = compute_function_of_correlations(
        MPI.COMM_WORLD, f = x -> x, datafolder = datafolder, correlations = [correlation], pIDs = [2]
    )
    expected_C, expected_ΔC = compute_function_of_correlations(
        f = x -> x, datafolder = datafolder, correlations = [correlation], pIDs = 2
    )
    @test C ≈ expected_C
    @test ΔC ≈ expected_ΔC
end
