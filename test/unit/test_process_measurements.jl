@testitem "Rebinning averages consecutive bins" tags=[:unit] begin

    # a vector of 4 bins rebinned into 2 bins
    @test SmoQyDQMC.rebin([1.0, 3.0, 5.0, 9.0], 2) ≈ [2.0, 7.0]

    # a matrix is rebinned along its first dimension
    @test SmoQyDQMC.rebin([1.0 10.0; 3.0 30.0; 5.0 50.0; 9.0 90.0], 2) ≈ [2.0 20.0; 7.0 70.0]
end

@testitem "Jackknife statistics of correlation data" tags=[:unit] begin

    using Random
    using Statistics

    # Binned correlation data for two pIDs, with 4 bins each, a lattice of L = 2 unit cells
    # and 2 ID pairs, giving arrays of shape (bins, L, ID pairs), together with the binned sign.
    rng = Xoshiro(1)
    datasets = [randn(rng, ComplexF64, 4, 2, 2) for pID in 1:2]
    signs = [0.8 .+ 0.1 * randn(rng, 4) .+ 0im for pID in 1:2]

    # rebin each pID from 4 to 2 bins, then concatenate the bins of the two pIDs
    n_bins = 2
    binned_sign = vcat((SmoQyDQMC.rebin(sign, n_bins) for sign in signs)...)
    average = zeros(ComplexF64, 2, 2)
    stdev = zeros(Float64, 2, 2)
    jackknife_sample_means = (similar(binned_sign), similar(binned_sign))
    jackknife_g = similar(binned_sign)
    SmoQyDQMC._jackknife_correlation_slices!(
        average, stdev, datasets, 1, n_bins,
        binned_sign, jackknife_sample_means, jackknife_g
    )

    # Jackknife estimate of ⟨x⋅s⟩/⟨s⟩, given binned values of x⋅s and the binned sign s.
    # Each jackknife sample leaves out one bin.
    function ratio_jackknife(xs, s)
        N = length(xs)
        xs_samples = (sum(xs) .- xs) ./ (N - 1)
        s_samples = (sum(s) .- s) ./ (N - 1)
        g = xs_samples ./ s_samples
        return mean(xs) / mean(s), sqrt((N - 1) * mean(abs2.(g .- mean(g))))
    end

    # compare against the jackknife for displacement r = 1 and ID pair 2
    xs = vcat((SmoQyDQMC.rebin(dataset[:, 2, 2], n_bins) for dataset in datasets)...)
    expected_average, expected_stdev = ratio_jackknife(xs, binned_sign)
    @test average[2, 2] ≈ expected_average
    @test stdev[2, 2] ≈ expected_stdev
end

@testitem "Processing measurements rejects invalid numbers of bins" tags=[:errors] begin

    # HDF5 is loaded through SmoQyDQMC, as it is not a test dependency
    using SmoQyDQMC.HDF5

    # Merged bin files for pIDs 0 and 3, written to a temporary directory, which only record the
    # number of data bins, as the number of bins is checked before anything else is read.
    datafolder = mktempdir()
    mkdir(joinpath(datafolder, "bins"))
    for (pID, N_BINS) in ((0, 4), (3, 6))
        h5open(joinpath(datafolder, "bins", "bins_pID-$(pID).h5"), "w") do file
            attributes(file)["N_BINS"] = N_BINS
        end
    end

    # n_bins must be a factor of the number of data bins written for every pID,
    # where pID 3 is found from the bin file names even though pIDs 1 and 2 are missing
    error = try
        process_measurements(datafolder = datafolder, n_bins = 4, export_to_csv = false)
    catch e
        e
    end
    @test error isa ArgumentError
    @test occursin("pID = 3", error.msg)
    @test_throws ArgumentError process_measurements(datafolder = datafolder, n_bins = 0, export_to_csv = false)

    # at least two bins in total are needed to estimate errors
    @test_throws ArgumentError process_measurements(datafolder = datafolder, pIDs = 0, n_bins = 1, export_to_csv = false)
end
