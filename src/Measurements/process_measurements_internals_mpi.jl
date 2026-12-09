# function to process the statistics for a single pID
function _process_measurements(
    comm::MPI.Comm,
    folder::String,
    filename::String,
    pIDs::Vector{Int},
    n_bins::Union{Nothing,Int},
    rm_binned_data::Bool,
    process_global_measurements::Bool,
    process_local_measurements::Bool,
    process_all_equal_time_measurements::Bool,
    process_all_time_displaced_measurements::Bool,
    process_all_integrated_measurements::Bool,
    standard_equal_time::Vector{String},
    standard_time_displaced::Vector{String},
    standard_integrated::Vector{String},
    composite_equal_time::Vector{String},
    composite_time_displaced::Vector{String},
    composite_integrated::Vector{String}
)

    # make sure number of pIDs matches number of MPI processes
    if length(pIDs) != MPI.Comm_size(comm)
        throw(ArgumentError("The number of pIDs ($(length(pIDs))) must equal the number of MPI processes ($(MPI.Comm_size(comm)))."))
    end

    # number of pID processes
    N_pIDs = length(pIDs)

    # get MPI rank
    rank = MPI.Comm_rank(comm)

    # if is the root process
    isroot = iszero(rank)

    # get the process ID
    pID = pIDs[rank+1]

    # directory containing binned data
    bin_folder = joinpath(folder, "bins")

    # bin file for the current process
    h5_bin_filename = joinpath(bin_folder, "bins_pID-$(pID).h5")

    # get the number of bins per pID, using the number of data bins on the root process by default
    n_data_bins = h5open(file -> read_attribute(file, "N_BINS"), h5_bin_filename)
    n_bins = isnothing(n_bins) ? MPI.bcast(n_data_bins, 0, comm) : n_bins

    # Check that the binned data for each pID can be rebinned into n_bins bins. Every process learns
    # whether all the checks passed, so that they all throw the same error instead of some
    # processes waiting forever on processes that have thrown an error.
    valid_n_bins = (n_bins >= 1) && iszero(n_data_bins % n_bins)
    if !MPI.Allreduce(valid_n_bins, &, comm)
        throw(ArgumentError("The number of bins n_bins = $n_bins must be a positive factor of the number of data bins written for every pID."))
    end

    # calculate total number bins across all pIDs
    N_bins = n_bins * N_pIDs

    # Check that there are enough bins in total to estimate errors.
    if N_bins <= 1
        throw(ArgumentError("The total number of bins is $N_bins, so measurement errors cannot be estimated; at least two bins are required."))
    end

    # open output HDF5 stats file if root process,
    # after the checks so that no files are left open if they fail
    h5_stats_filename = joinpath(folder, filename)
    H5StatsFile = isroot ? h5open(h5_stats_filename, "w") : nothing

    # open bin file
    H5BinFile = h5open(h5_bin_filename, "r")

    # get all equal-time correlations if necessary
    if process_all_equal_time_measurements
        standard_equal_time  = keys(H5BinFile["CORRELATIONS/STANDARD/EQUAL-TIME"])
        composite_equal_time = keys(H5BinFile["CORRELATIONS/COMPOSITE/EQUAL-TIME"])
    end

    # get all time-displaced correlations if necessary
    if process_all_time_displaced_measurements
        standard_time_displaced = keys(H5BinFile["CORRELATIONS/STANDARD/TIME-DISPLACED"])
        composite_time_displaced = keys(H5BinFile["CORRELATIONS/COMPOSITE/TIME-DISPLACED"])
    end

    # get all integrated correlations if necessary
    if process_all_integrated_measurements
        standard_integrated  = keys(H5BinFile["CORRELATIONS/STANDARD/INTEGRATED"])
        composite_integrated = keys(H5BinFile["CORRELATIONS/COMPOSITE/INTEGRATED"])
    end

    # allocate HDF5 stats file if root process
    if isroot
        allocate_stats_file!(
            H5StatsFile, H5BinFile,
            process_global_measurements, process_local_measurements,
            standard_equal_time, standard_time_displaced, standard_integrated,
            composite_equal_time, composite_time_displaced, composite_integrated
        )

        # record pIDs associated with stats HDF5 files
        attributes(H5StatsFile)["PIDS"] = pIDs
    end
    MPI.Barrier(comm)

    # get system size and inverse temperature
    N_orbitals = read_attribute(H5BinFile, "N_ORBITALS")
    β = read_attribute(H5BinFile, "BETA")
    Δτ = read_attribute(H5BinFile, "DELTA_TAU")
    Lτ = read_attribute(H5BinFile, "L_TAU")

    # record metadata about stats
    if isroot
        # record metadata about stats to computes
        attributes(H5StatsFile)["BETA"] = β
        attributes(H5StatsFile)["DELTA_TAU"] = Δτ
        attributes(H5StatsFile)["L_TAU"] = Lτ
        attributes(H5StatsFile)["N_ORBITALS"] = N_orbitals
        attributes(H5StatsFile)["N_BINS"] = N_bins
    end

    # calculate the binned average sign for each HDF5 containing binned data
    binned_sign = MPI.gather(rebin(read(H5BinFile["GLOBAL/sgn"]), n_bins), comm)

    # if root process
    if isroot

        # joint all the binned sign data together
        binned_sign = vcat(binned_sign...)

        # preallocate arrays for jackknife
        jackknife_sample_means = (similar(binned_sign), similar(binned_sign))
        jackknife_g = similar(binned_sign)

        # type of reported mean and standard deviations
        T_mean = eltype(binned_sign)
        T_std = real(T_mean)

        # get the output global measurement stats group
        Global_Out = H5StatsFile["GLOBAL"]

    # default values if not root process
    else

        # set defaults to nothing for jackknife arrays
        jackknife_sample_means, jackknife_g = nothing, nothing
    end

    # get the input global measurements group
    Global_In = H5BinFile["GLOBAL"]

    # global measurements to process, which is the same on every process
    global_keys = process_global_measurements ? keys(Global_In) : String[]

    # iterate over global measurements
    for key in global_keys
        # read in the global measurement bins for the current pID and rebin it
        binned_vals = MPI.gather(rebin(read(Global_In[key]), n_bins), comm)
        # if root process
        if isroot
            # concatenate all the data together
            binned_vals = vcat(binned_vals...)
            # if a global measurement does not require re-weighting
            if startswith(key,"sgn") || startswith(key,"log") || startswith(key,"action") || startswith(key,"chemical_potential")
                avg = mean(binned_vals)
                stdev = stdm(binned_vals, avg) / sqrt(N_bins)
            # if a global measurement requires re-weighting
            else
                avg, stdev = jackknife(
                    /, binned_vals, binned_sign;
                    jackknife_sample_means, jackknife_g
                )
            end
            # record the global measurement stats
            Global_Out[key]["MEAN"] = avg
            Global_Out[key]["STD"] = stdev
        end
    end

    # calculate the compressibility
    if process_global_measurements
        n̄ = rebin(read(Global_In["density"]), n_bins)
        N² = rebin(read(Global_In["Nsqrd"]), n_bins)
        n̄ = MPI.gather(n̄, comm)
        N² = MPI.gather(N², comm)
        if isroot
            n̄ = vcat(n̄...)
            N² = vcat(N²...)
            S = binned_sign
            κ, Δκ = jackknife(
                (n̄, N̄², S̄) -> (β/N_orbitals)*(N̄²/S̄ - (N_orbitals*n̄/S̄)^2),
                n̄, N², S
            )
            Compressibility = create_group(Global_Out, "compressibility")
            Compressibility["MEAN"] = κ
            Compressibility["STD"] = Δκ
        end
    end

    # get the output local measurement group
    Local_Out = isroot ? H5StatsFile["LOCAL"] : nothing

    # get the input local measurements group
    Local_In = H5BinFile["LOCAL"]

    # local measurements to process, which is the same on every process
    local_keys = process_local_measurements ? keys(Local_In) : String[]

    # iterate over local measurements
    for key in local_keys
        # get the input measurement bins dataset
        Measurement_In = Local_In[key]
        # gather rebinned measurement data
        data = MPI.gather(rebin(read(Measurement_In), n_bins), comm)
        # if root process
        if isroot
            # concatenate all the gathered data across pIDs
            data = vcat(data...)
            # number of IDs associated with local measurement
            N_IDs = size(data, 2)
            # allocate array to contain stats
            average = zeros(T_mean, N_IDs)
            stdev = zeros(T_std, N_IDs)
            # iterate over IDs associated with Local Measurement
            for ID in 1:N_IDs
                # perform jackknife reweighting to calculate stats
                average[ID], stdev[ID] = jackknife(
                    /, view(data, :, ID), binned_sign;
                    jackknife_sample_means, jackknife_g
                )
            end
            # record the local measurement stats
            Measurement_Out = Local_Out[key]
            Measurement_Out["MEAN"] = average
            Measurement_Out["STD"] = stdev
        end
    end

    # process standard equal-time correlations
    process_correlations!(
        comm, H5StatsFile, H5BinFile,
        "STANDARD", "EQUAL-TIME",
        standard_equal_time, n_bins,
        binned_sign, jackknife_sample_means, jackknife_g
    )

    # process standard time-displaced correlations
    process_correlations!(
        comm, H5StatsFile, H5BinFile,
        "STANDARD", "TIME-DISPLACED",
        standard_time_displaced, n_bins,
        binned_sign, jackknife_sample_means, jackknife_g
    )

    # process standard INTEGRATED correlations
    process_correlations!(
        comm, H5StatsFile, H5BinFile,
        "STANDARD", "INTEGRATED",
        standard_integrated, n_bins,
        binned_sign, jackknife_sample_means, jackknife_g
    )

    # process composite equal-time correlations
    process_correlations!(
        comm, H5StatsFile, H5BinFile,
        "COMPOSITE", "EQUAL-TIME",
        composite_equal_time, n_bins,
        binned_sign, jackknife_sample_means, jackknife_g
    )

    # process composite time-displaced correlations
    process_correlations!(
        comm, H5StatsFile, H5BinFile,
        "COMPOSITE", "TIME-DISPLACED",
        composite_time_displaced, n_bins,
        binned_sign, jackknife_sample_means, jackknife_g
    )

    # process composite INTEGRATED correlations
    process_correlations!(
        comm, H5StatsFile, H5BinFile,
        "COMPOSITE", "INTEGRATED",
        composite_integrated, n_bins,
        binned_sign, jackknife_sample_means, jackknife_g
    )

    # close the HDF5 bin file
    close(H5BinFile)

    # close HDF5 stats file
    if isroot
        close(H5StatsFile)
    end

    # delete HDF5 files containing binned data
    if rm_binned_data
        rm_bins(comm, folder)
    end

    return h5_stats_filename
end

function process_correlations!(
    comm::MPI.Comm,
    H5StatsFile::Union{HDF5.File,Nothing},
    H5BinFile::HDF5.File,
    correlation_group::String,
    correlation_type::String,
    correlations::Vector{String},
    n_bins::Int,
    binned_sign,
    jackknife_sample_means,
    jackknife_g
)

    # get current MPI rank
    rank = MPI.Comm_rank(comm)
    # get input and output groups containing correlation type
    Correlations_In = H5BinFile["CORRELATIONS"][correlation_group][correlation_type]
    Correlations_Out = isnothing(H5StatsFile) ? nothing : H5StatsFile["CORRELATIONS"][correlation_group][correlation_type]
    # iterate over correlations
    for key in correlations
        # input correlations
        Correlation_In = Correlations_In[key]
        Position_In = Correlation_In["POSITION"]
        Momentum_In = Correlation_In["MOMENTUM"]
        # get dimensions of output correlation group
        dims = size(Position_In)
        # initialize array to contain stats
        T = iszero(rank) ? real(eltype(binned_sign)) : nothing
        average = iszero(rank) ? zeros(Complex{T}, dims[2:end]) : nothing
        stdev = iszero(rank) ? zeros(T, dims[2:end]) : nothing
        # number of spatial dimensions of lattice
        D = length(dims) - 1 - Int("STANDARD" == correlation_group) - Int("TIME-DISPLACED" == correlation_type)
        # get extent of lattice size
        L = dims[2:D+1]
        # get index range associated with lattice size
        Ls = tuple((1:l for l in L)...)
        # iterate over imaginary-time slice and ID pairs when relevant
        for n in CartesianIndices(dims[D+2:end])
            # read in and rebin the position data
            data = rebin(Position_In[:,Ls...,n.I...], n_bins)
            # gather all the data into the root process
            data = MPI.gather(data, comm)
            # if root process
            if iszero(rank)
                # concatenate the bins from each pID together
                data = vcat(data...)
                # iterate over displacement vectors
                for c in CartesianIndices(L)
                    # perform jackknife reweighting
                    average[c.I..., n.I...], stdev[c.I..., n.I...] = jackknife(
                        /, view(data, :, c.I...), binned_sign;
                        jackknife_sample_means, jackknife_g
                    )
                end
            end
        end
        # record the position space correlation stats
        if iszero(rank)
            Correlations_Out[key]["POSITION"]["MEAN"] = average
            Correlations_Out[key]["POSITION"]["STD"] = stdev
        end
        # iterate over imaginary-time slice and ID pairs if relevant
        for n in CartesianIndices(dims[D+2:end])
            # read in and rebin the momentum data
            data = rebin(Momentum_In[:,Ls...,n.I...], n_bins)
            # gather all the data into the root process
            data = MPI.gather(data, comm)
            # if root process
            if iszero(rank)
                # concatenate the bins from each pID together
                data = vcat(data...)
                # iterate over displacement vectors
                for c in CartesianIndices(L)
                    # perform jackknife reweighting
                    average[c.I..., n.I...], stdev[c.I..., n.I...] = jackknife(
                        /, view(data, :, c.I...), binned_sign;
                        jackknife_sample_means, jackknife_g
                    )
                end
            end
        end
        # record the momentum space correlation stats
        if iszero(rank)
            Correlations_Out[key]["MOMENTUM"]["MEAN"] = average
            Correlations_Out[key]["MOMENTUM"]["STD"] = stdev
        end
    end

    return nothing
end