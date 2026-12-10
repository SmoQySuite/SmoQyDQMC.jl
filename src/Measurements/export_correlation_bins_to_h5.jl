@doc raw"""
    export_correlation_bins_to_h5(
        # ARGUMENTS
        comm::MPI.Comm;
        # KEYWORD ARGUMENTS
        datafolder::String,
        correlation::String,
        type::String,
        space::String,
        pIDs::Union{Vector{Int},Int} = Int[]
    )

    export_correlation_bins_to_h5(;
        # KEYWORD ARGUMENTS
        datafolder::String,
        correlation::String,
        type::String,
        space::String,
        pIDs::Union{Vector{Int},Int} = Int[]
    )

Export the binned data for a specified type of correlation to an HDF5 file living in the directory `/datafolder/type/correlation/space`.
The type of correlation function is specified by `type ∈ ("equal-time", "time-displaced", "integrated")`.
Whether the correlation function is in position or momentum space is given by `space ∈ ("momentum", "position")`.
The `pIDs` keyword specifies for which process IDs the binned correlation data is exported.
If `pIDs = Int[]`, then the binned correlation data for all process IDs is exported.
"""
function export_correlation_bins_to_h5(
    # ARGUMENTS
    comm::MPI.Comm;
    # KEYWORD ARGUMENTS
    datafolder::String,
    correlation::String,
    type::String,
    space::String,
    pIDs::Union{Vector{Int},Int} = Int[]
)

    filename = nothing
    if iszero(MPI.Comm_rank(comm))
        filename = export_correlation_bins_to_h5(
            datafolder = datafolder,
            correlation = correlation,
            type = type,
            space = space,
            pIDs = pIDs
        )
    end
    MPI.Barrier(comm)

    return filename
end

function export_correlation_bins_to_h5(;
    # KEYWORD ARGUMENTS
    datafolder::String,
    correlation::String,
    type::String,
    space::String,
    pIDs::Union{Vector{Int},Int} = Int[]
)

    # standard correlation names are lowercase, while composite correlation names are used exactly as given
    type, space = lowercase(type), lowercase(space)
    Type, Space = uppercase(type), uppercase(space)
    _check_correlation_export_arguments(datafolder, type, space)
    bin_folder = joinpath(datafolder, "bins")

    # filepath the HDF5 file will be written to
    filepath = mkpath(joinpath(datafolder, type, correlation, space))

    # correlation category
    Category = haskey(CORRELATION_FUNCTIONS, correlation) ? "STANDARD" : "COMPOSITE"

    # if single pID is being exported
    if isa(pIDs, Int)
        # construct filename for output HDF5 file
        filename = joinpath(filepath, @sprintf("%s_%s_%s_bins_pID-%d.h5", correlation, space, type))
        pIDs = [pIDs,]
    # if multiple pIDs being exported
    else
        # construct filename for output HDF5 file
        filename = joinpath(filepath, @sprintf("%s_%s_%s_bins.h5", correlation, space, type))
        # if binned data for all pIDs is being exported
        if isempty(pIDs)
            pIDs = _merged_bin_pIDs(datafolder)
        end
    end

    # HDF5 bin file names
    h5_bin_filenames = [joinpath(bin_folder, @sprintf("bins_pID-%d.h5", pID)) for pID in pIDs]

    # open all the input HDF5 bin files
    H5BinFiles = [h5open(file, "r") for file in h5_bin_filenames]

    # number of pIDs
    N_pIDs = length(pIDs)

    # open HDF5 file
    h5open(filename, "w") do file

        # record the pIDs
        attributes(file)["PIDS"] = pIDs

        # record info about measured correlation
        attributes(file)["CORRELATION"] = correlation
        attributes(file)["TYPE"] = Type
        attributes(file)["SPACE"] = Space

        # get correlation in group
        Correlation_Group_In = H5BinFiles[1]["CORRELATIONS"][Category][Type][correlation]
        
        # input correlation dataset
        Correlation_In = Correlation_Group_In[Space]

        # record ID type and pairs, which are recorded for standard correlation measurements
        if haskey(attrs(Correlation_Group_In), "ID_TYPE")
            attributes(file)["ID_TYPE"] = read_attribute(Correlation_Group_In, "ID_TYPE")
            attributes(file)["ID_PAIRS"] = read_attribute(Correlation_Group_In, "ID_PAIRS")
        end

        # make sure the binned data has the same dimensions for every pID
        in_dims = size(Correlation_In)
        for H5BinFile in H5BinFiles
            if size(H5BinFile["CORRELATIONS"][Category][Type][correlation][Space]) != in_dims
                throw(ArgumentError("The binned $correlation correlation data does not have the same dimensions for every pID."))
            end
        end

        # initialize dataset to contain binned data
        N_bins = in_dims[1]
        out_dims = (N_bins, N_pIDs, in_dims[2:end]...)
        Data = create_dataset(file, "DATA", eltype(Correlation_In), out_dims)

        # record dimensional labels of dataset
        bin_dim_labels = read_attribute(Correlation_In, "DIM_LABELS")
        attributes(Data)["DIM_LABELS"] = ["BIN", "PID", bin_dim_labels[2:end]...]        

        # get the assignment slice for dataset
        slice = tuple((1:d for d in in_dims[2:end])...)

        # iterate over process IDs
        for i in eachindex(pIDs)

            # get input correlation dataset for the current pID
            Correlation_In = H5BinFiles[i]["CORRELATIONS"][Category][Type][correlation][Space]

            # record the data
            Data[:,i,slice...] = read(Correlation_In)
        end
    end

    # close all the input HDF5 bin files
    close.(H5BinFiles)

    return filename
end

# Check the arguments specifying a correlation measurement to export.
function _check_correlation_export_arguments(datafolder::String, type::String, space::String)

    _check_datafolder(datafolder)
    if !in(type, ("equal-time", "time-displaced", "integrated"))
        throw(ArgumentError("The correlation type \"$type\" must be \"equal-time\", \"time-displaced\" or \"integrated\"."))
    end
    if !in(space, ("momentum", "position"))
        throw(ArgumentError("The space \"$space\" must be \"momentum\" or \"position\"."))
    end

    return nothing
end
