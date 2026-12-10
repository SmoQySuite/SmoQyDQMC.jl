@doc raw"""
    FermionPathIntegral{H<:Number, T<:Number, U<:Number, R<:AbstractFloat}

A type (mutable struct) to represent a fermion path integral. In particular, this type contains the information required to reconstruct
the diagonal on-site energy matrices ``V_l`` and hopping matrices ``K_l`` for each imaginary time
slice ``l \in [1, L_\tau],`` where ``\tau = \Delta\tau \cdot l`` and ``\beta = \Delta\tau \cdot L_\tau.``

# Types

- `H<:Number`: ``H_l = (K_l + V_l)`` Hamiltonian matrix element type.
- `T<:Number`: ``K_l`` kinetic energy matrix element type.
- `U<:Number`: ``V_l`` potential energy matrix element type.
- `R<:AbstractFloat`: Real number type.

# Fields

- `β::R`: Inverse temperature.
- `Δτ::R`: Discretization in imaginary time.
- `Lτ::Int`: Length of the imaginary time axis.
- `N::Int`: Number of orbitals in the lattice.
- `neighbor_table::Matrix{Int}`: Neighbor table for each pair of orbitals in the lattice connected by a hopping.
- `t::Matrix{T}`: Hopping amplitudes for imaginary-time slice ``l`` are stored in `t[:,l]`.
- `V::Matrix{U}`: The diagonal on-site energy matrices ``V_l`` for imaginary-time slice ``l`` are stored in `V[:,l]`.
- `K::Matrix{T}`: Used to construct hopping matrix to calculate exponentiated hopping matrix if checkerboard approximation is not being used.
- `Sb::H`: Keeps track of total bosonic action associated with fermionic path integral.
- `eigen_ws::HermitianEigenWs{T,Matrix{T},R}`: For calculating eigenvalues and eigenvectors of `K` while avoiding dynamic memory allocations.
- `u::Matrix{H}`: Temporary matrix to avoid dynamic allocation when performing local updates.
- `v::Matrix{H}`: Temporary matrix to avoid dynamic allocation when performing local updates.
- `hopping_slices::Vector{UnitRange{Int}}`: The columns of `neighbor_table` corresponding to each hopping ID.
- `checkerboard_neighbors::Vector{Int}`: The columns of `neighbor_table` whose hoppings are represented by the checkerboard approximation when using mixed propagators.
- `t_checkerboard_scratch::Vector{T}`: Scratch space that the hoppings `t[checkerboard_neighbors,l]` for an imaginary-time slice ``l`` are copied into
  when updating the checkerboard part of a mixed propagator. The current hoppings are always stored in `t`.
- `dense_neighbors::Vector{Int}`: The columns of `neighbor_table` whose hoppings are exponentiated exactly as a dense matrix when using mixed propagators.
- `t_dense_cache::Matrix{T}`: A record for each imaginary-time slice ``l``, stored in `t_dense_cache[:,l]`, of the hoppings `t[dense_neighbors,l]` used
  the last time the dense part of the mixed propagator for that slice was calculated, so that the dense exponentiated hopping matrix is only recalculated when these hoppings change.
"""
mutable struct FermionPathIntegral{H<:Number, T<:Number, U<:Number, R<:AbstractFloat}

    β::R

    Δτ::R

    Lτ::Int

    N::Int

    neighbor_table::Matrix{Int}

    t::Matrix{T}

    V::Matrix{U}

    K::Matrix{T}

    Sb::H

    eigen_ws::HermitianEigenWs{T,Matrix{T},R}

    u::Matrix{H}

    v::Matrix{H}

    hopping_slices::Vector{UnitRange{Int}}

    checkerboard_neighbors::Vector{Int}

    t_checkerboard_scratch::Vector{T}

    dense_neighbors::Vector{Int}

    t_dense_cache::Matrix{T}
end


@doc raw"""
    FermionPathIntegral(;
        # KEYWORD ARGUMENTS
        tight_binding_parameters::TightBindingParameters{T,R},
        β::R, Δτ::R,
        forced_complex_kinetic::Bool = false,
        forced_complex_potential::Bool = false
    ) where {T<:Number, R<:AbstractFloat}

Initialize an instance of [`FermionPathIntegral`](@ref) given an instance of [`TightBindingParameters`](@ref).

If `forced_complex_kinetic = true`, then the off-diagonal kinetic energy matrices ``K_l`` are assumed to be complex,
otherwise the matrix element type is inferred.

If `forced_complex_potential = true`, then the diagonal potential energy matrices ``V_l`` are assumed to be complex,
otherwise the matrix element type is inferred.
"""
function FermionPathIntegral(;
    # KEYWORD ARGUMENTS
    tight_binding_parameters::TightBindingParameters{T,R},
    β::R, Δτ::R,
    forced_complex_kinetic::Bool = false,
    forced_complex_potential::Bool = false
) where {T<:Number, R<:AbstractFloat}

    # rename for convenience
    tbp = tight_binding_parameters
    
    (; ϵ, neighbor_table) = tbp

    # type of kinetic energy matrix
    Tk = forced_complex_kinetic ? Complex{R} : T

    # type of potential energy matrix
    Tv = forced_complex_potential ? Complex{R} : R

    # type of eventual green's function matrix elements
    H = (Tk <: Complex || Tv <: Complex) ? Complex{R} : R

    # initialize bosonic phase factor to unit
    Sb = zero(H)

    # evaluate length of imaginary time axis
    Lτ = eval_length_imaginary_axis(β, Δτ)

    # get number of orbitals in lattice
    Nsites = length(ϵ)

    # number of pairs of neighboring orbitals connected by a bond in the lattice
    Nneighbors = size(neighbor_table, 2)

    # initialize hoppings to zero
    t = zeros(Tk, Nneighbors, Lτ)

    # set the value of the hopping for each imaginary time slice based on the
    # non-interacting tight binding model parameters
    for l in axes(t, 2)
        @views @. t[:,l] = tbp.t
    end

    # initialize diagonal on-site energy matrix
    V = zeros(Tv, Nsites, Lτ)

    # set the value on-site energy for each imaginary time slice based on the
    # non-interacting tight-binding model parameters
    for l in axes(V, 2)
        @views @. V[:,l] = tbp.ϵ - tbp.μ
    end

    # initialize hopping matrix
    K = zeros(Tk, Nsites, Nsites)

    # initialize workspace for calculating eigenvalue and eigenvector of K while avoid allocations
    eigen_ws = HermitianEigenWs(K, vecs=true)

    # allocate temporary vectors
    u = zeros(H, Nsites, 2)
    v = zeros(H, Nsites, 2)

    # columns of the neighbor table corresponding to each hopping ID
    hopping_slices = copy(tbp.hopping_slices)

    # The split of the hoppings into a checkerboard and a dense part, which is only used by mixed propagators,
    # is set when mixed propagators are initialized by `initialize_propagators`.
    checkerboard_neighbors = Int[]
    t_checkerboard_scratch = Tk[]
    dense_neighbors = Int[]
    t_dense_cache = Matrix{Tk}(undef, 0, Lτ)

    return FermionPathIntegral{H,Tk,Tv,R}(
        β, Δτ, Lτ, Nsites, neighbor_table, t, V, K, Sb, eigen_ws, u, v,
        hopping_slices, checkerboard_neighbors, t_checkerboard_scratch, dense_neighbors, t_dense_cache
    )
end


@doc raw"""
    initialize_propagators(
        # ARGUMENTS
        fermion_path_integral::FermionPathIntegral;
        # KEYWORD ARGUMENTS
        symmetric::Bool,
        checkerboard::Union{Bool, Vector{Int}}
    )

Initialize a propagator for each imaginary time slice, returning a vector of type `Vector{<:AbstractPropagator{T,E}}`.

If `symmetric = true`, then the propagators are defined using the symmetric Trotter decomposition
``B_l = e^{-\Delta\tau K_l/2} e^{-\Delta\tau V_l} [e^{-\Delta\tau K_l/2}]^\dagger``, otherwise the asymmetric decomposition
``B_l = e^{-\Delta\tau V_l} e^{-\Delta\tau K_l}`` is used.

The `checkerboard` keyword argument determines how the exponentiated hopping matrix is represented:

- `checkerboard = false`: The hopping matrix is exponentiated exactly as a dense matrix.
- `checkerboard = true`: The exponentiated hopping matrix is represented by the checkerboard approximation.
- `checkerboard = [hopping IDs...]`: Mixed propagators are used, where the hoppings with the listed hopping IDs are represented by the
  checkerboard approximation, and all other hoppings are exponentiated exactly as a dense matrix. If no hopping IDs are listed, this is the same as
  `checkerboard = false`, and if every hopping ID is listed, this is the same as `checkerboard = true`.

Mixed propagators are useful when some hoppings change during the simulation, such as hoppings modulated by an SSH electron-phonon coupling,
while others do not. Representing the changing hoppings with the checkerboard approximation makes them cheap to update,
while the dense exponentiated matrix for the remaining hoppings is only recalculated when they change.
Note that the split of the hoppings used by mixed propagators is recorded in `fermion_path_integral`, so each
[`FermionPathIntegral`](@ref) should only be used with one vector of mixed propagators.
"""
function initialize_propagators(
    # ARGUMENTS
    fermion_path_integral::FermionPathIntegral;
    # KEYWORD ARGUMENTS
    symmetric::Bool,
    checkerboard::Union{Bool, Vector{Int}}
)

    B = allocate_propagators(fermion_path_integral, symmetric=symmetric, checkerboard=checkerboard)
    calculate_propagators!(B, fermion_path_integral, calculate_exp_K=true, calculate_exp_V=true)

    return B
end

# allocate the propagators for each imaginary-time slice
function allocate_propagators(
    fpi::FermionPathIntegral;
    symmetric::Bool,
    checkerboard::Union{Bool, Vector{Int}}
)

    # if hopping IDs are passed, determine whether exact, checkerboard or mixed propagators are needed
    if isa(checkerboard, Vector{Int})
        checkerboard_hopping_ids = checkerboard
        _check_checkerboard_hopping_ids(fpi, checkerboard_hopping_ids)
        if isempty(checkerboard_hopping_ids)
            checkerboard = false
        elseif length(checkerboard_hopping_ids) == length(fpi.hopping_slices)
            checkerboard = true
        else
            checkerboard = checkerboard_hopping_ids
        end
    end

    # initialize mixed propagators, with the hoppings for the passed hopping IDs represented by the checkerboard approximation
    if isa(checkerboard, Vector{Int})

        _set_mixed_hoppings!(fpi, checkerboard)
        if symmetric
            B = _allocate_symmetric_mixed_propagators(fpi)
        else
            B = _allocate_asymmetric_mixed_propagators(fpi)
        end

    # initialize symmetric propagators using the checkerboard approximation
    elseif symmetric && checkerboard

        B = _allocate_symmetric_checkerboard_propagators(fpi)

    # initialize symmetric propagators using the exactly exponentiated hopping matrix
    elseif symmetric && !checkerboard

        B = _allocate_symmetric_exact_propagators(fpi)

    # initialize asymmetric propagators using the checkerboard approximation
    elseif !symmetric && checkerboard

        B = _allocate_asymmetric_checkerboard_propagators(fpi)

    # initialize asymmetric propagators using the exactly exponentiated hopping matrix
    else

        B = _allocate_asymmetric_exact_propagators(fpi)
    end

    return B
end

# check that the hopping IDs to represent by the checkerboard approximation are valid
function _check_checkerboard_hopping_ids(fpi::FermionPathIntegral, checkerboard_hopping_ids::Vector{Int})

    N_hopping_ids = length(fpi.hopping_slices)
    for hopping_id in checkerboard_hopping_ids
        if !(1 <= hopping_id <= N_hopping_ids)
            throw(ArgumentError("The hopping ID $hopping_id passed in `checkerboard` is not in the range 1:$N_hopping_ids of defined hopping IDs."))
        end
    end
    if !allunique(checkerboard_hopping_ids)
        throw(ArgumentError("The hopping IDs passed in `checkerboard` must be unique, but $checkerboard_hopping_ids were passed."))
    end

    return nothing
end

# record the split of the hoppings into those represented by the checkerboard approximation,
# given by the hopping IDs `checkerboard_hopping_ids`, and those exponentiated exactly as a dense matrix
function _set_mixed_hoppings!(fpi::FermionPathIntegral{H,T}, checkerboard_hopping_ids::Vector{Int}) where {H,T}

    (; hopping_slices, neighbor_table, Lτ) = fpi

    # columns of the neighbor table for the hoppings represented by the checkerboard approximation
    checkerboard_neighbors = Int[]
    for hopping_id in sort(checkerboard_hopping_ids)
        append!(checkerboard_neighbors, hopping_slices[hopping_id])
    end

    # columns of the neighbor table for the remaining hoppings, which are exponentiated as a dense matrix
    dense_neighbors = setdiff(axes(neighbor_table, 2), checkerboard_neighbors)

    fpi.checkerboard_neighbors = checkerboard_neighbors
    fpi.t_checkerboard_scratch = zeros(T, length(checkerboard_neighbors))
    fpi.dense_neighbors = dense_neighbors

    # The dense hoppings last used to calculate the dense exponentiated hopping matrix for each imaginary-time slice,
    # initialized to NaN so that the dense exponentiated hopping matrices are calculated the first time.
    fpi.t_dense_cache = fill(T(NaN), length(dense_neighbors), Lτ)

    return nothing
end

# allocate symmetric propagators with exactly exponentiated hopping matrix
function _allocate_symmetric_exact_propagators(fpi::FermionPathIntegral{H,T,U,R}) where {H,T,U,R}

    (; Lτ, N) = fpi

    # initialize vector of propagators
    B = SymExactPropagator{T,U}[]

    # iterate over imaginary time slice
    for l in 1:Lτ

        # allocate propagator for the current imaginary time slice
        expmΔτKo2_l = Matrix{T}(I, N, N)
        exppΔτKo2_l = Matrix{T}(I, N, N)
        expmΔτV_l = ones(U, N)
        B_l = SymExactPropagator{T,U}(expmΔτV_l, expmΔτKo2_l, exppΔτKo2_l)
        push!(B, B_l)
    end

    return B
end

# allocate asymmetric propagators with exactly exponentiated hopping matrix
function _allocate_asymmetric_exact_propagators(fpi::FermionPathIntegral{H,T,U,R}) where {H,T,U,R}

    (; Lτ, N) = fpi

    # initialize vector of propagators
    B = AsymExactPropagator{T,U}[]

    # iterate over imaginary time slice
    for l in 1:Lτ

        # allocate propagator for the current imaginary time slice
        expmΔτK_l = Matrix{T}(I, N, N)
        exppΔτK_l = Matrix{T}(I, N, N)
        expmΔτV_l = ones(U, N)
        B_l = AsymExactPropagator{T,U}(expmΔτV_l, expmΔτK_l, exppΔτK_l)
        push!(B, B_l)
    end

    return B
end

# allocate symmetric checkerboard propagators
function _allocate_symmetric_checkerboard_propagators(fpi::FermionPathIntegral{H,T,U,R}) where {H,T,U,R}

    (; Δτ, Lτ, N, neighbor_table) = fpi

    # initialize vector of propagators
    B = SymChkbrdPropagator{T,U}[]

    # get the number of neighbors
    Nneighbors = size(neighbor_table, 2)

    # initialize vector of zero hoppings
    t = zeros(T, Nneighbors)

    # initialize identity checkerboard matrix
    expnΔτKo2 = CheckerboardMatrix(neighbor_table, t, Δτ/2, Nsites = N)

    # iterate of imaginary time slices
    for l in 1:Lτ

        # allocate propagator for current imaginary time slice
        expmΔτKo2_l = CheckerboardMatrix(expnΔτKo2, new_matrix=true)
        expmΔτV_l = ones(U, N)
        B_l = SymChkbrdPropagator{T,U}(expmΔτV_l, expmΔτKo2_l)
        push!(B, B_l)
    end

    return B
end

# allocate asymmetric checkerboard propagators
function _allocate_asymmetric_checkerboard_propagators(fpi::FermionPathIntegral{H,T,U,R}) where {H,T,U,R}

    (; Δτ, Lτ, N, neighbor_table) = fpi

    # initialize vector of propagators
    B = AsymChkbrdPropagator{T,U}[]

    # get the number of neighbors
    Nneighbors = size(neighbor_table, 2)

    # initialize vector of zero hoppings
    t = zeros(T, Nneighbors)

    # initialize identity checkerboard matrix
    expnΔτK = CheckerboardMatrix(neighbor_table, t, Δτ, Nsites = N)

    # iterate of imaginary time slices
    for l in 1:Lτ

        # allocate propagator for current imaginary time slice
        expmΔτK_l = CheckerboardMatrix(expnΔτK, new_matrix=true)
        expmΔτV_l = ones(U, N)
        B_l = AsymChkbrdPropagator{T,U}(expmΔτV_l, expmΔτK_l)
        push!(B, B_l)
    end

    return B
end


# allocate symmetric mixed propagators
function _allocate_symmetric_mixed_propagators(fpi::FermionPathIntegral{H,T,U,R}) where {H,T,U,R}

    (; Δτ, Lτ, N, neighbor_table, checkerboard_neighbors) = fpi

    # initialize vector of propagators
    B = SymMixedPropagator{T,U}[]

    # initialize identity checkerboard matrix for the hoppings represented by the checkerboard approximation
    t = zeros(T, length(checkerboard_neighbors))
    expnΔτKo2c = CheckerboardMatrix(neighbor_table[:, checkerboard_neighbors], t, Δτ/2, Nsites = N)

    # iterate of imaginary time slices
    for l in 1:Lτ

        # allocate propagator for current imaginary time slice
        expmΔτKo2c_l = CheckerboardMatrix(expnΔτKo2c, new_matrix=true)
        expmΔτKo2d_l = Matrix{T}(I, N, N)
        exppΔτKo2d_l = Matrix{T}(I, N, N)
        expmΔτV_l = ones(U, N)
        B_l = SymMixedPropagator{T,U}(expmΔτV_l, expmΔτKo2c_l, expmΔτKo2d_l, exppΔτKo2d_l)
        push!(B, B_l)
    end

    return B
end

# allocate asymmetric mixed propagators
function _allocate_asymmetric_mixed_propagators(fpi::FermionPathIntegral{H,T,U,R}) where {H,T,U,R}

    (; Δτ, Lτ, N, neighbor_table, checkerboard_neighbors) = fpi

    # initialize vector of propagators
    B = AsymMixedPropagator{T,U}[]

    # initialize identity checkerboard matrix for the hoppings represented by the checkerboard approximation
    t = zeros(T, length(checkerboard_neighbors))
    expnΔτKc = CheckerboardMatrix(neighbor_table[:, checkerboard_neighbors], t, Δτ, Nsites = N)

    # iterate of imaginary time slices
    for l in 1:Lτ

        # allocate propagator for current imaginary time slice
        expmΔτKc_l = CheckerboardMatrix(expnΔτKc, new_matrix=true)
        expmΔτKd_l = Matrix{T}(I, N, N)
        exppΔτKd_l = Matrix{T}(I, N, N)
        expmΔτV_l = ones(U, N)
        B_l = AsymMixedPropagator{T,U}(expmΔτV_l, expmΔτKc_l, expmΔτKd_l, exppΔτKd_l)
        push!(B, B_l)
    end

    return B
end

@doc raw"""
    calculate_propagators!(
        # ARGUMENTS
        B::Vector{P},
        fpi::FermionPathIntegral;
        # KEYWORD ARGUMENTS
        calculate_exp_V::Bool,
        calculate_exp_K::Bool
    ) where {P<:AbstractPropagator}

Calculate the propagator matrices ``B_l``, given by `B[l]`, for all imaginary time slices ``\tau = \Delta\tau \cdot l.``
If `calculate_exp_V = true`, then calculate the diagonal exponentiated on-site energy matrices.
If `calculate_exp_K = true`, then calculate the exponentiated hopping matrices.
"""
function calculate_propagators!(
    # ARGUMENTS
    B::Vector{P},
    fpi::FermionPathIntegral;
    # KEYWORD ARGUMENTS
    calculate_exp_V::Bool,
    calculate_exp_K::Bool
) where {P<:AbstractPropagator}

    # iterate over imaginary time slices
    for l in eachindex(B)

        # calculate propagator for current imaginary time slice τ=Δτ⋅l
        calculate_propagator!(B[l], fpi, l, calculate_exp_V=calculate_exp_V, calculate_exp_K=calculate_exp_K)
    end

    return nothing
end

@doc raw"""
    calculate_propagator!(
        # ARGUMENTS
        B::P,
        fpi::FermionPathIntegral{H,T,U},
        l::Int;
        # KEYWORD ARGUMENTS
        calculate_exp_V::Bool,
        calculate_exp_K::Bool
    ) where {H<:Number, T<:Number, U<:Number, P<:AbstractPropagator{T,U}}

Calculate the propagator matrix ``B_l`` for imaginary time slice ``\tau = \Delta\tau \cdot l.``
If `calculate_exp_V = true`, then calculate the diagonal exponentiated on-site energy matrix.
If `calculate_exp_K = true`, then calculate the exponentiated hopping matrix.
"""
function calculate_propagator!(
    # ARGUMENTS
    B::P,
    fpi::FermionPathIntegral{H,T,U},
    l::Int;
    # KEYWORD ARGUMENTS
    calculate_exp_V::Bool,
    calculate_exp_K::Bool
) where {H<:Number, T<:Number, U<:Number, P<:AbstractPropagator{T,U}}

    # calculate exponentiated on-site energy matrix exp(-Δτ⋅V[l])
    if calculate_exp_V
        calculate_exp_V!(B, fpi, l)
    end

    # calculate exponentiated hopping matrix exp(-Δτ⋅K[l]) or exp(-Δτ/2⋅K[l])
    if calculate_exp_K
        calculate_exp_K!(B, fpi, l)
    end

    return nothing
end


# calculate exponentiated potential energy matrices for vector of propagators
function calculate_exp_V!(
    B::Vector{P},
    fpi::FermionPathIntegral{H,T,U}
) where {H, T, U, P<:AbstractPropagator{T,U}}

    # iterate over imaginary time slices
    for l in eachindex(B)

        # calculate exponentiated diagonal on-site energy matrix for imaginary time slice τ=Δτ⋅l
        calculate_exp_V!(B[l], fpi, l)
    end

    return nothing
end

# calculate exponentiated potential energy matrix for propagator for l'th imaginary time slice
function calculate_exp_V!(
    B::AbstractPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    @views @. B.expmΔτV = exp(-fpi.Δτ * fpi.V[:,l])

    return nothing
end


# calculate exponentiated hopping matrices for vector of propagators
function calculate_exp_K!(
    B::Vector{P},
    fpi::FermionPathIntegral{H,T,U}
) where {H, T, U, P<:AbstractPropagator{T,U}}

    # iterate over imaginary time slices
    for l in eachindex(B)

        # calculate exponentiated hopping matrix for imaginary time slice τ=Δτ⋅l
        calculate_exp_K!(B[l], fpi, l)
    end

    return nothing
end

# calculate exponentiated hopping matrix for propagator for l'th imaginary time slice
function calculate_exp_K!(
    B::AbstractPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    _calculate_exp_K!(B, fpi, l)

    return nothing
end

# calculate exponentiated hopping matrix for imaginary time slice l
function _calculate_exp_K!(
    B::SymExactPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    (; expmΔτKo2, exppΔτKo2) = B
    (; Δτ, K, neighbor_table, eigen_ws) = fpi

    # get hopping energies for imaginary time slice τ=Δτ⋅l
    t = @view fpi.t[:,l]

    # build the hopping matrix
    build_hopping_matrix!(K, neighbor_table, t)

    # calculate exponentiated hopping matrices
    exp!(expmΔτKo2, exppΔτKo2, K, -Δτ/2, workspace = eigen_ws, tol = 1e-9)

    return nothing
end

# calculate exponentiated hopping matrix for imaginary time slice l
function _calculate_exp_K!(
    B::AsymExactPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    (; expmΔτK, exppΔτK) = B
    (; Δτ, K, neighbor_table, eigen_ws) = fpi

    # get hopping energies for imaginary time slice τ=Δτ⋅l
    t = @view fpi.t[:,l]

    # build the hopping matrix
    build_hopping_matrix!(K, neighbor_table, t)

    # calculate exponentiated hopping matrices
    exp!(expmΔτK, exppΔτK, K, -Δτ, workspace = eigen_ws, tol = 1e-9)

    return nothing
end

# calculate checkerboard approximation for imaginary time slice l
function _calculate_exp_K!(
    B::SymChkbrdPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    (; expmΔτKo2) = B
    (; Δτ) = fpi

    # get hopping energies for imaginary time slice τ=Δτ⋅l
    t = @view fpi.t[:,l]

    # update checkerboard factorization
    Checkerboard.update!(expmΔτKo2, t, Δτ/2)

    return nothing
end

# calculate checkerboard approximation for imaginary time slice l
function _calculate_exp_K!(
    B::AsymChkbrdPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    (; expmΔτK) = B
    (; Δτ) = fpi

    # get hopping energies for imaginary time slice τ=Δτ⋅l
    t = @view fpi.t[:,l]

    # update checkerboard factorization
    Checkerboard.update!(expmΔτK, t, Δτ)

    return nothing
end

# calculate the mixed exponentiated hopping matrix for imaginary time slice l
function _calculate_exp_K!(
    B::SymMixedPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    (; expmΔτKo2c, expmΔτKo2d, exppΔτKo2d) = B
    (; Δτ, checkerboard_neighbors, t_checkerboard_scratch) = fpi

    # update checkerboard factorization for the hoppings represented by the checkerboard approximation,
    # first copying the hoppings into a contiguous vector to avoid dynamic memory allocations
    @views @. t_checkerboard_scratch = fpi.t[checkerboard_neighbors, l]
    Checkerboard.update!(expmΔτKo2c, t_checkerboard_scratch, Δτ/2)

    # calculate the dense exponentiated hopping matrices if the dense hoppings changed
    _calculate_dense_exp_K!(expmΔτKo2d, exppΔτKo2d, fpi, l, Δτ/2)

    return nothing
end

# calculate the mixed exponentiated hopping matrix for imaginary time slice l
function _calculate_exp_K!(
    B::AsymMixedPropagator{T,U},
    fpi::FermionPathIntegral{H,T,U},
    l::Int
) where {H, T, U}

    (; expmΔτKc, expmΔτKd, exppΔτKd) = B
    (; Δτ, checkerboard_neighbors, t_checkerboard_scratch) = fpi

    # update checkerboard factorization for the hoppings represented by the checkerboard approximation,
    # first copying the hoppings into a contiguous vector to avoid dynamic memory allocations
    @views @. t_checkerboard_scratch = fpi.t[checkerboard_neighbors, l]
    Checkerboard.update!(expmΔτKc, t_checkerboard_scratch, Δτ)

    # calculate the dense exponentiated hopping matrices if the dense hoppings changed
    _calculate_dense_exp_K!(expmΔτKd, exppΔτKd, fpi, l, Δτ)

    return nothing
end

# Calculate the dense exponentiated hopping matrices exp(-Δτ′⋅Kd) and exp(+Δτ′⋅Kd) for the part Kd of the hopping matrix
# for imaginary time slice l that is exponentiated exactly, but only if the dense hoppings changed since they were last calculated.
function _calculate_dense_exp_K!(
    expmΔτKd::Matrix{T},
    exppΔτKd::Matrix{T},
    fpi::FermionPathIntegral{H,T},
    l::Int,
    Δτ′::E
) where {H, T, E<:AbstractFloat}

    (; K, eigen_ws, neighbor_table, dense_neighbors, t_dense_cache) = fpi

    # current dense hoppings for imaginary time slice l
    t = @view fpi.t[dense_neighbors, l]

    # dense hoppings used the last time the dense exponentiated hopping matrices were calculated for imaginary time slice l
    t_cached = @view t_dense_cache[:, l]

    # only recalculate the dense exponentiated hopping matrices if the dense hoppings changed
    if t != t_cached

        # build the dense part of the hopping matrix, using the pairs of orbitals in the neighbor table connected by the dense hoppings
        fill!(K, 0)
        for n in eachindex(dense_neighbors)
            i = neighbor_table[1, dense_neighbors[n]]
            j = neighbor_table[2, dense_neighbors[n]]
            K[j,i] += -t[n]
            K[i,j] += conj(-t[n])
        end

        # calculate exponentiated hopping matrices
        exp!(expmΔτKd, exppΔτKd, K, -Δτ′, workspace = eigen_ws, tol = 1e-9)

        # record the dense hoppings used
        copyto!(t_cached, t)
    end

    return nothing
end
