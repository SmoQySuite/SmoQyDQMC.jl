@doc raw"""
    TightBindingModel{T<:Number, E<:AbstractFloat, D}

Defines a tight binding model in `D` dimensions. Note that `spin = 1 (spin = 2)` corresponds to
spin-up (spin-down), and `spin = 0` corresponds to both spin-up and spin-down.

# Types

- `T<:Number`: The type of the hopping energy, which can be a real or complex number.
- `E<:AbstractFloat`: The type of the chemical potential and on-site energy, which must be real.
- `D`: The number of spatial dimensions the model lives in.

# Fields

- `μ::E`: Chemical potential.
- `ϵ_mean::Vector{E}`: Mean on-site energy for each orbital in the unit cell. 
- `ϵ_std::Vector{E}`: Standard deviation of on-site energy for each orbital in the unit cell.
- `t_bond_ids::Vector{Int}`: The bond ID for each bond/hopping definition.
- `t_bonds::Vector{Bond{D}}`: Bond definition for each type of hopping in the tight binding model.
- `t_mean::Vector{T}`: Mean hopping energy for each type of hopping.
- `t_std::Vector{E}`: Standard deviation of hopping energy for each type of hopping.
- `η::Vector{E}`: Relative twist angle for each lattice vector direction ``d \in [1, D]`` such that ``\eta_d \in [0, 1).``
- `expniϕ::Vector{T}`: Twist angle phase ``\exp(i n_d \phi_d)`` for each hopping.
"""
struct TightBindingModel{T<:Number, E<:AbstractFloat, D}
    
    # chemical potential
    μ::E

    # mean on-site energy for each orbital in unit cell
    ϵ_mean::Vector{E}

    # standard deviation of on-site energy for each orbital in unit cell
    ϵ_std::Vector{E}

    # bond ID associated with each hopping in tight-binding model
    t_bond_ids::Vector{Int}

    # bond definition associated with each hopping
    t_bonds::Vector{Bond{D}}

    # mean hopping energy for each type of hopping in tight-binding model
    t_mean::Vector{T}

    # standard deviation of hopping energy for each type of hopping in tight-binding model
    t_std::Vector{E}

    # twist angle phase
    expniϕ::Vector{T}

    # relative twist angle
    η::Vector{E}
end

@doc raw"""
    TightBindingModel(;
        # KEYWORD ARGUMENTS
        model_geometry::ModelGeometry{D,E,N},
        μ::E,
        ϵ_mean::Vector{E},
        ϵ_std::Vector{E} = zeros(eltype(ϵ_mean), length(ϵ_mean)),
        t_bonds::Vector{Bond{D}} = Bond{ndims(model_geometry.unit_cell)}[],
        t_mean::Vector{T} = eltype(ϵ_mean)[],
        t_std::Vector{E} = zeros(eltype(ϵ_mean), length(t_mean)),
        η::Union{Vector{E},Nothing} = nothing
    ) where {T<:Number, E<:AbstractFloat, D, N}

Initialize and return an instance of [`TightBindingModel`](@ref), also adding/recording the bond definitions `t_bonds` to the
[`ModelGeometry`](@ref) instance `model_geometry`.
"""
function TightBindingModel(;
    # KEYWORD ARGUMENTS
    model_geometry::ModelGeometry{D,E,N},
    μ::E,
    ϵ_mean::Vector{E},
    ϵ_std::Vector{E} = zeros(eltype(ϵ_mean), length(ϵ_mean)),
    t_bonds::Vector{Bond{D}} = Bond{ndims(model_geometry.unit_cell)}[],
    t_mean::Vector{T} = eltype(ϵ_mean)[],
    t_std::Vector{E} = zeros(eltype(ϵ_mean), length(t_mean)),
    η::Union{Vector{E},Nothing} = nothing
) where {T<:Number, E<:AbstractFloat, D, N}

    # get the number of orbitals per unit cell
    (; bonds, unit_cell, lattice) = model_geometry
    (; n, reciprocal_vecs) = unit_cell
    (; L) = lattice

    # check that on-site energy is defined for each orbitals
    @assert length(ϵ_mean) == n
    @assert length(ϵ_std) == n

    # check that hopping definitions are consistent
    length(t_mean) == length(t_bonds) || throw(ArgumentError(
        "length(t_mean) = $(length(t_mean)) must equal length(t_bonds) = $(length(t_bonds))."
    ))
    length(t_std) == length(t_bonds) || throw(ArgumentError(
        "length(t_std) = $(length(t_std)) must equal length(t_bonds) = $(length(t_bonds))."
    ))
    if !isnothing(η)
        length(η) == D || throw(ArgumentError(
            "length(η) = $(length(η)) must equal the number of spatial dimensions D = $D."
        ))
    end

    # record bonds associated with hoppings
    t_bond_ids = zeros(Int, length(t_bonds))
    for i in eachindex(t_bonds)
        t_bond_ids[i] = add_bond!(model_geometry, t_bonds[i])
    end

    # set default twist angle to zero
    η = isnothing(η) ? zeros(E, D) : η

    # get the type of the hopping energy
    H = all(i->iszero(i), η) ? T : Complex{E}

    # set twist angle phase to unity if twist angles are all zero
    if H<:Real
        expniϕ = ones(H, length(t_bonds))
    # calculate the twist angle phase for each hopping
    else
        expniϕ = ones(H, length(t_bonds))
        # iterate over hoppings
        for h in eachindex(t_bonds)
            # calculate the displacement vector associated the bond
            R = bond_to_vec(t_bonds[h], unit_cell)
            # iterate of reciprocal lattice vectors
            for d in 1:D
                # get the current reciprocal lattice vector
                Kd = @view reciprocal_vecs[:,d]
                # update the twist angle phase
                expniϕ[h] = exp(-1im * η[d] * dot(Kd,R) / L[d]) * expniϕ[h]
            end
        end
    end

    return TightBindingModel{H,E,D}(μ, ϵ_mean, ϵ_std, t_bond_ids, t_bonds, Vector{H}(t_mean), t_std, expniϕ, η)
end


# show struct info as TOML formatted string for real hopping energies
function Base.show(io::IO, ::MIME"text/plain", tbm::TightBindingModel{T,E,D}; spin::Int=0) where {T<:AbstractFloat,E,D}

    if iszero(spin)
        @printf io "[TightBindingModel]\n\n"
    elseif isone(spin)
        @printf io "[TightBindingModelUp]\n\n"
    else
        @printf io "[TightBindingModelDown]\n\n"
    end
    @printf io "relative_twist_angle = %s\n"  string(round.(tbm.η, digits=6))
    @printf io "chemical_potential = %.8f\n\n" tbm.μ
    if iszero(spin)
        @printf io "[TightBindingModel.onsite_energy]\n\n"
    elseif isone(spin)
        @printf io "[TightBindingModelUp.onsite_energy]\n\n"
    else
        @printf io "[TightBindingModelDown.onsite_energy]\n\n"
    end
    @printf io "e_mean = %s\n" string(tbm.ϵ_mean)
    @printf io "e_std  = %s\n\n" string(tbm.ϵ_std)
    for i in eachindex(tbm.t_bonds)
        if iszero(spin)
            @printf io "[[TightBindingModel.hopping]]\n\n"
        elseif isone(spin)
            @printf io "[[TightBindingModelUp.hopping]]\n\n"
        else
            @printf io "[[TightBindingModelDown.hopping]]\n\n"
        end
        @printf io "HOPPING_ID   = %d\n" i
        @printf io "BOND_ID      = %d\n" tbm.t_bond_ids[i]
        @printf io "orbitals     = [%d, %d]\n" tbm.t_bonds[i].orbitals[1] tbm.t_bonds[i].orbitals[2]
        @printf io "displacement = %s\n" string(tbm.t_bonds[i].displacement)
        @printf io "t_mean       = %.8f\n" tbm.t_mean[i]
        @printf io "t_std        = %.8f\n\n" real(tbm.t_std[i])
    end

    return nothing
end

# show struct info as TOML formatted string for complex hopping energies
function Base.show(io::IO, ::MIME"text/plain", tbm::TightBindingModel{T,E,D}; spin::Int=0) where {T<:Complex,E,D}

    if iszero(spin)
        @printf io "[TightBindingModel]\n\n"
    elseif isone(spin)
        @printf io "[TightBindingModelUp]\n\n"
    else
        @printf io "[TightBindingModelDown]\n\n"
    end
    @printf io "relative_twist_angle = %s\n"  string(round.(tbm.η, digits=6))
    @printf io "chemical_potential = %.8f\n\n" tbm.μ
    if iszero(spin)
        @printf io "[TightBindingModel.onsite_energy]\n\n"
    elseif isone(spin)
        @printf io "[TightBindingModelUp.onsite_energy]\n\n"
    else
        @printf io "[TightBindingModelDown.onsite_energy]\n\n"
    end
    @printf io "e_mean = %s\n" string(tbm.ϵ_mean)
    @printf io "e_std  = %s\n\n" string(tbm.ϵ_std)
    for i in eachindex(tbm.t_bonds)
        if iszero(spin)
            @printf io "[[TightBindingModel.hopping]]\n\n"
        elseif isone(spin)
            @printf io "[[TightBindingModelUp.hopping]]\n\n"
        else
            @printf io "[[TightBindingModelDown.hopping]]\n\n"
        end
        @printf io "HOPPING_ID   = %d\n" i
        @printf io "BOND_ID      = %d\n" tbm.t_bond_ids[i]
        @printf io "orbitals     = [%d, %d]\n" tbm.t_bonds[i].orbitals[1] tbm.t_bonds[i].orbitals[2]
        @printf io "displacement = %s\n" string(tbm.t_bonds[i].displacement)
        @printf io "t_mean_real  = %.8f\n" real(tbm.t_mean[i])
        @printf io "t_mean_imag  = %.8f\n" imag(tbm.t_mean[i])
        @printf io "t_std        = %.8f\n\n" real(tbm.t_std[i])
    end

    return nothing
end

@doc raw"""
    TightBindingParameters{T<:Number, E<:AbstractFloat}

A mutable struct containing all the parameters needed to characterize a finite tight-binding Hamiltonian
for a single spin species ``\sigma`` on a finite lattice with periodic boundary conditions of the form
```math
\hat{H}_{0,\sigma}=-\sum_{\langle i,j\rangle}(t_{ij} \hat{c}_{\sigma,i}^{\dagger}\hat{c}_{\sigma,j}+\textrm{h.c.})+\sum_{i}(\epsilon_{i}-\mu)\hat{n}_{\sigma,i},
```
where ``\hat{c}_{\sigma,i}^\dagger`` is the fermion creation operator for an electron with spin ``\sigma`` on orbital ``i,``
``t_{i,j}`` are the hopping energies, ``\epsilon_i`` are the on-site energies for each orbital in the lattice,
and ``\mu`` is the chemical potential.

# Fields

- `μ::E`: The chemical potential ``\mu.``
- `const ϵ::Vector{E}`: A vector containing the on-site energy ``\epsilon_i`` for each orbital in the lattice.
- `const t::Vector{T}`: The hopping energy ``t_{i,j}`` associated with each pair of neighboring orbitals connected by a bond in the lattice.
- `const neighbor_table::Matrix{Int}`: Neighbor table containing all pairs of orbitals in the lattice connected by a bond, with a non-zero hopping energy between them.
- `const bond_ids::Vector{Int}`: The bond ID definitions that define the types of hopping in the lattice.
- `const hopping_slices::Vector{UnitRange{Int}}`: Slices of `neighbor_table` corresponding to given hopping ID i.e. the neighbors `neighbor_table[:,i]` corresponds to the `i`'th hopping ID.
- `const norbital::Int`: Number of orbitals per unit cell.
"""
mutable struct TightBindingParameters{T<:Number, E<:AbstractFloat}

    # chemical potential
    μ::E

    # on-site energy for each orbital
    const ϵ::Vector{E}

    # hopping energies for all pairs of orbitals connected by a bond in the lattice
    const t::Vector{T}

    # neighbor table for all pairs of orbitals connected by a bond in the lattice
    const neighbor_table::Matrix{Int}

    # bond IDs that define hoppings
    const bond_ids::Vector{Int}

    # view into neighbor table for each bond ID
    const hopping_slices::Vector{UnitRange{Int}}

    # number of orbitals per unit cell
    const norbital::Int
end


@doc raw"""
    TightBindingParameters(;
        tight_binding_model::TightBindingModel{T,E,D},
        model_geometry::ModelGeometry{D,E},
        rng::AbstractRNG
    ) where {T,E,D}

Initialize and return an instance of [`TightBindingParameters`](@ref).
"""
function TightBindingParameters(;
    tight_binding_model::TightBindingModel{T,E,D},
    model_geometry::ModelGeometry{D,E},
    rng::AbstractRNG
) where {T,E,D}

    (; unit_cell, lattice) = model_geometry
    N = lattice.N # number of unit cells in lattice
    n = unit_cell.n # number of orbital per unit cell

    # set chemical potential
    μ = tight_binding_model.μ

    # get the number of orbitals in the lattice
    N_sites = nsites(unit_cell, lattice)

    # set on-site energy for each orbital in lattice
    ϵ = zeros(E, N_sites)
    ϵ′ = reshape(ϵ, n, N)
    for i in 1:n
        ϵ_i = @view ϵ′[i,:]
        randn!(rng, ϵ_i)
        @. ϵ_i = tight_binding_model.ϵ_mean[i] + tight_binding_model.ϵ_std[i] * ϵ_i
    end

    # construct neighbor table for hoppings
    t_bonds = tight_binding_model.t_bonds::Vector{Bond{D}}
    if length(t_bonds) > 0
        neighbor_table = build_neighbor_table(t_bonds, unit_cell, lattice)
    else
        neighbor_table = Matrix{Int}(undef,2,0)
    end

    # get th slice of bonds in the neighbor_table associated with
    # hopping ID (and corresponding bond ID)
    bond_ids = copy(tight_binding_model.t_bond_ids)
    hopping_slices = UnitRange{Int}[]
    for i in eachindex(bond_ids)
        push!(hopping_slices, ((i-1)*N+1) : (i*N))
    end

    # get number of bond definitions in model
    nbonds = length(tight_binding_model.t_bonds)

    # get total number of bonds in lattice
    Nbonds = size(neighbor_table, 2)

    # set hopping energy for each bond in lattice
    t = zeros(T, Nbonds)
    if Nbonds > 0
        t′ = reshape(t, (N, nbonds))
        for b in axes(t′,2)
            t_mean = tight_binding_model.t_mean[b]
            t_std = tight_binding_model.t_std[b]
            expniϕ = tight_binding_model.expniϕ[b]
            t_b = @view t′[:,b]
            @. t_b = expniϕ  * (t_mean + sign_or_0to1(t_mean) * t_std * randn(rng))
        end
    end

    return TightBindingParameters(μ, ϵ, t, neighbor_table, bond_ids, hopping_slices, n)
end