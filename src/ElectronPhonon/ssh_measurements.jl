####################################
## MEASURE SSH INTERACTION ENERGY ##
####################################

@doc raw"""
    measure_ssh_energy(
        ssh_parameters::SSHParameters{S},
        G::Matrix{T}, x::Matrix{E}, ssh_id::Int
    ) where {S<:Number, T<:Number, E<:AbstractFloat}

Calculate and return the SSH interaction energy
```math
\epsilon_{\rm ssh} = \left\langle [\alpha \hat{X}     + \alpha_2 \hat{X}^2
                                 + \alpha_3 \hat{X}^3 + \alpha_4 \hat{X}^4]
                        (\hat{c}^\dagger_{\sigma,i} \hat{c}_{\sigma,j} + {\rm h.c.}) \right\rangle
```
for coupling definition specified by `ssh_id`.
"""
function measure_ssh_energy(
    ssh_parameters::SSHParameters{S},
    G::Matrix{T}, x::Matrix{E}, ssh_id::Int
) where {S<:Number, T<:Number, E<:AbstractFloat}

    (; nssh, Nssh, α, α2, α3, α4, neighbor_table, coupling_to_phonon) = ssh_parameters

    # length of imaginary time axis
    Lτ = size(x,2)

    # initialize ssh energy to zero, using a type that can hold the result
    # if either the SSH coupling or the Green's function is complex
    ϵ_ssh = zero(promote_type(S, T))

    # number of unit cells in lattice
    Nunitcell = Nssh ÷ nssh

    # get relevant views into arrays corresponding to ssh coupling id
    slice = (ssh_id-1)*Nunitcell+1:ssh_id*Nunitcell
    α′  = @view  α[slice]
    α2′ = @view α2[slice]
    α3′ = @view α3[slice]
    α4′ = @view α4[slice]
    nt  = @view neighbor_table[:,slice]
    ctp = @view coupling_to_phonon[:,slice]

    # iterate over unit cells
    for u in axes(ctp, 2)
        p  = ctp[1,u]
        p′ = ctp[2,u]
        Δx = x[p′,Lτ] - x[p,Lτ]
        j  = nt[1,u]
        i  = nt[2,u]
        hij = -G[j,i]
        hji = -G[i,j]
        ϵij = α′[u]*Δx + α2′[u]*Δx^2 + α3′[u]*Δx^3 + α4′[u]*Δx^4
        ϵ_ssh += ϵij*hij + conj(ϵij)*hji
    end

    # normalize measurement
    ϵ_ssh /= (Nunitcell)

    return ϵ_ssh
end
