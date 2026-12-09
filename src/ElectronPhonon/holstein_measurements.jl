#############################
## MEASURE HOLSTEIN ENERGY ##
#############################

@doc raw"""
    measure_holstein_energy(
        holstein_parameters::HolsteinParameters{E},
        G::Matrix{T},
        x::Matrix{E},
        holstein_id::Int
    ) where {T<:Number, E<:AbstractFloat}

Calculate and return the spin-resolved Holstein interaction energy
```math
\epsilon_{{\rm hol},\sigma} = \left\langle
                                [\alpha \hat{X} + \alpha_3 \hat{X}^3]
                                \left(\hat{n}_\sigma - \frac{1}{2}\right)
                                + [\alpha_2 \hat{X}^2 + \alpha_4 \hat{X}^4] \hat{n}_\sigma
                            \right\rangle
```
if the coupling uses the particle-hole symmetric form (`ph_sym_form = true`), and
```math
\epsilon_{{\rm hol},\sigma} = \left\langle
                                [\alpha \hat{X} + \alpha_2 \hat{X}^2 + \alpha_3 \hat{X}^3 + \alpha_4 \hat{X}^4]
                                \hat{n}_\sigma
                            \right\rangle
```
otherwise, for the Holstein coupling corresponding to `holstein_id`.
"""
function measure_holstein_energy(
    holstein_parameters::HolsteinParameters{E},
    G::Matrix{T},
    x::Matrix{E},
    holstein_id::Int
) where {T<:Number, E<:AbstractFloat}

    (; nholstein, Nholstein, α, α2, α3, α4, coupling_to_site, coupling_to_phonon, ph_sym_form) = holstein_parameters

    # initialize holstein electron-phonon coupling energy to zero,
    # using a type that can hold the result if the Green's function is complex
    ϵ_hol = zero(promote_type(E, T))

    # length of imaginary time axis
    Lτ = size(x,2)

    # number of unit cells in the lattice
    Nunitcell = Nholstein ÷ nholstein

    # get relevant views into arrays to holstein coupling id 
    slice = (holstein_id-1)*Nunitcell+1 : holstein_id*Nunitcell
    α′  = @view  α[slice]
    α2′ = @view α2[slice]
    α3′ = @view α3[slice]
    α4′ = @view α4[slice]
    cts  = @view coupling_to_site[slice]
    ctp = @view coupling_to_phonon[slice]

    # if using particle-hole symmetric form
    ph_sym = ph_sym_form[holstein_id]

    # iterate over unit cells
    for u in eachindex(ctp)
        x_ul = x[ctp[u],Lτ]
        i_ul = cts[u]
        n_ul = 1 - G[i_ul, i_ul]
        ϵ_hol += (α2′[u]*x_ul^2 + α4′[u]*x_ul^4) * n_ul
        if ph_sym
            ϵ_hol += (α′[u]*x_ul + α3′[u]*x_ul^3) * (n_ul - 0.5)
        else
            ϵ_hol += (α′[u]*x_ul + α3′[u]*x_ul^3) * n_ul
        end
    end

    # normalize measurement
    ϵ_hol /= (Nunitcell)

    return ϵ_hol
end