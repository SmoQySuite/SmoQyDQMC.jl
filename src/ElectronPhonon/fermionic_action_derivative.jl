# calculate the derivative of the fermionic action
function fermionic_action_derivative!(
    dSdx::AbstractMatrix{E},
    Gup::Matrix{T}, logdetGup::E, sgndetGup::T,
    Gdn::Matrix{T}, logdetGdn::E, sgndetGdn::T,
    δG::E, δθ::E,
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    fermion_greens_calculator_up::FermionGreensCalculator{T,E},
    fermion_greens_calculator_dn::FermionGreensCalculator{T,E},
    Bup::Vector{P}, Bdn::Vector{P},
    fermion_path_integral_up::FermionPathIntegral,
    fermion_path_integral_dn::FermionPathIntegral
) where {T<:Number, U<:Number, E<:AbstractFloat, P<:AbstractPropagator{T,U}}

    # get some temporary storage matrices to work with
    ldr_ws_up = fermion_greens_calculator_up.ldr_ws::LDRWorkspace{T}
    ldr_ws_dn = fermion_greens_calculator_dn.ldr_ws::LDRWorkspace{T}
    Gup′ = fermion_greens_calculator_up.G′::Matrix{T}
    Gdn′ = fermion_greens_calculator_dn.G′::Matrix{T}
    Gup″ = ldr_ws_up.M′::Matrix{T}
    Gdn″ = ldr_ws_dn.M′::Matrix{T}
    Gup‴ = ldr_ws_up.M″::Matrix{T}
    Gdn‴ = ldr_ws_dn.M″::Matrix{T}

    # Iterate over imaginary time τ=Δτ⋅l.
    for l in fermion_greens_calculator_up

        # Propagate equal-time Green's function matrix to current imaginary time G(τ±Δτ,τ±Δτ) ==> G(τ,τ)
        # depending on whether iterating over imaginary time in the forward or reverse direction
        propagate_equaltime_greens!(Gup, fermion_greens_calculator_up, Bup)
        propagate_equaltime_greens!(Gdn, fermion_greens_calculator_dn, Bdn)

        # calculate the derivative of the fermionic action with respect to each phonon field
        # for the current imaginary time slice τ = Δτ⋅l
        dSdx_l = @view dSdx[:,l]
        _fermionic_action_derivative!(dSdx_l, l, Gup, sgndetGup, electron_phonon_parameters, Bup[l], fermion_path_integral_up, Gup′, Gup″, Gup‴, spin = +1)
        _fermionic_action_derivative!(dSdx_l, l, Gdn, sgndetGdn, electron_phonon_parameters, Bdn[l], fermion_path_integral_dn, Gdn′, Gdn″, Gdn‴, spin = -1)

        # Periodically re-calculate the Green's function matrix for numerical stability.
        logdetGup, sgndetGup, δGup, δθup = stabilize_equaltime_greens!(Gup, logdetGup, sgndetGup, fermion_greens_calculator_up, Bup, update_B̄=false)
        logdetGdn, sgndetGdn, δGdn, δθdn = stabilize_equaltime_greens!(Gdn, logdetGdn, sgndetGdn, fermion_greens_calculator_dn, Bdn, update_B̄=false)

        # record maximum error recorded by numerical stabilization
        δG = max(δG, δGup, δGdn)
        δθ = maximum(abs, (δθ, δθup, δθdn))

        # keep spin-up and spin-down sectors synchronized
        iterate(fermion_greens_calculator_dn, fermion_greens_calculator_up)
    end

    return (logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ)
end


# calculate the derivative of the fermionic action
function fermionic_action_derivative!(
    dSdx::AbstractMatrix{E},
    G::Matrix{T}, logdetG::E, sgndetG::T, δG::E, δθ::E,
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    fermion_greens_calculator::FermionGreensCalculator{T,E},
    B::Vector{P},
    fermion_path_integral::FermionPathIntegral;
    spin::Int = +1
) where {T<:Number, U<:Number, E<:AbstractFloat, P<:AbstractPropagator{T,U}}

    # get some temporary storage matrices to work with
    ldr_ws = fermion_greens_calculator.ldr_ws::LDRWorkspace{T}
    G′ = fermion_greens_calculator.G′::Matrix{T}
    G″ = ldr_ws.M′::Matrix{T}
    G‴ = ldr_ws.M″::Matrix{T}

    # Iterate over imaginary time τ=Δτ⋅l.
    for l in fermion_greens_calculator

        # Propagate equal-time Green's function matrix to current imaginary time G(τ±Δτ,τ±Δτ) ==> G(τ,τ)
        # depending on whether iterating over imaginary time in the forward or reverse direction
        propagate_equaltime_greens!(G, fermion_greens_calculator, B)

        # calculate the derivative of the fermionic action with respect to each phonon field
        # for the current imaginary time slice τ = Δτ⋅l
        dSdx_l = @view dSdx[:,l]
        _fermionic_action_derivative!(dSdx_l, l, G, sgndetG, electron_phonon_parameters, B[l], fermion_path_integral, G′, G″, G‴, spin = spin)

        # Periodically re-calculate the Green's function matrix for numerical stability.
        logdetG, sgndetG, δG′, δθ′ = stabilize_equaltime_greens!(G, logdetG, sgndetG, fermion_greens_calculator, B, update_B̄=false)

        # record maximum error recorded by numerical stabilization
        δG = max(δG, δG′)
        δθ = maximum(abs, (δθ, δθ′))
    end

    return (logdetG, sgndetG, δG, δθ)
end


# evaluate the derivative of the fermionic action for at time slice l for symmetric propagators
function _fermionic_action_derivative!(
    dSdx::AbstractVector{E}, l::Int, G::Matrix{T}, sgndetG::T,
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    B::Union{SymChkbrdPropagator{T,U},SymExactPropagator{T,U}},
    fpi::FermionPathIntegral,
    G′::Matrix{T}, G″::Matrix{T}, G‴::Matrix{T};
    spin::Int
) where {T<:Number, U<:Number, E<:AbstractFloat}

    phonon_parameters = electron_phonon_parameters.phonon_parameters
    if isone(spin)
        holstein_parameters = electron_phonon_parameters.holstein_parameters_up
        ssh_parameters = electron_phonon_parameters.ssh_parameters_up
    else
        holstein_parameters = electron_phonon_parameters.holstein_parameters_dn
        ssh_parameters = electron_phonon_parameters.ssh_parameters_dn
    end

    # get discretization in imaginary time
    Δτ = electron_phonon_parameters.Δτ

    # get the phonon mass
    mass = phonon_parameters.M

    # get the phonon field associated with the current time slice
    x = @view electron_phonon_parameters.x[:,l]

    # every hopping is included in the exponentiated hopping matrix Γ
    hoppings = axes(fpi.t, 1)

    # define Λ = exp(-Δτ⋅V) and Γ = exp(-Δτ⋅K/2) and Γ⁻¹ = exp(+Δτ⋅K/2)
    Λ   = Diagonal(B.expmΔτV)
    Γ   = B.expmΔτKo2
    Γᵀ  = adjoint(Γ)
    Γ⁻¹ = get_inv_exp_K(B)

    # construct (G - I)
    copyto!(G″, I) # I
    @. G″ = G - G″ # G - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γ/∂x)⋅Γ⁻¹⋅(G - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ/2, sgndetG, G″, ssh_parameters, Γ, hoppings, mass, G‴)

    # construct (Γ⁻¹⋅G⋅Γ - I)
    mul!(G′, Γ⁻¹, G) # Γ⁻¹⋅G
    mul!(G″, G′, Γ)  # Γ⁻¹⋅G⋅Γ
    copyto!(G′, I)
    @. G′ = G″ - G′  # Γ⁻¹⋅G⋅Γ - I
    
    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Λ/∂x)⋅Λ⁻¹⋅(Γ⁻¹⋅G⋅Γ - I)]
    eval_tr_dΛdx_invΛ_A!(dSdx, x, Δτ, sgndetG, G′, holstein_parameters)

    # construct Γ⁻ᵀ⋅(I - Λ⁻¹⋅Γ⁻¹⋅G⋅Γ⋅Λ)
    ldiv!(Λ, G″)  # Λ⁻¹⋅Γ⁻¹⋅G⋅Γ
    rmul!(G″, Λ)   # Λ⁻¹⋅Γ⁻¹⋅G⋅Γ⋅Λ
    copyto!(G′, I)
    @. G″ = G″ - G′ # Λ⁻¹⋅Γ⁻¹⋅G⋅Γ⋅Λ - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γᵀ/∂x)⋅Γ⁻ᵀ⋅(Λ⁻¹⋅Γ⁻¹⋅G⋅Γ⋅Λ - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ/2, sgndetG, G″, ssh_parameters, Γᵀ, hoppings, mass, G‴)

    return nothing
end


# evaluate the derivative of the fermionic action for at time slice l for asymmetric propagators
function _fermionic_action_derivative!(
    dSdx::AbstractVector{E}, l::Int, G::Matrix{T}, sgndetG::T,
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    B::Union{AsymChkbrdPropagator{T,U},AsymExactPropagator{T,U}},
    fpi::FermionPathIntegral,
    G′::Matrix{T}, G″::Matrix{T}, G‴::Matrix{T};
    spin::Int
) where {T<:Number, U<:Number, E<:AbstractFloat}

    phonon_parameters = electron_phonon_parameters.phonon_parameters::PhononParameters{E}
    if isone(spin)
        holstein_parameters = electron_phonon_parameters.holstein_parameters_up::HolsteinParameters{E}
        ssh_parameters = electron_phonon_parameters.ssh_parameters_up::SSHParameters{T}
    else
        holstein_parameters = electron_phonon_parameters.holstein_parameters_dn::HolsteinParameters{E}
        ssh_parameters = electron_phonon_parameters.ssh_parameters_dn::SSHParameters{T}
    end

    # get discretization in imaginary time
    Δτ = electron_phonon_parameters.Δτ

    # get the phonon mass
    mass = phonon_parameters.M

    # get the phonon field associated with the current time slice
    x = @view electron_phonon_parameters.x[:,l]

    # every hopping is included in the exponentiated hopping matrix Γ
    hoppings = axes(fpi.t, 1)

    # define Λ = exp(-Δτ⋅V) and Γ = exp(-Δτ⋅K) and Γ⁻¹ = exp(+Δτ⋅K)
    Λ = Diagonal(B.expmΔτV)
    Γ = B.expmΔτK

    # construct (I - G)
    copyto!(G′, I)
    @. G′ = G - G′ # G - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Λ/∂x)⋅Λ⁻¹⋅(G - I)]
    eval_tr_dΛdx_invΛ_A!(dSdx, x, Δτ, sgndetG, G′, holstein_parameters)

    # construct (I - Λ⁻¹⋅G⋅Λ)
    mul!(G′, G, Λ) # G⋅Λ
    ldiv!(Λ, G′)   # Λ⁻¹⋅G⋅Λ
    copyto!(G″, I)
    @. G″ = G′ - G″  # Λ⁻¹⋅G⋅Λ - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γ/∂x)⋅Γ⁻¹⋅(Λ⁻¹⋅G⋅Λ - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ, sgndetG, G″, ssh_parameters, Γ, hoppings, mass, G‴)

    return nothing
end


# evaluate the derivative of the fermionic action for at time slice l for symmetric mixed propagators
function _fermionic_action_derivative!(
    dSdx::AbstractVector{E}, l::Int, G::Matrix{T}, sgndetG::T,
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    B::SymMixedPropagator{T,U},
    fpi::FermionPathIntegral,
    G′::Matrix{T}, G″::Matrix{T}, G‴::Matrix{T};
    spin::Int
) where {T<:Number, U<:Number, E<:AbstractFloat}

    phonon_parameters = electron_phonon_parameters.phonon_parameters::PhononParameters{E}
    if isone(spin)
        holstein_parameters = electron_phonon_parameters.holstein_parameters_up::HolsteinParameters{E}
        ssh_parameters = electron_phonon_parameters.ssh_parameters_up::SSHParameters{T}
    else
        holstein_parameters = electron_phonon_parameters.holstein_parameters_dn::HolsteinParameters{E}
        ssh_parameters = electron_phonon_parameters.ssh_parameters_dn::SSHParameters{T}
    end

    # get discretization in imaginary time
    Δτ = electron_phonon_parameters.Δτ

    # get the phonon mass
    mass = phonon_parameters.M

    # get the phonon field associated with the current time slice
    x = @view electron_phonon_parameters.x[:,l]

    # the hoppings in the checkerboard and dense parts of the exponentiated hopping matrix
    (; checkerboard_neighbors, dense_neighbors) = fpi

    # The propagator is B = Γd⋅Γc⋅Λ⋅Γcᵀ⋅Γd, where Λ = exp(-Δτ⋅V), Γc = exp(-Δτ⋅Kc/2) is represented by the checkerboard approximation,
    # and Γd = exp(-Δτ⋅Kd/2) is a dense matrix. The derivative of the fermionic action is the sum of a term for each factor F,
    # ∂S/∂x += sgn(det(G))⋅Tr[(∂F/∂x)⋅F⁻¹⋅(W⁻¹⋅G⋅W - I)], where W is the product of the factors to the left of F.
    Λ    = Diagonal(B.expmΔτV)
    Γc   = B.expmΔτKo2c
    Γcᵀ  = adjoint(Γc)
    Γd   = B.expmΔτKo2d
    Γd⁻¹ = B.exppΔτKo2d

    # construct (G - I)
    copyto!(G″, I) # I
    @. G″ = G - G″ # G - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γd/∂x)⋅Γd⁻¹⋅(G - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ/2, sgndetG, G″, ssh_parameters, Γd, dense_neighbors, mass, G‴)

    # construct Γd⁻¹⋅G⋅Γd
    mul!(G″, G, Γd)    # G⋅Γd
    mul!(G′, Γd⁻¹, G″) # Γd⁻¹⋅G⋅Γd

    # construct (Γd⁻¹⋅G⋅Γd - I)
    copyto!(G″, I) # I
    @. G″ = G′ - G″ # Γd⁻¹⋅G⋅Γd - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γc/∂x)⋅Γc⁻¹⋅(Γd⁻¹⋅G⋅Γd - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ/2, sgndetG, G″, ssh_parameters, Γc, checkerboard_neighbors, mass, G‴)

    # construct Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc
    rmul!(G′, Γc)
    ldiv!(Γc, G′)

    # construct (Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc - I)
    copyto!(G″, I) # I
    @. G″ = G′ - G″ # Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Λ/∂x)⋅Λ⁻¹⋅(Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc - I)]
    eval_tr_dΛdx_invΛ_A!(dSdx, x, Δτ, sgndetG, G″, holstein_parameters)

    # construct Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ
    ldiv!(Λ, G′)
    rmul!(G′, Λ)

    # construct (Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ - I)
    copyto!(G″, I) # I
    @. G″ = G′ - G″ # Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γcᵀ/∂x)⋅Γc⁻ᵀ⋅(Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ/2, sgndetG, G″, ssh_parameters, Γcᵀ, checkerboard_neighbors, mass, G‴)

    # construct Γc⁻ᵀ⋅Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ⋅Γcᵀ
    rmul!(G′, Γcᵀ)
    ldiv!(Γcᵀ, G′)

    # construct (Γc⁻ᵀ⋅Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ⋅Γcᵀ - I)
    copyto!(G″, I) # I
    @. G″ = G′ - G″ # Γc⁻ᵀ⋅Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ⋅Γcᵀ - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γd/∂x)⋅Γd⁻¹⋅(Γc⁻ᵀ⋅Λ⁻¹⋅Γc⁻¹⋅Γd⁻¹⋅G⋅Γd⋅Γc⋅Λ⋅Γcᵀ - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ/2, sgndetG, G″, ssh_parameters, Γd, dense_neighbors, mass, G‴)

    return nothing
end


# evaluate the derivative of the fermionic action for at time slice l for asymmetric mixed propagators
function _fermionic_action_derivative!(
    dSdx::AbstractVector{E}, l::Int, G::Matrix{T}, sgndetG::T,
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    B::AsymMixedPropagator{T,U},
    fpi::FermionPathIntegral,
    G′::Matrix{T}, G″::Matrix{T}, G‴::Matrix{T};
    spin::Int
) where {T<:Number, U<:Number, E<:AbstractFloat}

    phonon_parameters = electron_phonon_parameters.phonon_parameters::PhononParameters{E}
    if isone(spin)
        holstein_parameters = electron_phonon_parameters.holstein_parameters_up::HolsteinParameters{E}
        ssh_parameters = electron_phonon_parameters.ssh_parameters_up::SSHParameters{T}
    else
        holstein_parameters = electron_phonon_parameters.holstein_parameters_dn::HolsteinParameters{E}
        ssh_parameters = electron_phonon_parameters.ssh_parameters_dn::SSHParameters{T}
    end

    # get discretization in imaginary time
    Δτ = electron_phonon_parameters.Δτ

    # get the phonon mass
    mass = phonon_parameters.M

    # get the phonon field associated with the current time slice
    x = @view electron_phonon_parameters.x[:,l]

    # the hoppings in the checkerboard and dense parts of the exponentiated hopping matrix
    (; checkerboard_neighbors, dense_neighbors) = fpi

    # The propagator is B = Λ⋅Γc⋅Γd, where Λ = exp(-Δτ⋅V), Γc = exp(-Δτ⋅Kc) is represented by the checkerboard approximation,
    # and Γd = exp(-Δτ⋅Kd) is a dense matrix. The derivative of the fermionic action is the sum of a term for each factor F,
    # ∂S/∂x += sgn(det(G))⋅Tr[(∂F/∂x)⋅F⁻¹⋅(W⁻¹⋅G⋅W - I)], where W is the product of the factors to the left of F.
    Λ  = Diagonal(B.expmΔτV)
    Γc = B.expmΔτKc
    Γd = B.expmΔτKd

    # construct (G - I)
    copyto!(G″, I) # I
    @. G″ = G - G″ # G - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Λ/∂x)⋅Λ⁻¹⋅(G - I)]
    eval_tr_dΛdx_invΛ_A!(dSdx, x, Δτ, sgndetG, G″, holstein_parameters)

    # construct Λ⁻¹⋅G⋅Λ
    mul!(G′, G, Λ) # G⋅Λ
    ldiv!(Λ, G′)   # Λ⁻¹⋅G⋅Λ

    # construct (Λ⁻¹⋅G⋅Λ - I)
    copyto!(G″, I) # I
    @. G″ = G′ - G″ # Λ⁻¹⋅G⋅Λ - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γc/∂x)⋅Γc⁻¹⋅(Λ⁻¹⋅G⋅Λ - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ, sgndetG, G″, ssh_parameters, Γc, checkerboard_neighbors, mass, G‴)

    # construct Γc⁻¹⋅Λ⁻¹⋅G⋅Λ⋅Γc
    rmul!(G′, Γc)
    ldiv!(Γc, G′)

    # construct (Γc⁻¹⋅Λ⁻¹⋅G⋅Λ⋅Γc - I)
    copyto!(G″, I) # I
    @. G″ = G′ - G″ # Γc⁻¹⋅Λ⁻¹⋅G⋅Λ⋅Γc - I

    # evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Γd/∂x)⋅Γd⁻¹⋅(Γc⁻¹⋅Λ⁻¹⋅G⋅Λ⋅Γc - I)]
    eval_tr_dΓdx_invΓ_A!(dSdx, x, Δτ, sgndetG, G″, ssh_parameters, Γd, dense_neighbors, mass, G‴)

    return nothing
end



# evaluate ∂S/∂x += sgn(det(G))⋅Tr[(∂Λ/∂x)⋅Λ⁻¹⋅A]
function eval_tr_dΛdx_invΛ_A!(
    dSdx::AbstractVector{E}, x::AbstractVector{E},
    Δτ::E, sgndetG::T, A::Matrix{T},
    holstein_parameters::HolsteinParameters{E}
) where {T,E}

    (; Nholstein, α, α2, α3, α4, coupling_to_site, coupling_to_phonon) = holstein_parameters

    # check if finite number of holstein couplings
    if Nholstein > 0
        # iterate over holstein coupling
        @inbounds for c in 1:Nholstein
            # get the phonon associated with the coupling
            p = coupling_to_phonon[c]
            # get the orbital whose density is getting coupled to
            i = coupling_to_site[c]
            # calculate the non-zero matrix element ∂Λ/∂x[i,i] associated with current holstein coupling,
            # recalling that Λ = exp(-Δτ⋅V), where V is the diagonal on-site energy matrix.
            # therefore, ∂Λ/∂x⋅Λ⁻¹ = -Δτ⋅(∂V/∂x)
            nΔτdVdt_ii = -Δτ * (α[c] + 2*α2[c]*x[p] + 3*α3[c]*x[p]^2 + 4*α4[c]*x[p]^3)
            # evaluate ∂S/∂x += Tr[(∂Λ/∂x)⋅A]
            dSdx[p] += real(nΔτdVdt_ii * A[i,i])
        end
    end

    return nothing
end


# evaluate ∂S/∂x += Tr[(∂Γ/∂x)⋅Γ⁻¹⋅A] for a dense exponentiated hopping matrix Γ,
# where `hoppings` are the hoppings in the hopping matrix that Γ is the exponential of
function eval_tr_dΓdx_invΓ_A!(
    dSdx::AbstractVector{E}, x::AbstractVector{E},
    Δτ::E, sgndetG::T, A::Matrix{T}, ssh_parameters::SSHParameters{T},
    Γ::AbstractMatrix{T}, hoppings::AbstractVector{Int}, M::Vector{E}, A′::Matrix{T}
) where {T,E}

    (; Nssh, α, α2, α3, α4, coupling_to_phonon, neighbor_table, hopping_to_couplings) = ssh_parameters

    # comment: Γ = exp(-Δτ⋅K) ==> ∂Γ/∂x⋅Γ⁻¹ ≈ -Δτ⋅∂K/∂x.
    # This is only exact if K and ∂K/∂x commute, so for a dense Γ the derivative of the fermionic action
    # is accurate up to corrections of order Δτ². This only reduces the HMC acceptance rate,
    # as the accept/reject step uses the exact action. For the checkerboard method below each
    # 2×2 block exp(-Δτ⋅Kₙ) commutes with its own derivative, so the derivative is exact.

    # if finite number of ssh couplings
    if Nssh > 0
        # iterate over the SSH couplings for the hoppings in the hopping matrix
        @inbounds for h in hoppings, c in hopping_to_couplings[h]
            # get the pair of phonons getting coupled
            p  = coupling_to_phonon[1,c]
            p′ = coupling_to_phonon[2,c]
            # get the pair of orbitals that the coupled phonon live on
            i = neighbor_table[1,c]
            j = neighbor_table[2,c]
            # calculate the difference in phonon position
            Δx = x[p′] - x[p]
            # if mass of initial phonon is finite
            if isfinite(M[p])
                # get off-diagonal matrix element of -Δτ⋅∂K/∂x
                nΔτdKdx_ji = -Δτ * (-α[c] - 2*α2[c]*Δx - 3*α3[c]*Δx^2 - 4*α4[c]*Δx^3)
                # evaluate Tr[-Δτ⋅∂K/∂x⋅A]
                dSdx[p] += real(nΔτdKdx_ji * A[i,j] + conj(nΔτdKdx_ji) * A[j,i])
            end
            # if mass of final phonon is finite
            if isfinite(M[p′])
                # get off-diagonal matrix element of -Δτ⋅∂K/∂x
                nΔτdKdx_ji = -Δτ * (α[c] + 2*α2[c]*Δx + 3*α3[c]*Δx^2 + 4*α4[c]*Δx^3)
                # evaluate Tr[-Δτ⋅∂K/∂x⋅A]
                dSdx[p′] += real(nΔτdKdx_ji * A[i,j] + conj(nΔτdKdx_ji) * A[j,i])
            end
        end
    end

    return nothing
end

# evaluate ∂S/∂x += Tr[(∂Γ/∂x)⋅Γ⁻¹⋅A] for a checkerboard exponentiated hopping matrix Γ,
# where Γ was constructed from the hoppings `hoppings`, i.e. the n'th bond in the neighbor table
# Γ was constructed from corresponds to the hopping `hoppings[n]`
function eval_tr_dΓdx_invΓ_A!(
    dSdx::AbstractVector{E}, x::AbstractVector{E},
    Δτ::E, sgndetG::T, A::Matrix{T},
    ssh_parameters::SSHParameters{T},
    Γ::CheckerboardMatrix{T}, hoppings::AbstractVector{Int}, M::Vector{E}, A′::Matrix{T}
) where {T,E}

    (; Nssh, α, α2, α3, α4, coupling_to_phonon, hopping_to_couplings) = ssh_parameters
    (; Ncolors, perm, neighbor_table) = Γ
    color_bounds = Γ.colors

    # check if there are a finite number of ssh couplings
    if Nssh > 0
        # copy original matrix
        copyto!(A′, A)
        # determine the order to iterate over the checkerboard colors in
        color_order = Γ.transposed ? (1:Ncolors) : (Ncolors:-1:1)
        # iterate over checkerboard colors
        @inbounds for color in color_order
            # iterate over bounds for current color
            start = color_bounds[1,color]
            stop  = color_bounds[2,color]
            for n in start:stop
                # get the hopping associated with the 2x2 checkerboard matrix
                h = hoppings[perm[n]]
                # get ssh coupling
                h_to_c = hopping_to_couplings[h]
                # if there is an ssh coupling associated with the hopping
                if !isempty(h_to_c)
                    # iterate over ssh coupling associated with hopping
                    for c in h_to_c
                        # get the pair of phonons getting coupled
                        p  = coupling_to_phonon[1,c]
                        p′ = coupling_to_phonon[2,c]
                        # get the pair of orbitals that the coupled phonons live on
                        i = neighbor_table[1,n]
                        j = neighbor_table[2,n]
                        # calculate the difference in phonon position
                        Δx = x[p′] - x[p]
                        # if mass of initial phonon is finite
                        if isfinite(M[p])
                            # get off-diagonal matrix element of -Δτ⋅∂K/∂x
                            nΔτdKdx_ji = -Δτ * (-α[c] - 2*α2[c]*Δx - 3*α3[c]*Δx^2 - 4*α4[c]*Δx^3)
                            # evaluate Tr[(∂Γ/∂x)⋅A] = Tr[-Δτ⋅∂K/∂x⋅A′]
                            dSdx[p] += real(nΔτdKdx_ji * A′[i,j] + conj(nΔτdKdx_ji) * A′[j,i])
                        end
                        # if mass of final phonon is finite
                        if isfinite(M[p′])
                            # get off-diagonal matrix element of -Δτ⋅∂K/∂x
                            nΔτdKdx_ji = -Δτ * (α[c] + 2*α2[c]*Δx + 3*α3[c]*Δx^2 + 4*α4[c]*Δx^3)
                            # evaluate Tr[(∂Γ/∂x)⋅A] = Tr[-Δτ⋅∂K/∂x⋅A′]
                            dSdx[p′] += real(nΔτdKdx_ji * A′[i,j] + conj(nΔτdKdx_ji) * A′[j,i])
                        end
                    end
                end
            end
            # apply the wrapping transformation A′ := Γₙ⁻¹⋅A′⋅Γₙ
            if color != last(color_order)
                ldiv!(Γ, A′, color)
                rmul!(A′, Γ, color)
            end
        end
    end

    return nothing
end


# return the inverse of the exponentiated hopping matrix for a propagator
get_inv_exp_K(B::SymExactPropagator) = B.exppΔτKo2
get_inv_exp_K(B::AsymExactPropagator) = B.exppΔτK
get_inv_exp_K(B::SymChkbrdPropagator) = inv(B.expmΔτKo2)
get_inv_exp_K(B::AsymChkbrdPropagator) = inv(B.expmΔτK)

