# BYM and BYM2: an intrinsic Besag effect plus unstructured noise on an
# augmented latent vector (η, u). Docs: docs/src/guide/inla.md.

"""
    BYM(graph; scale_model = false, adjust_for_con_comp = true,
        unstructured = nothing, spatial = nothing, numerics = ExactNumerics())

The Besag-York-Mollié model (R-INLA's `bym`) on an `n`-node `graph`: the
latent vector is `(η, u)` of length `2n`, with `u` a [`Besag`](@ref) effect of
precision `τᵤ` and `η = u + v`, `v ~ N(0, I/τᵥ)`:

    Q = [τᵥI  -τᵥI; -τᵥI  τᵥI + τᵤR].

The linear predictor uses `η` (the first half). The default constraint is
on `u`: sum to zero per connected component with at least two nodes.

Hyperparameters: `log τᵥ` and `log τᵤ`, both `LogGamma(1, 5e-4)`, initial 4.

R-INLA's normalising constant counts `log(1/√(2π))` for `n/2 + (n - r)/2`
nodes instead of the `2n - r` dimensions of the model; this is corrected
here (a constant shift of the log marginal likelihood).
"""
struct BYM <: AbstractLatentModel
    besag::Besag
    unstructured::Hyperparameter
end

function BYM(graph; scale_model::Bool = false, adjust_for_con_comp::Bool = true, unstructured = nothing,
             spatial = nothing, numerics::Numerics = ExactNumerics())
    v = Hyperparameter("Log precision for {} (idd component)", LogTransform(), LogGamma(1.0, 5e-4), 4.0;
                       user_name = "Precision for {} (iid component)")
    u = Hyperparameter("Log precision for {} (spatial component)", LogTransform(), LogGamma(1.0, 5e-4), 4.0;
                       user_name = "Precision for {} (spatial component)")
    besag = Besag(graph; scale_model = scale_model, adjust_for_con_comp = adjust_for_con_comp,
                  precision = override(u, spatial), numerics = numerics)
    return BYM(besag, override(v, unstructured))
end

nlatent(m::BYM) = 2 * nlatent(m.besag)
nvalues(m::BYM) = nlatent(m.besag)
hyperparameters(m::BYM) = [m.unstructured, m.besag.precision]
default_constr(::BYM) = true
intrinsic_rank_deficiency(m::BYM) = intrinsic_rank_deficiency(m.besag)
sum_to_zero_constraints(m::BYM) = besag_constraints(m.besag, nvalues(m), nlatent(m))

precision(m::BYM, θ) = bym_precision(exp(θ[1]), precision(m.besag, θ[2:2]))
# Qfunc_bym (inla-Qfunc.c): libamath's exp for both precisions.
precision(m::BYM, θ::AbstractVector{Float64}, numerics::INLACompat) =
    bym_precision(amath_exp(θ[1]), precision(m.besag, θ[2:2], numerics))

function bym_precision(τv, Qu)
    D = τv * sparse(1.0I, size(Qu, 1), size(Qu, 1))
    return [D -D; -D (D + Qu)]
end

function log_normalizing_constant(m::BYM, θ, r)
    n = nvalues(m)
    return (2n - r) * LOG_NORMC_GAUSSIAN + n / 2 * θ[1] + (n - r) / 2 * θ[2]
end

function bind_values(m::BYM, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    m.besag.scale_model || return m
    return BYM(bind_values(m.besag, 1:nvalues(m); numerics = numerics), m.unstructured)
end

"""
    BYM2(graph; adjust_for_con_comp = true, precision = nothing, phi = nothing,
         numerics = ExactNumerics())

The reparameterised BYM model of Riebler et al. (2016) (R-INLA's `bym2`) on
an `n`-node `graph`. The latent vector is `(η, u)` of length `2n`, with `u`
a scaled [`Besag`](@ref) effect (structure `R*`) and

    η = (√(1 - φ) v + √φ u)/√τ,   v ~ N(0, I),

so `τ` is the total precision and `φ ∈ (0, 1)` the proportion of variance
that is spatial:

    Q = [τ/(1-φ) I   -√(φτ)/(1-φ) I;  -√(φτ)/(1-φ) I   φ/(1-φ) I + R*].

Hyperparameters: `log τ` (`PCPrecision(1, 0.01)`, initial 4) and `logit φ`
(initial -3) with the PC prior of [`PCBYM2Phi`](@ref) (`u = 0.5`,
`α = 0.5`; `phi = PCBYM2Phi(u, α)` changes them). Under
[`INLACompat`](@ref) the φ prior is R-INLA's tabulated version of it (see
[`bym2_phi_prior`](@ref)).

R-INLA's normalising constant omits `(n - r) log(1/√(2π))` of the `u` part,
which every other intrinsic model includes; this is corrected here (a
constant shift of the log marginal likelihood).
"""
struct BYM2 <: AbstractLatentModel
    besag::Besag
    precision::Hyperparameter
    phi::Hyperparameter
end

function BYM2(graph; adjust_for_con_comp::Bool = true, precision = nothing, phi = nothing,
              numerics::Numerics = ExactNumerics())
    besag = Besag(graph; scale_model = true, adjust_for_con_comp = adjust_for_con_comp, numerics = numerics)
    τ = Hyperparameter("Log precision", LogTransform(), PCPrecision(1.0, 0.01), 4.0; user_name = "Precision")
    φ = override(Hyperparameter("Logit phi", LogitTransform(), PCBYM2Phi(0.5, 0.5), -3.0; user_name = "Phi"), phi)
    return BYM2(besag, override(τ, precision), attach_phi_prior(φ, (u, α) -> bym2_phi_prior(besag, u, α, numerics)))
end

nlatent(m::BYM2) = 2 * nlatent(m.besag)
nvalues(m::BYM2) = nlatent(m.besag)
hyperparameters(m::BYM2) = [m.precision, m.phi]
default_constr(::BYM2) = true
intrinsic_rank_deficiency(m::BYM2) = intrinsic_rank_deficiency(m.besag)
sum_to_zero_constraints(m::BYM2) = besag_constraints(m.besag, nvalues(m), nlatent(m))

function precision(m::BYM2, θ)
    n = nvalues(m)
    τ = exp(θ[1])
    φ = to_user(LogitTransform(), θ[2])
    return bym2_precision(m, τ, φ)
end

# Qfunc_bym2 (inla-Qfunc.c): libamath's exp for τ and φ = 1/(1 + exp(-θ₂)).
precision(m::BYM2, θ::AbstractVector{Float64}, ::INLACompat) =
    bym2_precision(m, amath_exp(θ[1]), 1.0 / (1.0 + amath_exp(-θ[2])))

function bym2_precision(m::BYM2, τ, φ)
    n = nvalues(m)
    E = sparse(1.0I, n, n)
    return [(τ / (1 - φ)) * E (-sqrt(φ * τ) / (1 - φ)) * E;
            (-sqrt(φ * τ) / (1 - φ)) * E (φ / (1 - φ)) * E + scaled_structure(m.besag)]
end

function log_normalizing_constant(m::BYM2, θ, r)
    n = nvalues(m)
    φ = to_user(LogitTransform(), θ[2])
    return (2n - r) * LOG_NORMC_GAUSSIAN + n / 2 * (θ[1] - log1p(-φ))
end

function bind_values(m::BYM2, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    besag = bind_values(m.besag, 1:nvalues(m); numerics = numerics)
    return BYM2(besag, m.precision, attach_phi_prior(m.phi, (u, α) -> bym2_phi_prior(besag, u, α, numerics)))
end
