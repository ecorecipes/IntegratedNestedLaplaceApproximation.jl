# The PC prior for the mixing parameter φ of BYM2, exact and as R-INLA's
# table, with the table prior (R's splines are in numerics/r_numerics.jl).
# Docs: docs/src/guide/inla.md, docs/src/api/hyperparameters_and_priors.md.

"""
    TablePrior(x, y)

R-INLA's `table:` prior: the log density of the internal value `θ`
interpolated through the points `(xᵢ, yᵢ)` by a natural cubic spline, and
extrapolated linearly outside them; under [`INLACompat`](@ref) as GMRFLib's
splines do, with GSL's spline ([`GMRFLibSpline`](@ref)), through the points
as R-INLA reads them: R writes the table as text with `paste()`, which keeps
15 significant digits, and R-INLA's R code reads it back with
`as.numeric()`.
"""
struct TablePrior{S, C} <: HyperPrior
    spline::S
    compat::C
end
TablePrior(x::AbstractVector, y::AbstractVector) =
    TablePrior(GMRFLibSpline(x, y, ExactNumerics()), CompatSplines(x, y; text = true))

function logdensity(p::TablePrior, θ)
    s = p.spline
    s.xmin < θ < s.xmax && return evaluate(s.spline, θ)
    t = clamp(ForwardDiff.value(θ), s.xmin, s.xmax)
    slope = t == s.xmax ? s(t + 1) - s(t) : s(t) - s(t - 1)
    return s(t) + (θ - t) * slope
end

# inla_eval_table: GMRFLib_spline_eval, with its extrapolation.
logdensity(p::TablePrior, θ::Float64, ::INLACompat) = p.compat()(θ)

"""
    PCBYM2Phi(γinv, u, α; table = nothing)

The penalised-complexity prior for the mixing parameter `φ` of [`BYM2`](@ref)
(Riebler et al. 2016) on `θ = logit φ`, with `P(φ < u) = α`. The base model is
`φ = 0`. `γinv` holds `1/γᵢ` for the eigenvalues `γᵢ` of the scaled Besag
structure `R*` (0 on its null space). With `aᵢ = 1/γᵢ - 1`, the distance from
the base model is

    d(φ) = √(2 KLD) = √(Σᵢ φaᵢ - log(1 + φaᵢ)),

`d` has an exponential prior with rate `λ = -log(1 - α)/d(u)`, and

    log π(θ) = log λ - λ d(φ) + log d′(θ).

If `table` is a [`TablePrior`](@ref), it is used instead: R-INLA's
tabulation of the same density (see [`bym2_phi_prior`](@ref)).
"""
struct PCBYM2Phi{T} <: HyperPrior
    γinv::Vector{Float64}
    u::Float64
    α::Float64
    λ::Float64
    table::T
end

function PCBYM2Phi(γinv::AbstractVector, u::Real, α::Real; table = nothing)
    0 < u < 1 && 0 < α < 1 || throw(ArgumentError("PC prior for φ needs 0 < u < 1 and 0 < α < 1"))
    λ = -log(1 - α) / pc_bym2_distance(γinv, log(u / (1 - u)))[1]
    return PCBYM2Phi(Vector{Float64}(γinv), Float64(u), Float64(α), λ, table)
end

"""
    PCBYM2Phi(u, α)

The prior given by `u` and `α` alone, as R-INLA's
`hyper = list(phi = list(prior = "pc", param = c(u, α)))`: the model it is
given to ([`BYM2`](@ref), [`RW2DIID`](@ref)) fills in the eigenvalues of its
structure, e.g. `BYM2(graph; phi = PCBYM2Phi(0.5, 2/3))`.
"""
function PCBYM2Phi(u::Real, α::Real)
    0 < u < 1 && 0 < α < 1 || throw(ArgumentError("PC prior for φ needs 0 < u < 1 and 0 < α < 1"))
    return PCBYM2Phi(Float64[], Float64(u), Float64(α), NaN, nothing)
end

# A PC prior for φ completed for a model's structure: `prior(u, α)` gives the
# model's version of it. Other priors are kept as they are.
attach_phi_prior(φ::Hyperparameter, prior) = φ.prior isa PCBYM2Phi ? override(φ, prior(φ.prior.u, φ.prior.α)) : φ

# x - log(1 + x) = x²/2 - x³/3 + …, accurate for small x.
function xmlog1p(x)
    abs(x) >= 0.01 && return x - log1p(x)
    t = zero(x) - 1 / 11
    for k in 10:-1:2
        t = (iseven(k) ? 1 / k : -1 / k) + x * t
    end
    return x * x * t
end

# d and dd/dθ at θ = logit φ, with 1 + φaᵢ = (1 - φ) + φ/γᵢ evaluated without
# cancellation for φ near 1.
function pc_bym2_distance(γinv, θ)
    φ, ψ = 1 / (1 + exp(-θ)), 1 / (1 + exp(θ))
    d2 = zero(φ)
    dd2 = zero(φ)
    for g in γinv
        x = φ * (g - 1)
        d2 += abs(x) < 0.01 ? xmlog1p(x) : x - log(ψ + φ * g)
        dd2 += φ * (g - 1)^2 / (ψ + φ * g)
    end
    d = sqrt(d2)
    return d, dd2 / (2d) * φ * ψ
end

function logdensity(p::PCBYM2Phi{Nothing}, θ)
    isempty(p.γinv) && throw(ArgumentError("PCBYM2Phi(u, α) must be given to a model (BYM2 or RW2DIID) before use"))
    d, dθ = pc_bym2_distance(p.γinv, θ)
    return log(p.λ) - p.λ * d + log(dθ)
end
logdensity(p::PCBYM2Phi{<:TablePrior}, θ) = logdensity(p.table, θ)

"""
    bym2_phi_prior(besag, u, α, numerics)

The default prior of `logit φ` in [`BYM2`](@ref): [`PCBYM2Phi`](@ref) for the
scaled Besag model `besag`. Under [`INLACompat`](@ref) it carries R-INLA's
table, computed as R's `inla.pc.bym.phi` computes it
([`rinla_bym2_phi_table`](@ref)).
"""
function bym2_phi_prior(besag::Besag, u::Real, α::Real, numerics::Numerics)
    γ = sort(eigvals(Symmetric(Matrix(scaled_structure(besag)))); rev = true)
    k = count(c -> length(c) >= 2, besag.components)
    n = length(γ)
    positive = γ[1:(n - k)]
    γinv = vcat(1 ./ positive, zeros(k))
    numerics isa INLACompat || return PCBYM2Phi(γinv, u, α)
    return with_numerics(() -> PCBYM2Phi(γinv, u, α; table = rinla_bym2_phi_table(besag, u, α)), numerics)
end

"""
    rinla_bym2_phi_table(besag, u, α)

R-INLA's table of the PC prior of `logit φ` for BYM2 (`inla.pc.bym.phi` for
a graph), in R's order of operations: the scaling of each connected
component by `inla.qinv` of `R + max(diag R) √ε I` under its sum-to-zero
constraint (`inla.scale.model.internal`), the mean marginal variance `f`,
the constrained log-determinants of the scaled `R + (√ε + φ/(1-φ)) I` for
`φ = 0` and the 28 mixing parameters at `logit φ ∈ {-15, …, 12}`
(`inla.qlogdet`), the distances `d(φ)`, then `pc_phi_table`. The
factorisations are the TAUCS port's, in R-INLA's ordering, as the `inla`
program's `qinv` and `qlogdet` modes compute them, and R's `log` and `exp`
the C library's.
"""
function rinla_bym2_phi_table(besag::Besag, u::Real, α::Real)
    W = besag.adjacency
    n = size(W, 1)
    R = besag_structure(W)
    variances = zeros(n)
    Qscaled = copy(R)
    rows = Vector{Float64}[]
    ε = sqrt(eps())
    for c in besag.components
        if length(c) == 1
            Qscaled[c[1], c[1]] = 1.0
            variances[c[1]] = 1.0
            continue
        end
        RR = R[c, c]
        ridge = maximum(diag(RR)) * ε
        Σ = gmrflib_mode_qinv(RR + ridge * I, GMRFLibConstraint(ones(1, length(c)), [0.0]; scale = true,
                                                                 internal_opt = true))
        v = [Σ[i, i] for i in eachindex(c)]
        fac = libm_exp(r_mean(libm_log.(v)))
        Qscaled[c, c] = fac .* RR
        variances[c] = v ./ fac
        row = zeros(n)
        row[c] .= 1.0
        push!(rows, row)
    end
    f = r_mean(variances) - 1.0
    φ = [1 / (1 + libm_exp(-x)) for x in vcat(-15.0:1.0:0.0, 1.0:12.0)]
    φs = vcat(0.0, φ)
    shifts = ε .+ φs ./ (1.0 .- φs)
    constraint = GMRFLibConstraint(reduce(vcat, permutedims.(rows)), zeros(length(rows)); scale = true,
                                   internal_opt = true)
    logdets = gmrflib_mode_qlogdet(Qscaled, shifts, constraint)
    q1 = logdets[1]
    D = logdets[2:end]
    aa = n .* φ .* f
    bb = (n .* libm_log.((1.0 .- φ) ./ φ) .+ D) .- (q1 .- n .* libm_log.(φ))
    d = sqrt.(max.(0.0, aa .- bb))
    return pc_phi_table(φ, d, u, α)
end

# The tail of R's inla.pc.bym.phi: from the distances d at the mixing
# parameters φ to R-INLA's table of log π(logit φ), with R's splines
# (r_splinefun), which evaluate a vector keeping the interval of the previous
# point, so that a point on a knot takes the piece on its left, and R's `exp`
# and `log`, the C library's.
function pc_phi_table(φ, d, u, α)
    u, α = Float64(u), Float64(α)
    keep = d .> 0
    θk = libm_log.(φ[keep] ./ (1 .- φ[keep]))
    ff = r_splinefun(θk, libm_log.(d[keep]))
    θ = r_seq(minimum(θk) - 0, maximum(θk), 10000)
    φs = 1 ./ (1 .+ libm_exp.(-θ))
    core = r_splinefun(θ, libm_log.(libm_exp.(ff(θ))))
    slope = r_spline_derivative(core)
    dθ = libm_exp.(core(libm_log.(φs ./ (1 .- φs))))
    λ = -libm_log(1 - α) / libm_exp(core(libm_log(u / (1 - u))))
    logprior = (libm_log(λ) .- λ .* dθ) .+ libm_log.(abs.(libm_exp.(core(θ)) .* slope(θ)))
    h = diff(θ)
    ssum = foldl(+, libm_exp.(logprior) .* (vcat(0.0, h) .+ vcat(h, 0.0))) / 2.0
    logprior = logprior .- libm_log(ssum)
    # R-INLA's R code writes the table with paste(), as text
    θ, logprior = r_character_value.(θ), r_character_value.(logprior)
    return TablePrior(GMRFLibSpline(θ, logprior, ExactNumerics()), CompatSplines(θ, logprior))
end
