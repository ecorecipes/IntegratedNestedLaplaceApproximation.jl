# R-INLA's control.update: the posterior of a fit's hyperparameters as the
# joint prior of a new fit (inla.R's inla.update.section, inla.c's
# inla_update_density), in place of their own priors.

"""
    ThetaUpdatePrior(fit)
    ThetaUpdatePrior(mode, σplus, σminus, sqrt_eigenvalues, eigenvectors)

R-INLA's `control.update = list(result = fit)`: the joint prior that a
previous fit's posterior gives the hyperparameters (on the internal scale),
the skewed Gaussian of its θ design. With `θ*` the fit's mode
(`mode\$theta`), `V` and `λ` the eigenvectors and eigenvalues of the
negative Hessian there (`misc\$cov.intern.eigenvectors` and
`1/misc\$cov.intern.eigenvalues`), `θ = θ* + V diag(1/√λ) z`, and each `zᵢ`
has a split Gaussian density, with scale `σᵢ⁺` above zero and `σᵢ⁻` below
(the fit's skewness corrections, `misc\$stdev.corr.positive` and
`misc\$stdev.corr.negative`):

`log π(θ) = Σᵢ [-½ (zᵢ/σᵢ^±)² - ½ log 2π - log((σᵢ⁺ + σᵢ⁻)/2) + log √λᵢ]`.

It replaces the priors of all the hyperparameters ([`inla`](@ref)'s
`control_update`). R-INLA normalises it with `+½ log(σᵢ⁺σᵢ⁻)` in place of
`-log((σᵢ⁺ + σᵢ⁻)/2)`, so that its prior integrates to
`Πᵢ (σᵢ⁺ + σᵢ⁻)/2 · √(σᵢ⁺σᵢ⁻)`, not one, and its marginal likelihood is
off by the log of that (a bug, fixed under both numerics). Under
[`INLACompat`](@ref) the rest is R-INLA's arithmetic, with `√λ` as R passes
it, `1/√(1/λ)`.
"""
struct ThetaUpdatePrior
    mode::Vector{Float64}
    σplus::Vector{Float64}
    σminus::Vector{Float64}
    sqrt_eigenvalues::Vector{Float64}
    eigenvectors::Matrix{Float64}
    function ThetaUpdatePrior(mode, σplus, σminus, sqrt_eigenvalues, eigenvectors)
        n = length(mode)
        all(==(n), (length(σplus), length(σminus), length(sqrt_eigenvalues))) && size(eigenvectors) == (n, n) ||
            throw(DimensionMismatch("an update prior needs n values of each and an n × n matrix of eigenvectors"))
        return new(Vector{Float64}(mode), Vector{Float64}(σplus), Vector{Float64}(σminus),
                   Vector{Float64}(sqrt_eigenvalues), Matrix{Float64}(eigenvectors))
    end
end

function ThetaUpdatePrior(fit::INLAResult)
    m = fit.theta.mode
    # R-INLA reports the covariance's eigenvalues, 1/λ, and R passes 1/√(1/λ).
    return ThetaUpdatePrior(fit.theta.best_θ, m.σplus, m.σminus, 1.0 ./ sqrt.(1.0 ./ m.eigenvalues), m.directions)
end

# The number of hyperparameters of a joint prior of them all (nothing if unknown).
ntheta_prior(p::ThetaUpdatePrior) = length(p.mode)
ntheta_prior(p::UserPrior) = p.ntheta
ntheta_prior(p) = nothing

"""
    ExpertJointPrior(f, names)

R-INLA's `control.expert = list(jp = inla.jp.define(f))`: the joint log prior
of all the free hyperparameters on the internal scale, `f(θ)`, or
`f(θ, names)` with their internal names (R-INLA's `.theta.desc`), in place
of their own priors. [`inla`](@ref)'s `control_expert = (jp = f,)` makes it,
with the model's names.
"""
struct ExpertJointPrior{F}
    f::F
    names::Vector{String}
end

logdensity(p::ExpertJointPrior, θ::AbstractVector, ::Numerics = ExactNumerics()) =
    applicable(p.f, θ, p.names) ? p.f(θ, p.names) : p.f(θ)

# The joint prior of control_expert's `jp` (a function, or a joint prior of
# all the hyperparameters such as a UserPrior) for a model with
# hyperparameters `names`.
expert_joint_prior(f::Function, names) = ExpertJointPrior(f, collect(String, names))
expert_joint_prior(p, names) = p

# control_update's or control_expert's joint prior of all the hyperparameters
# (R-INLA takes one at a time).
function theta_joint_prior(control_update::NamedTuple, control_expert::NamedTuple)
    prior = update_prior(control_update)
    haskey(control_expert, :jp) && prior !== nothing &&
        throw(ArgumentError("control_expert's jp and control_update's result each replace the hyperparameters' " *
                            "priors: give one"))
    return prior
end

# control_update's joint prior of the hyperparameters: `result`, a fit (whose
# posterior it is) or the prior itself; nothing for a fit without
# hyperparameters, as R-INLA writes no update then.
function update_prior(control_update::NamedTuple)
    unknown = setdiff(keys(control_update), (:result,))
    isempty(unknown) ||
        throw(ArgumentError("unsupported control_update options $(Tuple(unknown)); the package's is `result`"))
    result = get(control_update, :result, nothing)
    result isa INLAResult && return isempty(result.theta.best_θ) ? nothing : ThetaUpdatePrior(result)
    return result
end

function logdensity(p::ThetaUpdatePrior, θ::AbstractVector, numerics::Numerics = ExactNumerics())
    length(θ) == length(p.mode) ||
        throw(DimensionMismatch("control_update's prior has $(length(p.mode)) hyperparameters, θ has $(length(θ))"))
    return update_quadratic(p, θ, numerics) - update_log_constant(p)
end

"""
    update_quadratic(p, θ, numerics)

`Σᵢ -½ (zᵢ/σᵢ^±)²` of a [`ThetaUpdatePrior`](@ref) at `θ`; under
[`INLACompat`](@ref) as `inla_update_density` and `GMRFLib_ai_theta2z` compute
it, `zᵢ = √λᵢ Σⱼ Vⱼᵢ (θⱼ - θ*ⱼ)` with the products fused into the running
sum.
"""
function update_quadratic(p::ThetaUpdatePrior, θ::AbstractVector, ::Numerics)
    z = (p.eigenvectors' * (θ .- p.mode)) .* p.sqrt_eigenvalues
    return sum(-(zi / (zi > 0 ? sp : sm))^2 / 2 for (zi, sp, sm) in zip(z, p.σplus, p.σminus); init = zero(eltype(z)))
end

function update_quadratic(p::ThetaUpdatePrior, θ::AbstractVector{Float64}, ::INLACompat)
    u = θ .- p.mode
    value = 0.0
    for i in eachindex(p.mode)
        s = 0.0
        for j in eachindex(u)
            s = fma(p.eigenvectors[j, i], u[j], s)
        end
        z = s * p.sqrt_eigenvalues[i]
        t = z / (z > 0 ? p.σplus[i] : p.σminus[i])
        value = fma(-0.5, t * t, value)
    end
    return value
end

update_log_constant(p::ThetaUpdatePrior) =
    sum(LOG_2PI / 2 + log((sp + sm) / 2) - log(s) for (sp, sm, s) in zip(p.σplus, p.σminus, p.sqrt_eigenvalues);
        init = 0.0)
