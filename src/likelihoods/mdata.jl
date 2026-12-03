# Vector-valued responses (R-INLA's inla.mdata): several responses per
# observation, with covariates for a second linear predictor of the family.
# Docs: docs/src/guide/likelihoods.md.

"""
    MData(y, x = Float64[])

A vector-valued response, as R-INLA's `inla.mdata`: the responses `y` of one
observation (the counts of repeated visits to a site, say) and covariates `x`
that the family uses in a linear predictor of its own (a "simple" predictor,
whose coefficients are hyperparameters). `y` may be a number.

Missing values (`missing` or `NaN`) are kept as `NaN`. Missing responses
keep their place, so that a family can match them with their covariates, and
are ignored; an observation whose responses are all missing has no data, and
its row of the linear predictor is a prediction. Missing covariates count as
zero, as in R-INLA; other data in `x` (such as `E`) must not be missing.

The families [`Inflated`](@ref), [`NMixture`](@ref) and [`Occupancy`](@ref)
take `MData` responses, and so do [`ThinnedPoisson`](@ref),
[`RandomlyCensoredPoisson`](@ref), [`GGaussian`](@ref) and
[`GGaussianS`](@ref), whose data are otherwise auxiliary; [`mdata`](@ref)
builds a column of them, as `inla.mdata` does.
"""
struct MData
    y::Vector{Float64}
    x::Vector{Float64}
    function MData(y::AbstractVector, x::AbstractVector = Float64[])
        missing_as_nan(v) = Float64[ismissing(a) ? NaN : a for a in v]
        return new(missing_as_nan(y), missing_as_nan(x))
    end
end
MData(y::Union{Real, Missing}, x::AbstractVector = Float64[]) = MData([y], x)

Base.:(==)(a::MData, b::MData) = isequal(a.y, b.y) && isequal(a.x, b.x)
Base.hash(d::MData, h::UInt) = hash((d.y, d.x), hash(MData, h))

function Base.show(io::IO, d::MData)
    show_values(v) = "[" * join((isnan(a) ? "missing" : string(a) for a in v), ", ") * "]"
    print(io, "MData(", show_values(d.y))
    isempty(d.x) || print(io, ", ", show_values(d.x))
    print(io, ")")
end

# A covariate's value: missing ones count as zero, as in R-INLA.
covariate_value(v) = isnan(v) ? zero(v) : v

"""
    mdata(Y, X...)

A vector of [`MData`](@ref) responses, one per row of `Y`, as R-INLA's
`inla.mdata(Y, X...)`: row `i` of the vector or matrix `Y` holds the
responses of observation `i`, and row `i` of the covariates `X...` its
covariates, in order. Each covariate is a vector, a matrix or a number that
applies to every observation (`mdata(Y, 1, x)` is `inla.mdata(Y, 1, x)`, an
intercept and a covariate). Missing values may be `missing` or `NaN`.
"""
function mdata(Y::AbstractVecOrMat, X...)
    n = size(Y, 1)
    columns = map(X) do x
        x isa AbstractVecOrMat || return fill(x, n, 1)
        size(x, 1) == n || throw(DimensionMismatch("covariates have $(size(x, 1)) rows, the responses $n"))
        return x isa AbstractVector ? reshape(x, n, 1) : x
    end
    Z = isempty(columns) ? zeros(n, 0) : reduce(hcat, columns)
    return [MData(Y isa AbstractVector ? [Y[i]] : Y[i, :], Z[i, :]) for i in 1:n]
end

"""
    observed_responses(y::MData)

The indices of the responses of `y` that are not missing.
"""
observed_responses(y::MData) = findall(!isnan, y.y)

# The front end's response of one row: missing when no response is observed.
response_value(y::MData) = all(isnan, y.y) ? missing : y
response_vector(y::AbstractVector{MData}) = Vector{MData}(y)

check_response(ℓ::AbstractLikelihood, ::MData, θ, aux, i) = mdata_rejected(ℓ, i)
mdata_rejected(ℓ, i) =
    throw(ArgumentError("observation $i is an MData response, which $(likelihood_family_name(ℓ)) does not take"))
likelihood_family_name(ℓ::AbstractLikelihood) = string(typeof(ℓ))

# A family takes MData responses if its check or its log-density does, and
# R-INLA's families where they say so.
check_response(ℓ::Likelihood, y::MData, θ, aux, i) = check_family_response(ℓ, y, θ, aux, i)
check_response(ℓ::Likelihood{<:BuiltinFamily}, ::MData, θ, aux, i) = mdata_rejected(ℓ, i)
Distributions.logpdf(d::FamilyDistribution, y::MData) = family_logpdf(d.family, y, d.μ, d.θ, d.aux)
Distributions.insupport(d::FamilyDistribution, y::MData) = logpdf(d, y) > -Inf

# Families whose responses must be MData: `check_response` for other responses.
function mdata_required(ℓ, i)
    throw(ArgumentError("observation $i: $(likelihood_family_name(ℓ)) takes MData responses (see `mdata`)"))
end

"""
    simple_predictor(y::MData, β)

The second, "simple" linear predictor `xᵀβ` of an [`MData`](@ref)
response, for coefficients `β` (hyperparameters of the family).
"""
function simple_predictor(y::MData, β)
    length(β) == length(y.x) ||
        throw(DimensionMismatch("the response has $(length(y.x)) covariates for $(length(β)) coefficients"))
    return sum(β[k] * covariate_value(y.x[k]) for k in eachindex(y.x); init = zero(eltype(β)))
end

# The option `covariates` of family F from its MData responses `y`, whose
# numbers of covariates (`count` of each response) must agree.
function covariate_options(F, y; count = v -> length(v.x))
    counts = unique(count(v) for v in y if v isa MData)
    length(counts) <= 1 || throw(ArgumentError("the MData responses of $F have different numbers of covariates $counts"))
    return isempty(counts) ? (;) : (covariates = only(counts),)
end

# The hyperparameters β₁, …, β_K of a simple predictor, named and with priors
# as R-INLA: `name(k)` for βₖ, with prior N(first_mean, first_precision) and
# initial value `first_initial` for β₁, N(0, precision) and 0 for the others.
function simple_coefficients(name, K::Integer; first_mean, first_initial, first_precision, precision)
    hyper = ntuple(K) do k
        Hyperparameter(name(k), IdentityTransform(),
                       k == 1 ? GaussianPrior(first_mean, first_precision) : GaussianPrior(0.0, precision),
                       k == 1 ? first_initial : 0.0)
    end
    return NamedTuple{ntuple(k -> Symbol("beta$k"), K)}(hyper)
end

# M17's families whose R-INLA response inla.mdata(y, a₁, …, a_m, z₁, …, z_K)
# holds their auxiliary data a (`mdata_leading`) and the covariates z of
# their simple predictor: tpoisson and rcpoisson (E, event, offset),
# ggaussian (scale) and ggaussianS (offset). With an MData response these
# data come from it rather than from the auxiliary data.
const AuxMDataFamily = Union{ThinnedPoissonFamily, RandomlyCensoredPoissonFamily, GGaussianFamily, GGaussianSFamily}

mdata_leading(::Union{ThinnedPoissonFamily, RandomlyCensoredPoissonFamily}) = (:E, :event, :z_offset)
mdata_leading(::GGaussianFamily) = (:scale,)
mdata_leading(::GGaussianSFamily) = (:z_offset,)

# The auxiliary data `aux` with the family's data from the MData response y.
function mdata_aux(ℓ::Likelihood{<:AuxMDataFamily}, y::MData, aux)
    lead = mdata_leading(ℓ.family)
    names = (lead..., simple_covariates(ℓ.family.covariates)...)
    values = ntuple(k -> k <= length(lead) ? y.x[k] : covariate_value(y.x[k]), length(names))
    return merge(aux, NamedTuple{names}(values))
end

function check_mdata_aux(ℓ::Likelihood{<:AuxMDataFamily}, y::MData, θ, aux, i)
    f = ℓ.family
    name = family_name(f)
    lead = mdata_leading(f)
    K = f.covariates
    length(y.y) == 1 || throw(ArgumentError("observation $i: $name takes one response per observation, not $(length(y.y))"))
    length(y.x) == length(lead) + K ||
        throw(DimensionMismatch("observation $i: the MData response of $name holds $(join(lead, ", ")) and $K " *
                                "covariates, not $(length(y.x)) values"))
    any(isnan, view(y.x, 1:length(lead))) &&
        throw(ArgumentError("observation $i: missing $(join(lead, ", ")) in the MData response of $name"))
    defaults = aux_defaults(f)
    all(name -> aux[name] == defaults[name], keys(defaults)) ||
        throw(ArgumentError("observation $i: give the data of $name in its MData response or as auxiliary data, not both"))
    return check_response(ℓ, only(y.y), θ, mdata_aux(ℓ, y, aux), i)
end

# The number of covariates from the MData responses.
function family_for_data(f::F, y, names) where {F <: AuxMDataFamily}
    o = covariate_options(family_name(f), y; count = v -> length(v.x) - length(mdata_leading(f)))
    return isempty(o) ? f : F(o.covariates)
end

check_response(ℓ::Likelihood{<:AuxMDataFamily}, y::MData, θ, aux, i) = check_mdata_aux(ℓ, y, θ, aux, i)
loglik(ℓ::Likelihood{<:AuxMDataFamily}, y::MData, η, θ, aux) = loglik(ℓ, only(y.y), η, θ, mdata_aux(ℓ, y, aux))
loglik(ℓ::Likelihood{<:AuxMDataFamily}, y::MData, η, θ, aux, numerics::Numerics) =
    loglik(ℓ, only(y.y), η, θ, mdata_aux(ℓ, y, aux), numerics)
likelihood_cdf(ℓ::Likelihood{<:AuxMDataFamily}, y::MData, η, θ, aux, numerics::Numerics) =
    likelihood_cdf(ℓ, only(y.y), η, θ, mdata_aux(ℓ, y, aux), numerics)
