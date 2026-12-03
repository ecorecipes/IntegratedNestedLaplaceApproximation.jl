"""
    ObservationBlock(likelihood, rows, y; aux = (;), weights = ones(length(rows)), lp_scale = zeros(Int, length(rows)))

Observations `y` of the linear-predictor rows `rows`, all with the same
`likelihood`. The responses are numbers, [`SurvivalTime`](@ref)s for
censored time-to-event data or [`MData`](@ref)s for families with
vector-valued responses. `aux` gives per-observation auxiliary data by
name (vectors, or scalars that apply to all). Names the family declares but
`aux` omits take the family's defaults (see `aux_defaults`). `weights`
multiply each observation's log-likelihood, as R-INLA's `weights` do.
`lp_scale` gives each observation's scaling of its linear predictor in the
likelihood (R-INLA's `lp.scale`): the index of its scale among the model's
`lp.scale` hyperparameters, or 0 for none (see [`LatentGaussianModel`](@ref)).
"""
struct ObservationBlock{L <: AbstractLikelihood, X <: NamedTuple, Y}
    likelihood::L
    rows::Vector{Int}
    y::Vector{Y}
    aux::X
    weights::Vector{Float64}
    lp_scale::Vector{Int}
end

ObservationBlock(likelihood, rows, y, aux, weights) =
    ObservationBlock(likelihood, rows, y, aux, weights, zeros(Int, length(rows)))

response_vector(y::AbstractVector{SurvivalTime}) = Vector{SurvivalTime}(y)
response_vector(y::AbstractVector) = Vector{Float64}(y)

function ObservationBlock(likelihood::AbstractLikelihood, rows::AbstractVector{<:Integer}, y::AbstractVector;
                          aux::NamedTuple = (;), weights::AbstractVector = ones(length(rows)),
                          lp_scale::AbstractVector{<:Integer} = zeros(Int, length(rows)))
    n = length(rows)
    length(y) == n == length(weights) == length(lp_scale) ||
        throw(DimensionMismatch("rows, y, weights and lp_scale must have equal lengths"))
    all(>=(0), lp_scale) || throw(ArgumentError("lp_scale must be 0 (no scaling) or the index of a scale"))
    defaults = aux_defaults(likelihood)
    for name in keys(aux)
        haskey(defaults, name) ||
            throw(ArgumentError("unknown auxiliary data `$name`; the family accepts $(keys(defaults))"))
    end
    full = map(keys(defaults)) do name
        v = get(aux, name, defaults[name])
        v isa AbstractVector ? Vector{Float64}(v) : fill(Float64(v), n)
    end
    auxdata = NamedTuple{keys(defaults)}(full)
    all(v -> length(v) == n, values(auxdata)) || throw(DimensionMismatch("auxiliary data must have length $n"))
    block = ObservationBlock(likelihood, Vector{Int}(rows), response_vector(y), auxdata, Vector{Float64}(weights),
                             Vector{Int}(lp_scale))
    check_support(block)
    return block
end

Base.length(b::ObservationBlock) = length(b.rows)

function check_support(b::ObservationBlock)
    θ = initial_hyperparameters(b.likelihood)
    for y in b.y
        y isa SurvivalTime && length(y.cure) != ncure(b.likelihood) &&
            throw(ArgumentError("a response has $(length(y.cure)) cure covariates but the likelihood has " *
                                "$(ncure(b.likelihood)) cure coefficients"))
    end
    for i in eachindex(b.y)
        check_response(b.likelihood, b.y[i], θ, observation_aux(b.aux, i), i)
    end
end

"""
    check_response(ℓ, y, θ, aux, i)

Throw an error if `y`, observation `i`, is not a valid response of the
likelihood `ℓ` with hyperparameters `θ` and auxiliary data `aux`: by
default, if it is outside the support of its distribution. Families with
other responses (such as [`MData`](@ref)) define their own checks.
"""
function check_response(ℓ::AbstractLikelihood, y, θ, aux, i)
    d = distribution(ℓ, 0.0, θ, aux)
    insupport(d, y) || throw(DomainError(y, "observation $i is outside the support of $(typeof(d))"))
    return nothing
end

initial_hyperparameters(ℓ::AbstractLikelihood) = [h.initial for h in hyperparameters(ℓ)]
