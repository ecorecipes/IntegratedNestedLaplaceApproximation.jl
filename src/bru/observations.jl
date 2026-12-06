# inlabru's observation models (bru_obs): a likelihood, a response and a
# predictor expression of component effects and data.
# Docs: docs/src/guide/bru.md.

"""
    BruObservation

An inlabru observation model ([`observation`](@ref)): the `likelihood`, the
`response` and auxiliary inputs (`E`, `Ntrials`, `scale`, `weights`) on
`data`, and the `predictor`, a function `(effects, data) -> η` of the
components' effects (a `NamedTuple` of vectors by label) and the data
(`nothing` for the sum of the components used). `used` lists the component
labels the predictor may refer to (`nothing`: all). `additive` marks a
predictor that is a sum of effects and data, hence linear in the latent
variables. `rowwise` means row `i` of the predictor (before any
aggregation) depends only on row `i` of the effects. A model whose data
depend on the numerics (the integration points of a Poisson process) keeps
them as `numerics`, with `remake(numerics)` to build it for a fit's.
"""
struct BruObservation
    likelihood::AbstractLikelihood
    response::Any
    predictor::Union{Nothing, Function}
    used::Union{Nothing, Vector{String}}
    additive::Bool
    rowwise::Bool
    data::Any
    E::Any
    Ntrials::Any
    scale::Any
    weights::Any
    tag::String
    response_data::Any
    aggregation::Any
    numerics::Union{Nothing, Numerics}
    remake::Union{Nothing, Function}
    control_gcpo::Union{Nothing, NamedTuple}
    blocks::Union{Nothing, Vector{Int}}
end

# The observation model `obs`, built with `numerics`, which `remake` builds for others.
with_remake(obs::BruObservation, numerics::Numerics, remake::Function) =
    BruObservation(obs.likelihood, obs.response, obs.predictor, obs.used, obs.additive, obs.rowwise, obs.data, obs.E,
                   obs.Ntrials, obs.scale, obs.weights, obs.tag, obs.response_data, obs.aggregation, numerics, remake,
                   obs.control_gcpo, obs.blocks)

# The observation model `obs` with the blocks of its rows (a Poisson
# process's, for group-CPO by block).
with_blocks(obs::BruObservation, blocks::Vector{Int}) =
    BruObservation(obs.likelihood, obs.response, obs.predictor, obs.used, obs.additive, obs.rowwise, obs.data, obs.E,
                   obs.Ntrials, obs.scale, obs.weights, obs.tag, obs.response_data, obs.aggregation, obs.numerics,
                   obs.remake, obs.control_gcpo, blocks)

"""
    for_numerics(obs, numerics)

The observation model `obs` for a fit with `numerics`: rebuilt if its data
depend on the numerics (the integration points of a Poisson process, fmesher's
under [`INLACompat`](@ref)) and were built with others.
"""
for_numerics(obs::BruObservation, numerics::Numerics) =
    obs.remake === nothing || obs.numerics == numerics ? obs : obs.remake(numerics)

const AGGREGATION_TYPES = (:sum, :average, :logsumexp, :logaverageexp, :logitaverage, :logitsum_log,
                           :logitsum_identity, :logitaverage_log, :logitaverage_identity)

# The aggregation types whose weights are rescaled to sum to 1 in each block,
# and the link of the logit types (`:logit`, `:log`, `:identity`).
rescaled_aggregation(type::Symbol) = type in (:average, :logaverageexp, :logitaverage, :logitaverage_log,
                                              :logitaverage_identity)
logit_aggregation_link(type::Symbol) =
    type in (:logitsum_log, :logitaverage_log) ? :log :
    type in (:logitsum_identity, :logitaverage_identity) ? :identity : :logit

"""
    Aggregation(type, block, weights, nblock)

An observation model's aggregation of its predictor from the rows of its
data to `nblock` response rows (inlabru's `bm_aggregate`, `bm_logsumexp`,
`bm_logitaverage` and `bm_logitsum`). Row `i` contributes to block
`block[i]` with weight `wᵢ = weights[i]`; `pᵢ = 1/(1 + e^{-ηᵢ})`.

* `:sum`: `Σᵢ wᵢ ηᵢ`; `:average`: the same with the weights rescaled to sum
  to 1 in each block.
* `:logsumexp`: `log Σᵢ wᵢ exp(ηᵢ)`; `:logaverageexp`: the same with
  rescaled weights.
* `:logitaverage`: `logit(Σᵢ wᵢ pᵢ)` with rescaled weights, the logit of
  the block's average probability (`bm_logitsum(rescale = TRUE, link =
  "logit")`).
* `:logitsum_log`: `log Σᵢ wᵢ pᵢ`; `:logitsum_identity`: `Σᵢ wᵢ pᵢ`
  (`bm_logitsum(link = "log")`, `link = "identity"`).
* `:logitaverage_log` and `:logitaverage_identity`: the same with rescaled
  weights, the log of the block's average probability and the average
  itself (`bm_logitsum(rescale = TRUE, link = "log")`, `link = "identity"`).

The logit types work on `log pᵢ` and `log(1 - pᵢ)` with log-sum-exp, as
inlabru does.

`raw_weights` keeps the weights as given, from which [`INLACompat`](@ref)
computes as inlabru does in R ([`inlabru_aggregate`](@ref)). `cp_points > 0` marks
the compressed Poisson-process likelihood ([`observation`](@ref)), whose first
`cp_points` rows are points and the others integration points.
"""
struct Aggregation
    type::Symbol
    block::Vector{Int}
    weights::Vector{Float64}
    nblock::Int
    raw_weights::Vector{Float64}
    cp_points::Int
    function Aggregation(type::Symbol, block::AbstractVector{<:Integer}, weights::AbstractVector{<:Real}, nblock::Integer;
                         raw_weights::AbstractVector{<:Real} = weights, cp_points::Integer = 0)
        type === :logitsum_logit &&
            throw(ArgumentError("aggregate = :logitsum_logit needs rescaled weights; use :logitaverage"))
        type in AGGREGATION_TYPES ||
            throw(ArgumentError("aggregate must be one of $(join(repr.(AGGREGATION_TYPES), ", ")), not :$type"))
        length(block) == length(weights) || throw(DimensionMismatch("one block and weight per data row"))
        all(b -> 1 <= b <= nblock, block) || throw(ArgumentError("blocks must lie in 1:$nblock"))
        w = Vector{Float64}(weights)
        if rescaled_aggregation(type)
            total = zeros(nblock)
            for (b, wi) in zip(block, w)
                total[b] += wi
            end
            w = [wi / total[b] for (b, wi) in zip(block, w)]
        end
        return new(type, Vector{Int}(block), w, Int(nblock), Vector{Float64}(raw_weights), Int(cp_points))
    end
end

"""
    aggregate(a::Aggregation, η)

The aggregated predictor of the blocks, from `η` on the data rows.
"""
function aggregate(a::Aggregation, η::AbstractVector)
    if a.type in (:sum, :average)
        out = zeros(eltype(η), a.nblock)
        for (i, b) in enumerate(a.block)
            out[b] += a.weights[i] * η[i]
        end
        return out
    end
    a.type in (:logsumexp, :logaverageexp) && return block_logsumexp(a, η)
    logp = block_logsumexp(a, -log1pexp.(-η))              # log Σ wᵢ pᵢ
    link = logit_aggregation_link(a.type)
    link === :log && return logp
    link === :identity && return exp.(logp)
    return logp .- block_logsumexp(a, -log1pexp.(η))       # log Σ wᵢ pᵢ - log Σ wᵢ (1 - pᵢ)
end

# log Σᵢ wᵢ exp(vᵢ) in each block, each shifted by its largest term.
function block_logsumexp(a::Aggregation, v::AbstractVector)
    T = eltype(v)
    top = fill(T(-Inf), a.nblock)
    for (i, b) in enumerate(a.block)
        a.weights[i] > 0 && (top[b] = max(top[b], v[i] + log(a.weights[i])))
    end
    total = zeros(T, a.nblock)
    for (i, b) in enumerate(a.block)
        a.weights[i] > 0 && (total[b] += exp(v[i] + log(a.weights[i]) - top[b]))
    end
    return top .+ log.(total)
end

"""
    aggregation_jacobian(a::Aggregation, η)

The sparse Jacobian `∂aggregate(a, η)/∂η`, one row per block. Row `i`
contributes to block `b = block[i]`:

* `wᵢ` for sums and averages;
* `wᵢ e^{ηᵢ - gᵦ}` for log-sum-exp types, where `g` is the aggregate;
* `wᵢ pᵢ (1 - pᵢ)` divided by `Σ wⱼ pⱼ` (the log link: `:logitsum_log`,
  `:logitaverage_log`), by nothing (the identity: `:logitsum_identity`,
  `:logitaverage_identity`), or by `Σ wⱼ pⱼ` and `Σ wⱼ (1 - pⱼ)` and summed
  (`:logitaverage`).
"""
function aggregation_jacobian(a::Aggregation, η::AbstractVector{<:Real})
    n, b, w = length(a.block), a.block, a.weights
    if a.type in (:sum, :average)
        x = copy(w)
    elseif a.type in (:logsumexp, :logaverageexp)
        g = block_logsumexp(a, η)
        x = [w[i] > 0 ? exp(η[i] + log(w[i]) - g[b[i]]) : 0.0 for i in 1:n]
    else
        logp, logq = -log1pexp.(-η), -log1pexp.(η)
        lw = [w[i] > 0 ? log(w[i]) + logp[i] + logq[i] : -Inf for i in 1:n]   # log(wᵢ pᵢ (1 - pᵢ))
        link = logit_aggregation_link(a.type)
        if link === :identity
            x = exp.(lw)
        else
            P = block_logsumexp(a, logp)
            x = [exp(lw[i] - P[b[i]]) for i in 1:n]
            if link === :logit
                Q = block_logsumexp(a, logq)
                x .+= [exp(lw[i] - Q[b[i]]) for i in 1:n]
            end
        end
    end
    return sparse(b, 1:n, x, a.nblock, n)
end

# The observation model `obs` with the aggregation `a`.
with_aggregation(obs::BruObservation, a::Aggregation) =
    BruObservation(obs.likelihood, obs.response, obs.predictor, obs.used, obs.additive, obs.rowwise, obs.data, obs.E,
                   obs.Ntrials, obs.scale, obs.weights, obs.tag, obs.response_data, a, obs.numerics, obs.remake,
                   obs.control_gcpo, obs.blocks)

include("r_aggregation.jl")

# `observation(response, predictor; ...)` (src/frontend/api_names.jl), inlabru's bru_obs.
function bru_observation(response, predictor::Union{Nothing, Function} = nothing; family = Normal(), data = nothing,
                         E = nothing, Ntrials = nothing, scale = nothing, weights = nothing, used = nothing,
                         additive::Bool = predictor === nothing, rowwise::Bool = true, tag::AbstractString = "",
                         response_data = nothing, aggregate = nothing, aggregate_block = :block,
                         aggregate_weights = nothing, response_block = nothing, domain = nothing, samplers = nothing,
                         ips = nothing, method::Symbol = :stable, nsub = nothing, nsub1 = nothing, nsub2 = nothing,
                         control_gcpo = nothing, numerics::Numerics = ExactNumerics())
    labels = used === nothing ? nothing : String.(collect(used))
    computed = domain !== nothing && ips === nothing
    rows = data
    if domain !== nothing || ips !== nothing
        aggregate === nothing &&
            throw(ArgumentError("`domain` and `ips` give the rows of an aggregation (`aggregate`), or the " *
                                "integration points of a point process (`family = :cp`)"))
        rows = integration_data(computed ? integration_points(domain; samplers, method, nsub, nsub1, nsub2, numerics) :
                                ips, data)
    end
    rows === nothing && throw(ArgumentError("an observation model needs `data`"))
    table = Tables.columntable(rows)
    responses, aggregation, linear = response_data, nothing, additive
    if aggregate !== nothing
        response_data === nothing && throw(ArgumentError("aggregation needs `response_data` with the response"))
        responses = Tables.columntable(response_data)
        n, nresponse = Tables.rowcount(table), Tables.rowcount(responses)
        targets = response_block !== nothing ? evaluate_input(response_block, responses, nresponse) :
                  hasproperty(responses, :block) ? collect(responses.block) : nothing
        block = aggregation_rows(evaluate_input(aggregate_block, table, n), targets)
        weights_given = aggregate_weights !== nothing ? aggregate_weights : hasproperty(table, :weight) ? :weight : 1.0
        aggregation = Aggregation(Symbol(aggregate), block, Float64.(evaluate_input(weights_given, table, n)),
                                  nresponse)
        # Sums and averages of an additive predictor stay linear (one INLA run, as in inlabru).
        linear = additive && aggregation.type in (:sum, :average)
    elseif response_data !== nothing
        responses = Tables.columntable(response_data)
    end
    y = aggregation === nothing ? response_values(evaluate_input(response, table, Tables.rowcount(table))) :
        response_values(evaluate_input(response, responses, aggregation.nblock))
    given = Tuple(name for (name, spec) in ((:E, E), (:Ntrials, Ntrials), (:scale, scale)) if spec !== nothing)
    likelihood = observation_likelihood(family, y, given)
    obs = BruObservation(likelihood, response, predictor, labels, linear, rowwise, table, E, Ntrials, scale,
                         weights, String(tag), responses, aggregation, nothing, nothing, gcpo_settings(control_gcpo),
                         nothing)
    computed || return obs
    # Integration points computed here follow the numerics of the fit (see for_numerics).
    return with_remake(obs, numerics,
                       other -> bru_observation(response, predictor; family, data, E, Ntrials, scale, weights, used,
                                                additive, rowwise, tag, response_data, aggregate, aggregate_block,
                                                aggregate_weights, response_block, domain, samplers, method, nsub,
                                                nsub1, nsub2, control_gcpo, numerics = other))
end

# The response row of each data row of an aggregation, from the data rows'
# blocks: rows of the response, or values matched to the response's blocks
# `targets` (the first match, as R's match()).
function aggregation_rows(blocks::AbstractVector, targets)
    if targets === nothing
        k = findfirst(b -> !(b isa Real && isinteger(b)), blocks)
        k === nothing ||
            throw(ArgumentError("block `$(blocks[k])` is not a row of `response_data`; blocks of other values are " *
                                "matched to the response's blocks, `response_block`"))
        return Int.(blocks)
    end
    rows = indexin(blocks, collect(targets))
    k = findfirst(isnothing, rows)
    k === nothing || throw(ArgumentError("block `$(blocks[k])` of the data is not among the response's blocks"))
    return Int.(rows)
end

# Integration points as the rows of an aggregation (inlabru's bru_agg_data):
# the points' columns, with those of `data`, if given, joined by block (its
# `block` column, or else its row numbers; `missing` for blocks it lacks).
function integration_data(ips, data)
    points = Tables.columntable(ips)
    hasproperty(points, :block) && hasproperty(points, :weight) ||
        throw(ArgumentError("integration points need columns `block` (the sampler of each point) and `weight`"))
    data === nothing && return points
    table = Tables.columntable(data)
    block = Int.(collect(points.block))
    nblock = maximum(block; init = 0)
    rows = if hasproperty(table, :block)
        keys = collect(table.block)
        allunique(keys) || throw(ArgumentError("`data` has several rows of a block"))
        index = Dict(k => i for (i, k) in enumerate(keys))
        [get(index, b, nothing) for b in block]
    else
        Tables.rowcount(table) == nblock ||
            throw(ArgumentError("`data` has $(Tables.rowcount(table)) rows, but the integration points have " *
                                "$nblock blocks"))
        block
    end
    columns = [name for name in propertynames(table) if name !== :block]
    shared = intersect(columns, propertynames(points))
    isempty(shared) ||
        throw(ArgumentError("`data` and the integration points both have columns $(join(shared, ", "))"))
    joined = (name => [r === nothing ? missing : getproperty(table, name)[r] for r in rows] for name in columns)
    return merge(points, (; joined...))
end

# Rows of the data (where the components are evaluated) and of the response.
ndata(obs::BruObservation) = Tables.rowcount(obs.data)
nrows(obs::BruObservation) = obs.aggregation === nothing ? ndata(obs) : obs.aggregation.nblock
response_table(obs::BruObservation) = obs.aggregation === nothing ? obs.data : obs.response_data

# The response, missing (as are NaN) for prediction rows: numbers as Float64,
# survival times and R-INLA's multiple data (SurvivalTime, MData) as they are.
observation_response(obs::BruObservation) =
    response_values(evaluate_input(obs.response, response_table(obs), nrows(obs)))

response_values(y) = [isabsent(v) ? missing : response_value(v) for v in y]

# The likelihood of `family` for the responses `y`, as inla()'s formulas make
# it: R-INLA's survival version of the family for survival times, with their
# cure coefficients, and the options the family reads from its responses or
# from the auxiliary data given (`aux_names`).
function observation_likelihood(family, y::AbstractVector, aux_names)
    observed = [v for v in y if !ismissing(v)]
    family isa AbstractLikelihood && return likelihood_for_data(family, observed, aux_names)
    f = front_end_family(family; survival = any(v -> v isa SurvivalTime, observed))
    return Likelihood(family_for_data(f, observed, aux_names); cure = cure_count(observed))
end

"""
    observation_block(obs, rows)

The [`ObservationBlock`](@ref) of the observed responses, whose predictor
rows in the combined model are `rows`.
"""
function observation_block(obs::BruObservation, rows::AbstractVector{<:Integer})
    n = nrows(obs)
    y = observation_response(obs)
    observed = findall(!ismissing, y)
    accepted = keys(aux_defaults(obs.likelihood))
    aux = Dict{Symbol, Any}()
    for (name, spec) in ((:E, obs.E), (:Ntrials, obs.Ntrials), (:scale, obs.scale))
        spec === nothing && continue
        name in accepted || throw(ArgumentError("the likelihood $(obs.likelihood) has no auxiliary data `$name`"))
        aux[name] = Float64.(evaluate_input(spec, response_table(obs), n))[observed]
    end
    w = obs.weights === nothing ? ones(length(observed)) :
        Float64.(evaluate_input(obs.weights, response_table(obs), n))[observed]
    return ObservationBlock(obs.likelihood, rows[observed], [y[i] for i in observed]; aux = (; aux...), weights = w)
end
