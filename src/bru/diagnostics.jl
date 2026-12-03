# inlabru's diagnostics: the times of a fit's steps (iteration_timings), the
# log of its progress (bru's `verbose`), comparisons of fits by DIC and WAIC
# (delta_ic), group-CPO by block and observation model (block_gcpo,
# gcpo_table) and the point-process criteria (lgcp_ic, delta_ic).

const TimingRow = @NamedTuple{task::String, iteration::Int, time::Float64, system::Float64, elapsed::Float64}

# The step timer of a fit (iteration_timings): the rows of its finished steps, and
# the task, iteration, CPU times and clock of the step in progress.
mutable struct StepTimer
    rows::Vector{TimingRow}
    task::Union{Nothing, String}
    iteration::Int
    cpu::NTuple{2, Float64}
    clock::UInt64
end

StepTimer(rows::Vector{TimingRow} = TimingRow[]) = StepTimer(rows, nothing, 0, (NaN, NaN), time_ns())

# Ends the step in progress, if any, and starts `task` of `iteration`
# (`nothing`: none).
function step!(t::StepTimer, task::Union{Nothing, AbstractString}, iteration::Integer = 0)
    clock, cpu = time_ns(), process_cpu_times()
    if t.task !== nothing
        push!(t.rows, (task = t.task, iteration = t.iteration, time = cpu[1] - t.cpu[1], system = cpu[2] - t.cpu[2],
                       elapsed = (clock - t.clock) / 1e9))
    end
    t.task, t.iteration, t.cpu, t.clock = task === nothing ? nothing : String(task), Int(iteration), cpu, clock
    return t
end

done!(t::StepTimer) = step!(t, nothing)

# The process's user and system CPU seconds (getrusage's ru_utime and
# ru_stime), NaN where the system does not give them. On 64-bit Unix systems
# `struct rusage` starts with these two `timeval`s, each 16 bytes, seconds
# then microseconds (the low 32 bits of the second word), and has 144 bytes.
function process_cpu_times()
    (Sys.isunix() && Sys.WORD_SIZE == 64) || return (NaN, NaN)
    usage = Ref(ntuple(_ -> Int64(0), 18))
    ccall(:getrusage, Cint, (Cint, Ptr{NTuple{18, Int64}}), 0, usage) == 0 || return (NaN, NaN)
    u = usage[]
    seconds(s, us) = s + (us & 0xffffffff) / 1e6
    return (seconds(u[1], u[2]), seconds(u[3], u[4]))
end

# Logs a message of a fit's progress at `level`, and shows it when `level` is
# at most the fit's `verbose` (inlabru's bru_log_message).
function bru_message!(log::Vector{String}, verbose::Integer, level::Integer, text::AbstractString)
    push!(log, text)
    level <= verbose && @info text
    return nothing
end

function bru_history(fit::INLAResult)
    fit.iterations === nothing && throw(ArgumentError("not a fit of bru (or of inla with effects)"))
    return fit.iterations
end

"""
    iteration_timings(fit)

The times of an inlabru fit's steps (inlabru's `bru_timings`): a `DataFrame`
with the columns `Task`, `Iteration`, `Time` and `System` (the process's
user and system CPU seconds; `NaN` where the system does not give them) and
`Elapsed` (seconds). The tasks are inlabru's:

* `Preprocess` (iteration 0): the model, its components' inputs and mappers
  and the observation models (integration points made for the fit's
  numerics);
* `Preprocess` (iteration 1): the start, and in later iterations the
  linearised model's latent Gaussian model (inlabru's stack);
* `Linearise`: the linearisation of the predictors, which includes
  evaluating the mappers (inlabru's separate `Simplify` step), and in the
  first iteration the first linearised model;
* `Run inla()`: the INLA run (the hyperparameters' mode, and for the final
  run the posterior);
* `Postprocess`: the INLA run's joint mode, or the final result;
* `Line search`: the line search towards the new joint mode.

A fit continued from `fit` ([`refit`](@ref), `initial = fit`) has
`fit`'s timings first, its iterations numbered on.
"""
function iteration_timings(fit::INLAResult)
    rows = bru_history(fit).timings
    return DataFrame(Task = [r.task for r in rows], Iteration = [r.iteration for r in rows],
                     Time = [r.time for r in rows], System = [r.system for r in rows],
                     Elapsed = [r.elapsed for r in rows])
end

"""
    iteration_log(fit)

The messages of an inlabru fit's progress, in order (inlabru's `bru_log`):
those of every level, which [`bru`](@ref)`(...; verbose)` shows up to its
level (1: each INLA run and the convergence check; 3: each step).
"""
iteration_log(fit::INLAResult) = copy(bru_history(fit).log)

# Fits with names: pairs `name => fit`, or fits named by position.
named_fits(fits) = [f isa Pair ? (string(first(f)), last(f)) : (string(k), f) for (k, f) in enumerate(fits)]

# `delta_ic` of fits (src/frontend/api_names.jl), inlabru's deltaIC.
function delta_ic_fits(fits::Union{INLAResult, Pair}...; criterion = :DIC)
    criteria = criterion isa Symbol || criterion isa AbstractString ? [Symbol(criterion)] : Symbol.(collect(criterion))
    issubset(criteria, (:DIC, :WAIC)) && !isempty(criteria) ||
        throw(ArgumentError("criterion must be :DIC, :WAIC or both"))
    named = named_fits(fits)
    isempty(named) && throw(ArgumentError("delta_ic compares fits"))
    function values(name)
        map(enumerate(named)) do (k, (_, fit))
            c = name === :DIC ? fit.dic : fit.waic
            c === nothing && throw(ArgumentError("fit $k has no $name; fit it with $(lowercase(String(name))) = true"))
            return name === :DIC ? c.dic : c.waic
        end
    end
    dic = :DIC in criteria ? values(:DIC) : nothing
    waic = :WAIC in criteria ? values(:WAIC) : nothing
    order = sortperm(something(dic, waic); alg = Base.Sort.DEFAULT_STABLE)
    result = DataFrame(Model = first.(named)[order])
    if dic !== nothing
        result.DIC = dic[order]
        result[!, "Delta.DIC"] = result.DIC .- minimum(dic)
    end
    if waic !== nothing
        result.WAIC = waic[order]
        result[!, "Delta.WAIC"] = result.WAIC .- minimum(waic)
    end
    return result
end

# An observation model's group-CPO settings (`control_gcpo`): `nothing`, or
# the GCPOOptions fields it sets (`true`: none, R-INLA's defaults).
gcpo_settings(::Nothing) = nothing
gcpo_settings(enable::Bool) = enable ? (;) : nothing
function gcpo_settings(settings::NamedTuple)
    haskey(settings, :enable) && !settings.enable && return nothing
    settings = Base.structdiff(settings, NamedTuple{(:enable,)})
    unknown = setdiff(keys(settings), fieldnames(GCPOOptions))
    isempty(unknown) || throw(ArgumentError("unknown group-CPO option(s) $(join(unknown, ", ")); see GCPOOptions"))
    return settings
end
function gcpo_settings(options::GCPOOptions)
    default = GCPOOptions()
    set = Tuple(f for f in fieldnames(GCPOOptions) if getfield(options, f) != getfield(default, f))
    return NamedTuple{set}(map(f -> getfield(options, f), set))
end

const GCPO_INDEX_SETTINGS = (:groups, :selection, :group_selection, :friends, :weights)

# For each row of a Poisson process, the rows of its block.
function block_friends(blocks::AbstractVector{<:Integer})
    members = Dict{Int, Vector{Int}}()
    for (i, b) in enumerate(blocks)
        push!(get!(() -> Int[], members, b), i)
    end
    return [members[b] for b in blocks]
end

"""
    bru_gcpo(model, gcpo)

The group-CPO options of a fit of the [`BruModel`](@ref) `model` (inlabru's
`bru_obs_control_gcpo`): [`bru`](@ref)'s `gcpo` (`false`, `true` or
[`GCPOOptions`](@ref)) with the settings of its observation models'
`control_gcpo`, or `gcpo` itself when none has any. The observation models'
row indices are shifted to the fit's rows, which are theirs in order;
`groups`, `selection` and `group_selection` are given by every observation
model with settings or by none; `weights` given by one are 1 for the others;
`friends` are none for the rows of observation models without them; and
a Poisson process's rows are friends by block (see [`observation`](@ref)). Other
settings must agree where several give them. As R-INLA does, without level
sets (`num_level_sets ≤ 0`, the default) each row's group is then itself and
its friends.
"""
function bru_gcpo(bm::BruModel, gcpo)
    settings = [o.control_gcpo for o in bm.observations]
    all(isnothing, settings) && return gcpo
    sizes = length.(bm.rows)
    offsets = first.(bm.rows) .- 1
    given = [k for k in eachindex(settings) if settings[k] !== nothing]
    local_settings = Dict{Int, NamedTuple}()
    for k in given
        s, o = settings[k], bm.observations[k]
        o.blocks === nothing || (s = merge(s, (friends = block_friends(o.blocks),)))
        haskey(s, :weights) && length(s.weights) != sizes[k] &&
            throw(ArgumentError("observation model $k: its group-CPO weights ($(length(s.weights))) are not one per " *
                                "row ($(sizes[k]))"))
        local_settings[k] = s
    end
    combined = Dict{Symbol, Any}()
    for name in (:groups, :selection, :group_selection)
        having = [k for k in given if haskey(local_settings[k], name)]
        isempty(having) && continue
        length(having) == length(given) ||
            throw(ArgumentError("group-CPO `$name` given in some observation models but not all"))
        combined[name] = reduce(vcat, [name === :groups ? [v .+ offsets[k] for v in local_settings[k][name]] :
                                       local_settings[k][name] .+ offsets[k] for k in given])
    end
    if any(k -> haskey(local_settings[k], :friends), given)
        combined[:friends] = reduce(vcat, [haskey(get(local_settings, k, (;)), :friends) ?
                                           [v .+ offsets[k] for v in local_settings[k].friends] :
                                           [Int[] for _ in 1:sizes[k]] for k in eachindex(settings)])
    end
    if any(k -> haskey(local_settings[k], :weights), given)
        combined[:weights] = reduce(vcat, [haskey(get(local_settings, k, (;)), :weights) ?
                                           Float64.(local_settings[k].weights) : ones(sizes[k])
                                           for k in eachindex(settings)])
    end
    sources = [gcpo === false || gcpo === true ? (;) : gcpo_settings(gcpo); [local_settings[k] for k in given]]
    for s in sources, (name, value) in pairs(s)
        name in GCPO_INDEX_SETTINGS && continue
        haskey(combined, name) && combined[name] != value &&
            throw(ArgumentError("group-CPO `$name` is given different values"))
        combined[name] = value
    end
    haskey(combined, :groups) && haskey(combined, :friends) &&
        throw(ArgumentError("group-CPO `groups` and `friends` (a Poisson process's blocks) cannot be combined"))
    # Without level sets, R-INLA makes each row's friends its group (inla.R).
    if get(combined, :num_level_sets, GCPOOptions().num_level_sets) <= 0 && haskey(combined, :friends)
        friends = pop!(combined, :friends)
        combined[:groups] = [sort(unique([i; f])) for (i, f) in enumerate(friends)]
    end
    return GCPOOptions(; combined...)
end

# The names of a model's observation models: their tags, else `lhood<k>`.
observation_names(bm::BruModel) = [isempty(o.tag) ? "lhood$k" : o.tag for (k, o) in enumerate(bm.observations)]

"""
    block_gcpo(fit)

The group-CPO scores of an inlabru fit by block (inlabru's
`bru_block_gcpo`): a `DataFrame` with each row's `observation` model (its
tag, else `lhood<k>`), `block` and `gcpo`, on the probability scale as
`fit.cpo`'s. A Poisson process ([`observation`](@ref), [`lgcp`](@ref)) left out
by block has one score per block, the mean of its rows' (R's mean under
[`INLACompat`](@ref)); another observation model one per row, numbered from
1. The fit needs group-CPO: [`bru`](@ref)'s `gcpo` or its observation
models' `control_gcpo`.
"""
function block_gcpo(fit::INLAResult)
    bm = bru_history(fit).model
    fit.gcpo === nothing &&
        throw(ArgumentError("the fit has no group-CPO; fit it with `gcpo = true` or observation models' `control_gcpo`"))
    gcpo, numerics = fit.gcpo.gcpo, fit.theta.numerics
    average(v) = numerics isa INLACompat ? r_mean(Vector{Float64}(v)) : mean(v)
    names = observation_names(bm)
    tables = map(eachindex(bm.observations)) do k
        o, values = bm.observations[k], gcpo[bm.rows[k]]
        o.blocks === nothing && return DataFrame(observation = names[k], block = collect(eachindex(values)),
                                                 gcpo = values)
        blocks = unique(o.blocks)
        return DataFrame(observation = names[k], block = blocks, gcpo = [average(values[o.blocks .== b]) for b in blocks])
    end
    return reduce(vcat, tables)
end

"""
    gcpo_table(fits::Pair...)

The group-CPO scores of several inlabru fits of the same observations by
block ([`block_gcpo`](@ref); inlabru's `bru_gcpo_table`): a `DataFrame`
with the columns `observation` and `block`, then one column per fit, named
by the pairs `name => fit`.
"""
function gcpo_table(fits::Pair...)
    length(fits) >= 2 ||
        throw(ArgumentError("gcpo_table compares two fits or more, as `name => fit`; see block_gcpo for one"))
    tables = [block_gcpo(last(f)) for f in fits]
    first_table = first(tables)
    result = first_table[:, [:observation, :block]]
    for (f, t) in zip(fits, tables)
        (t.observation == first_table.observation && t.block == first_table.block) ||
            throw(ArgumentError("the fits' observation models or blocks differ"))
        result[!, string(first(f))] = t.gcpo
    end
    return result
end

"""
    lgcp_ic([rng,] fit, data, predictor; domain = nothing, samplers = nothing, ips = nothing, n = 2000,
            method = :stable, nsub = nothing, nsub1 = nothing, nsub2 = nothing)

Information criteria of a Poisson-process fit ([`lgcp`](@ref), [`observation`](@ref))
from `n` posterior samples (inlabru's experimental `lgcp_IC`): a `DataFrame`
with the columns `Criterion`, `Method`, `lppd` (the log pointwise predictive
density), `p_eff` (the effective number of parameters), `IC`
(`-2 (lppd - p_eff)`) and the Monte Carlo standard errors `lppd.std_err`,
`p_eff.std_err` and `IC.std_err` (`2 (lppd.std_err + p_eff.std_err)`;
`missing` for the exact rows).

`data` are the observed points, with a `block` column if the integration
points have several blocks; `predictor` the log-intensity `η`, a one-sided
formula of [`@inlaformula`](@ref) (or a function `(effects, data) -> η`), as
for [`predict`](@ref). The integration points are `ips`, or
[`integration_points`](@ref)`(domain; samplers, method, nsub, nsub1, nsub2)` with the fit's
numerics, each with a `weight` and a `block`.

With `λ = exp(η)`, the points `yᵢ`, the integral `Λ = Σⱼ wⱼ λ(sⱼ)` over the
integration points and the domain's measure `|Ω| = Σⱼ wⱼ`, the
log-likelihood relative to a Poisson process of unit rate is
`ℓ = Σᵢ η(yᵢ) - Λ + |Ω|`. As the counts of a partition into ever smaller
cells, whose pointwise predictive densities tend to `E[λ(yᵢ)]` for each
point and `exp(|Ω| - E[Λ])` overall:

* `Limit`: `lppd = Σᵢ log E[λ(yᵢ)] + |Ω| - E[Λ]`; for `WAIC`
  `p_eff = Σᵢ Var(η(yᵢ))`, and for `DIC` `p_eff = 2 Var(ℓ)` (the deviance's
  variance over two);
* `Blockwise` (`WAIC`): the counts `N_b` of the blocks, Poisson with mean
  `Λ_b = Σ_{j∈b} wⱼ λ(sⱼ)`, whose log-likelihood relative to unit rate is
  `ℓ_b = |b| - Λ_b + N_b log(Λ_b/|b|)` (`|b|` the block's measure):
  `lppd = Σ_b log E[e^{ℓ_b}]` and `p_eff = Σ_b Var(ℓ_b)`, over the blocks
  with `|b| > 0`;
* `INLA`: from the fit's `dic` and `waic` (which it needs), `lppd = -IC/2 + p_eff`;
  `DIC_adjusted` and `WAIC_adjusted` add `|Ω|`, as R-INLA's Poisson-process
  likelihood leaves it out.

The expectations are Monte Carlo means, with the standard errors of
[`summarise`](@ref) carried through by the delta method. A predictor
that does not depend on the data (an intercept) takes its value at every
point; official inlabru 2.15 gives `NaN` for it (the inlabru fork
`ecorecipes/inlabru` fixes it: fix 015). [`delta_ic`](@ref) compares
several fits' criteria.
"""
function lgcp_ic(rng::AbstractRNG, fit::INLAResult, data, predictor; domain = nothing, samplers = nothing,
                 ips = nothing, n::Integer = 2000, method::Symbol = :stable, nsub = nothing, nsub1 = nothing,
                 nsub2 = nothing)
    numerics = fit.theta.numerics
    return with_numerics(numerics) do
        f, used = predictor isa INLAFormula ? prediction_function(predictor) : (predictor, nothing)
        if ips === nothing
            domain === nothing &&
                throw(ArgumentError("lgcp_ic needs `domain` (and `samplers`) or integration points `ips`"))
            ips = integration_points(domain; samplers, method, nsub, nsub1, nsub2, numerics)
        end
        points, integration = Tables.columntable(data), Tables.columntable(ips)
        ny, m = Tables.rowcount(points), Tables.rowcount(integration)
        w = Float64.(collect(integration.weight))
        iblock = hasproperty(integration, :block) ? Int.(collect(integration.block)) : ones(Int, m)
        nblock = maximum(iblock; init = 1)
        yblock = hasproperty(points, :block) && nblock > 1 ? Int.(collect(points.block)) : ones(Int, ny)
        nblock = max(nblock, maximum(yblock; init = 1))
        columns = union(propertynames(points), propertynames(integration))
        rows = (; (c => stack_column(column_or_nothing(points, c), ny, column_or_nothing(integration, c), m)
                   for c in columns)...)
        X = generate(rng, fit, rows, f, n; used)
        X isa AbstractMatrix || throw(ArgumentError("lgcp_ic needs a numeric log-intensity"))
        size(X, 1) == 1 && (X = repeat(X, ny + m))
        size(X, 1) == ny + m || throw(ArgumentError("the log-intensity has $(size(X, 1)) values, not one per point " *
                                                    "and integration point ($(ny + m))"))
        total(v) = numerics isa INLACompat ? r_sum(v) : sum(v)
        area, measure = total(w), [total(w[iblock .== b]) for b in 1:nblock]
        npoints = [Float64(count(==(b), yblock)) for b in 1:nblock]
        ηy, ηi = X[1:ny, :], X[(ny + 1):end, :]
        Λ = [total(w .* exp.(ηi[:, k])) for k in 1:n]
        Λb = reduce(hcat, [[total((w .* exp.(ηi[:, k]))[iblock .== b]) for b in 1:nblock] for k in 1:n])
        ℓ = [sum(ηy[:, k]) + area - Λ[k] for k in 1:n]
        ℓb = measure .- Λb .+ npoints .* log.(Λb ./ measure)
        likeb = exp.(ℓb .- measure .+ npoints .* log.(measure) .- loggamma.(npoints .+ 1))
        mc(M) = summarise(M; numerics = numerics)
        sλ, sη, sΛ, sℓ = mc(exp.(ηy)), mc(ηy), mc(reshape(Λ, 1, :)), mc(reshape(ℓ, 1, :))
        sb, sℓb = mc(likeb), mc(ℓb)
        merr(s) = s[!, "mean.mc_std_err"]
        serr(s) = s[!, "sd.mc_std_err"]
        lppd_limit = sum(log.(sλ.mean)) + area - only(sΛ.mean)
        p_waic_limit = sum(sη.sd .^ 2)
        p_dic = 2 * only(sℓ.sd)^2
        lppd_limit_se = sqrt(sum((merr(sλ) ./ sλ.mean) .^ 2) + only(merr(sΛ))^2)
        p_dic_se = sqrt(4 * (2 * only(sℓ.sd))^2 * only(serr(sℓ))^2)
        p_waic_limit_se = sqrt(sum((2 .* sη.sd) .^ 2 .* serr(sη) .^ 2))
        ok = measure .> 0
        lppd_block = sum((log.(sb.mean) .+ measure .- npoints .* log.(measure) .+ loggamma.(npoints .+ 1))[ok])
        p_waic_block = sum(sℓb.sd[ok] .^ 2)
        lppd_block_se = sqrt(sum((merr(sb)[ok] ./ sb.mean[ok]) .^ 2))
        p_waic_block_se = sqrt(sum((2 .* sℓb.sd[ok]) .^ 2 .* serr(sℓb)[ok] .^ 2))
        dic_p = fit.dic === nothing ? missing : fit.dic.p_eff
        waic_p = fit.waic === nothing ? missing : fit.waic.p_eff
        lppd_dic = fit.dic === nothing ? missing : fit.dic.dic / -2 + dic_p
        lppd_waic = fit.waic === nothing ? missing : fit.waic.waic / -2 + waic_p
        ic(lppd, p) = -2 * (lppd - p)
        table = DataFrame(Criterion = ["DIC", "DIC", "DIC_adjusted", "WAIC", "WAIC", "WAIC", "WAIC_adjusted"],
                          Method = ["Limit", "INLA", "INLA", "Limit", "Blockwise", "INLA", "INLA"],
                          lppd = [lppd_limit, lppd_dic, lppd_dic + area, lppd_limit, lppd_block, lppd_waic,
                                  lppd_waic + area],
                          p_eff = [p_dic, dic_p, dic_p, p_waic_limit, p_waic_block, waic_p, waic_p])
        table.IC = [ic(lppd_limit, p_dic), fit.dic === nothing ? missing : fit.dic.dic, ic(lppd_dic + area, dic_p),
                    ic(lppd_limit, p_waic_limit), ic(lppd_block, p_waic_block),
                    fit.waic === nothing ? missing : fit.waic.waic, ic(lppd_waic + area, waic_p)]
        table[!, "lppd.std_err"] = [lppd_limit_se, missing, missing, lppd_limit_se, lppd_block_se, missing, missing]
        table[!, "p_eff.std_err"] = [p_dic_se, missing, missing, p_waic_limit_se, p_waic_block_se, missing, missing]
        table[!, "IC.std_err"] = 2 .* (table[!, "lppd.std_err"] .+ table[!, "p_eff.std_err"])
        return table
    end
end

lgcp_ic(fit::INLAResult, data, predictor; kwargs...) = lgcp_ic(Random.default_rng(), fit, data, predictor; kwargs...)

# `delta_ic` of lgcp_ic's tables (src/frontend/api_names.jl), inlabru's delta_IC.
function delta_ic_tables(table::DataFrame)
    hasproperty(table, :Model) || throw(ArgumentError("delta_ic compares the criteria of models named in `Model`"))
    result = copy(table)
    groups = collect(zip(result.Criterion, result.Method))
    lowest = Dict(k => minimum(result.IC[[g == k for g in groups]]) for k in unique(groups))
    result.Delta_IC = [result.IC[i] - lowest[groups[i]] for i in eachindex(groups)]
    return sort!(result, [:Criterion, :Method, :IC])
end

function delta_ic_tables(tables::Pair...)
    stacked = map(tables) do (model, table)
        t = DataFrame(table)
        t.Model = fill(string(model), nrow(t))
        return t
    end
    return delta_ic_tables(reduce(vcat, stacked))
end
