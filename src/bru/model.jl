# The model behind bru(): components with their mappers completed from the
# data, the layout of the latent vector, and the linearisation of the
# observation predictors. Docs: docs/src/guide/bru.md.

"""
    BruModel(components, observations; numerics = ExactNumerics())

The components used by the observation models, with their mappers completed
from the data (inlabru's `bru_model`). The latent vector `u` of the INLA
model holds one block per component: latent terms and factors in component
order, then the linear components as fixed effects. Constant components have
no block.

For observation model `o` and component `c`, `jacobians[o][c]` and
`offsets[o][c]` give the effect `b + J u_c` (weights included) on the rows of
`o`'s data. For a component with a marginal transform, the weights instead
scale the transformed effect, and are `scales[o][c]`. The observation models
occupy rows `rows[o]` of the combined predictor.
"""
struct BruModel
    components::Vector{Component}
    mappers::Vector{AbstractMapper}
    observations::Vector{BruObservation}
    used::Vector{Vector{Int}}
    jacobians::Vector{Dict{Int, SparseMatrixCSC{Float64, Int}}}
    offsets::Vector{Dict{Int, Vector{Float64}}}
    scales::Vector{Dict{Int, Vector{Float64}}}
    blocks::Vector{UnitRange{Int}}
    terms::Vector{LatentTerm}
    fixed::FixedEffects
    term_values::Vector{Vector{Any}}
    rows::Vector{UnitRange{Int}}
    observation_blocks::Vector{ObservationBlock}
    response::Vector
end

# The components each observation model uses, by index into `components`:
# by their effects, latent vectors (`<label>_latent`) or evaluators
# (`<label>_eval`).
function used_components(obs::BruObservation, labels::Vector{String})
    obs.used === nothing && return collect(eachindex(labels))
    return [i for (i, l) in enumerate(labels) if l in obs.used || uses_root(obs, l)]
end

# Whether an observation model's predictor uses a component's latent vector
# or evaluator rather than its effect at the data (inlabru's root variables).
uses_root(obs::BruObservation, label::AbstractString) =
    obs.used !== nothing && ("$(label)_latent" in obs.used || "$(label)_eval" in obs.used)
root_components(bm::BruModel, o::Integer) = [c for c in bm.used[o] if uses_root(bm.observations[o], bm.components[c].label)]

function BruModel(components::AbstractVector{Component}, observations::AbstractVector{BruObservation};
                  numerics::Numerics = ExactNumerics())
    labels = [c.label for c in components]
    allunique(labels) || throw(ArgumentError("component labels must be distinct"))
    isempty(observations) && throw(ArgumentError("bru needs at least one observation model"))
    keep = sort(unique(reduce(vcat, Vector{Int}[used_components(o, labels) for o in observations])))
    # Components copied by used components are part of the model too.
    while true
        targets = [findfirst(==(of), labels) for of in copied_component.(components[keep]) if of !== nothing]
        any(isnothing, targets) && throw(ArgumentError("a component copies a component that does not exist"))
        extra = setdiff(targets, keep)
        isempty(extra) && break
        keep = sort(vcat(keep, extra))
    end
    components = collect(Component, components[keep])
    labels = labels[keep]
    used = [used_components(o, labels) for o in observations]
    # Inputs on each observation model's data, then the mappers and the
    # components' places in the INLA model; a copy maps through the mapper of
    # the component it copies. A latent model with hidden nodes gets a mapper
    # that leaves them out of the data (HiddenNodesMapper), which its copies
    # share.
    inputs = [Dict{Int, Any}(c => component_input(components[c], o.data, ndata(o)) for c in u)
              for (o, u) in zip(observations, used)]
    mappers = Vector{AbstractMapper}(undef, length(components))
    places = Vector{Any}(undef, length(components))
    for c in eachindex(components)
        copied_component(components[c]) === nothing || continue
        given = [inputs[k][c] for k in eachindex(used) if c in used[k]]
        comp = components[c]
        isempty(given) && comp.mapper === nothing && comp.values === nothing && comp.n === nothing &&
            !(comp.model isa AbstractLatentModel && model_mapper(comp.model) !== nothing) &&
            throw(ArgumentError("component `$(labels[c])` is only copied, so it needs `values`, `n` or a `mapper`"))
        mappers[c] = default_mapper(comp, given)
        places[c] = latent_block(comp, mappers[c], numerics)
        mappers[c] = with_hidden_nodes(mappers[c], places[c])
    end
    for c in eachindex(components)
        of = copied_component(components[c])
        of === nothing && continue
        target = findfirst(==(of), labels)
        copied_component(components[target]) === nothing ||
            throw(ArgumentError("component `$(labels[c])` copies `$of`, which is itself a copy"))
        own = components[c].mapper
        mappers[c] = own === nothing ? mappers[target] : hidden_like(own, mappers[target])
        places[c] = latent_block(components[c], mappers[c], numerics)
    end
    for k in eachindex(inputs), c in keys(inputs[k])
        inputs[k][c] = mapper_input(mappers[c], inputs[k][c])
    end
    # The latent layout: terms first, then the fixed effects.
    terms = LatentTerm[p for p in places if p isa LatentTerm]
    term_values = [collect(Any, mapper_values(m)) for (p, m) in zip(places, mappers) if p isa LatentTerm]
    linear = findall(==(:fixed), places)
    fixed = FixedEffects(labels[linear]; mean = [components[c].mean_linear for c in linear],
                         precision = [components[c].prec_linear for c in linear])
    blocks = fill(1:0, length(components))
    start = 1
    for (c, p) in enumerate(places)
        p isa LatentTerm || continue
        blocks[c] = start:(start + nlatent(p) - 1)
        start = last(blocks[c]) + 1
    end
    for c in linear
        blocks[c] = start:start
        start += 1
    end
    # Effects on each observation model's rows.
    jacobians = Dict{Int, SparseMatrixCSC{Float64, Int}}[]
    offsets = Dict{Int, Vector{Float64}}[]
    scales = Dict{Int, Vector{Float64}}[]
    for (k, (o, u)) in enumerate(zip(observations, used))
        J, b, S = Dict{Int, SparseMatrixCSC{Float64, Int}}(), Dict{Int, Vector{Float64}}(), Dict{Int, Vector{Float64}}()
        for c in u
            J[c], b[c], scale = component_map(components[c], mappers[c], inputs[k][c], o.data, ndata(o); numerics)
            scale === nothing || (S[c] = scale)
        end
        push!(jacobians, J)
        push!(offsets, b)
        push!(scales, S)
    end
    sizes = nrows.(observations)
    rows = [(sum(sizes[1:(k - 1)]) + 1):sum(sizes[1:k]) for k in eachindex(observations)]
    observation_blocks = [observation_block(o, r) for (o, r) in zip(observations, rows)]
    response = reduce(vcat, [observation_response(o) for o in observations])
    return BruModel(components, mappers, collect(BruObservation, observations), used, jacobians, offsets, scales,
                    blocks, terms, fixed, term_values, rows, observation_blocks, response)
end

"""
    IterationHistory

The iterated INLA of a fit with effects named by labels (inlabru's model,
fitted by [`bru`](@ref)), kept in its [`INLAResult`](@ref) as
`iterations`: the [`BruModel`](@ref) `model`, the linearisation points
`states`, the line-search `steps`, the `track` of each INLA run's mode and
sds (latent variables, then θ), and whether the iterations `converged`. A
model whose predictors are linear takes one INLA run: one state, no steps.
A fit continued from another ([`refit`](@ref), `initial = fit`) holds
that fit's history first, its last state repeated, as inlabru's does; the
number of INLA runs is always `length(states)`.

For continuing the fit, `order` holds the order of the components in the
last state (see [`Linearisation`](@ref)), `basis` the final run's optimiser
basis (R-INLA's `misc\$opt.directions`; `nothing` when that run held θ),
and `options` the keyword arguments of the call.

`timings` are the times of the fit's steps ([`iteration_timings`](@ref)), and
`log` the messages of its progress ([`bru`](@ref)'s `verbose`).
"""
struct IterationHistory
    model::BruModel
    states::Vector{Vector{Float64}}
    steps::Vector{Float64}
    track::Vector{@NamedTuple{mode::Vector{Float64}, sd::Vector{Float64}}}
    converged::Bool
    order::Vector{Int}
    basis::Any
    options::NamedTuple
    timings::Vector{@NamedTuple{task::String, iteration::Int, time::Float64, system::Float64, elapsed::Float64}}
    log::Vector{String}
end

nlatent(bm::BruModel) = isempty(bm.blocks) ? 0 : maximum(last, bm.blocks; init = 0)
component_labels(bm::BruModel) = [c.label for c in bm.components]

"""
    is_linear(model)

Whether every observation predictor is additive and no component has a
marginal transform, so a single INLA run is exact (inlabru's `bru_is_linear`).
"""
is_linear(bm::BruModel) = all(o -> o.additive, bm.observations) && all(c -> c.marginal === nothing, bm.components)

# Whether bru() fits the model by one INLA run under `numerics`. Under
# INLACompat with INLACompatGPL a compressed Poisson process is iterated, as
# inlabru does: its compressed predictor is not row-wise (bru_compress_cp;
# inlabru_rules).
is_linear(bm::BruModel, ::Numerics) = is_linear(bm)
is_linear(bm::BruModel, ::INLACompat) =
    is_linear(bm) && (!any(compressed_cp, bm.observations) || inlabru_rules().compressed_cp_rowwise)

# Whether an observation model is a compressed Poisson process (`family = :cp`).
compressed_cp(obs::BruObservation) = obs.aggregation !== nothing && obs.aggregation.cp_points > 0

"""
    component_effects(model, o, u, numerics = ExactNumerics())

The effects `b + J u_c` of the components used by observation model `o` at
the latent state `u`, as a `NamedTuple` by label (marginal transforms in R's
arithmetic under [`INLACompat`](@ref)), with the latent vectors
(`<label>_latent`) and evaluators (`<label>_eval`, see
[`component_evaluator`](@ref)) of the components whose latent vectors or
evaluators the predictor uses.
"""
function component_effects(bm::BruModel, o::Integer, u::AbstractVector, numerics::Numerics = ExactNumerics())
    used = bm.used[o]
    names = Tuple(Symbol(bm.components[c].label) for c in used)
    effects = NamedTuple{names}(Tuple(component_effect(bm.components[c],
                                                       bm.offsets[o][c] .+ bm.jacobians[o][c] * u[bm.blocks[c]],
                                                       get(bm.scales[o], c, nothing), numerics)
                                      for c in used))
    for c in root_components(bm, o)
        effects = merge(effects, root_effects(bm, c, u[bm.blocks[c]], numerics))
    end
    return effects
end

# A component's latent vector `uc` and its evaluator, by the names
# `<label>_latent` and `<label>_eval`.
function root_effects(bm::BruModel, c::Integer, uc::AbstractVector, numerics::Numerics)
    label = bm.components[c].label
    return NamedTuple{(Symbol(label, "_latent"), Symbol(label, "_eval"))}(
        (uc, component_evaluator(bm.components[c], bm.mappers[c], uc, numerics)))
end

"""
    component_evaluator(component, mapper, uc, numerics; draw = nothing)

The function `<label>_eval(main, group = 1, replicate = 1, weights = nothing)`
of a component with latent vector `uc` (inlabru's `bru_comp_eval`): its
effect at other inputs than the data's, through its mapper (and with groups
and replicates its group and replicate mappers), its marginal transform and
`weights`. The inputs are values (vectors, coordinates as matrices or
tuples of vectors); `group`, `replicate` and `weights` are also keywords.
`draw(keys)`, if given, gives the values of inputs that an iid component's
index mapper does not map (new levels in predictions).
"""
function component_evaluator(c::Component, mapper::AbstractMapper, uc::AbstractVector, numerics::Numerics;
                             draw = nothing)
    return function (main, group_ = nothing, replicate_ = nothing, weights_ = nothing; group = group_,
                     replicate = replicate_, weights = weights_)
        x = evaluator_input(main)
        n = output_rows(mapper isa KroneckerMapper ? mapper.main : mapper, x)
        indices(v) = v === nothing ? ones(Int, n) : evaluate_input(v, (;), n)
        input = mapper isa KroneckerMapper ? (main = x, group = indices(group), replicate = indices(replicate)) : x
        J, b = jacobian(mapper, input, numerics), mapper_offset(mapper, input)
        z = b .+ J * uc
        if draw !== nothing && mapper isa IndexMapper
            new = [i for (i, v) in enumerate(x) if !isabsent(v) && !(isinteger(v) && 1 <= v <= mapper.n)]
            isempty(new) || (z = convert(Vector{promote_type(eltype(z), Float64)}, z); z[new] = draw(x[new]))
        end
        v = c.marginal === nothing ? z : marginal_values(c.marginal, z, numerics)
        return weights === nothing ? v : v .* [isabsent(w) ? 0.0 : Float64(w) for w in evaluate_input(weights, (;), n)]
    end
end

# An evaluator's input, as given: coordinates as a tuple of vectors become a
# matrix, a scalar one row, and a named tuple (the inputs of a composite
# mapper's parts, or of a tensor space's spaces) holds each part's as given.
evaluator_input(main::NamedTuple) = map(v -> v === nothing ? nothing : evaluator_input(v), main)
evaluator_input(main) =
    evaluate_input(main, (;), main isa Tuple ? length(first(main)) : main isa AbstractVecOrMat ? input_rows(main) : 1)

# The predictor of observation model `o` from its effects on the rows of its
# data, before any aggregation; a formula's predictor computes with R's
# functions under INLACompat (call_predictor).
function row_predictor(bm::BruModel, o::Integer, effects::NamedTuple, numerics::Numerics = ExactNumerics())
    obs = bm.observations[o]
    n = ndata(obs)
    η = obs.predictor === nothing ? reduce(.+, values(effects); init = zeros(n)) :
        call_predictor(obs.predictor, effects, obs.data, numerics)
    η isa AbstractVector || (η = fill(η, n))
    length(η) == 1 && n > 1 && (η = fill(only(η), n))
    length(η) == n || throw(DimensionMismatch("observation model $o: the predictor has $(length(η)) values for $n rows"))
    return η
end

# The predictor of observation model `o` from its effects, as a vector of its
# response rows (aggregated, if it aggregates: as inlabru does under
# INLACompat, inlabru_aggregate).
function evaluate_predictor(bm::BruModel, o::Integer, effects::NamedTuple, numerics::Numerics = ExactNumerics())
    η = row_predictor(bm, o, effects, numerics)
    a = bm.observations[o].aggregation
    a === nothing && return η
    return numerics isa INLACompat ? inlabru_aggregate(a, η) : aggregate(a, η)
end

"""
    nonlinear_predictor(model, u, numerics = ExactNumerics())

The combined predictor `η̃(u)` of all observation models at the latent state
`u` (in R's arithmetic under [`INLACompat`](@ref), as inlabru evaluates it).
"""
nonlinear_predictor(bm::BruModel, u::AbstractVector, numerics::Numerics = ExactNumerics()) =
    reduce(vcat, AbstractVector[evaluate_predictor(bm, o, component_effects(bm, o, u, numerics), numerics)
                                for o in eachindex(bm.observations)])

"""
    Linearisation

The first-order expansion `η̄(u) = offset + A u` of the predictors at a state.
Under [`INLACompat`](@ref) with INLACompatGPL `order` holds the components
in the order of inlabru's state at that point (empty: the model's order),
in which inlabru sums the expansion's terms and lays out its stack
([`inlabru_state_order`](@ref)).
"""
struct Linearisation
    offset::Vector{Float64}
    A::SparseMatrixCSC{Float64, Int}
    order::Vector{Int}
end
Linearisation(offset::AbstractVector, A::AbstractSparseMatrix) = Linearisation(offset, A, Int[])

# The components in a linearisation's order (see Linearisation).
component_order(bm::BruModel, lin::Linearisation) = isempty(lin.order) ? collect(eachindex(bm.components)) : lin.order

# Whether each component is a fixed effect of the INLA model.
function fixed_components(bm::BruModel)
    fixed = Set(bm.fixed.names)
    return [c.label in fixed for c in bm.components]
end

# The latent blocks of the components in the order `order`.
ordered_blocks(bm::BruModel, order) = [bm.blocks[c] for c in order]

linear_predictor(lin::Linearisation, u::AbstractVector) = lin.offset .+ lin.A * u

# The linearised predictor at `u` as the fit evaluates it: under INLACompat
# with INLACompatGPL as inlabru does (inlabru_taylor_predictor).
linear_predictor(bm::BruModel, lin::Linearisation, u::AbstractVector, ::INLACompat) =
    inlabru_taylor_predictor(lin.offset, lin.A, u, ordered_blocks(bm, component_order(bm, lin)))
linear_predictor(::BruModel, lin::Linearisation, u::AbstractVector, ::Numerics) = linear_predictor(lin, u)

"""
    inlabru_taylor_predictor(offset, A, u, blocks)

The linearised predictor `offset + A u` of an [`INLACompat`](@ref) inlabru
fit: with INLACompatGPL as inlabru evaluates it (`ibm_eval.bm_taylor`),
adding `A[:, b] u[b]` block by block in the order of `blocks` (the
components in the order of its state); without it, `offset + A u`.
"""
inlabru_taylor_predictor(offset::AbstractVector, A::AbstractMatrix, u::AbstractVector, blocks) =
    inlabru_taylor_predictor(gpl_backend(), offset, A, u, blocks)
inlabru_taylor_predictor(::MITBackend, offset::AbstractVector, A::AbstractMatrix, u::AbstractVector, blocks) =
    offset .+ A * u

# Effects with component `c`'s effect shifted by `t` (all rows).
shift_effect(effects::NamedTuple, c::Symbol, t) =
    merge(effects, NamedTuple{(c,)}((getproperty(effects, c) .+ t,)))

# Row-wise derivatives of the (row) predictor with respect to an effect:
# exact (dual numbers), or under INLACompat as inlabru takes them
# (inlabru_effect_derivative).
function effect_derivative(bm::BruModel, o::Integer, effects::NamedTuple, c::Symbol, η0, numerics::Numerics)
    numerics isa INLACompat &&
        return inlabru_effect_derivative(t -> row_predictor(bm, o, shift_effect(effects, c, t), numerics), η0)
    return ForwardDiff.derivative(t -> row_predictor(bm, o, shift_effect(effects, c, t)), 0.0)
end

"""
    inlabru_effect_derivative(f, η0)

The row-wise derivative at 0 of `f(t)`, the predictor with an effect moved
by `t` (`η0 = f(0)`), for an [`INLACompat`](@ref) inlabru fit: with
INLACompatGPL inlabru's forward difference with step 10⁻⁶; without it
exact (dual numbers).
"""
inlabru_effect_derivative(f, η0::AbstractVector) = inlabru_effect_derivative(gpl_backend(), f, η0)
inlabru_effect_derivative(::MITBackend, f, η0::AbstractVector) = ForwardDiff.derivative(f, 0.0)

# The exact Jacobian of a non-row-wise predictor with respect to component
# `c`'s latent vector (dual numbers).
function latent_jacobian(bm::BruModel, o::Integer, u::AbstractVector, c::Integer)
    block = bm.blocks[c]
    function predictor_of(uc)
        v = copy(u) .+ zero(eltype(uc))
        v[block] = uc
        return evaluate_predictor(bm, o, component_effects(bm, o, v))
    end
    return sparse(ForwardDiff.jacobian(predictor_of, u[block]))
end

"""
    linearise(model, u, numerics)

The [`Linearisation`](@ref) of the predictors at `u` (inlabru's `bm_taylor`):
`A = ∂η̃/∂u` and `offset = η̃(u) - A u`.

* For a row-wise predictor, each component contributes `diag(∂η/∂v_c) J_c`.
  The derivative with respect to the effect is taken exactly (dual numbers)
  or, under [`INLACompat`](@ref), by inlabru's forward difference with step
  10⁻⁶.
* An aggregated row-wise predictor chains this with the aggregation's
  Jacobian ([`aggregation_jacobian`](@ref); under `INLACompat`
  [`inlabru_aggregation_jacobian`](@ref) and R's sparse product,
  [`r_spmatmul`](@ref)).
* Other predictors are differentiated with respect to each latent variable:
  exactly, or under `INLACompat` along the columns of the components'
  Jacobians ([`inlabru_latent_jacobian`](@ref): with INLACompatGPL by
  inlabru's forward differences, which it also takes for a compressed
  Poisson process, [`observation`](@ref)).

Under `INLACompat` with INLACompatGPL the offset is inlabru's
([`inlabru_taylor_offset`](@ref)) and the marginal transforms are computed
in R's arithmetic, as inlabru computes them.
"""
function linearise(bm::BruModel, u::AbstractVector, numerics::Numerics; order::AbstractVector{<:Integer} = Int[])
    N = nlatent(bm)
    offsets, blocks = Vector{Float64}[], SparseMatrixCSC{Float64, Int}[]
    compat = numerics isa INLACompat
    for o in eachindex(bm.observations)
        obs = bm.observations[o]
        effects = compat ? component_effects(bm, o, u, numerics) : component_effects(bm, o, u)
        ηrows = compat ? row_predictor(bm, o, effects, numerics) : row_predictor(bm, o, effects)
        a = obs.aggregation
        η0 = a === nothing ? ηrows : compat ? inlabru_aggregate(a, ηrows) : aggregate(a, ηrows)
        # An aggregation's Jacobian is chained (inlabru's 'fullchain'), but
        # under INLACompat with INLACompatGPL, as inlabru does, a compressed
        # Poisson process, whose predictor is then not row-wise, is
        # differentiated by latent value.
        # A predictor that uses latent vectors or evaluators is differentiated
        # by latent value, as inlabru does for its root variables.
        roots = root_components(bm, o)
        chain = obs.rowwise && isempty(roots) && !(compat && compressed_cp(obs) && !inlabru_rules().compressed_cp_rowwise)
        D = chain && a !== nothing ? (compat ? inlabru_aggregation_jacobian(a, ηrows) : aggregation_jacobian(a, ηrows)) :
            nothing
        A = spzeros(length(η0), N)
        for c in bm.used[o]
            isempty(bm.blocks[c]) && continue
            B = if chain
                label = Symbol(bm.components[c].label)
                ∂η = effect_derivative(bm, o, effects, label, ηrows, numerics)
                d = bm.components[c].marginal
                Brows = if d === nothing
                    Diagonal(∂η) * bm.jacobians[o][c]
                elseif compat
                    compat_marginal_jacobian(bm, o, c, u, ∂η)
                elseif d isa AbstractNonlinearMapper           # chain rule through the mapper's Jacobian
                    Diagonal(∂η) * stage_component_jacobian(bm, o, c, u, numerics)
                else                                        # chain rule through the marginal transform
                    z = bm.offsets[o][c] .+ bm.jacobians[o][c] * u[bm.blocks[c]]
                    scale = get(bm.scales[o], c, nothing)
                    v = scale === nothing ? getproperty(effects, label) : marginal_transform.(Ref(d), z)
                    ∂η = ∂η .* marginal_derivative.(Ref(d), z, v)
                    scale === nothing || (∂η = ∂η .* scale)
                    Diagonal(∂η) * bm.jacobians[o][c]
                end
                D === nothing ? Brows : compat ? r_spmatmul(D, Brows) : D * Brows
            elseif compat
                c in roots ? compat_state_jacobian(bm, o, c, u, effects, η0) :
                compat_latent_jacobian(bm, o, c, u, effects, η0)
            else
                latent_jacobian(bm, o, u, c)
            end
            A[:, bm.blocks[c]] = B
        end
        push!(offsets, compat ? compat_offset(bm, o, A, η0, u, order) : η0 .- A * u)
        push!(blocks, dropzeros!(A))
    end
    return Linearisation(reduce(vcat, offsets), reduce(vcat, blocks), collect(Int, order))
end

# The Jacobian of a component with a marginal transform (and weights) under
# INLACompat: its pipe mapper's Jacobian J_scale (J_marginal J_core)
# (inlabru's ibm_eval2.bm_pipe), then the predictor's derivative,
# Diagonal(∂η) J, with the transform's derivative as inlabru computes it
# with INLACompatGPL (inlabru_marginal_derivative).
compat_marginal_jacobian(bm::BruModel, o::Integer, c::Integer, u::AbstractVector, ∂η::AbstractVector) =
    Diagonal(∂η) * compat_component_jacobian(bm, o, c, u)

# The Jacobian of component `c`'s effect on observation model `o` at `u`
# under INLACompat: its mapper's, or with a marginal transform the pipe's,
# J_scale (J_marginal J_core).
function compat_component_jacobian(bm::BruModel, o::Integer, c::Integer, u::AbstractVector)
    d = bm.components[c].marginal
    J = bm.jacobians[o][c]
    d === nothing && return J
    d isa AbstractNonlinearMapper && return stage_component_jacobian(bm, o, c, u, INLACompat())
    z = bm.offsets[o][c] .+ J * u[bm.blocks[c]]
    der = inlabru_marginal_derivative.(Ref(d), z, inlabru_marginal_transform.(Ref(d), z))
    Jc = Diagonal(der) * J
    scale = get(bm.scales[o], c, nothing)
    scale === nothing || (Jc = Diagonal(scale) * Jc)
    return Jc
end

# The Jacobian at `u` of the effect of component `c`, whose marginal stage is
# a non-linear mapper, on observation model `o`: J_scale (J_stage J_core), the
# stage's Jacobian at the mapped values (R's sparse product under INLACompat,
# as inlabru's pipe takes it).
function stage_component_jacobian(bm::BruModel, o::Integer, c::Integer, u::AbstractVector, numerics::Numerics)
    J = bm.jacobians[o][c]
    z = bm.offsets[o][c] .+ J * u[bm.blocks[c]]
    Jc = sparse_product(mapper_jacobian(bm.components[c].marginal, nothing, z, numerics), J, numerics)
    scale = get(bm.scales[o], c, nothing)
    return scale === nothing ? Jc : Diagonal(scale) * Jc
end

# The Jacobian under INLACompat of a predictor that is not row-wise with
# respect to component `c`'s latent values, along the columns of the
# component's Jacobian (inlabru_latent_jacobian).
function compat_latent_jacobian(bm::BruModel, o::Integer, c::Integer, u::AbstractVector, effects::NamedTuple,
                                η0::AbstractVector)
    label = Symbol(bm.components[c].label)
    Jc = concrete_sparse(compat_component_jacobian(bm, o, c, u))
    moved(effect) = evaluate_predictor(bm, o, merge(effects, NamedTuple{(label,)}((effect,))), INLACompat())
    I, J, V = inlabru_latent_jacobian(moved, concrete_vector(getproperty(effects, label)), Jc, concrete_vector(η0))
    return sparse(I, J, V, length(η0), size(Jc, 2))
end

# The finite differences' arrays as concrete types. The effects and the
# predictor are inferred only abstractly here (the model's components name
# them), and code inferred for abstract arrays is invalidated, with the fits
# that call it, by methods that packages loaded later define (CSV's
# dependencies, for one).
concrete_vector(x) = convert(Vector{Float64}, x)::Vector{Float64}
concrete_sparse(A) = convert(SparseMatrixCSC{Float64, Int}, A)::SparseMatrixCSC{Float64, Int}

# The Jacobian under INLACompat of a predictor that uses component `c`'s
# latent vector or evaluator, with respect to its latent values: along each,
# the component's effect moved along its Jacobian's column and the latent
# value itself (inlabru_state_jacobian).
function compat_state_jacobian(bm::BruModel, o::Integer, c::Integer, u::AbstractVector, effects::NamedTuple,
                               η0::AbstractVector)
    label = Symbol(bm.components[c].label)
    Jc = concrete_sparse(compat_component_jacobian(bm, o, c, u))
    function moved(effect, state)
        replaced = merge(NamedTuple{(label,)}((effect,)), root_effects(bm, c, state, INLACompat()))
        return evaluate_predictor(bm, o, merge(effects, replaced), INLACompat())
    end
    I, J, V = inlabru_state_jacobian(moved, concrete_vector(getproperty(effects, label)), Jc,
                                     concrete_vector(u[bm.blocks[c]]), concrete_vector(η0))
    return sparse(I, J, V, length(η0), size(Jc, 2))
end

"""
    inlabru_state_jacobian(f, base, J, state, η0)

The Jacobian, as triplets `(I, J, V)`, of a predictor that uses a
component's latent vector (`<label>_latent`) or evaluator (`<label>_eval`),
with respect to its latent values, for an [`INLACompat`](@ref) inlabru fit:
`f(effect, state)` is the predictor with the component's effect `base` and
latent vector `state` replaced, `J` the component's Jacobian and
`η0 = f(base, state)`. Along each latent value `k`: with INLACompatGPL
inlabru's forward difference (`ibm_jacobian` of `bm_expr` with root
variables: `f(base + J[:, k]·10⁻⁶, state + 10⁻⁶ eₖ)`, leaving out
non-finite predictors and zero differences); without it the exact
directional derivative (dual numbers), leaving out zeros.
"""
inlabru_state_jacobian(f, base::AbstractVector, J::AbstractMatrix, state::AbstractVector, η0::AbstractVector) =
    inlabru_state_jacobian(gpl_backend(), f, base, J, state, η0)
function inlabru_state_jacobian(::MITBackend, f, base::AbstractVector, Jc::AbstractMatrix, state::AbstractVector,
                                η0::AbstractVector)
    I, J, V = Int[], Int[], Float64[]
    for k in axes(Jc, 2)
        column = Vector(Jc[:, k])
        unit = [i == k ? 1.0 : 0.0 for i in eachindex(state)]
        d = ForwardDiff.derivative(t -> f(base .+ column .* t, state .+ unit .* t), 0.0)
        for i in eachindex(d)
            isfinite(d[i]) && !iszero(d[i]) && (push!(I, i); push!(J, k); push!(V, d[i]))
        end
    end
    return I, J, V
end

"""
    inlabru_latent_jacobian(f, base, J, η0)

The Jacobian, as triplets `(I, J, V)`, of a predictor that is not row-wise
with respect to a component's latent values, for an [`INLACompat`](@ref)
inlabru fit: `f(effect)` is the predictor with the component's effect `base`
replaced, `J` the component's Jacobian and `η0 = f(base)`. Along each
column `k` of `J`: with INLACompatGPL inlabru's forward difference
(`ibm_jacobian` of `bm_expr`: `f(base + J[:, k]·10⁻⁶)`, leaving out
non-finite predictors and zero differences); without it the exact
directional derivative (dual numbers), leaving out zeros.
"""
inlabru_latent_jacobian(f, base::AbstractVector, J::AbstractMatrix, η0::AbstractVector) =
    inlabru_latent_jacobian(gpl_backend(), f, base, J, η0)
function inlabru_latent_jacobian(::MITBackend, f, base::AbstractVector, Jc::AbstractMatrix, η0::AbstractVector)
    I, J, V = Int[], Int[], Float64[]
    for k in axes(Jc, 2)
        column = Vector(Jc[:, k])
        d = ForwardDiff.derivative(t -> f(base .+ column .* t), 0.0)
        for i in eachindex(d)
            isfinite(d[i]) && !iszero(d[i]) && (push!(I, i); push!(J, k); push!(V, d[i]))
        end
    end
    return I, J, V
end

# The offset of a linearisation under INLACompat: the predictor less J_c u_c,
# component by component in the order of the state (`order`; empty: the
# model's order) with INLACompatGPL (inlabru_taylor_offset).
compat_offset(bm::BruModel, o::Integer, A::AbstractMatrix, η0::AbstractVector, u::AbstractVector,
              order::AbstractVector{<:Integer} = Int[]) =
    inlabru_taylor_offset(η0, A, u, ordered_blocks(bm, isempty(order) ? bm.used[o] : filter(in(bm.used[o]), order)))

"""
    inlabru_taylor_offset(η0, A, u, blocks)

The offset `η0 - A u` of the linearisation at `u` of an
[`INLACompat`](@ref) inlabru fit, `η0` the predictor there: with
INLACompatGPL as inlabru computes it (`ibm_as_taylor`), subtracting
`A[:, b] u[b]` block by block in the order of `blocks` (the components in
the order of its state); without it, `η0 - A u`.
"""
inlabru_taylor_offset(η0::AbstractVector, A::AbstractMatrix, u::AbstractVector, blocks) =
    inlabru_taylor_offset(gpl_backend(), η0, A, u, blocks)
inlabru_taylor_offset(::MITBackend, η0::AbstractVector, A::AbstractMatrix, u::AbstractVector, blocks) = η0 .- A * u

"""
    compiled_model(model, linearisation, numerics = ExactNumerics())

The INLA model of a linearisation, as a [`CompiledModel`](@ref): the
components' latent terms and fixed effects, the observation blocks, and
predictor `offset + A u` (with R-INLA's Model.ini rounding under
[`INLACompat`](@ref), see [`model_ini`](@ref)). The fitted value of a row
without data applies its observation model's inverse link, as inlabru's
do.
"""
compiled_model(bm::BruModel, lin::Linearisation, numerics::Numerics = ExactNumerics()) =
    linearised_model(bm, lin, numerics)

# The linearisation's INLA model. A row without data takes the fitted value
# of its observation model's inverse link, as inlabru's rows do (BRU.link).
function linearised_model(bm::BruModel, lin::Linearisation, numerics::Numerics)
    model = model_ini(LatentGaussianModel(bm.terms, bm.fixed, lin.A, bm.observation_blocks; offset = lin.offset),
                      numerics)
    m = size(lin.A, 1)
    links = predictor_links(stack_links(bm), bm.observation_blocks, stack_aux_data(bm), 0, m, false)
    return CompiledModel(model, bm.fixed.names, bm.term_values, bm.response, 0, links)
end

# Under INLACompat with INLACompatGPL, inlabru's own representation of the
# linearisation: the stack it passes to R-INLA (bru_make_stack, inla.stack),
# with its Predictor rows' latent nodes from inlabru_stack_nodes. R-INLA's
# APredictor rows are the observations, `pA · Predictor + offset`; its
# Predictor rows, one per latent node, are `A₀ x`. pA is the linearisation's
# Jacobian on the Predictor rows, so the likelihood's rows `pA A₀` are
# `lin.A` itself. The links of the rows without data are their observation
# models' (BRU.link). The terms' IDs are R-INLA's (rinla_term_ids). Without
# INLACompatGPL, the linearisation's model as under the other numerics.
function compiled_model(bm::BruModel, lin::Linearisation, numerics::INLACompat)
    nodes = inlabru_stack_nodes(bm.used, component_order(bm, lin), bm.blocks, stack_visible(bm))
    nodes === nothing && return linearised_model(bm, lin, numerics)
    m, npred = size(lin.A, 1), length(nodes)
    A0 = sparse(1:npred, nodes, ones(npred), npred, nlatent(bm))
    model = model_ini(LatentGaussianModel(bm.terms, bm.fixed, [lin.A; A0], bm.observation_blocks;
                                          offset = [lin.offset; zeros(npred)], n_apredictor = m), numerics)
    links = predictor_links(stack_links(bm), bm.observation_blocks, stack_aux_data(bm), m, npred, true)
    return CompiledModel(model, bm.fixed.names, rinla_term_ids(bm), [bm.response; fill(missing, npred)], m, links)
end

# The IDs R-INLA reports for each term's latent values (summary.random's ID,
# as for the terms of a formula, node_ids): the mapper's values, but
# 0, …, n - 1 for an SPDE model.
rinla_term_ids(bm::BruModel) =
    [t.model isa SPDEModel ? collect(Any, 0:(length(v) - 1)) : v for (t, v) in zip(bm.terms, bm.term_values)]

"""
    inlabru_stack_nodes(used, order, blocks, visible)

The latent node of each of R-INLA's Predictor rows in the stack an
[`INLACompat`](@ref) inlabru fit passes to its INLA runs, as inlabru lays it
out (`bru_make_stack`), with INLACompatGPL: `used[o]` are the components of
observation model `o`, `order` the components in the order of the state,
`blocks[c]` component `c`'s latent block and `visible[c]` the positions in
it that data can reach ([`visible_columns`](@ref)). Without INLACompatGPL,
`nothing`: no stack, the linearisation's model.
"""
inlabru_stack_nodes(used, order::AbstractVector{<:Integer}, blocks, visible) =
    inlabru_stack_nodes(gpl_backend(), used, order, blocks, visible)
inlabru_stack_nodes(::MITBackend, used, order::AbstractVector{<:Integer}, blocks, visible) = nothing

# The positions within each component's latent block that data can reach (not
# the hidden nodes of models such as `bym2`).
stack_visible(bm::BruModel) =
    [isempty(b) ? Int[] : collect(Int, visible_columns(m)) for (b, m) in zip(bm.blocks, bm.mappers)]

# inlabru's BRU.link: each observation row's observation model.
stack_links(bm::BruModel) = reduce(vcat, [fill(k, length(r)) for (k, r) in enumerate(bm.rows)])

# The auxiliary data of every APredictor row, observed or not, for the links.
function stack_aux_data(bm::BruModel)
    m = last(bm.rows[end])
    aux = Dict{Symbol, Vector{Float64}}()
    for (k, obs) in enumerate(bm.observations), (name, spec) in ((:E, obs.E), (:Ntrials, obs.Ntrials), (:scale, obs.scale))
        spec === nothing && continue
        values = get!(() -> fill(NaN, m), aux, name)
        values[bm.rows[k]] = Float64.(evaluate_input(spec, response_table(obs), nrows(obs)))
    end
    return aux
end
