# inlabru's components: a latent model together with the input that maps it
# onto each observation model's data. Docs: docs/src/guide/bru.md.

include("r_arithmetic.jl")

const COMPONENT_KINDS = (:linear, :const, :offset, :factor_full, :factor_contrast, :fixed)

"""
    Component(label, main = Symbol(label); model = :linear, weights = nothing, mapper = nothing,
              values = nothing, n = nothing, mean_linear = 0.0, prec_linear = 0.001,
              constr = nothing, extraconstr = nothing, diagonal = nothing, rankdef = nothing,
              group = nothing, ngroup = nothing, group_mapper = nothing, control_group = GroupExchangeable(),
              replicate = nothing, nrep = nothing, replicate_mapper = nothing, copy = nothing,
              marginal = nothing, main_layer = nothing, main_selector = nothing, ...)

An inlabru component named `label`. On the rows of an observation model's
data its effect is `weights .* (b + J u)`, where `u` is the component's latent
vector and the mapper gives `b` and `J` from the `main` input.

* `main`, `weights`: a function of the data (a Tables.jl column table), a
  column name, a value repeated over the rows, or a [`SpatialCovariate`](@ref)
  evaluated at the rows' coordinates (see [`evaluate_spatial`](@ref)).
* `main_layer`, `main_selector` (and `weights_`, `group_`, `replicate_`
  likewise): the layer of a spatial covariate input. `<input>_layer` is a
  layer name or index, one per row, or a function of the data giving them;
  `<input>_selector` names the data column that gives each row's layer. By
  default the layer named `label` if the covariate has one (for `main`),
  else the first (inlabru's `main_layer` and `main_selector`).
* `model`:
  * `:linear`: a scalar with prior `N(mean_linear, 1/prec_linear)`;
  * `:const` or `:offset`: a known offset;
  * `:factor_full` or `:factor_contrast`: one effect per level (the first
    level is the reference for a contrast), prior `N(0, 1/prec_linear)`;
  * `:fixed`: a matrix input, one effect per column;
  * a latent model such as `IID()`, `RW1()`, `RW2()` or `AR1()`, or an
    [`SPDE2`](@ref) field (its input: coordinates, e.g. `field((x, y); model = spde)`).
* `mapper` replaces the default mapper:
  * linear for `:linear`;
  * level indicators for factors and non-numeric inputs;
  * otherwise piecewise-linear interpolation between the sorted distinct
    numeric inputs (or `values`, or `1:n`).

  It is affine, as inlabru's component mappers are; composites such as
  [`SumMapper`](@ref) and [`PipeMapper`](@ref) take a named tuple of
  inputs, e.g. `main = (a = :x, b = :z)`.
* `constr`, `extraconstr`, `diagonal`, `rankdef`: as for [`LatentTerm`](@ref)
  (`rankdef`, the rank deficiency of the model's precision, R-INLA's, sets
  its normalising constant in the marginal likelihood).
* `group`, `replicate`: inputs (like `main`) giving each row's group and
  replicate. Integers `1, 2, …` are indices (up to `ngroup`/`nrep`, by
  default the largest given); other values are levels. The latent model is
  then repeated over `ngroup` groups, which are dependent through
  `control_group` (see [`AbstractGroupModel`](@ref)), and over `nrep`
  independent replicates. See [`KroneckerMapper`](@ref).
* `group_mapper`, `replicate_mapper`: the mappers of the group and
  replicate inputs instead (inlabru's): e.g.
  `group_mapper = MeshMapper(IntervalMesh(0:2.5:10))` for groups at the
  knots of a 1-D mesh over time, each row between two of them. Their sizes
  give `ngroup` and `nrep`, which are then not given.
* `marginal`: a distribution. The effect is transformed elementwise to it
  by [`marginal_transform`](@ref) (inlabru's `bm_marginal`), e.g.
  `marginal = Exponential(2.0)` with an `IID` model of fixed precision 1.
  Or a non-linear mapper ([`AbstractNonlinearMapper`](@ref)) of the mapped
  values (inlabru's marginal stage). The predictor is then non-linear.
  `weights` multiply the transformed effect.
* `copy`: the label of another component. This component is then a scaled
  copy of that one's latent field, through its mapper at this component's
  inputs (R-INLA's `copy`). `model = Copy(label; fixed = false)` estimates
  the scaling, and `model = SCopy(label; covariate, ...)` scales it by a
  smooth function of a covariate (R-INLA's and inlabru's `scopy`; the
  covariate has a value for each of the copied component's latent nodes,
  see [`SCopy`](@ref)). A copy's `group` and `replicate` select the copied
  field's groups and replicates.
* Latent models with hidden nodes, such as [`BYM2`](@ref), whose latent
  vectors are longer than their locations, are mapped by a
  [`HiddenNodesMapper`](@ref): the data see the locations, and the
  component's latent vector holds every node. A model of a fixed size, such
  as a graph's, takes all its locations when its inputs are integer
  indices, even those without data.

Formulas of [`@inlaformula`](@ref) write components as inlabru does (see
[`effect_components`](@ref)).
"""
struct Component
    label::String
    main::Any
    weights::Any
    model::Any
    mapper::Union{Nothing, AbstractMapper}
    values::Union{Nothing, AbstractVector}
    n::Union{Nothing, Int}
    mean_linear::Float64
    prec_linear::Float64
    options::NamedTuple
    group::Any
    ngroup::Union{Nothing, Int}
    control_group::AbstractGroupModel
    replicate::Any
    nrep::Union{Nothing, Int}
    marginal::Union{Nothing, UnivariateDistribution, AbstractNonlinearMapper}
    layers::NamedTuple
    group_mapper::Union{Nothing, AbstractMapper}
    replicate_mapper::Union{Nothing, AbstractMapper}
end

# The layer options of a component's inputs (inlabru's `<input>_layer` and
# `<input>_selector`).
const LAYER_OPTIONS = (:main_layer, :main_selector, :weights_layer, :weights_selector, :group_layer, :group_selector,
                       :replicate_layer, :replicate_selector)

function Component(label::AbstractString, main = Symbol(label); model = :linear, weights = nothing,
                   mapper::Union{Nothing, AbstractMapper} = nothing, values = nothing, n = nothing,
                   mean_linear::Real = 0.0, prec_linear::Real = 0.001, constr = nothing, extraconstr = nothing,
                   diagonal = nothing, rankdef = nothing, group = nothing, ngroup = nothing,
                   group_mapper::Union{Nothing, AbstractMapper} = nothing,
                   control_group::AbstractGroupModel = GroupExchangeable(), replicate = nothing, nrep = nothing,
                   replicate_mapper::Union{Nothing, AbstractMapper} = nothing, copy = nothing,
                   marginal::Union{Nothing, UnivariateDistribution, AbstractNonlinearMapper} = nothing,
                   main_layer = nothing,
                   main_selector = nothing, weights_layer = nothing, weights_selector = nothing,
                   group_layer = nothing, group_selector = nothing, replicate_layer = nothing,
                   replicate_selector = nothing)
    ngroup !== nothing && group_mapper !== nothing &&
        throw(ArgumentError("component `$label`: give `ngroup` or `group_mapper`, not both"))
    nrep !== nothing && replicate_mapper !== nothing &&
        throw(ArgumentError("component `$label`: give `nrep` or `replicate_mapper`, not both"))
    copy === nothing || model isa AbstractCopy || (model = Copy(copy))
    model isa Symbol && !(model in COMPONENT_KINDS) &&
        throw(ArgumentError("unknown component model :$model; use one of $COMPONENT_KINDS or a latent model"))
    model isa Symbol || model isa AbstractLatentModel ||
        throw(ArgumentError("a component model must be a Symbol or a latent model, not $(typeof(model))"))
    all(m -> m === nothing || is_linear_mapper(m), (mapper, group_mapper, replicate_mapper)) ||
        throw(ArgumentError("component `$label`: its mappers are affine; a non-linear mapper transforms " *
                            "the effect as `marginal`"))
    # A group or replicate mapper without its input maps them all to 1, as in inlabru.
    group_mapper === nothing || group !== nothing || (group = 1)
    replicate_mapper === nothing || replicate !== nothing || (replicate = 1)
    grouped = group !== nothing || replicate !== nothing
    grouped && !(model isa AbstractLatentModel) &&
        throw(ArgumentError("component `$label`: group and replicate need a latent model"))
    given = ((:constr, constr), (:extraconstr, extraconstr), (:diagonal, diagonal), (:rankdef, rankdef))
    options = (; (k => v for (k, v) in given if v !== nothing)...)
    layer_values = (main_layer, main_selector, weights_layer, weights_selector, group_layer, group_selector,
                    replicate_layer, replicate_selector)
    layers = (; (k => v for (k, v) in zip(LAYER_OPTIONS, layer_values) if v !== nothing)...)
    return Component(String(label), main, weights, model, mapper, values, n, Float64(mean_linear),
                     Float64(prec_linear), options, group, ngroup, control_group, replicate, nrep, marginal, layers,
                     group_mapper, replicate_mapper)
end

"""
    marginal_transform(d, z)

inlabru's marginal mapper (`bm_marginal`): `F⁻¹(Φ(z))`, the value with
distribution `d` at the probability that `z` has under `N(0, 1)`. A latent
`N(0, 1)` variable then has marginal `d`. It is computed from the tail of
`z`'s sign on the log scale, as inlabru does, and is differentiable with
ForwardDiff: `dv/dz = φ(z)/f(v)`.
"""
marginal_transform(d::UnivariateDistribution, z::Real) =
    z >= 0 ? invlogccdf(d, logccdf(Normal(), z)) : invlogcdf(d, logcdf(Normal(), z))

function marginal_transform(d::UnivariateDistribution, z::ForwardDiff.Dual{T}) where {T}
    v = marginal_transform(d, ForwardDiff.value(z))
    return ForwardDiff.Dual{T}(v, marginal_derivative(d, ForwardDiff.value(z), v) * ForwardDiff.partials(z))
end

# dv/dz of the marginal transform at z, with v = marginal_transform(d, z).
marginal_derivative(d::UnivariateDistribution, z::Real, v::Real) = exp(logpdf(Normal(), z) - logpdf(d, v))

"""
    component_map(component, mapper, input, data, nrows; numerics = ExactNumerics())

The component's mapped value `b + J u` on `data` as `(J, b, scale)`, with
the mapper's Jacobian under `numerics`. Its weights are folded into `J` and
`b`, unless the component has a marginal transform: they then scale the
transformed effect, and are returned as `scale` (otherwise `nothing`).
"""
function component_map(c::Component, mapper::AbstractMapper, input, data, nrows::Integer;
                       numerics::Numerics = ExactNumerics())
    J, b = jacobian(mapper, input, numerics), mapper_offset(mapper, input)
    c.weights === nothing && return (sparse(J), b, nothing)
    w = [isabsent(x) ? 0.0 : Float64(x) for x in component_layer_input(c, :weights, c.weights, data, nrows)]
    c.marginal === nothing || return (sparse(J), b, w)
    return (sparse(Diagonal(w) * J), w .* b, nothing)
end

"""
    component_effect(component, z, scale = nothing, numerics = ExactNumerics())

The component's effect from its mapped value `z`: transformed to its
marginal, if any, then multiplied by `scale` (its weights) if given. Under
[`INLACompat`](@ref) with INLACompatGPL a distribution's transform is
computed in R's arithmetic, as inlabru does
([`inlabru_marginal_transform`](@ref)); a non-linear mapper gives its value
under the numerics.
"""
function component_effect(c::Component, z::AbstractVector, scale = nothing, numerics::Numerics = ExactNumerics())
    c.marginal === nothing && return z
    v = marginal_values(c.marginal, z, numerics)
    return scale === nothing ? v : scale .* v
end

# A component's marginal stage at its mapped values `z`: a distribution's
# transform (R's arithmetic under INLACompat), or a non-linear mapper's value
# without input (inlabru's marginal stage).
marginal_values(d::UnivariateDistribution, z::AbstractVector, numerics::Numerics) =
    numerics isa INLACompat ? inlabru_marginal_transform.(Ref(d), z) : marginal_transform.(Ref(d), z)
marginal_values(m::AbstractNonlinearMapper, z::AbstractVector, numerics::Numerics) = mapper_value(m, nothing, z, numerics)

is_grouped(c::Component) = c.group !== nothing || c.replicate !== nothing
copied_component(c::Component) = c.model isa AbstractCopy ? c.model.of : nothing

"""
    component_input(component, data, nrows)

The component's input on `data`: its `main` input, or with groups or
replicates the named tuple `(main, group, replicate)` (a missing group or
replicate is 1).
"""
function component_input(c::Component, data, nrows::Integer)
    main = component_layer_input(c, :main, c.main, data, nrows)
    is_grouped(c) || return main
    group = c.group === nothing ? ones(Int, nrows) : component_layer_input(c, :group, c.group, data, nrows)
    replicate = c.replicate === nothing ? ones(Int, nrows) :
                component_layer_input(c, :replicate, c.replicate, data, nrows)
    return (main = main, group = group, replicate = replicate)
end

# One of a component's inputs (`:main`, `:weights`, `:group`, `:replicate`)
# on `data`, with its layer options; a spatial covariate's default layer is
# the one named by the label (inlabru's input labels: `label`,
# `label.weights`, `label.group`, `label.repl`).
function component_layer_input(c::Component, input::Symbol, spec, data, nrows::Integer)
    label = input === :main ? c.label : input === :replicate ? "$(c.label).repl" : "$(c.label).$(input)"
    layer = get(c.layers, Symbol(input, :_layer), nothing)
    selector = get(c.layers, Symbol(input, :_selector), nothing)
    return evaluate_input(spec, data, nrows; label, layer, selector)
end

# A copy without groups of its own, of a component with groups or
# replicates, maps into the first group and replicate.
mapper_input(::KroneckerMapper, x::NamedTuple) = x
mapper_input(::KroneckerMapper, x) = (main = x, group = ones(Int, input_rows(x)), replicate = ones(Int, input_rows(x)))
mapper_input(::AbstractMapper, x) = x

component_kind(c::Component) = c.model isa Symbol ? (c.model === :offset ? :const : c.model) : :latent

"""
    evaluate_input(spec, data, nrows; label = nothing, layer = nothing, selector = nothing)

A component input or observation quantity on `data` (a column table with
`nrows` rows): a function of the data, a column name, or a value. Vectors of
length one and scalars are repeated over the rows; matrices are kept, a
tuple of coordinate vectors becomes a matrix of points, and a named tuple
holds an input for each space of a [`TensorSpace`](@ref) or each part of a
composite mapper ([`SumMapper`](@ref), [`PipeMapper`](@ref), …). A
[`SpatialCovariate`](@ref) is evaluated at the rows' coordinates, in
`layer` (names or indices, or a function of the data giving them), or in
each row's layer named by the column `selector`, or by default in the layer
named `label` if there is one.
"""
function evaluate_input(spec, data, nrows::Integer; label = nothing, layer = nothing, selector = nothing)
    x = spec isa Function ? spec(data) : spec isa Symbol ? Tables.getcolumn(data, spec) : spec
    x isa SpatialCovariate && (x = spatial_input(x, data, label; layer = layer isa Function ? layer(data) : layer,
                                                 selector))
    # The inputs of a tensor space's spaces (MeshMapper of a TensorSpace), or
    # of a composite mapper's parts (a part without one has `nothing`).
    x isa NamedTuple && return map(v -> v === nothing ? nothing : evaluate_input(v, data, nrows; label, layer, selector), x)
    # Coordinates given as a tuple of vectors become a matrix of points.
    x isa Tuple && all(v -> v isa AbstractVector, x) && (x = reduce(hcat, [coalesce.(v, NaN) for v in x]))
    x isa AbstractMatrix && return x
    if x isa AbstractVector
        length(x) == nrows && return x
        length(x) == 1 && return fill(only(x), nrows)
        throw(DimensionMismatch("an input has $(length(x)) values for $nrows rows"))
    end
    return fill(x, nrows)
end

# The distinct values of a component's inputs over the observation models,
# sorted (inlabru's make_unique_inputs).
function distinct_inputs(inputs)
    values = unique(x for input in inputs for x in input if !isabsent(x))
    return all(x -> x isa Real, values) ? sort(values) : sort(values; by = string)
end

"""
    default_mapper(component, inputs)

The component's mapper, completed from its inputs on every observation model
that uses it (inlabru's `make_mapper`). A latent model of a fixed size (a
graph, a matrix: `nvalues`) indexed by integers takes all its locations,
as inlabru takes `n` from its graph, `Cmatrix` or `Z`, and a model bound to
positions of its own (`RW1(positions)`, [`bound_locations`](@ref)) takes
them.
"""
function default_mapper(c::Component, inputs)
    if is_grouped(c) && !(c.model isa AbstractCopy)
        main = c.mapper !== nothing ? c.mapper :
               default_mapper(Component(c.label, c.main; model = c.model, values = c.values, n = c.n),
                              [i.main for i in inputs])
        group = c.group_mapper !== nothing ? c.group_mapper :
                c.group === nothing ? IndexMapper(1) : index_mapper([i.group for i in inputs], c.ngroup)
        replicate = c.replicate_mapper !== nothing ? c.replicate_mapper :
                    c.replicate === nothing ? IndexMapper(1) : index_mapper([i.replicate for i in inputs], c.nrep)
        return KroneckerMapper(main, group, replicate)
    end
    c.mapper === nothing || return c.mapper
    c.model isa AbstractLatentModel && (m = model_mapper(c.model)) !== nothing && return m
    kind = component_kind(c)
    kind === :linear && return LinearMapper()
    kind === :const && return ConstMapper()
    if kind === :fixed
        ncol = size(first(inputs), 2)
        labels = c.values === nothing ? ["$k" for k in 1:ncol] : string.(c.values)
        return MatrixMapper(labels)
    end
    values = c.n !== nothing ? collect(1:c.n) : c.values !== nothing ? collect(c.values) :
             c.model isa AbstractLatentModel && bound_locations(c.model) !== nothing ? collect(bound_locations(c.model)) :
             distinct_inputs(inputs)
    if c.n === nothing && c.values === nothing && c.model isa AbstractLatentModel
        k = nvalues(c.model)
        k !== nothing && all(x -> x isa Real && isinteger(x) && 1 <= x <= k, values) && (values = collect(1:k))
    end
    kind in (:factor_full, :factor_contrast) && return FactorMapper(values; contrast = kind === :factor_contrast)
    all(x -> x isa Real, values) || return FactorMapper(values)
    length(values) >= 2 && return Mesh1DMapper(Float64.(values))
    return LinearMapper()
end

"""
    latent_block(component, mapper, numerics)

The component's place in the INLA model: a [`LatentTerm`](@ref) (latent
models, and factor or fixed components as iid effects with precision
`prec_linear`), `:fixed` for a linear component (a fixed effect), or
`nothing` for an offset.
"""
function latent_block(c::Component, mapper::AbstractMapper, numerics::Numerics)
    kind = component_kind(c)
    kind === :linear && return :fixed
    kind === :const && return nothing
    n = latent_size(mapper)
    if kind in (:factor_full, :factor_contrast, :fixed)
        return LatentTerm(c.label, IID(n; precision = (initial = log(c.prec_linear), fixed = true)); c.options...)
    end
    c.model isa AbstractCopy && return LatentTerm(c.label, bind(c.model, n); c.options...)
    if mapper isa KroneckerMapper
        ng, nr = latent_size(mapper.group), latent_size(mapper.replicate)
        group = ng == 1 ? nothing : bind(c.control_group, ng; numerics = numerics)
        model = bind_values(c.model, mapper_values(mapper.main); numerics = numerics)
        return LatentTerm(c.label, model; c.options..., group = group, nrep = nr)
    end
    return LatentTerm(c.label, bind_values(c.model, mapper_values(mapper); numerics = numerics); c.options...)
end

"""
    with_hidden_nodes(mapper, place)

The mapper of a component whose latent model, as bound in its place (see
[`latent_block`](@ref)), has hidden nodes: more nodes than the mapper has
locations (R-INLA's `aug.factor > 1`, and [`IntSlope`](@ref)), but not more
locations than the model takes. It is a [`HiddenNodesMapper`](@ref) (inside
the [`KroneckerMapper`](@ref) of groups and replicates); other mappers are
returned as they are. A mapper that hides latent values itself (a hidden
[`CollectMapper`](@ref)) maps every node of its model, and takes its IDs.
"""
with_hidden_nodes(m::AbstractMapper, place) = m
function with_hidden_nodes(m::AbstractMapper, t::LatentTerm)
    main = m isa KroneckerMapper ? m.main : m
    model = t.model
    N, n, k = nlatent(model), latent_size(main), nvalues(model)
    if hides_nodes(main)
        N == n || throw(ArgumentError("component `$(t.name)`: its hidden collection maps $n latent values, " *
                                      "its model has $N"))
    else
        (N > n && (k === nothing || k < N)) || return m
    end
    hidden = HiddenNodesMapper(main, collect(Any, node_ids(model, mapper_values(main))))
    return m isa KroneckerMapper ? KroneckerMapper(hidden, m.group, m.replicate) : hidden
end

# A copy's own mapper, to the locations of a component with hidden nodes,
# with the copied component's nodes.
hidden_like(m::AbstractMapper, like::AbstractMapper) = m
hidden_like(m::AbstractMapper, like::HiddenNodesMapper) = m isa HiddenNodesMapper ? m : HiddenNodesMapper(m, like.ids)
