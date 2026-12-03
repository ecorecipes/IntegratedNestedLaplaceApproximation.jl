# R-INLA's inla.knmodels and inla.knmodels.sample: the space-time
# interactions of Knorr-Held (2000). Docs: docs/src/guide/inla.md.

const KNMODEL_TYPES = ("1", "2", "3", "4", "2c", "3c", "4c", "2d", "3d", "4d")
const KNMODEL_OPTIONS = (:time, :space, :spacetime, :graph, :type, :diagonal, :timeref, :spaceref, :precision)

"""
    knmodels(formula, data; control_st, progress = false, kwargs...)

R-INLA's `inla.knmodels`: fits of the R-INLA formula `formula` (of
[`@inlaformula`](@ref), with `f()` terms) with a space-time interaction
term added, one fit per interaction type of Knorr-Held (2000). The other
keywords are those of [`inla`](@ref). The result is an `OrderedDict` of the
fits by type, or the fit itself for one type, as in R-INLA.

`control_st` is R-INLA's `control.st`, a `NamedTuple` with

* `time`, `space` and `spacetime`: the columns of the time, the area and
  the space-time cell of each row (`spacetime` is required; the rows are
  the cells, ordered by time and then by area, as R-INLA assumes);
* `graph`: the areas' graph (an adjacency matrix, neighbour lists or a
  graph file, see [`adjacency_matrix`](@ref)), needed by types 3 and 4;
* `type`: the types to fit, of `"1"`, `"2"`, `"3"`, `"4"`, `"2c"`, `"3c"`,
  `"4c"`, `"2d"`, `"3d"` and `"4d"` (default all);
* `diagonal` (`1e-5`), `timeref` (1), `spaceref` (1): see below;
* `precision`: the interaction's precision hyperparameter, as the
  `precision` keyword of [`Generic0`](@ref) (default `LogGamma(1, 5e-5)`,
  as R-INLA's, whose documentation promises a PC prior it does not set).

With `Rₜ` the first-order random walk's structure matrix over the times and
`Rₛ` the Besag model's over the areas, both scaled by [`scale_model`](@ref)
under a sum-to-zero constraint, the interaction of type

* 1 is i.i.d. ([`IID`](@ref));
* 2, 3 and 4 are [`Generic0`](@ref) effects with structure `Rₜ ⊗ I`,
  `I ⊗ Rₛ` and `Rₜ ⊗ Rₛ`. When the formula has an `f()` term of the `space`
  column, the interaction sums to zero over the times of each area (types 2
  and 4), and when it has one of the `time` column, over the areas of each
  time (types 3 and 4), as `extraconstr`;
* 2c, 3c and 4c are their contrast versions: the cells of time `timeref`
  (2c, 4c) and of area `spaceref` (3c, 4c) are zero, the term is indexed by
  a column `st2`, `st3` or `st4` (added to the data, missing in those cells)
  and named after it, and linear combinations give the interaction centred
  as in types 2–4 (`"st001"`, …), and, with the `space` and `time` terms,
  those terms' first `n` nodes plus the interaction's means (`"s01"`, …,
  `"t01"`, …);
* 2d, 3d and 4d add `diagonal` to the structure's diagonal, with a
  sum-to-zero constraint and `rankdef` the number of areas, of times, and
  their sum, and the same linear combinations.

The linear combinations of types 2d and 3d are named as those of 4d
(`"s01"`, `"t01"`, `"st001"`): R-INLA names some of them `"lc01"` and
`"lc001"`, which fails as duplicated names when the number of areas has as
many digits as the number of cells. R-INLA's `inla.knmodels` also never
reads `control.st`'s `diagonal` (with one given, the `d` types fail or use a
variable `diagonal` of the caller, and the given value also goes to `f()`'s
own `diagonal`), and passes only one of `control.st`'s other options to
`f()`; here `diagonal` is the value added and `precision` is the
interaction's prior. See [`knmodels_sample`](@ref) to simulate the models.

```julia
fits = knmodels(@inlaformula(y ~ f(time, BYM2(time_graph)) + f(space, BYM2(W))), df; family = Poisson(), E = :e,
                control_st = (time = :time, space = :space, spacetime = :spacetime, graph = W, type = ["4", "4c"]))
fits["4c"].summary_lincomb_derived
```
"""
function knmodels(formula::INLAFormula, data; control_st::NamedTuple, progress::Bool = false, kwargs...)
    has_labelled_effects(formula) &&
        throw(ArgumentError("knmodels takes R-INLA's formulas, with f() terms; `$formula` names effects by labels"))
    st = knmodel_options(control_st)
    parts = rinla_model(formula, data; offset = get(kwargs, :offset, nothing),
                        control_predictor = get(kwargs, :control_predictor, (;)))
    table = Tables.columntable(parts.data)
    design = knmodel_design(st, table, parts.random, get(kwargs, :numerics, ExactNumerics()))
    options = (; (k => v for (k, v) in pairs(kwargs) if !(k in (:offset, :lincombs)))...)
    user_lincombs = get(kwargs, :lincombs, nothing)
    user_lincombs isa Union{Nothing, LinearCombinations} ||
        throw(ArgumentError("knmodels adds its linear combinations to those of `LinearCombinations` only"))
    fits = OrderedDict{String, INLAResult}()
    for type in st.types
        t = knmodel_term(design, type)
        lincombs = t.lincombs === nothing ? user_lincombs :
                   user_lincombs === nothing ? t.lincombs : vcat(user_lincombs, t.lincombs)
        fits[type] = fit_dynamically(inla, parts.formula, merge(table, t.columns); random = [parts.random; t.term],
                                     offset = parts.offset, lincombs = lincombs, options...)
        progress && @info "knmodels: type $type fitted"
    end
    return length(fits) == 1 ? only(values(fits)) : fits
end

function knmodel_options(control_st::NamedTuple)
    for k in keys(control_st)
        k in KNMODEL_OPTIONS || throw(ArgumentError("unknown control_st option `$k`; the options are $KNMODEL_OPTIONS"))
    end
    haskey(control_st, :spacetime) || throw(ArgumentError("control_st needs `spacetime`, the space-time cells' column"))
    requested = string.(get(control_st, :type, KNMODEL_TYPES))
    requested isa AbstractString && (requested = [requested])
    for t in requested
        t in KNMODEL_TYPES || throw(ArgumentError("unknown interaction type \"$t\"; the types are $KNMODEL_TYPES"))
    end
    return (time = get(control_st, :time, nothing), space = get(control_st, :space, nothing),
            spacetime = control_st.spacetime, graph = get(control_st, :graph, nothing),
            types = [t for t in KNMODEL_TYPES if t in requested], diagonal = Float64(get(control_st, :diagonal, 1e-5)),
            timeref = get(control_st, :timeref, 1), spaceref = get(control_st, :spaceref, 1),
            precision = get(control_st, :precision, nothing))
end

# The structure matrices, constraint rows and the terms of the space and time
# columns, as inla.knmodels sets them up.
function knmodel_design(st, table, random, numerics::Numerics)
    column(name) = name === nothing ? nothing : collect(Tables.getcolumn(table, name))
    time, space, spacetime = column(st.time), column(st.space), column(st.spacetime)
    nst = length(unique(spacetime))
    length(spacetime) == nst || throw(ArgumentError("knmodels needs one row per space-time cell, ordered by time " *
                                                    "and then by area (R-INLA's assumption)"))
    nt = time === nothing ? nothing : length(unique(time))
    ns, Rs = nothing, nothing
    if st.graph !== nothing
        Rs = besag_scaled(st.graph, numerics)
        ns = size(Rs, 1)
        space === nothing || length(unique(space)) == ns ||
            throw(ArgumentError("the graph has $ns areas but the column `$(st.space)` $(length(unique(space)))"))
    elseif any(t -> t[1] in ('3', '4'), st.types)
        throw(ArgumentError("interaction types 3 and 4 need the areas' `graph`"))
    end
    any(t -> t[1] in ('2', '4'), st.types) && time === nothing &&
        throw(ArgumentError("interaction types 2 and 4 need the `time` column"))
    any(t -> length(t) == 2, st.types) && (time === nothing || space === nothing) &&
        throw(ArgumentError("the types 2c–4c and 2d–4d need the `time` and `space` columns"))
    Rt = nothing
    if nt !== nothing && any(t -> t[1] in ('2', '4'), st.types)
        Rt = rw1_scaled(nt, numerics)
    end
    ns === nothing && nt === nothing && throw(ArgumentError("knmodels needs the `time` column or the `graph`"))
    nt === nothing && (nt = div(nst, ns))
    ns === nothing && (ns = div(nst, nt))
    ns * nt == nst || throw(ArgumentError("knmodels needs one row per space-time cell: $ns areas and $nt times " *
                                          "but $nst cells"))
    # A term of the space (time) column makes the interaction sum to zero
    # over the times of each area (the areas of each time).
    named(c) = (k = findfirst(t -> c !== nothing && t.column === c, random); k === nothing ? nothing : random[k].name)
    M2 = kron(fill(1 / nt, 1, nt), Matrix(1.0I, ns, ns))
    M3 = kron(Matrix(1.0I, nt, nt), fill(1 / ns, 1, ns))
    return (st = st, time = time, space = space, spacetime = spacetime, ns = ns, nt = nt, Rs = Rs, Rt = Rt, M2 = M2,
            M3 = M3, sname = named(st.space), tname = named(st.time), stname = string(st.spacetime))
end

# The interaction term of one type, its added data column and its linear
# combinations.
function knmodel_term(d, type::String)
    st, ns, nt = d.st, d.ns, d.nt
    nst = ns * nt
    c = 1 / (ns * nt)
    Is, It = sparse(1.0I, ns, ns), sparse(1.0I, nt, nt)
    generic(C) = Generic0(C; precision = st.precision)
    sum_to_zero(A) = (A = A, e = zeros(size(A, 1)))
    term(column, model; kwargs...) = RandomTerm(column, model; name = string(column), kwargs...)
    if type == "1"
        return (term = term(st.spacetime, IID(; precision = st.precision)), columns = (;), lincombs = nothing)
    elseif type in ("2", "3", "4")
        C = type == "2" ? kron(d.Rt, Is) : type == "3" ? kron(It, d.Rs) : kron(d.Rt, d.Rs)
        rows = type == "2" ? (d.sname === nothing ? nothing : d.M2) :
               type == "3" ? (d.tname === nothing ? nothing : d.M3) :
               d.sname !== nothing && d.tname !== nothing ? [d.M2; d.M3][2:end, :] :
               d.sname !== nothing ? d.M2 : d.tname !== nothing ? d.M3 : nothing
        return (term = term(st.spacetime, generic(C); constr = false,
                            extraconstr = rows === nothing ? nothing : sum_to_zero(rows)),
                columns = (;), lincombs = nothing)
    elseif type in ("2c", "3c", "4c")
        dropped = type == "2c" ? d.time .== st.timeref : type == "3c" ? d.space .== st.spaceref :
                  (d.time .== st.timeref) .| (d.space .== st.spaceref)
        before = cumsum(dropped)
        index = [dropped[i] ? missing : d.spacetime[i] - before[i] for i in eachindex(dropped)]
        kept = findall(!, dropped)
        name = "st" * type[1:1]
        keep_t, keep_s = setdiff(1:nt, st.timeref), setdiff(1:ns, st.spaceref)
        C = type == "2c" ? kron(d.Rt[keep_t, keep_t], Is) : type == "3c" ? kron(It, d.Rs[keep_s, keep_s]) :
            kron(d.Rt[keep_t, keep_t], d.Rs[keep_s, keep_s])
        cells = Matrix(1.0I, nst, nst)[:, kept]
        W = type == "2c" ? cells .- d.M2[d.space, kept] : type == "3c" ? cells .- d.M3[d.time, kept] :
            ((cells .- d.M2[d.space, kept]) .- d.M3[d.time, kept]) .+ c
        lincombs = renamed(LinearCombinations(name => W), "st")
        if type in ("3c", "4c") && d.tname !== nothing
            lincombs = vcat(renamed(LinearCombinations(d.tname => It, name => d.M3[:, kept] .- c), "t"), lincombs)
        end
        if type in ("2c", "4c") && d.sname !== nothing
            lincombs = vcat(renamed(LinearCombinations(d.sname => Is, name => d.M2[:, kept] .- c), "s"), lincombs)
        end
        return (term = term(Symbol(name), generic(C); constr = false), columns = NamedTuple{(Symbol(name),)}((index,)),
                lincombs = lincombs)
    else
        structure = type == "2d" ? kron(d.Rt, Is) : type == "3d" ? kron(It, d.Rs) : kron(d.Rt, d.Rs)
        C = structure + spdiagm(0 => fill(st.diagonal, nst))
        rankdef = type == "2d" ? ns : type == "3d" ? nt : ns + nt
        cells = Matrix(1.0I, nst, nst)
        W = type == "2d" ? cells .- d.M2[d.space, :] : type == "3d" ? cells .- d.M3[d.time, :] :
            ((cells .- d.M2[d.space, :]) .- d.M3[d.time, :]) .+ c
        blocks = LinearCombinations[]
        type in ("2d", "4d") && d.sname !== nothing &&
            push!(blocks, renamed(LinearCombinations(d.sname => Is, d.stname => d.M2), "s"))
        type in ("3d", "4d") && d.tname !== nothing &&
            push!(blocks, renamed(LinearCombinations(d.tname => It, d.stname => d.M3), "t"))
        push!(blocks, renamed(LinearCombinations(d.stname => W), "st"))
        return (term = term(st.spacetime, generic(C); constr = true, rankdef = rankdef), columns = (;),
                lincombs = vcat(blocks...))
    end
end

renamed(lc::LinearCombinations, prefix::AbstractString) =
    LinearCombinations(replace.(lc.names, "lc" => prefix; count = 1), lc.effects)

"""
    vcat(lincombs::LinearCombinations...)

The linear combinations of each argument in turn, as R's `c()` of
`inla.make.lincombs` lists: an effect absent from a block has no weights in
its combinations.
"""
function Base.vcat(a::LinearCombinations, rest::LinearCombinations...)
    blocks = (a, rest...)
    names = reduce(vcat, [b.names for b in blocks])
    effects = unique(reduce(vcat, [first.(b.effects) for b in blocks]))
    weights = map(effects) do name
        columns = maximum(size(last(p), 2) for b in blocks for p in b.effects if first(p) == name)
        name => reduce(vcat, map(blocks) do b
            k = findfirst(p -> first(p) == name, b.effects)
            W = k === nothing ? spzeros(length(b.names), columns) : last(b.effects[k])
            size(W, 2) < columns ? [W spzeros(size(W, 1), columns - size(W, 2))] : W
        end)
    end
    return LinearCombinations(names, weights)
end

"""
    knmodels_sample([rng = default_rng()], graph, m; type = 4, intercept = 0, tau_t = 1, phi_t = 0.7, tau_s = 1,
                    phi_s = 0.7, tau_st = 1, eigen_t = nothing, eigen_s = nothing, numerics = ExactNumerics())

R-INLA's `inla.knmodels.sample`: a draw of the models of [`knmodels`](@ref)
on `m` times and the areas of `graph`, as a `NamedTuple` of the indices
`time`, `space` and `spacetime` of the cells (by time, then area) and the
effects `x`: the scaled first-order random walk `t_str` over the times and
an i.i.d. `t_iid`, the BYM2-like time effect `time = [(√φₜ t_str + √(1-φₜ)
t_iid)/√τₜ; t_str]`, likewise `s_str` (the scaled Besag model on the
graph), `s_iid` and `space`, the interaction `spacetime` of `type` (1–4)
with precision `tau_st`, and the predictor `eta`. The intrinsic models are
drawn on their eigenvectors with eigenvalues above `√ε`, as R-INLA does;
`eigen_t` and `eigen_s` are the structure matrices' eigen decompositions
(`LinearAlgebra.Eigen`), to reuse them between draws (`graph` and `m` are
then not needed); `numerics` is that of [`scale_model`](@ref), R-INLA's
scaling under [`INLACompat`](@ref). R-INLA's random numbers are R's, which
these are not.
"""
knmodels_sample(graph, m = nothing; kwargs...) = knmodels_sample(Random.default_rng(), graph, m; kwargs...)

function knmodels_sample(rng::AbstractRNG, graph, m = nothing; type = 4, intercept::Real = 0, tau_t::Real = 1,
                         phi_t::Real = 0.7, tau_s::Real = 1, phi_s::Real = 0.7, tau_st::Real = 1,
                         eigen_t::Union{Nothing, Eigen} = nothing, eigen_s::Union{Nothing, Eigen} = nothing,
                         numerics::Numerics = ExactNumerics())
    type = Int(type isa AbstractString ? parse(Int, type) : type)
    type in 1:4 || throw(ArgumentError("`type` must be 1, 2, 3 or 4"))
    if eigen_t === nothing
        m === nothing && throw(ArgumentError("give the number of times `m` or `eigen_t`"))
        eigen_t = knmodel_eigen(rw1_scaled(m, numerics))
    end
    if eigen_s === nothing
        graph === nothing && throw(ArgumentError("give the `graph` or `eigen_s`"))
        eigen_s = knmodel_eigen(besag_scaled(graph, numerics))
    end
    m, n = length(eigen_t.values), length(eigen_s.values)
    t_str = eigen_draw(rng, eigen_t.values, eigen_t.vectors)
    t_iid = randn(rng, m)
    s_iid = randn(rng, n)
    s_str = eigen_draw(rng, eigen_s.values, eigen_s.vectors)
    time = [(sqrt(phi_t) .* t_str .+ sqrt(1 - phi_t) .* t_iid) ./ sqrt(tau_t); t_str]
    space = [(sqrt(phi_s) .* s_str .+ sqrt(1 - phi_s) .* s_iid) ./ sqrt(tau_s); s_str]
    λ, V = knmodel_interaction_eigen(type, eigen_t, eigen_s)
    spacetime = (λ === nothing ? randn(rng, m * n) : eigen_draw(rng, λ, V)) ./ sqrt(tau_st)
    it, is = repeat(1:m; inner = n), repeat(1:n; outer = m)
    eta = intercept .+ time[it] .+ space[is] .+ spacetime
    return (time = it, space = is, spacetime = collect(1:(m * n)),
            x = (t_str = t_str, t_iid = t_iid, time = time, s_iid = s_iid, s_str = s_str, space = space,
                 spacetime = spacetime, eta = eta))
end

# The scaled structure matrices of the first-order random walk on m times and
# of the Besag model on the graph, as inla.knmodels builds them.
function rw1_scaled(m::Integer, numerics::Numerics = ExactNumerics())
    D = diff(sparse(1.0I, m, m); dims = 1)
    return scale_model(sparse(D' * D); constr = (A = ones(1, m), e = [0.0]), numerics = numerics)
end

function besag_scaled(graph, numerics::Numerics = ExactNumerics())
    W = adjacency_matrix(graph)
    n = size(W, 1)
    return scale_model(besag_structure(W); constr = (A = ones(1, n), e = [0.0]), numerics = numerics)
end
knmodel_eigen(R) = eigen(Symmetric(Matrix(R)))

# A draw of N(0, Q⁻) from Q's eigenpairs, on those with eigenvalues above √ε.
function eigen_draw(rng::AbstractRNG, λ::AbstractVector, V::AbstractMatrix)
    keep = findall(>(sqrt(eps(Float64))), λ)
    return V[:, keep] * (randn(rng, length(keep)) ./ sqrt.(λ[keep]))
end

# The interaction's eigenpairs (nothing for the i.i.d. type 1).
function knmodel_interaction_eigen(type::Integer, et::Eigen, es::Eigen)
    m, n = length(et.values), length(es.values)
    type == 1 && return nothing, nothing
    type == 2 && return repeat(et.values; inner = n), kron(et.vectors, Matrix(1.0I, n, n))
    type == 3 && return repeat(es.values; outer = m), kron(Matrix(1.0I, m, m), es.vectors)
    return repeat(et.values; inner = n) .* repeat(es.values; outer = m), kron(et.vectors, es.vectors)
end
