# SPDE terms in the front end: f((x, y), spde) builds the term's columns of
# the predictor matrix from the mesh's basis functions at the data's
# coordinates. Docs: docs/src/guide/spatial.md.

# Matérn and other SPDE models, indexed by mesh node.
const SPDEModel = Union{SPDE2, SPDE3}
iid_groups(m::SPDE2) = m.n_iid_group
iid_groups(::SPDE3) = 1

"""
    term_design(term, model::SPDE2, data, n; numerics)

The projector block of an SPDE term: row `i` is the mesh's [`basis`](@ref)
at the coordinates of data row `i`, times the term's weight. Coordinates
come from the term's columns: two columns `(x, y)` (or one column of
coordinate pairs) for a [`TriangleMesh`](@ref), three (or one column of
points) for a [`SphereMesh`](@ref) or a [`TetrahedronMesh`](@ref), one
column for an [`IntervalMesh`](@ref). Rows with missing coordinates, or
outside the mesh, get no contribution. The IDs are `0, …, n - 1`, as R-INLA
reports the nodes of SPDE models. The basis, and a Matérn model's matrices,
are computed under `numerics` (fmesher's, errors included, under
[`INLACompat`](@ref)).
"""
function term_design(r::RandomTerm, m::SPDEModel, data, n::Integer; numerics::Numerics = ExactNumerics())
    r.values === nothing || throw(ArgumentError("an SPDE term takes no `values`: its nodes are the mesh's"))
    iid_groups(m) == 1 || throw(ArgumentError("f($(r.name)): a model with n_iid_group > 1 needs its matrix, " *
                                              "e.g. A = basis(mesh, points; group)"))
    A = basis(m.mesh, term_points(m.mesh, data, r.column, n); numerics = numerics)
    model = with_numerics(m, numerics)
    return sparse(Diagonal(term_weights(r, data, n)) * A), model, collect(Any, 0:(nlatent(m) - 1))
end

coordinate(x) = ismissing(x) ? NaN : Float64(x)

function term_points(::TriangleMesh, data, column, n)
    if column isa Tuple
        length(column) == 2 || throw(ArgumentError("a planar SPDE term needs two coordinate columns, e.g. (:x, :y)"))
        x, y = getproperty(data, column[1]), getproperty(data, column[2])
        return [coordinate(c[i]) for i in 1:n, c in (x, y)]
    end
    points = getproperty(data, column)
    return [ismissing(points[i]) ? NaN : coordinate(points[i][k]) for i in 1:n, k in 1:2]
end

function term_points(mesh::Union{SphereMesh, TetrahedronMesh}, data, column, n)
    if column isa Tuple
        place = mesh isa SphereMesh ? "on the sphere" : "in space"
        length(column) == 3 ||
            throw(ArgumentError("an SPDE term $place needs three coordinate columns, e.g. (:x, :y, :z)"))
        x, y, z = getproperty(data, column[1]), getproperty(data, column[2]), getproperty(data, column[3])
        return [coordinate(c[i]) for i in 1:n, c in (x, y, z)]
    end
    points = getproperty(data, column)
    return [ismissing(points[i]) ? NaN : coordinate(points[i][k]) for i in 1:n, k in 1:3]
end

function term_points(::IntervalMesh, data, column, n)
    column isa Symbol || throw(ArgumentError("a 1-D SPDE term needs one coordinate column"))
    return [coordinate(x) for x in getproperty(data, column)]
end

has_term_design(::SPDEModel) = true

# One column of numbers indexes a planar, spherical or 3-D model by node
# (1, …, n), as R-INLA's f(i, model = spde) does; points, or two or three
# columns, are coordinates (as one column is for a 1-D mesh).
function node_indexed(m::SPDEModel, column, data)
    (column isa Symbol && !(m.mesh isa IntervalMesh)) || return false
    v = getproperty(data, column)
    return nonmissingtype(eltype(v)) <: Real || all(x -> ismissing(x) || x isa Real, v)
end

# Indexed by node (with a predictor matrix, as in R-INLA): values 1, …, n,
# reported as 0, …, n - 1.
nvalues(m::SPDEModel) = nlatent(m)
node_ids(m::SPDEModel, locations) = 0:(nlatent(m) - 1)
grouped_ids(m::SPDEModel, ids, ng, nr) = collect(Any, 0:(nlatent(m) * ng * nr - 1))

# `basis(mesh, name; ngroup, nrep)` (spde_basis.jl), R-INLA's inla.spde.make.index.
function spde_index(name, n_spde::Integer; n_group::Integer = 1, n_repl::Integer = 1)
    node = repeat(1:n_spde, n_group * n_repl)
    group = repeat(repeat(1:n_group; inner = n_spde), n_repl)
    repl = repeat(1:n_repl; inner = n_spde * n_group)
    return NamedTuple{(Symbol(name), Symbol(name, "_group"), Symbol(name, "_repl"))}((node, group, repl))
end

# `basis(mesh, points; group, replicate, ngroup, nrep, weights)` (spde_basis.jl), R-INLA's
# inla.spde.make.A.
spde_projector(mesh::AbstractMesh, points = nothing; kwargs...) = spde_basis(mesh, points; kwargs...)
