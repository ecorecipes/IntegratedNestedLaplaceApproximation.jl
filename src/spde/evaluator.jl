# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Fields on meshes evaluated at points or on lattices, and pixel grids over
# meshes. Follows fmesher's fm_evaluator, fm_evaluate and fm_evaluator_lattice
# (R/evaluator.R), fm_is_within (R/basis.R) and fm_pixels (R/mesh.R),
# fmesher 0.8.0.9005 (MPL-2.0) with its fork's fixes; polygon masks follow sf's st_covered_by
# (GEOS). Docs: docs/src/guide/inlabru_coverage.md.

"""
    MeshEvaluator(mesh; points = nothing, lattice = nothing, crs = nothing, xlim = nothing, ylim = nothing,
                  dims = (100, 100), projection = :longlat, numerics = ExactNumerics())

The basis functions of `mesh` at a set of points, for evaluating fields on
it with [`evaluate_field`](@ref) (fmesher's `fm_evaluator`). Its `A` is the
projector ([`basis`](@ref)), and `ok[i]` tells whether point `i` lies in
the mesh (fmesher's `ok`).

* With `points` (`k × 2` for a [`TriangleMesh`](@ref), `k × 3` for a
  [`SphereMesh`](@ref), a vector for an [`IntervalMesh`](@ref)), the field
  is evaluated there.
* Otherwise on a lattice ([`Lattice2D`](@ref); fmesher's
  `fm_evaluator_lattice`): `lattice`, or `dims` equally spaced values (see
  [`lattice_axis`](@ref)) over `xlim` and `ylim`. These default to the
  range of the mesh's vertices for a planar mesh, and for a sphere mesh to
  the extent of the map `projection` (`:longlat`, `:longsinlat` or
  `:mollweide`; see [`mesh_2d_map`](@ref)), whose points are mapped onto the
  sphere.
* An [`IntervalMesh`](@ref) is evaluated at `points` or at `dims` values
  over `xlim`, by default its interval (fmesher's default of 100 values).
* A [`TetrahedronMesh`](@ref) is evaluated at `points` (`k × 3`), as
  fmesher's `fm_evaluator` (it has no lattices in 3-D).
* A [`TensorSpace`](@ref) is evaluated at `points`: one set of locations
  per space, as its [`basis`](@ref) takes them; a [`Lattice2D`](@ref) or
  [`LatticeND`](@ref), by its bilinear basis, at `points` along its axes.

If the mesh has a coordinate reference system ([`crs`](@ref)), points in
another one, given as `crs` (or the lattice's), are transformed into it
([`transform_crs`](@ref); fmesher's `fm_onto_mesh`), and without `points` or
`lattice` the lattice is built in `crs`, over its bounds ([`crs_bounds`](@ref))
and, for a planar mesh, the range of its vertices in `crs`, as in fmesher
with its fork's fix 025 (official fmesher takes their range in the mesh's
coordinates, whatever the lattice's CRS).

Under [`INLACompat`](@ref) the lattice, the projector and the evaluations
are fmesher's bit for bit: R's `seq`, fmesher's point location
([`FmesherLocator`](@ref)) and R's sparse products.
"""
struct MeshEvaluator{M <: AbstractMesh, P, L}
    mesh::M
    points::P
    lattice::L
    A::SparseMatrixCSC{Float64, Int}
    ok::BitVector
    numerics::Numerics
end

function MeshEvaluator(mesh::Union{TriangleMesh, SphereMesh}; points = nothing, lattice::Union{Nothing, Lattice2D} = nothing,
                       crs::Union{Nothing, CRS} = nothing, xlim = nothing, ylim = nothing, dims = (100, 100),
                       projection::Symbol = :longlat, numerics::Numerics = ExactNumerics())
    if points === nothing
        lattice = something(lattice, evaluator_lattice(mesh, xlim, ylim, grid_dims(dims), projection, crs, numerics))
        points, crs = lattice.loc, lattice.crs
    else
        lattice = nothing
    end
    A = basis(mesh, onto_mesh(mesh, points, crs, numerics); numerics)
    return MeshEvaluator(mesh, points, lattice, A, located(A), numerics)
end

# fmesher's fm_onto_mesh: points in another CRS than the mesh's transformed
# into it.
onto_mesh(mesh, points, c, numerics) = c === nothing || mesh.crs === nothing || c == mesh.crs ? points :
                                       transform_crs(points, mesh.crs; from = c, numerics)

function MeshEvaluator(mesh::IntervalMesh; points = nothing, xlim = mesh.interval, dims = 100,
                       numerics::Numerics = ExactNumerics())
    x = points === nothing ? lattice_axis(xlim..., first(dims), numerics) : Float64.(collect(points))
    return MeshEvaluator(mesh, x, nothing, basis(mesh, x; numerics), BitVector(.!isnan.(x)), numerics)
end

function MeshEvaluator(mesh::TetrahedronMesh; points, numerics::Numerics = ExactNumerics())
    A = basis(mesh, points; numerics)
    return MeshEvaluator(mesh, points, nothing, A, located(A), numerics)
end

function MeshEvaluator(t::Union{TensorSpace, Lattice2D, LatticeND}; points, numerics::Numerics = ExactNumerics())
    A = basis(t, points; numerics)
    return MeshEvaluator(t, points, nothing, A, located(A), numerics)
end

# fm_evaluator_lattice.fm_mesh_2d.
function evaluator_lattice(mesh::TriangleMesh, xlim, ylim, dims, projection, crs, numerics)
    crs === nothing || mesh.crs === nothing || return crs_lattice(mesh, xlim, ylim, dims, crs, numerics)
    x = lattice_axis(something(xlim, extrema(view(mesh.vertices, :, 1)))..., dims[1], numerics)
    y = lattice_axis(something(ylim, extrema(view(mesh.vertices, :, 2)))..., dims[2], numerics)
    return Lattice2D(x, y; numerics)
end

# A lattice in `crs` over its bounds, for a planar mesh within the range of
# its vertices in `crs` (fmesher's fork's fix 025; official fmesher takes
# their range in the mesh's coordinates).
function crs_lattice(mesh, xlim, ylim, dims, crs, numerics)
    bounds = crs_bounds(crs; numerics)
    if mesh isa TriangleMesh
        V = transform_crs(mesh.vertices[:, 1:2], crs; from = mesh.crs, passthrough = true, numerics)
        within(lim, k) = (r = extrema(filter(!isnan, view(V, :, k))); (max(lim[1], r[1]), min(lim[2], r[2])))
        bounds = (xlim = within(bounds.xlim, 1), ylim = within(bounds.ylim, 2))
    end
    xlim, ylim = something(xlim, bounds.xlim), something(ylim, bounds.ylim)
    all(isfinite, (xlim..., ylim...)) ||
        throw(ArgumentError("the coordinates of the lattice's CRS are unbounded: give its xlim and ylim"))
    return Lattice2D(lattice_axis(xlim..., dims[1], numerics), lattice_axis(ylim..., dims[2], numerics); crs, numerics)
end

function evaluator_lattice(mesh::SphereMesh, xlim, ylim, dims, projection, crs, numerics)
    crs === nothing || mesh.crs === nothing || return crs_lattice(mesh, xlim, ylim, dims, crs, numerics)
    projection in (:longlat, :longsinlat, :mollweide) ||
        throw(ArgumentError("a sphere mesh is evaluated on a :longlat, :longsinlat or :mollweide map"))
    limits = map_limits(projection)
    x = lattice_axis(something(xlim, limits.xlim)..., dims[1], numerics)
    y = lattice_axis(something(ylim, limits.ylim)..., dims[2], numerics)
    return Lattice2D(x, y; units = projection, numerics)
end

# Whether each row of a projector has a basis function: whether its point
# was located in the mesh.
function located(A::SparseMatrixCSC)
    ok = falses(size(A, 1))
    ok[rowvals(A)] .= true
    return ok
end

Base.show(io::IO, e::MeshEvaluator) =
    print(io, "MeshEvaluator(", e.mesh, ", ", e.lattice === nothing ? "$(length(e.ok)) points" : e.lattice,
          ", $(count(e.ok)) in the mesh)")

"""
    evaluate_field(evaluator::MeshEvaluator, field)
    evaluate_field(mesh, field; kwargs...)

The field with basis weights `field` (one per basis function of the mesh,
or a matrix with one column per field) at the evaluator's points (fmesher's
`fm_evaluate`): `A * field`, with `NaN` at points outside the mesh (R's
`NA`). On a lattice, a single field is returned as a matrix of the
lattice's `dims`, with `x` varying along the rows. The second form builds
the evaluator from `mesh` and the keywords of [`MeshEvaluator`](@ref).
Under [`INLACompat`](@ref) the products are R's (CHOLMOD's
`cholmod_sdmult`, with fused multiply-adds).
"""
function evaluate_field(e::MeshEvaluator, field::AbstractVecOrMat{<:Real})
    size(field, 1) == size(e.A, 2) ||
        throw(DimensionMismatch("the field has $(size(field, 1)) weights, the mesh $(size(e.A, 2)) basis functions"))
    values = sparse_dense_product(e.A, field, e.numerics)
    outside = findall(!, e.ok)
    if values isa AbstractVector
        values[outside] .= NaN
        return e.lattice === nothing ? values : reshape(values, e.lattice.dims)
    end
    values[outside, :] .= NaN
    return values
end

evaluate_field(mesh::AbstractMesh, field::AbstractVecOrMat{<:Real}; kwargs...) =
    evaluate_field(MeshEvaluator(mesh; kwargs...), field)

sparse_dense_product(A::SparseMatrixCSC, F::AbstractVecOrMat, ::Numerics) = A * Float64.(F)

# R's Matrix product A %*% F (CHOLMOD's cholmod_sdmult): each entry
# accumulated over the columns of A in order, from zero, with fused
# multiply-adds.
function sparse_dense_product(A::SparseMatrixCSC, F::AbstractVecOrMat, ::INLACompat)
    out = zeros(size(A, 1), size(F, 2))
    rows, vals = rowvals(A), nonzeros(A)
    for k in axes(F, 2), j in axes(A, 2)
        f = Float64(F[j, k])
        for p in nzrange(A, j)
            out[rows[p], k] = fma(vals[p], f, out[rows[p], k])
        end
    end
    return F isa AbstractVector ? vec(out) : out
end

"""
    is_within(points, mesh; numerics = ExactNumerics())

Whether each point lies in the mesh (fmesher's `fm_is_within`): whether
[`basis`](@ref) locates it in a triangle, or a tetrahedron of a
[`TetrahedronMesh`](@ref) (under [`INLACompat`](@ref) by fmesher's point
location, which misses a few points on the edges of planar meshes). Every
point with coordinates is within an [`IntervalMesh`](@ref), whose basis
extends beyond its interval.
"""
is_within(points, mesh::Union{TriangleMesh, SphereMesh, TetrahedronMesh}; numerics::Numerics = ExactNumerics()) =
    located(basis(mesh, points; numerics))
is_within(points::AbstractVector{<:Real}, ::IntervalMesh; numerics::Numerics = ExactNumerics()) =
    BitVector(.!isnan.(points))

"""
    pixels(mesh; dims = (150, 150), xlim = nothing, ylim = nothing, mask = true,
           format = :dataframe, minimal = true, numerics = ExactNumerics())

The centres of a grid of `dims` pixels over a planar mesh (fmesher's
`fm_pixels`): equally spaced values over `xlim` and `ylim` (see
[`lattice_axis`](@ref)), all pairs with `x` varying fastest, kept if they
lie in the `mask`:

* `mask = true`: in the mesh ([`is_within`](@ref)); `false` or `nothing`:
  every pixel;
* a [`Polygon`](@ref), a matrix of polygon vertices, or a vector of these:
  in or on the boundary of one of the polygons (as sf's `st_covered_by`
  decides, exactly).

The limits default to the range of the mesh's vertices or, with a polygon
mask and `minimal`, to its intersection with the polygons' bounding box.
`format = :dataframe` (fmesher's `"sf"`) gives a `DataFrame` with the
coordinates `x` and `y` of the pixels kept; `format = :lattice` gives the
whole grid as a [`Lattice2D`](@ref) and a mask of the pixels kept, as
`(lattice, mask)`; `format = :raster` (fmesher's `"terra"`, with Rasters.jl
loaded) gives a Rasters.jl `Raster` named `:mask` on the grid of the pixels'
bounding box (as fmesher's), `true` at the pixels kept and `missing`
elsewhere, in the mesh's CRS. Under [`INLACompat`](@ref) the pixels and the
mask are fmesher's bit for bit (the raster's extent to rounding: fmesher
takes it from sp's grid of the pixels).
"""
function pixels(mesh::TriangleMesh; dims = (150, 150), xlim = nothing, ylim = nothing, mask = true,
                format::Symbol = :dataframe, minimal::Bool = true, numerics::Numerics = ExactNumerics())
    format in (:dataframe, :lattice, :raster) ||
        throw(ArgumentError("format must be :dataframe, :lattice or :raster, not :$format"))
    format === :raster && require_rasters("pixels(...; format = :raster)")
    n = grid_dims(dims)
    region = mask === nothing ? false : mask isa Bool ? mask : mask_polygons(mask)
    function limits(lim, k)
        lim === nothing || return Float64.((lim[1], lim[2]))
        lo, hi = extrema(view(mesh.vertices, :, k))
        if minimal && !(region isa Bool)
            blo, bhi = extrema(r[i, k] for p in region for r in p.rings for i in axes(r, 1))
            lo, hi = max(lo, blo), min(hi, bhi)
        end
        return (lo, hi)
    end
    x = lattice_axis(limits(xlim, 1)..., n[1], numerics)
    y = lattice_axis(limits(ylim, 2)..., n[2], numerics)
    if format in (:lattice, :raster)
        lattice = Lattice2D(x, y; crs = mesh.crs)
        keep = pixel_mask(mesh, lattice.loc, region, numerics)
        return format === :lattice ? (lattice = lattice, mask = keep) : pixel_raster(lattice, keep, mesh.crs)
    end
    points = hcat(repeat(x, length(y)), repeat(y; inner = length(x)))
    keep = pixel_mask(mesh, points, region, numerics)
    return DataFrame(x = points[keep, 1], y = points[keep, 2])
end

# Rasters.jl, from the extension INLARastersExt: `pixel_raster(lattice, mask,
# crs)` makes pixels' raster, and SpatialRaster, integration_points and
# evaluate_spatial take Rasters.jl's rasters and stacks.
const RASTERS_LOADED = Ref(false)
function pixel_raster end

require_rasters(what) = RASTERS_LOADED[] ||
    throw(ArgumentError("$what needs Rasters.jl: load it (`using Rasters`), which loads the package's extension INLARastersExt"))

pixel_mask(mesh, points, region::Bool, numerics) = region ? is_within(points, mesh; numerics) : trues(size(points, 1))
pixel_mask(mesh, points, region::AbstractVector{Polygon}, numerics) =
    BitVector([any(p -> polygon_covers(p, (points[i, 1], points[i, 2])), region) for i in axes(points, 1)])

mask_polygons(p::Polygon) = [p]
mask_polygons(m::AbstractMatrix{<:Real}) = [Polygon(m)]
mask_polygons(v::AbstractVector) = reduce(vcat, (mask_polygons(p) for p in v); init = Polygon[])

"""
    polygon_covers(polygon, point)

Whether `point` lies in `polygon` or on its boundary, decided exactly (with
exact orientation tests), as sf's `st_covered_by` decides it: on a ring's
edge, or inside an odd number of rings (inside the outer ring and outside the
holes, or in one of a multipolygon's polygons).
"""
function polygon_covers(polygon::Polygon, p)
    inside = false
    for ring in polygon.rings
        location = ring_location(ring, p)
        location === :boundary && return true
        location === :inside && (inside = !inside)
    end
    return inside
end

# Where p lies relative to a ring: :boundary on an edge, else :inside or
# :outside by the parity of the edges that cross the ray from p in the +x
# direction (the crossing-number test, each edge half-open in y).
function ring_location(ring::AbstractMatrix{Float64}, p)
    q = (Float64(p[1]), Float64(p[2]))
    n = size(ring, 1)
    inside = false
    for i in 1:n
        a = (ring[i, 1], ring[i, 2])
        b = i == n ? (ring[1, 1], ring[1, 2]) : (ring[i + 1, 1], ring[i + 1, 2])
        on_segment(a, b, q) && return :boundary
        if (a[2] > q[2]) != (b[2] > q[2])
            s = orientation_sign(a, b, q)                  # > 0: q is left of a → b
            (b[2] > a[2] ? s > 0 : s < 0) && (inside = !inside)
        end
    end
    return inside ? :inside : :outside
end

on_segment(a, b, q) = min(a[1], b[1]) <= q[1] <= max(a[1], b[1]) && min(a[2], b[2]) <= q[2] <= max(a[2], b[2]) &&
                      orientation_sign(a, b, q) == 0
