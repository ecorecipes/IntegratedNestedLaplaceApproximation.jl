# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Building planar meshes as fmesher does: fm_rcdt_2d_inla and fm_mesh_2d_inla
# (R/mesh_2d.R, fmesher 0.8.0.9005, MPL-2.0) over the port of fmesher's C++
# mesh generator (FmesherRCDT, src/spde/fmesher), with the fixes of the fork
# ecorecipes/fmesher's branch `reference`. Under INLACompat the meshes are
# that build's bit for bit; ExactNumerics runs the same algorithm with exact
# orientation predicates and Julia's elementary functions.
# Docs: docs/src/guide/inlabru_coverage.md.

# A mesh as fm_rcdt_2d_inla returns it: vertices (3 columns), triangles,
# boundary and interior segments (indices into the vertices, with groups),
# each input point's vertex (0 where fmesher's index is NA), the CRS and the
# manifold ("R2" or "S2").
struct FmMesh
    loc::Matrix{Float64}
    tv::Matrix{Int}
    bnd::Matrix{Int}
    bnd_grp::Vector{Int}
    int::Matrix{Int}
    int_grp::Vector{Int}
    idx_loc::Vector{Int}
    crs::Union{Nothing, CRS}
    manifold::String
end

# Without the manifold: fmesher's test, a plane where every |z| < 1e-10.
FmMesh(loc, tv, bnd, bnd_grp, int, int_grp, idx_loc, crs) =
    FmMesh(loc, tv, bnd, bnd_grp, int, int_grp, idx_loc, crs, all(z -> abs(z) < 1e-10, view(loc, :, 3)) ? "R2" : "S2")

nvertices(m::FmMesh) = size(m.loc, 1)
TriangleMesh(m::FmMesh) =
    TriangleMesh(m.loc[:, 1:2], m.tv; crs = m.crs,
                 segments = (boundary = planar(mesh_segments(m, true)), interior = planar(mesh_segments(m, false))))
SphereMesh(m::FmMesh) =
    SphereMesh(m.loc, m.tv; crs = m.crs, segments = (boundary = mesh_segments(m, true), interior = mesh_segments(m, false)))
# The package's mesh of a planar or spherical fmesher mesh.
mesh_from(m::FmMesh) = m.manifold == "S2" ? SphereMesh(m) : TriangleMesh(m)

# fmesher meshes geocentric CRSs on the unit sphere ("sphere"), and transforms
# the result into the CRS.
working_crs(crs::Union{Nothing, CRS}, numerics::Numerics) = is_geocentric(crs) ? CRS(:sphere; numerics) : crs

# fm_diameter.matrix without a manifold: twice the largest distance from the
# centre of the bounding box, over all columns, in R's arithmetic under
# INLACompat (for a plane, nonconvex_hull.jl's hull_diameter).
function fm_diameter_matrix(P::AbstractMatrix, numerics::Numerics)
    size(P, 1) <= 1 && return 0.0
    centre = [numerics isa INLACompat ? r_mean(collect(extrema(view(P, :, k)))) : sum(extrema(view(P, :, k))) / 2
              for k in axes(P, 2)]
    d = maximum(axes(P, 1)) do i
        acc = 0.0
        for k in axes(P, 2)
            acc += (centre[k] - P[i, k]) * (centre[k] - P[i, k])
        end
        r_square_root(numerics, acc)
    end
    return 2 * d
end

# fm_unify_coords: three columns (zeros for the third).
unify_coords(::Nothing) = zeros(0, 3)
function unify_coords(m::AbstractMatrix{<:Real})
    size(m, 2) <= 3 || throw(DimensionMismatch("coordinates have at most 3 columns"))
    size(m, 1) == 0 && return zeros(0, 3)
    return hcat(Matrix{Float64}(m), zeros(size(m, 1), 3 - size(m, 2)))
end

# fm_segm(mesh, boundary): a mesh's boundary or interior segments with the
# vertices they use, renumbered in the mesh's order.
mesh_segments(m::FmMesh, boundary::Bool) =
    boundary ? Segments(m.loc; idx = m.bnd, group = m.bnd_grp, boundary = true, crs = m.crs) :
               Segments(m.loc; idx = m.int, group = m.int_grp, boundary = false, crs = m.crs)

# Segments with the planar coordinates of their points.
planar(s::Segments) = Segments(s.loc[:, 1:2], s.idx, s.group, s.boundary, s.crs)

# fm_transform(x, crs, passthrough = TRUE) for segments and lattices: into
# `crs`, or as they are (then with `crs`) where either has no CRS. Given a
# crs, fmesher transforms segments from `crs` to `crs` again in each
# triangulation; ExactNumerics skips those transformations, and so do both
# modes for a CRS taken from the boundary (`given = false`: fmesher, without
# a crs, transforms nothing).
into_crs(x, crs, numerics::Numerics, given::Bool = true) =
    x.crs == crs && !(given && numerics isa INLACompat) ? x : transform_crs(x, crs; passthrough = true, numerics)

# handle_rcdt_options_inla: fmesher_rcdt's options from fm_rcdt_2d_inla's
# `extend` (false, true or (n, offset)) and `refine` (false, true or a
# NamedTuple of min_angle, max_edge, max_edge_extra, max_n_strict and max_n,
# NaN for NA), with `loc` the points passed on.
function rcdt_options(extend, refine, loc::Matrix{Float64}, numerics::Numerics)
    opts = Dict{Symbol, Any}()
    extend === true && (extend = (;))
    if extend isa NamedTuple
        opts[:cet_sides] = Int(get(extend, :n, 16))
        opts[:cet_margin] = Float64(get(extend, :offset, -0.1))
    end
    refine === true && (refine = (;))
    max_edge_extra = nothing
    if refine isa NamedTuple
        given(x) = x !== nothing && !(x isa Real && isnan(x))
        # Twice the diameter, to cover the sphere too, widened by the extension.
        default = fm_diameter_matrix(loc, numerics) * 2
        if extend isa NamedTuple && haskey(extend, :offset)
            default = default + max(0, 2 * extend.offset)
            default = default * (1 + max(0, -2 * extend.offset))
        end
        opts[:rcdt_min_angle] = Float64(something(get(refine, :min_angle, nothing), 21))
        max_edge = get(refine, :max_edge, nothing)
        opts[:rcdt_max_edge] = given(max_edge) ? Float64(max_edge) : default
        extra = get(refine, :max_edge_extra, nothing)
        max_edge_extra = given(extra) ? Float64(extra) : opts[:rcdt_max_edge]
        n0, n1 = get(refine, :max_n_strict, nothing), get(refine, :max_n, nothing)
        opts[:rcdt_max_n0] = given(n0) ? trunc(Int, n0) : -1
        opts[:rcdt_max_n1] = given(n1) ? trunc(Int, n1) : -1
    end
    return opts, max_edge_extra
end

# fm_rcdt_2d_inla: the boundary and interior segments' points, then the
# lattice's, the given points and the globe's, triangulated by fmesher_rcdt;
# then the unused vertices are removed (remap_unused). A geocentric CRS is
# meshed on the unit sphere and the vertices transformed into it; `loc` is
# in that working CRS.
function fm_rcdt_2d_inla(loc; boundary::Union{Nothing, Segments} = nothing,
                         interior::Union{Nothing, Segments} = nothing, lattice = nothing, globe = nothing,
                         extend = true, refine = false, cutoff::Real = 1e-12, quality = nothing,
                         crs::Union{Nothing, CRS} = nothing, crs_given::Bool = crs !== nothing,
                         exact_predicates::Bool = false, numerics::Numerics = ExactNumerics())
    target = crs
    crs_given && (crs = working_crs(crs, numerics))
    L = unify_coords(loc)
    if globe !== nothing
        G = globe_points(globe; numerics)
        (crs_given && crs !== nothing) &&
            (G = transform_crs(G, crs; from = CRS(:sphere; numerics), passthrough = true, numerics))
        L = vcat(L, unify_coords(G))
    end
    lattice_boundary = nothing
    lattice_loc = zeros(0, 3)
    if lattice !== nothing
        lattice.crs === nothing || (lattice = into_crs(lattice, crs, numerics, crs_given))
        lattice_loc = unify_coords(lattice.loc)
        extend === false && (lattice_boundary = lattice.boundary)
    end
    if lattice_boundary !== nothing && boundary === nothing
        boundary, lattice_boundary = lattice_boundary, nothing
    end
    segm_n = 0
    bnd = bnd_grp = int = int_grp = nothing
    loc_bnd = loc_int = zeros(0, 3)
    if boundary !== nothing
        if nsegments(boundary) == 0 && size(boundary.loc, 1) == 0
            boundary = Segments(L, zeros(Int, 0, 2), boundary.group, true, crs)
        elseif crs !== nothing
            boundary = into_crs(boundary, crs, numerics, crs_given)
        end
        lattice_boundary === nothing || (boundary = join_segments(Segments[boundary, lattice_boundary]))
        bnd, bnd_grp = boundary.idx .+ segm_n, boundary.group
        loc_bnd = unify_coords(boundary.loc)
        segm_n += size(loc_bnd, 1)
    end
    if interior !== nothing
        # fmesher gives segments without points (an empty fm_segm) the points.
        if nsegments(interior) == 0 && size(interior.loc, 1) == 0
            interior = Segments(L, zeros(Int, 0, 2), interior.group, false, crs)
        elseif crs !== nothing
            interior = into_crs(interior, crs, numerics, crs_given)
        end
        int, int_grp = interior.idx .+ segm_n, interior.group
        loc_int = unify_coords(interior.loc)
        segm_n += size(loc_int, 1)
    end
    all_loc = vcat(loc_bnd, loc_int, lattice_loc, L)
    opts, max_edge_extra = rcdt_options(extend, refine, all_loc, numerics)
    if quality !== nothing
        # quality.spec: limits for the segments' points, the lattice's and the
        # given points, in that order; NA (NaN) becomes max.edge.extra.
        q = fill(NaN, size(all_loc, 1))
        lattice_n = size(lattice_loc, 1)
        for (part, first) in ((:segm, 0), (:lattice, segm_n), (:loc, segm_n + lattice_n))
            values = get(quality, part, nothing)
            values === nothing && continue
            span = first .+ (1:(part == :segm ? segm_n : part == :lattice ? lattice_n : size(L, 1)))
            q[span] .= values
        end
        max_edge_extra === nothing || (q[isnan.(q)] .= max_edge_extra)
        opts[:quality] = q
    end
    r = FmesherRCDT.fmesher_rcdt(all_loc; boundary = bnd === nothing ? nothing : bnd .- 1,
                                 interior = int === nothing ? nothing : int .- 1,
                                 boundary_grp = bnd_grp, interior_grp = int_grp, cutoff = Float64(cutoff),
                                 compat = numerics isa INLACompat, exact_predicates, opts...)
    idx = r.idx .+ 1
    tv = r.tv .+ 1
    bnd_idx, int_idx = r.segm_bnd_idx .+ 1, r.segm_int_idx .+ 1
    S = r.s
    if crs !== nothing && crs != target
        # A geocentric target other than the unit sphere.
        S = transform_crs(S, target; from = crs, numerics)
        crs = target
    end
    # remap_unused: renumber the vertices the triangles use.
    used = falses(size(S, 1))
    used[vec(tv)] .= true
    map_to = zeros(Int, length(used))
    map_to[used] .= 1:count(used)
    remap(i) = i == 0 ? 0 : map_to[i]
    return FmMesh(S[used, :], remap.(tv), remap.(bnd_idx), r.segm_bnd_grp, remap.(int_idx), r.segm_int_grp,
                  remap.(idx[(size(all_loc, 1) - size(L, 1) + 1):end]), crs, r.manifold)
end

"""
    rcdt_2d(points; boundary = nothing, interior = nothing, lattice = nothing, globe = nothing,
            extend = true, refine = false, cutoff = 1e-12, quality = nothing, crs = nothing,
            points_crs = nothing, exact_predicates = false, numerics = ExactNumerics())

A refined constrained Delaunay triangulation of `points` (`k × 2`, or `k × 3` on
a sphere centred at the origin), as fmesher's `fm_rcdt_2d_inla`: the boundary
and interior segments ([`Segments`](@ref)) are constraints, a
[`Lattice2D`](@ref)'s points are vertices too (and without an extension its edge
is the boundary), and the triangles outside the boundary are removed.

`extend` adds a polygon around the points first: `true`, or
`(n = sides, offset = distance)` (fmesher's defaults 16 and -0.1; a negative
offset is relative to the points' extent). `refine` (`true`, or a NamedTuple of
`min_angle`, `max_edge`, `max_edge_extra`, `max_n_strict` and `max_n`) adds
vertices until triangles have angles of at least `min_angle` (21) degrees and
edges of at most `max_edge`, unless that would take more than `max_n_strict`
vertices (or `max_n`, for the edge lengths only).

A number as `boundary` gives fmesher's documented boundary, the non-convex hull
`fm_nonconvex_hull(points, convex = boundary)`, in both numerics modes: fmesher
itself stops with an error there, as its hull now comes in `sf` format (fixed on
the fork `ecorecipes/fmesher`, fix 026).
`quality = (segm = ..., lattice = ..., loc = ...)` gives per-point limits on the
edge lengths (`max_edge_extra` where `NaN`).

`crs`, `points_crs` and `exact_predicates` are as for [`mesh_2d`](@ref) (a
lattice with a CRS is transformed too, and without `crs` the mesh takes the CRS
of the boundary, the interior lines or the lattice). Points on a sphere (all at
the same distance from the origin), `globe = k` (fmesher's
[`globe_points`](@ref) of `k` subsegments, added to the points) or a geocentric
`crs` give a [`SphereMesh`](@ref), as described for [`mesh_2d`](@ref). Under
[`INLACompat`](@ref) the mesh is fmesher's bit for bit.
"""
function rcdt_2d(points::AbstractMatrix{<:Real} = zeros(0, 2); boundary = nothing, interior = nothing,
                 lattice::Union{Nothing, Lattice2D} = nothing, globe::Union{Nothing, Integer} = nothing,
                 extend = true, refine = false, cutoff::Real = 1e-12, quality = nothing,
                 crs::Union{Nothing, CRS} = nothing, points_crs::Union{Nothing, CRS} = nothing,
                 exact_predicates::Bool = false, numerics::Numerics = ExactNumerics())
    lines = interior_segments(interior)
    b = boundary === nothing || boundary isa Real ? nothing : boundary_segments(boundary)
    crs_given = crs !== nothing
    crs_given || (crs = inherited_crs([b, lines, lattice]))
    # fmesher transforms points with a CRS into the working CRS (the unit
    # sphere for a geocentric crs).
    work = crs_given ? working_crs(crs, numerics) : crs
    P = points_crs === nothing ? points : transform_crs(points, work; from = points_crs, passthrough = true, numerics)
    if boundary isa Real
        size(P, 2) == 2 || all(iszero, view(P, :, 3)) ||
            throw(ArgumentError("a number as the boundary (a non-convex hull) needs planar points"))
        b = nonconvex_hull(P[:, 1:2]; convex = boundary, numerics)
    end
    m = fm_rcdt_2d_inla(P; boundary = b, interior = lines, lattice, globe, extend, refine, cutoff, quality, crs,
                        crs_given, exact_predicates, numerics)
    return mesh_from(m)
end

"""
    mesh_2d(points = zeros(0, 2); boundary = nothing, interior = nothing, domain = nothing,
            max_edge = nothing, offset = nothing, n = nothing, min_angle = 21, cutoff = 1e-12,
            max_n = nothing, max_n_strict = nothing, crs = nothing, points_crs = nothing,
            exact_predicates = false, numerics = ExactNumerics())

A [`TriangleMesh`](@ref) for SPDE models on a planar domain (or a
[`SphereMesh`](@ref) on the sphere): fmesher's `fm_mesh_2d_inla`, with the
fixes of the fork `ecorecipes/fmesher` (below), whose triangulation it
reproduces bit for bit under [`INLACompat`](@ref) (vertices, their order and
the triangles'), from a port of fmesher's mesh generator. Under
`ExactNumerics` the orientation predicates are exact, which changes the mesh
only for nearly degenerate input (such as nearly collinear points); on the
sphere, Julia's elementary functions change the last bits of the
coordinates.

* `points` (an `n × 2` matrix, or `n × 3` on a sphere) become vertices,
  except that points at most `cutoff` from an earlier one are merged into
  it, and points outside the domain are left out;
* the mesh has one or two layers, as many as the values of `max_edge`,
  `offset`, `n`, `min_angle`, `max_n` or `max_n_strict`, or the boundaries
  given: an inner domain, and around it an outer extension, to keep the
  SPDE's boundary effects away from the data;
* `boundary` is the inner domain's boundary, or a vector of the two layers'
  boundaries, as fmesher's `boundary = list(inner, outer)` (`nothing` for a
  default): a matrix of a polygon's vertices, a [`Polygon`](@ref) (with
  holes) or boundary [`Segments`](@ref) (closed rings, outer rings
  counter-clockwise and holes clockwise, as [`nonconvex_hull`](@ref) and
  [`nonconvex_hulls`](@ref) give them), each of which may have several parts;
* without an inner boundary, the inner domain is a polygon of `n[1]` sides
  (8) around the points, the `domain` points (fmesher's `loc.domain`) and the
  `interior` lines, at distance `offset[1]`; without an outer one, the outer
  extension is a polygon of `n[2]` sides (16) around the inner mesh at
  distance `offset[2]`. A negative offset is a multiple of the points'
  extent (the defaults are `-0.05` and `-0.15`);
* `interior` gives lines that triangle edges follow (fmesher's interior
  constraints): [`Segments`](@ref), a [`Polyline`](@ref), a matrix of a
  line's points, or a vector of these;
* GeoInterface geometries (Shapefile's, GeoDataFrames', LibGEOS'...) serve
  too: polygons and lines as boundaries and interior lines, and the points
  of geometries (or of a vector of them) as `points` and `domain`, in their
  CRS as `points_crs` gives it;
* holes in the inner domain are holes of a one-layer mesh; with two layers,
  as in fmesher, the inner boundary constrains the mesh and its holes are
  meshed as the outer layer is;
* triangles have edges of at most `max_edge` (by layer; by default about
  twice the points' extent) and angles of at least `min_angle` degrees, as
  far as the boundary allows, unless that would take more than
  `max_n_strict` vertices (or `max_n`, for the edge lengths only; for the
  outer layer, the vertices it adds);
* `crs` is the mesh's coordinate reference system ([`CRS`](@ref)), which
  the mesh carries. As in fmesher, boundaries and interior lines given as
  [`Segments`](@ref) with a CRS are transformed into it, and so are
  `points` and `domain` if `points_crs` gives theirs ([`transform_crs`](@ref);
  this needs Proj.jl); other inputs are taken to be in `crs`. Lengths
  (`max_edge`, `offset`, `cutoff`) are then in the units of `crs`, but for
  a geocentric `crs` (below). Without `crs`, the mesh takes the CRS of its
  boundaries, or else of its
  interior lines, if they have one: inputs in that CRS are used as they are
  (as fmesher, without a `crs`, transforms nothing), and inputs in another
  CRS are transformed into it.

Points on a sphere centred at the origin (three coordinates, all at the
same distance from the origin) give a [`SphereMesh`](@ref) with geodesic
triangles, as in fmesher: the default boundaries are caps around the points,
enclosed by `n` great circles (points spread around the sphere give a mesh
of the whole sphere), and boundaries and interior lines are [`Segments`](@ref)
with points on the sphere. With a geocentric `crs` (such as `CRS(:sphere)`,
or `CRS(:globe)`, the Earth in kilometres), fmesher builds the mesh on the
unit sphere and transforms it into `crs`: `points` in longitude and latitude
(with `points_crs`) are transformed onto the unit sphere, points without a
CRS are taken to be on it, and lengths (`max_edge`, `offset`, `cutoff`) are
in radians whatever the units of `crs`. Points on a sphere of another radius
(coordinates without a geocentric `crs`) are meshed on that sphere.

The meshes are those of fmesher with the fixes of the fork
`ecorecipes/fmesher` that the goldens come from (its branch `reference`; see
the numerics guide), which change meshes only where official fmesher goes
wrong: a single `max_n_strict` limits both layers (fix 015; official
fmesher limits only the inner one); a vertex into which `cutoff` merges
points keeps the smallest of their per-point edge limits (014; `rcdt_2d`'s
`quality`); each of a point's barycentric coordinates is checked before it
is inserted (013); a segment too short to split in floating point stops
being split (017; official fmesher loops); a vertex counts as on a
constraint segment if its distance from the segment is within rounding of
the coordinates (038; official fmesher's tolerance is absolute: with
coordinates of size 10 or more it misses such vertices and leaves sliver
triangles, and in the thousands it adds crossing points at the same place
for ever); and on the sphere, the barycentric coordinates of new points are
gnomonic (012; official fmesher's spherical area ratios change its refined
sphere meshes), three formulas hold on spheres of any radius (032 to 034:
the test for an enclosure of the whole sphere, the angle at which a segment
is split, and the radius of the point where segments cross), and a point is
not inserted where a vertex already is (035; official fmesher inserts
copies for ever).

fmesher's Delaunay test accepts an edge when the in-circle determinant is at
most 1e-15, an absolute tolerance on a quantity of the fourth degree in the
coordinates: on a scale of 1e-4 or less, every edge passes, and the
refinement cannot finish. `exact_predicates = true` (in either numerics
mode) makes the geometric predicates exact and the test the determinant's
sign, as the fixes 006 and 016 of the fmesher fork `ecorecipes/fmesher` do
(which its branch `reference` leaves out), so that meshes do not depend on
the coordinates' scale. It changes other meshes too, wherever points are
nearly co-circular: of 53 test meshes (`fm_mesh_2d_inla`, `fm_rcdt_2d_inla`
and `fmesher_rcdt` cases), 28 differ from the default ones under
`INLACompat` (which then gives the meshes of the fork's `fixes`, with all
its fixes), 12 of them only in the order of their vertices and triangles,
13 in less than 3% of their vertices, and 3 with many co-circular points
(lattices, a pentagonal domain) in a quarter to two thirds. By default
(`false`) the meshes keep fmesher's tolerance.

[`mesh_domain`](@ref) builds the domain and [`triangulate_domain`](@ref)
triangulates it. Where fmesher's mesh generator would loop for ever, the
port stops with a
[`RefinementError`](@ref IntegratedNestedLaplaceApproximation.FmesherRCDT.RefinementError),
in either numerics mode: on planar coordinates of order 1e-4 or less, where
a big triangle cannot be split (use `exact_predicates = true`, or rescale
the coordinates). The error's message names the case.
"""
function mesh_2d(points::AbstractMatrix{<:Real} = zeros(0, 2); boundary = nothing, interior = nothing, domain = nothing,
                 max_edge = nothing, offset = nothing, n = nothing, min_angle = 21, cutoff::Real = 1e-12,
                 max_n = nothing, max_n_strict = nothing, crs::Union{Nothing, CRS} = nothing,
                 points_crs::Union{Nothing, CRS} = nothing, exact_predicates::Bool = false,
                 numerics::Numerics = ExactNumerics())
    d = mesh_domain(points; boundary, interior, domain, offset, n, crs, points_crs, numerics)
    return triangulate_domain(d; max_edge, min_angle, cutoff, max_n, max_n_strict, exact_predicates, numerics)
end

# Layer parameters as R vectors: nothing → NA (NaN).
layer_values(::Nothing) = [NaN]
layer_values(x::Real) = [Float64(x)]
layer_values(x) = Float64[v === nothing ? NaN : Float64(v) for v in x]

"""
    triangulate_domain(domain::MeshDomain; max_edge = nothing, min_angle = 21, cutoff = 1e-12,
                       max_n = nothing, max_n_strict = nothing, exact_predicates = false,
                       numerics = ExactNumerics())

The triangulation of a [`MeshDomain`](@ref), as fmesher's `fm_mesh_2d_inla`
builds it: without an inner boundary, a first triangulation of the points
within the default polygon gives the inner boundary; the inner layer is
triangulated within its boundary and refined; an outer layer is triangulated
around the inner mesh, whose vertices and segments it keeps, and refined.
See [`mesh_2d`](@ref) for the keywords.
"""
function triangulate_domain(d::MeshDomain; max_edge = nothing, min_angle = 21, cutoff::Real = 1e-12,
                            max_n = nothing, max_n_strict = nothing, exact_predicates::Bool = false,
                            numerics::Numerics = ExactNumerics())
    cutoff >= 0 || throw(ArgumentError("cutoff must not be negative"))
    loc, domain, crs = unify_coords(d.points), unify_coords(d.domain), d.crs
    # A given geocentric crs is meshed on the unit sphere (fmesher's "sphere")
    # and the mesh transformed into it.
    given = d.crs_given
    work = given ? working_crs(crs, numerics) : crs
    boundary, interior = copy(d.boundary), d.interior
    if max_edge === nothing && max_n_strict === nothing && max_n === nothing
        max_edge = NaN
    end
    offset = d.offset === nothing ? (length(boundary) < 2 ? [-0.05] : [-0.05, -0.15]) : copy(d.offset)
    n = d.n === nothing ? [8] : copy(d.n)
    edges, angles = layer_values(max_edge), layer_values(min_angle)
    strict, nmax = layer_values(max_n_strict), layer_values(max_n)
    layers = maximum(length, (boundary, offset, n, angles, edges, strict, nmax))
    layers > 2 && @warn "num.layers=$layers > 2 detected.  Excess information ignored."
    layers = min(layers, 2)
    length(boundary) < layers && append!(boundary, fill(nothing, layers - length(boundary)))
    length(angles) < layers && (angles = vcat(angles, angles))
    # A single max_n_strict limits both layers (official fmesher assigns the
    # recycled max.n.strict to an unused variable: fork fix 015).
    length(strict) < layers && (strict = vcat(strict, strict))
    length(nmax) < layers && (nmax = vcat(nmax, nmax))
    length(edges) < layers && (edges = vcat(edges, edges))
    length(offset) < layers && push!(offset, -0.15)
    length(n) < layers && push!(n, 16)
    at(v, k) = k <= length(v) ? v[k] : NaN
    diameter(P) = fm_diameter_matrix(P, numerics)
    if diameter(loc) + diameter(domain) + (interior === nothing ? 0.0 : diameter(interior.loc)) == 0.0
        bnd_diam = 0.0
        for k in 1:layers
            boundary[k] === nothing || (bnd_diam += diameter(boundary[k].loc))
            (offset[k] < 0 && bnd_diam == 0.0) && (offset[k] = 1)
        end
    end
    # unify_segm_coords: the segments into the mesh's (working) CRS.
    boundary = Union{Nothing, Segments}[b === nothing ? nothing : into_crs(b, work, numerics, given) for b in boundary]
    interior === nothing || (interior = into_crs(interior, work, numerics, given))
    refine(k, extra) = (min_angle = angles[k], max_edge = edges[k], max_edge_extra = edges[k],
                        max_n_strict = at(strict, k) + extra, max_n = at(nmax, k) + extra)
    common = (; cutoff, crs = work, crs_given = given, exact_predicates, numerics)
    if boundary[1] === nothing
        # The inner boundary: a first triangulation within fmesher's polygon;
        # on the sphere, the inner layer is extended too.
        mesh1 = fm_rcdt_2d_inla(vcat(domain, loc); interior, extend = (n = n[1], offset = offset[1]), refine = false,
                                common...)
        mesh2 = fm_rcdt_2d_inla(loc; boundary = mesh_segments(mesh1, true), interior = mesh_segments(mesh1, false),
                                extend = mesh1.manifold == "S2" ? (n = n[1], offset = offset[1]) : false,
                                refine = refine(1, 0), common...)
    else
        mesh2 = fm_rcdt_2d_inla(loc; boundary = boundary[1], interior, extend = false, refine = refine(1, 0), common...)
    end
    # The mesh in the given CRS, from the unit sphere.
    finish(m) = work == crs ? mesh_from(m) :
                mesh_from(FmMesh(transform_crs(m.loc, crs; from = work, numerics), m.tv, m.bnd, m.bnd_grp, m.int,
                                 m.int_grp, m.idx_loc, crs, m.manifold))
    layers == 1 && return finish(mesh2)
    inner = join_segments(Segments[mesh_segments(mesh2, true), mesh_segments(mesh2, false)]; boundary = false)
    mesh3 = fm_rcdt_2d_inla(vcat(loc, mesh2.loc); boundary = boundary[2], interior = inner,
                            extend = (n = n[2], offset = offset[2]), refine = refine(2, nvertices(mesh2)), common...)
    return finish(mesh3)
end

"""
    refine_mesh(mesh; refine = (max_edge = 1,), exact_predicates = false, numerics = ExactNumerics())

fmesher's `fm_refine`: the mesh's ([`TriangleMesh`](@ref) or
[`SphereMesh`](@ref)) vertices triangulated again within its
boundary and interior segments (`mesh.segments`), in its CRS, and refined as
[`rcdt_2d`](@ref)'s `refine` asks (`true`, or a NamedTuple of `min_angle`,
`max_edge`, `max_edge_extra`, `max_n_strict` and `max_n`). The mesh's
vertices stay vertices, in fmesher's order: the boundary's first, then the
interior segments' and the others. A mesh without recorded segments (such as
one imported with `TriangleMesh(loc, tv)`) is bounded by its triangles'
boundary edges, as fmesher bounds a mesh given by its triangles
(`fm_rcdt_2d_inla(loc, tv, delaunay = FALSE)`). Under [`INLACompat`](@ref)
the mesh is fmesher's bit for bit; `exact_predicates` is as for
[`mesh_2d`](@ref).
"""
function refine_mesh(mesh::Union{TriangleMesh, SphereMesh}; refine = (max_edge = 1,), exact_predicates::Bool = false,
                     numerics::Numerics = ExactNumerics())
    s = mesh.segments === nothing ? triangle_segments(mesh) : mesh.segments
    m = fm_rcdt_2d_inla(mesh.vertices; boundary = s.boundary, interior = s.interior, refine, crs = mesh.crs,
                        exact_predicates, numerics)
    return mesh_from(m)
end

# fm_segm(mesh) of a mesh given by its triangles: fmesher_rcdt without a
# Delaunay triangulation makes the boundary segments from the triangles'
# boundary edges; there are no interior segments.
function triangle_segments(mesh::Union{TriangleMesh, SphereMesh})
    V = mesh.vertices
    r = FmesherRCDT.fmesher_rcdt(V; tv = mesh.triangles .- 1, delaunay = false, compat = true)
    return (boundary = Segments(V; idx = r.segm_bnd_idx .+ 1, group = r.segm_bnd_grp, boundary = true, crs = mesh.crs),
            interior = Segments(V; idx = zeros(Int, 0, 2), group = Int[], boundary = false, crs = mesh.crs))
end

# Whether p lies inside the closed polygon P (crossing number).
function inside_polygon(p, P)
    inside = false
    for i in eachindex(P)
        a, b = P[i], P[mod1(i + 1, length(P))]
        if (a[2] > p[2]) != (b[2] > p[2])
            x = a[1] + (p[2] - a[2]) * (b[1] - a[1]) / (b[2] - a[2])
            x > p[1] && (inside = !inside)
        end
    end
    return inside
end
