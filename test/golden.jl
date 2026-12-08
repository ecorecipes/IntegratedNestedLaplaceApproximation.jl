# Loader for golden reference files written by test/reference/R/golden_io.R.
# Doubles are stored with 17 significant digits (exact round trip); non-finite
# values as the strings "NA", "NaN", "Inf", "-Inf"; matrices column-major with
# explicit dimensions; sparse matrices as 1-based triplets.

using JSON
using LinearAlgebra
using SparseArrays
using Test

# The goldens, test/reference/golden, are those of R-INLA 26.11.21 with the
# fixes of the bugs that the package fixes under both numerics (docs/src/design.md,
# "Upstream bugs"): the
# program and R package of the `fixes` branch of ecorecipes/r-inla, which
# golden_io.R runs by default (test/reference/README.md,
# test/reference/build_inla/NOTES.md). For the models that those bugs do not
# touch, they are the official 26.11.21 program's results. One is the official
# program's, on purpose: compat_control_inla_cmin_default (test/rinla_bugs.jl).
const GOLDEN_DIR = joinpath(@__DIR__, "reference", "golden")

golden_file(name::AbstractString) = joinpath(GOLDEN_DIR, name * ".json")

# Objects have Symbol keys and dot access to them (e.g. `g.inputs.data[:x]`).
load_golden(name::AbstractString) =
    JSON.parse(read(golden_file(name), String); dicttype = JSON.Object{Symbol, Any})

gnum(x::Real) = Float64(x)
function gnum(x::AbstractString)
    x == "NA" && return NaN
    x == "NaN" && return NaN
    x == "Inf" && return Inf
    x == "-Inf" && return -Inf
    throw(ArgumentError("unexpected numeric string \"$x\""))
end

gvec(v) = Float64[gnum(x) for x in v]

function gscalar(v)
    length(v) == 1 || throw(ArgumentError("expected a length-1 array, got $(length(v))"))
    return gnum(only(v))
end

gint(v) = Int(only(v))

gmatrix(m) = reshape(gvec(m.data), gint(m.nrow), gint(m.ncol))

"""
    gsparse(s; symmetric = true)

Rebuild a sparse matrix from triplets. R-INLA config matrices hold only the
upper triangle (`upper = true`); with `symmetric = true` they are symmetrised.
"""
function gsparse(s; symmetric::Bool = true)
    A = sparse(Int.(s.i), Int.(s.j), gvec(s.x), gint(s.nrow), gint(s.ncol))
    if symmetric && only(s.upper)
        A = A + A' - Diagonal(diag(A))
    end
    return A
end

"""
    gdf(df)

A golden data frame as `(rownames, columns)` where `columns` maps each R
column name to a vector.
"""
function gdf(df)
    names = String.(df.columns)
    cols = Dict(n => (first(df.data[Symbol(n)]) isa AbstractString &&
                      !(first(df.data[Symbol(n)]) in ("NA", "NaN", "Inf", "-Inf")) ?
                      String.(df.data[Symbol(n)]) : gvec(df.data[Symbol(n)])) for n in names)
    return (rownames = String.(df.rownames), columns = cols)
end

# Platforms (test/reference/README.md, "Platforms"). The goldens are made on
# macOS arm64, the reference platform, where the port follows the arithmetic
# of R-INLA's, fmesher's, R's and PROJ's builds bit for bit: it calls the
# platform's C maths library where they do (src/numerics/system_libm.jl) and
# fuses products as their compilers do on arm64. Elsewhere the last bits
# differ (glibc's libm on Linux and openlibm on Windows round otherwise than
# Apple's, PROJ is built against them, and BLAS kernels and SIMD reductions
# differ on x86-64), so exact comparisons with the goldens are exact on the
# reference platform only. Elsewhere they compare floating-point values
# within a tolerance suited to each quantity (`platform_equal`,
# `platform_tol`), and discrete outputs that the last bits can change, such
# as a mesh's triangles and its number of vertices, by their invariants
# (`platform_same_mesh`). INLA_TEST_REFERENCE_PLATFORM=false runs the
# comparisons of other platforms on this one.
const REFERENCE_PLATFORM =
    get(ENV, "INLA_TEST_REFERENCE_PLATFORM", string(Sys.isapple() && Sys.ARCH === :aarch64)) == "true"

# A tolerance that is zero (bit for bit) on the reference platform, `tol` elsewhere.
platform_tol(tol::Real) = REFERENCE_PLATFORM ? zero(tol) : tol

"""
    close_values(a, b; rtol = 1e-12, atol = 0)

Whether `a` and `b` have the same shape and the same non-finite entries
(`NaN` against `NaN`, the same infinities), and their finite entries differ
by at most `atol + rtol * m`, `m` the largest finite `|b|`: relative to the
values' scale, so that one platform's zeros may be another's rounding
residuals. Sparse matrices compare as dense ones; tables (data frames) column
by column, their columns of other than floating-point values exactly.
"""
close_values(a::Number, b::Number; kwargs...) = close_values([a], [b]; kwargs...)
function close_values(a::AbstractArray, b::AbstractArray; rtol::Real = 1e-12, atol::Real = 0.0)
    size(a) == size(b) || return false
    eltype(b) <: AbstractArray && return all(close_values(x, y; rtol, atol) for (x, y) in zip(a, b))
    eltype(b) <: AbstractFloat || return isequal(a, b)
    a isa AbstractSparseArray && b isa AbstractSparseArray &&
        return all(isfinite, nonzeros(a)) && all(isfinite, nonzeros(b)) &&
               maximum(abs, nonzeros(a - b); init = 0.0) <= atol + rtol * maximum(abs, nonzeros(b); init = 0.0)
    finite = isfinite.(b)
    all(isfinite(x) == f && (f || isequal(x, y)) for (x, y, f) in zip(a, b, finite)) || return false
    scale = maximum(abs, view(b, finite); init = 0.0)
    return all(abs(x - y) <= atol + rtol * scale for (x, y, f) in zip(a, b, finite) if f)
end
function close_values(a, b; rtol::Real = 1e-12, atol::Real = 0.0)
    names = propertynames(b)
    propertynames(a) == names || return false
    return all(names) do c
        x, y = getproperty(a, c), getproperty(b, c)
        eltype(y) <: AbstractFloat ? close_values(x, y; rtol, atol) : isequal(x, y)
    end
end

"""
    platform_equal(a, b; rtol = 1e-12, atol = 0, exact = ==)

`exact(a, b)`, bit for bit, on the reference platform; elsewhere
[`close_values`](@ref)`(a, b; rtol, atol)`.
"""
platform_equal(a, b; rtol::Real = 1e-12, atol::Real = 0.0, exact = ==) =
    REFERENCE_PLATFORM ? exact(a, b) : close_values(a, b; rtol, atol)

"""
    platform_same_mesh(mesh, loc, tv; segments = Set(), margin = 0.1)
    platform_same_mesh(mesh, reference)

A mesh against a golden one's vertices `loc`, triangles `tv` and constrained
vertex pairs `segments` (an fmesher mesh's `loc`, `graph\$tv` and segments),
or against a `reference` mesh: equal on the reference platform. Elsewhere
the mesh must have the invariants that the last bits cannot change
([`mesh_invariants`](@ref), `like_invariants`): a valid triangulation with
the golden's Euler characteristic, area and boundary length, as many
vertices within `margin` (relative, or 3), its smallest angle and longest
edge within 1° and 5% of the golden's, and no more edges that are not
locally Delaunay than twice the golden's (none, for a constrained Delaunay
triangulation). Its vertices are not compared: even with the golden's
triangles, a refinement splits an encroached segment at a point that the
last bits of a length can move along it (fmesher's split at a power-of-two
fraction).
"""
function platform_same_mesh(mesh, loc::AbstractMatrix, tv::AbstractMatrix{<:Integer};
                            segments = Set{Tuple{Int, Int}}(), margin::Real = 0.1)
    V, T = mesh.vertices, mesh.triangles
    REFERENCE_PLATFORM && return V == loc && T == tv
    ours = mesh_invariants(V, T; segments = mesh_segment_pairs(mesh))
    theirs = mesh_invariants(loc, tv; segments)
    same = like_invariants(ours, theirs; margin)
    same || @warn "The mesh differs from the golden's" ours theirs
    return same
end
platform_same_mesh(mesh, reference) =
    platform_same_mesh(mesh, reference.vertices, reference.triangles; segments = mesh_segment_pairs(reference))

# The vertex pairs of a mesh's boundary and interior segments (constrained
# edges, which need not be Delaunay).
function mesh_segment_pairs(mesh)
    pairs = Set{Tuple{Int, Int}}()
    mesh.segments === nothing && return pairs
    V = mesh.vertices
    for s in (mesh.segments.boundary, mesh.segments.interior)
        c = min(size(s.loc, 2), size(V, 2))
        index = Dict(Tuple(V[i, 1:c]) => i for i in axes(V, 1))
        for k in axes(s.idx, 1)
            i, j = (get(index, Tuple(s.loc[s.idx[k, m], 1:c]), 0) for m in 1:2)
            i > 0 && j > 0 && push!(pairs, minmax(i, j))
        end
    end
    return pairs
end
# The vertex pairs of segments given by indices into the vertices (rows of `idx`).
index_pairs(idx::AbstractMatrix{<:Integer}) = Set(minmax(i, j) for (i, j) in eachrow(idx))

"""
    mesh_invariants(V, T; segments = Set(), all_used = true)

The invariants of a triangulation with vertices `V` (`n × 2` on the plane,
`n × 3` on a sphere centred at the origin) and triangles `T`: `valid` (each
triangle counter-clockwise, seen from outside on the sphere; each directed
edge in one triangle at most; with `all_used`, each vertex in a triangle),
the Euler characteristic `euler`, the `area` and boundary `length`
(geodesic on the sphere), the number `n` of vertices in triangles, the
smallest angle `angle` (degrees), the longest edge `edge`, and the number of
interior edges, but the `segments`' vertex pairs, that are not locally
Delaunay to rounding (`nondelaunay`).
"""
function mesh_invariants(V::AbstractMatrix, T::AbstractMatrix{<:Integer}; segments = Set{Tuple{Int, Int}}(),
                         all_used::Bool = true)
    sphere = size(V, 2) == 3 && any(!iszero, view(V, :, 3))
    V = sphere ? V : V[:, 1:2]
    n, used = size(V, 1), length(unique(T))
    radius = sphere ? norm(V[1, :]) : 1.0
    point(i) = V[i, :]
    valid = all(1 <= i <= n for i in T) && (!all_used || used == n)
    edges = Dict{Tuple{Int, Int}, Int}()                 # directed edge => its triangle
    area, angle, longest = 0.0, 180.0, 0.0
    for t in axes(T, 1)
        valid || break
        a, b, c = point(T[t, 1]), point(T[t, 2]), point(T[t, 3])
        valid &= triangle_orientation(a, b, c, sphere) > 0
        area += triangle_area(a, b, c, sphere, radius)
        for k in 1:3
            i, j = T[t, k], T[t, mod1(k + 1, 3)]
            valid &= !haskey(edges, (i, j))
            edges[(i, j)] = t
            p, q, r = point(i), point(j), point(T[t, mod1(k + 2, 3)])
            longest = max(longest, edge_length(p, q, sphere, radius))
            u, v = q - p, r - p
            angle = min(angle, acosd(clamp(dot(u, v) / (norm(u) * norm(v)), -1, 1)))
        end
    end
    boundary, nondelaunay = 0.0, 0
    for ((i, j), t) in edges
        if !haskey(edges, (j, i))
            boundary += edge_length(point(i), point(j), sphere, radius)
        elseif valid && i < j && !(minmax(i, j) in segments)
            k = sum(T[t, :]) - i - j
            l = sum(T[edges[(j, i)], :]) - i - j
            nondelaunay += !locally_delaunay(point(i), point(j), point(k), point(l), sphere)
        end
    end
    nedges = count(((i, j),) -> i < j || !haskey(edges, (j, i)), keys(edges))
    return (valid = valid, euler = used - nedges + size(T, 1), area = area, length = boundary, n = used, angle = angle,
            edge = longest, nondelaunay = nondelaunay)
end

# Whether two meshes' invariants agree: the first valid, the same Euler
# characteristic, area and boundary length (relative 1e-9), the numbers of
# vertices within `margin` (relative, or 3), the smallest angle and longest
# edge within 1° and 5%, and no more edges that are not locally Delaunay
# than twice the second's.
like_invariants(ours, theirs; margin::Real = 0.1) =
    ours.valid && ours.euler == theirs.euler && isapprox(ours.area, theirs.area; rtol = 1e-9) &&
    isapprox(ours.length, theirs.length; rtol = 1e-9, atol = 1e-12) &&
    abs(ours.n - theirs.n) <= max(3, margin * theirs.n) && ours.angle >= theirs.angle - 1 &&
    ours.edge <= 1.05 * theirs.edge && ours.nondelaunay <= 2 * theirs.nondelaunay

"""
    close_segments(a, b, g, a0, b0, g0; rtol = 1e-12, margin = 0.1)

Segments with end points the rows of `a` and `b` and groups `g` against a
golden's (`a0`, `b0`, `g0`), on a platform other than the reference: the same
number of segments, their end points within `rtol` ([`close_values`](@ref))
and the same groups; or, where the last bits have split the segments
otherwise, as many within `margin` (relative, or 3), and each group's total
length (geodesic on a sphere) within 1e-9, relative.
"""
function close_segments(a, b, g, a0, b0, g0; rtol::Real = 1e-12, margin::Real = 0.1)
    size(a) == size(a0) && g == g0 && close_values(a, a0; rtol) && close_values(b, b0; rtol) && return true
    sphere = size(a0, 2) == 3 && any(!iszero, view(a0, :, 3))
    function lengths(a, b, g)
        total = Dict{Int, Float64}()
        for k in axes(a, 1)
            group = g === nothing ? 0 : g[k]
            total[group] = get(total, group, 0.0) + edge_length(a[k, :], b[k, :], sphere, norm(a[k, :]))
        end
        return total
    end
    ours, theirs = lengths(a, b, g), lengths(a0, b0, g0)
    same = abs(size(a, 1) - size(a0, 1)) <= max(3, margin * size(a0, 1)) && keys(ours) == keys(theirs) &&
           all(isapprox(ours[k], theirs[k]; rtol = 1e-9) for k in keys(theirs))
    same || @warn "The segments differ from the golden's" size(a, 1) size(a0, 1) ours theirs
    return same
end

triangle_orientation(a, b, c, sphere::Bool) =
    sphere ? dot(a, cross(b - a, c - a)) : (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
# A spherical triangle's area by its excess, tan(E/2) = |a⋅(b×c)| / (1 + a⋅b + b⋅c + c⋅a) on the unit sphere.
function triangle_area(a, b, c, sphere::Bool, radius)
    sphere || return triangle_orientation(a, b, c, false) / 2
    a, b, c = a / norm(a), b / norm(b), c / norm(c)
    return 2 * atan(abs(dot(a, cross(b, c))), 1 + dot(a, b) + dot(b, c) + dot(c, a)) * radius^2
end
edge_length(p, q, sphere::Bool, radius) =
    sphere ? 2 * radius * atan(norm(q / norm(q) - p / norm(p)), norm(q / norm(q) + p / norm(p))) : norm(q - p)
# Whether the edge (i, j) of the triangles (i, j, k) and (j, i, l) is locally
# Delaunay: l not inside the circumcircle of (i, j, k), to rounding (relative
# to the magnitude of the in-circle determinant's terms). On the sphere, l
# not above the plane of (i, j, k).
function locally_delaunay(i, j, k, l, sphere::Bool)
    if sphere
        normal = cross(j - i, k - i)
        return dot(normal, l - i) <= 1e-9 * norm(normal) * norm(l - i)
    end
    a, b, c = i - l, j - l, k - l
    terms = (sum(abs2, a) * (b[1] * c[2] - c[1] * b[2]), sum(abs2, b) * (c[1] * a[2] - a[1] * c[2]),
             sum(abs2, c) * (a[1] * b[2] - b[1] * a[2]))
    return sum(terms) <= 1e-9 * sum(abs, terms)
end

# Comparisons with R-INLA without INLACompatGPL (the standalone run,
# INLA_TEST_GPL=false, opted in to the MIT fallbacks): INLACompat then takes
# the package's MIT functions where R-INLA calls GSL, its Rmath and R, which
# agree with them to rounding, and its own θ optimiser, whose path to the
# mode differs from R-INLA's; its fits carry that into their summaries. Each
# comparison below is R-INLA's bit for bit with the companion loaded, and
# within a tolerance measured in the standalone run (about ten times the
# largest gap seen) without it. `parity(tol, standalone)` is a comparison's
# tolerance `tol` with the companion loaded, and the larger `standalone`
# without it. Checks of R-INLA's own path (its optimiser's evaluations,
# METIS's tie order) run with the companion only (`TEST_GPL && @test`), and
# the few without a meaningful tolerance are skipped without it (`skip =
# !TEST_GPL`, with the reason).
standalone_run() = !IntegratedNestedLaplaceApproximation.GPL_LOADED[]
parity(tol::Real, standalone::Real) = standalone_run() ? max(tol, standalone) : tol
parity(tol::NamedTuple, standalone::NamedTuple) = map(parity, tol, standalone)

# To measure the tolerances: INLA_PARITY_LOG=<file> appends, for each
# standalone comparison below, its test sets, its caller, what it compares,
# its largest gap and its tolerance; INLA_PARITY_MEASURE=true also lifts the
# tolerances, so that one run measures every comparison.
const PARITY_LOG = get(ENV, "INLA_PARITY_LOG", "")
const PARITY_MEASURE = get(ENV, "INLA_PARITY_MEASURE", "false") == "true"
function log_parity(what, gap, tol)
    isempty(PARITY_LOG) && return
    sets = String[]
    for ts in get(task_local_storage(), :__BASETESTNEXT__, Test.AbstractTestSet[])
        hasproperty(ts, :description) && push!(sets, ts.description)
    end
    here, frames = @__FILE__, stacktrace()
    i = findfirst(f -> string(f.file) != here && startswith(string(f.file), @__DIR__), frames)
    caller = i === nothing ? "?" : "$(relpath(string(frames[i].file), @__DIR__)):$(frames[i].line)"
    open(PARITY_LOG, "a") do io
        println(io, join(sets, " / "), "\t", caller, "\t", what, "\t", gap, "\t", tol)
    end
end
# Whether a standalone comparison's gap is within its tolerance (logged); a
# gap beyond it is reported, with what it compares and its tolerance. So a
# check that values are not R-INLA's uses `differs`, not a negated parity
# check, whose passing would be reported as a failure.
function within(what, gap, tol)
    log_parity(what, gap, tol)
    (PARITY_MEASURE || gap <= tol) && return true
    @error "Parity gap beyond its tolerance" what gap tol
    return false
end

# The largest differences between a summary table and a golden data frame,
# over the golden's columns but `ID` (which must be equal): in R-INLA's
# posterior sds, the means, sds and quantiles' (`gap`, and the `column` it is
# in) and the modes' (`mode`; the mode of a marginal whose top is flat moves
# far with small changes of the density), and kld's absolute (`kld`). A row
# without a posterior sd compares relative to its value; NaN against a number
# is an infinite gap.
function table_gaps(ours, golden; columns = String.(golden.columns))
    sd = gvec(golden.data[:sd])
    gap, column, mode, kld = 0.0, "", 0.0, 0.0
    differ(a, b, s) = isequal(a, b) ? 0.0 : (d = abs(a - b) / (s > 0 ? s : max(abs(b), 1.0)); isnan(d) ? Inf : d)
    for c in columns
        x, y = Float64.(ours[!, c]), gvec(golden.data[Symbol(c)])
        length(x) == length(y) || return (gap = Inf, column = "rows", mode = Inf, kld = Inf)
        if c == "ID"
            x == y || return (gap = Inf, column = "ID", mode = Inf, kld = Inf)
        elseif c == "kld"
            kld = max(kld, maximum((isequal(a, b) ? 0.0 : (d = abs(a - b); isnan(d) ? Inf : d) for (a, b) in zip(x, y));
                                   init = 0.0))
        elseif c == "mode"
            mode = max(mode, maximum((differ(a, b, s) for (a, b, s) in zip(x, y, sd)); init = 0.0))
        else
            g = maximum((differ(a, b, s) for (a, b, s) in zip(x, y, sd)); init = 0.0)
            g > gap && ((gap, column) = (g, c))
        end
    end
    return (; gap, column, mode, kld)
end

# Whether a summary table equals a golden data frame in every golden column
# (but R-INLA's numbering of the linear combinations, `ID`, which ours lack).
# With `standalone`, a parity check: in the standalone run, the table within
# `standalone` posterior sds, its modes within `mode` and kld within `kld`
# (absolute) instead.
function same_table(ours, golden; standalone = nothing, mode = STANDALONE_FIT.mode, kld = STANDALONE_FIT.kld,
                    what = "table")
    columns = String.(golden.columns)
    if standalone === nothing || !standalone_run()
        return all(values_agree(Float64.(ours[!, c]), gvec(golden.data[Symbol(c)])) for c in columns)
    end
    t = table_gaps(ours, golden; columns)
    return within("$what [$(t.column)]", t.gap, standalone) &
           ("mode" in columns ? within("$what mode", t.mode, mode) : true) &
           ("kld" in columns ? within("$what kld", t.kld, kld) : true)
end
same_lincomb_table(ours, golden; standalone = nothing, mode = STANDALONE_FIT.mode, kld = STANDALONE_FIT.kld) =
    same_table(ours, (; golden.data, columns = filter(!=("ID"), String.(golden.columns))); standalone, mode, kld,
               what = "lincomb table")

"""
    parity_close(ours, r; tol, scale = 1.0, what = "values")
    parity_match(ours, r; rtol, atol = 0.0, what = "values")

Parity checks of numbers or arrays: `ours == r` with INLACompatGPL loaded;
in the standalone run each value within `tol·scale` of R's (`scale` a number
or an array like `r`, e.g. R's posterior sds), or within `atol + rtol·|r|`.
Values equal under `isequal` (NaN, missing) always agree.
"""
function parity_close(ours, r; tol, scale = 1.0, what = "values")
    standalone_run() || return values_agree(ours, r)
    size(ours) == size(r) || return false
    s = scale isa Number ? Iterators.repeated(scale) : scale
    gap = maximum((isequal(a, b) ? 0.0 : abs(a - b) / si for (a, b, si) in zip(ours, r, s)); init = 0.0)
    return within(what, gap, tol)
end
# `ours == r`, but values equal under `isequal` (NaN where R-INLA has NaN or
# NA, missing) agree.
values_agree(a::Union{Number, Missing}, b::Union{Number, Missing}) = isequal(a, b) || (a == b) === true
values_agree(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(values_agree(x, y) for (x, y) in zip(a, b))
values_agree(a, b) = a == b
# (The gap logged is relative: |ours - r|/(atol/rtol + |r|).)
parity_match(ours, r; rtol, atol = 0.0, what = "values") =
    iszero(rtol) ? parity_close(ours, r; tol = atol, what) :
    parity_close(ours, r; tol = rtol, scale = atol / rtol .+ abs.(r), what)

"""
    close_within(ours, r; atol = 0.0, rtol = 0.0, what = "values")

`ours ≈ r` elementwise within `atol + rtol·|r|`, in both runs (the caller's
tolerances, e.g. `parity(...)`); in the standalone run the largest gap is
logged (`within`), relative if `rtol` is given.
"""
function close_within(ours, r; atol = 0.0, rtol = 0.0, what = "values")
    agree = size(ours) == size(r) && all(isapprox.(ours, r; atol, rtol))
    standalone_run() || return agree
    iszero(rtol) || return parity_match(ours, r; rtol, atol, what) && (agree || PARITY_MEASURE)
    return within(what, maximum(abs.(ours .- r); init = 0.0), atol) && (agree || PARITY_MEASURE)
end

"""
    differs(ours, r; atol = 0.0, rtol = 0.0)

Whether `ours` and `r` differ in shape, or somewhere beyond
`isapprox(a, b; atol, rtol)` (values equal under `isequal`, such as NaN,
agree): the check that values are not R-INLA's, alike in both runs. Unlike a
negated parity check, it neither logs a gap nor reports one beyond the
tolerance, and INLA_PARITY_MEASURE does not lift it.
"""
differs(ours, r; atol = 0.0, rtol = 0.0) =
    size(ours) != size(r) || !all(isequal(a, b) || isapprox(a, b; atol, rtol) for (a, b) in zip(ours, r))

# The tolerances of `test_bit_for_bit` in the standalone run: the summaries
# (`summary`), the hyperparameters' (`hyper`) and the modes of the marginals
# (`mode`) in R-INLA's posterior sds, θ̂ in its internal posterior sds
# (`theta`), kld and the marginal likelihoods (`mlik`) absolute. Measured
# over the suite's fits (2026-11-30; median, 90th percentile and largest gap
# but for STANDALONE_FLAT's): summaries 6e-4, 0.017, 0.067; hyperparameters
# 3e-3, 0.033, 0.097; modes 8e-4, 0.024, 0.15; θ̂ 1.2e-3, 0.012, 0.049; kld
# 5e-8, 3e-4, 5e-3; marginal likelihoods 4e-4, 6e-3, 0.044. The tolerances
# are about ten times the 90th percentiles and at least three times the
# largest gaps.
const STANDALONE_FIT = (summary = 0.2, hyper = 0.3, mode = 0.5, theta = 0.15, kld = 0.02, mlik = 0.15)

"""
    test_bit_for_bit(r, output; correction = 0.0, standalone = (;), name = "")

Tests that the summaries of the INLACompat fit `r`, its θ̂ (R-INLA's
`mode\$theta`, the best θ evaluated) and its marginal likelihoods are those of a
deterministic R-INLA golden's `output` bit for bit, the marginal likelihoods
up to the `correction` of R-INLA's missing constants
(`compat_constant_correction`). In the standalone run, within the tolerances
`STANDALONE_FIT`, or those of the fit `name` in STANDALONE_FLAT and then of
`standalone` where they give them; the checks of a fit in STANDALONE_SKIP
are skipped.
"""
function test_bit_for_bit(r, o; correction = 0.0, standalone = (;), name = "")
    standalone_run() && return test_standalone_fit(r, o, merge(STANDALONE_FIT, standalone_tolerances(name), standalone);
                                                   correction, skip = standalone_skip(name))
    haskey(o, :summary_fixed) && @test same_table(r.summary_fixed, o.summary_fixed)
    for (term, df) in r.summary_random
        @test same_table(df, o.summary_random[Symbol(term)])
    end
    for part in (:summary_hyperpar, :internal_summary_hyperpar, :summary_linear_predictor, :summary_fitted_values)
        haskey(o, part) && @test same_table(getproperty(r, part), o[part])
    end
    @test r.theta.best_θ == gvec(o.mode.theta)
    @test collect(values(r.mlik)) == gvec(o.mlik) .+ correction
end

function test_standalone_fit(r, o, t; correction = 0.0, skip::Bool = false)
    check(what, ours, golden, tol) = @test same_table(ours, golden; standalone = tol, t.mode, t.kld, what) skip = skip
    haskey(o, :summary_fixed) && check("summary_fixed", r.summary_fixed, o.summary_fixed, t.summary)
    for (term, df) in r.summary_random
        check("summary_random $term", df, o.summary_random[Symbol(term)], t.summary)
    end
    for p in (:summary_hyperpar, :internal_summary_hyperpar, :summary_linear_predictor, :summary_fitted_values)
        tol = p in (:summary_hyperpar, :internal_summary_hyperpar) ? t.hyper : t.summary
        haskey(o, p) && check(string(p), getproperty(r, p), o[p], tol)
    end
    θ, θr = r.theta.best_θ, gvec(o.mode.theta)
    sd = haskey(o, :internal_summary_hyperpar) ? gvec(o.internal_summary_hyperpar.data[:sd]) : ones(length(θr))
    @test length(θ) == length(θr) && within("theta", maximum(abs.(θ .- θr) ./ sd; init = 0.0), t.theta) skip = skip
    @test within("mlik", maximum(abs.(collect(values(r.mlik)) .- (gvec(o.mlik) .+ correction)); init = 0.0),
                 t.mlik) skip = skip
end

# The θ stage without INLACompatGPL (the standalone run): the package's
# memoryless BFGS takes its own path to the mode, and LAPACK's eigenvectors
# lay out the θ design in another order and orientation than GSL's, so
# R-INLA's evaluations, its optimiser's basis, GSL's eigenvectors and the
# design's configurations are checked with the companion only, and the
# mode, its Hessian, log π̃ at R-INLA's configurations and the results
# against R-INLA's within these tolerances: θ in R-INLA's internal posterior
# sds; the covariance relative to its largest entry; the skewness scales
# relative; log π̃ absolute; a configuration's latent mode and corrected mean
# in R-INLA's latent sds and its sds relative; the summaries and the
# hyperparameters' in posterior sds (`summary`, `hyper`; the marginals' modes
# within STANDALONE_FIT.mode); the marginal likelihoods and the deviances
# (DIC, WAIC) absolute; CPO, PIT, PO and GCPO values relative, with that
# floor; the tabulated marginals relative to their range and peak; log π̃ at
# R-INLA's configurations (`configurations`) absolute. Measured as
# STANDALONE_FIT's (90th percentile and largest gap): θ̂ 7e-3, 0.049; the
# covariance 5e-3, 0.067; the skewness scales 5e-3, 0.036; log π̃ at
# R-INLA's configurations 2.4e-5, 1.9e-4, its largest value 2.8e-5, 1.6e-3,
# at the matched configurations of one fit 0.036; a configuration's latent
# moments 0.01; the deviances 0.057, 0.30; the criteria 1.1e-3, 0.05; the
# tabulated marginals 2.8e-3.
const STANDALONE_STAGE = (theta = 0.15, covariance = 0.2, skewness = 0.1, log_posterior = 0.1, configurations = 2e-3,
                          latent = 0.1, summary = 0.2, hyper = 0.3, mlik = 0.15, deviance = 1.0, criteria = 0.15,
                          marginal = 0.03)

# R-INLA's θ mode `θ`, its covariance `Σ`, and its skewness scales `σ` along
# its eigenvectors `V` (each if given); `skip` skips the checks (see
# STANDALONE_SKIP).
function test_theta_mode(mode; θ = nothing, Σ, σ = nothing, V = nothing, t = STANDALONE_STAGE, skip::Bool = false)
    θ === nothing ||
        @test parity_close(mode.θ, θ; tol = t.theta, scale = sqrt.(diag(Σ)), what = "θ mode") skip = skip
    @test parity_close(mode.covariance, Σ; tol = t.covariance, scale = maximum(abs, Σ),
                       what = "θ covariance") skip = skip
    σ === nothing && return
    plus, minus = standalone_run() ? skewness_along(mode, V) : (mode.σplus, mode.σminus)
    @test parity_close(plus, σ[1]; tol = t.skewness, scale = σ[1], what = "skewness +") skip = skip
    @test parity_close(minus, σ[2]; tol = t.skewness, scale = σ[2], what = "skewness -") skip = skip
end

# The skewness scales of `mode` along R-INLA's eigenvectors (the columns of
# `V`): each matched to the direction of ours with the largest |cosine|, the
# two scales swapped where the two point opposite ways (NaN if two of R-INLA's
# match the same one of ours).
function skewness_along(mode, V)
    C = mode.directions' * V
    k = [argmax(abs.(view(C, :, j))) for j in axes(V, 2)]
    allunique(k) || return (fill(NaN, size(V, 2)), fill(NaN, size(V, 2)))
    flip = [C[k[j], j] < 0 for j in axes(V, 2)]
    return ([f ? mode.σminus[i] : mode.σplus[i] for (i, f) in zip(k, flip)],
            [f ? mode.σplus[i] : mode.σminus[i] for (i, f) in zip(k, flip)])
end

# The fits that the standalone run does not compare with R-INLA's, and why:
# their parity checks are skipped there (and counted as broken), but measured
# with INLA_PARITY_MEASURE (the gaps measured in the comments).
const STANDALONE_SKIP = Dict(
    # θ̂ 24 internal sds away
    "latent_rw_scaled" =>
        "θ's posterior has two modes; R-INLA's GSL iteration reaches one, the package's BFGS the other",
    # θ̂ 74 and 12 internal sds away; log π̃ at R-INLA's configurations 11 apart
    "group_rw1_noconstr_iid_intercept" =>
        "an rw1 without its constraint beside an intercept: the level is not identified",
    "group_rw1_noconstr_ar1_intercept" =>
        "an rw1 without its constraint beside an intercept: the level is not identified",
    # θ̂ 0.04 to 1.9 internal sds away; fitted values whose sds are rounding
    "latent_sigm" => "a parametric effect of precision e¹⁴: R-INLA's θ̂ follows its rounding (noisy differences)",
    "latent_revsigm" => "a parametric effect of precision e¹⁴: R-INLA's θ̂ follows its rounding (noisy differences)",
    "latent_log1exp" => "a parametric effect of precision e¹⁴: R-INLA's θ̂ follows its rounding (noisy differences)",
    "latent_logdist" => "a parametric effect of precision e¹⁴: R-INLA's θ̂ follows its rounding (noisy differences)",
    # θ̂ within 0.01 sds; some nodes 0.44 sds and kld 32 apart
    "latent_clinear" => "nodes of precision e¹⁴: R-INLA tabulates some of their marginals as points (sd 0, kld 0)",
    # θ̂ within 0.01 sds; some nodes 0.30 sds apart
    "latent_mec_default" => "nodes of precision e¹⁴: their Gaussian and simplified Laplace marginals differ (kld ≈ 40)",
    # θ̂ within 0.06 sds; the Hessian's variance of the log precision 3.3 against R-INLA's 1.6; the precision's
    # sd 15 times R-INLA's, mlik 0.34 apart
    "barrier_fit" => "the observations' log precision has a flat, skewed posterior: the package's BFGS stops 0.05 sd " *
                     "from R-INLA's θ̂, where the Hessian is half R-INLA's in that direction, which widens the design",
    # θ̂ 0.17 internal sds away; the hyperparameters' 0.975 quantiles 10⁴ to 2·10⁵ sds apart; CPO 0.24, PIT 0.62
    "control_inla_hessian" => "a diagonal Hessian in the optimiser's directions with the gridsum interpolator: " *
                              "the package's BFGS takes other directions than R-INLA's, so the diagonal and the " *
                              "marginals of the hyperparameters differ",
    # θ̂ 0.6 apart and the internal summaries 0.6 (relative norms); mlik 1.9e-3 (relative)
    "prior_gaps_pc_ar" => "pc.ar's joint prior is unbounded at its base model (log density -(p - 1) log r as the " *
                          "partial autocorrelations go to 0), next to which the posterior's mode lies: where the " *
                          "optimisers stop depends on their last bits",
)
standalone_skip(name) = standalone_run() && !PARITY_MEASURE && haskey(STANDALONE_SKIP, name)

# The fits whose posterior of θ is flat enough that the package's BFGS stops
# measurably away from R-INLA's θ̂: their own tolerances (of STANDALONE_FIT's
# and STANDALONE_STAGE's names), about three times the largest gaps measured
# (in the comments).
const STANDALONE_FLAT = Dict(
    "latent_copy" => (hyper = 1.0, covariance = 0.5, mlik = 0.2),                    # 0.32, 0.15, 0.053
    "latent_fgn2" => (hyper = 1.0, covariance = 1.0, mlik = 0.5),                    # 0.29, 0.22, 0.15
    "drivers_ar1" => (theta = 0.5, hyper = 0.5, covariance = 0.5, skewness = 0.2),   # 0.13, 0.16, 0.10, 0.067
    "group_iid_ar1" => (hyper = 0.5, deviance = 5.0),                                # 0.12; DIC 1.2, WAIC 0.64
    "latent_iid3d" => (summary = 0.5,),                                              # 0.12
    "latent_scopy" => (mode = 1.0,),                                                 # 0.21
    # a design along GSL's eigenvectors
    "user_std" => (kld = 0.05,),                                                     # 0.014
    # a precision's 0.975 quantile; a precision's sd and a random effect's mode
    "barrier_fit_fraction_0.1" => (hyper = 2.0,),                                    # 0.64
    "knmodels" => (summary = 0.7, hyper = 2.1, mode = 2.0),                          # 0.22, 0.70, 0.66
    # a grouped rw2diid's posterior, flat towards the group correlation's
    # boundary (ρ → 1), with and without R-INLA's stupid search; at
    # configurations that far apart, the CPO failure flags of R-INLA's check
    # of the leave-one-out densities (fix/138) differ at one (failure 0.20)
    "group_rw2diid" => (theta = 1.0, log_posterior = 0.4, deviance = 10.0, criteria = 0.6),  # 0.35, 0.13; DIC 3.3, WAIC 1.0
    "control_inla_nostupid" => (theta = 1.0, deviance = 10.0, criteria = 0.6),               # 0.35; DIC 3.3, WAIC 1.0
    # a Student-t model with outliers, its curvatures clamped at 0
    "control_inla_bstrategy" => (deviance = 3.0,),                                   # DIC 1.08, WAIC 1.01
    # INLAjoint's joint models: the baselines' precisions, flat (their sds on
    # the user's scale), and with them a baseline's quantiles and the
    # selection's means. Off the reference platform BFGS stops elsewhere on
    # them (θ̂ 0.035 to 0.142 sds away in `multi`, 0.073 to 0.118 in `cv_cs`,
    # on GitHub's runners, 2026-12-07): three times the largest.
    "joint_multi" => (hyper = 20.0, summary = 1.5, mlik = 0.6, theta = 0.15 + platform_tol(0.3)),  # 6.7, 0.49, 0.19
    "joint_cv_cs" => (hyper = 1.2, theta = 0.15 + platform_tol(0.2)),                             # 0.39
)
standalone_tolerances(name) = get(STANDALONE_FLAT, name, (;))

# CPO, PIT and GCPO values (relative, with an absolute floor, without the companion).
criteria_match(ours, theirs; what = "PIT", t = STANDALONE_STAGE) =
    parity_match(Float64[ismissing(v) ? NaN : v for v in vcat(ours)], theirs; rtol = t.criteria, atol = t.criteria,
                 what)

# METIS breaks ties in the order of glibc's qsort, which INLACompatGPL brings:
# with it the orderings are R-INLA's; without it, an ordering is checked by
# the fill of the Cholesky factor of the graph's pattern, against R-INLA's
# ordering's (relative, STANDALONE_METIS_FILL; 2.2% more fill at most, measured).
const STANDALONE_METIS_FILL = 0.2
function cholesky_fill(G::SparseMatrixCSC, p::AbstractVector{<:Integer})
    A = SparseMatrixCSC{Float64, Int}(G .!= 0) + size(G, 1) * I
    return nnz(sparse(cholesky(Symmetric(A, :L); perm = p).L))
end
function test_ordering(G, p, remap)
    if standalone_run()
        @test isperm(p) && within("METIS fill", cholesky_fill(G, p) / cholesky_fill(G, invperm(remap)) - 1,
                                  STANDALONE_METIS_FILL)
    else
        @test isperm(p) && invperm(p) == remap
    end
end

# The arithmetic of the goldens' R functions (rgeneric models): R's exp and
# log, the C library's, and dnorm(x, 0, 1, log = TRUE) as R's dnorm4 is
# compiled, -(½|x|·|x| + log √(2π)) fused; Julia's exp and log for dual
# numbers.
r_exp(x::Float64) = IntegratedNestedLaplaceApproximation.libm_exp(x)
r_exp(x) = exp(x)
r_log(x::Float64) = IntegratedNestedLaplaceApproximation.libm_log(x)
r_log(x) = log(x)
r_log1p(x::Float64) = IntegratedNestedLaplaceApproximation.libm_log1p(x)
r_log1p(x) = log1p(x)
r_dnorm_log(x) = -fma(0.5 * abs(x), abs(x), -IntegratedNestedLaplaceApproximation.LOG_NORMC_GAUSSIAN)

# The LU factorisation of a 2 × 2 matrix by R's LAPACK (dgetrf): the pivot
# of larger magnitude, l = a₂₁ (1/a₁₁) and u₂₂ = a₂₂ - u₁₂ l fused.
function r_lu2x2(A)
    swap = abs(A[2, 1]) > abs(A[1, 1])
    p11, p12, q21, q22 = swap ? (A[2, 1], A[2, 2], A[1, 1], A[1, 2]) : (A[1, 1], A[1, 2], A[2, 1], A[2, 2])
    l21 = q21 * (1.0 / p11)
    return (swap = swap, u11 = p11, u12 = p12, l21 = l21, u22 = fma(-p12, l21, q22))
end

# R's solve(A) of a 2 × 2 matrix (dgesv: the LU factors, then the triangular
# solves of the identity, fused, skipping zeros as reference BLAS's dtrsm).
function r_solve2x2(A)
    lu = r_lu2x2(A)
    T = typeof(lu.u22)
    X = zeros(T, 2, 2)
    for j in 1:2
        b1, b2 = xor(lu.swap, j == 2) ? (zero(T), one(T)) : (one(T), zero(T))
        y2 = iszero(b1) ? b2 : fma(-b1, lu.l21, b2)
        x2 = iszero(y2) ? y2 : y2 / lu.u22
        x1 = iszero(x2) ? b1 : fma(-x2, lu.u12, b1)
        X[1, j], X[2, j] = iszero(x1) ? x1 : x1 / lu.u11, x2
    end
    return X
end

# R's determinant(A)$modulus of a 2 × 2 matrix: log|u₁₁| + log|u₂₂|.
r_logdet2x2(A) = (lu = r_lu2x2(A); (0.0 + r_log(abs(lu.u11))) + r_log(abs(lu.u22)))
