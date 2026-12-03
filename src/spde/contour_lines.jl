# Contour lines of a function on a grid, for fmesher's non-convex hulls
# (fm_segm_contour_helper calls R's grDevices::contourLines). R's algorithm is
# GPL-licensed: under INLACompat the hook below calls its port in
# INLACompatGPL; the package's own method is marching squares.
# Docs: docs/src/guide/inlabru_coverage.md.

const ContourLine = @NamedTuple{level::Float64, x::Vector{Float64}, y::Vector{Float64}}

"""
    contour_lines(x, y, z, levels, numerics = ExactNumerics())

The contour lines of the grid function with values `z[i, j]` at
`(x[i], y[j])` (increasing axes) at each of `levels`, as R's
`contourLines` gives them: a vector of curves `(; level, x, y)`, each a
polyline through the points where the line crosses the grid's edges, found
by linear interpolation along the edges. A closed curve ends at its first
point.

Under [`INLACompat`](@ref) these are R's contour lines (their order,
directions and starting points too), from INLACompatGPL. Otherwise, and
without it, they come from the package's marching squares: the same points
to rounding, in other lines' order and from other starting points, except
that values equal to the level are not moved (R raises them by a thousandth
of the range of `z`), saddle cells follow the bilinear interpolant (R joins
the two leftmost and the two rightmost points) and cells with a missing
(`NaN`) value are skipped (R draws the part with finite values).
"""
contour_lines(x, y, z, levels, ::Numerics = ExactNumerics()) = contour_lines(MITBackend(), x, y, z, levels)
contour_lines(x, y, z, levels, numerics::INLACompat) = contour_lines(gpl_backend(numerics), x, y, z, levels)

function contour_lines(::MITBackend, x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, z::AbstractMatrix{<:Real},
                       levels)
    size(z) == (length(x), length(y)) || throw(DimensionMismatch("z must have length(x) rows and length(y) columns"))
    all(>(0), diff(x)) && all(>(0), diff(y)) || throw(ArgumentError("increasing x and y values expected"))
    curves = ContourLine[]
    for level in levels
        append!(curves, marching_squares(Float64.(x), Float64.(y), Float64.(z), Float64(level)))
    end
    return curves
end

# The contour lines at one level. Every grid edge whose ends lie on either
# side of the level (a value equal to it counts as above) holds one point of
# the lines; each cell joins the points on its edges in pairs (in a saddle
# cell as the level set of the bilinear interpolant does: the corners on the
# side of its saddle value stay connected), and the pairs are chained through
# shared edges into polylines: open ones from the grid's boundary, then closed
# loops.
function marching_squares(x::Vector{Float64}, y::Vector{Float64}, z::Matrix{Float64}, level::Float64)
    nx, ny = length(x), length(y)
    nh = (nx - 1) * ny                                   # horizontal edges first, then vertical ones
    hedge(i, j) = i + (j - 1) * (nx - 1)
    vedge(i, j) = nh + i + (j - 1) * nx
    above(i, j) = z[i, j] >= level
    function crossing(za, zb, pa, pb)
        t = (level - za) / (zb - za)
        return pa + t * (pb - pa)
    end
    points = Dict{Int, NTuple{2, Float64}}()
    function edge_point(e)
        get!(points, e) do
            if e <= nh
                i, j = mod1(e, nx - 1), cld(e, nx - 1)
                (crossing(z[i, j], z[i + 1, j], x[i], x[i + 1]), y[j])
            else
                i, j = mod1(e - nh, nx), cld(e - nh, nx)
                (x[i], crossing(z[i, j], z[i, j + 1], y[j], y[j + 1]))
            end
        end
    end
    # The segments of each cell, as pairs of edges.
    links = Dict{Int, Vector{Int}}()                     # edge => indices of its segments
    segments = NTuple{2, Int}[]
    function link!(a, b)
        push!(segments, (a, b))
        push!(get!(links, a, Int[]), length(segments))
        push!(get!(links, b, Int[]), length(segments))
    end
    for j in 1:(ny - 1), i in 1:(nx - 1)
        corners = (z[i, j], z[i + 1, j], z[i + 1, j + 1], z[i, j + 1])
        any(isnan, corners) && continue
        sides = (above(i, j), above(i + 1, j), above(i + 1, j + 1), above(i, j + 1))
        # The cell's edges, counter-clockwise from the bottom: edge k joins corners k and k + 1.
        edges = (hedge(i, j), vedge(i + 1, j), hedge(i, j + 1), vedge(i, j))
        crossed = [k for k in 1:4 if sides[k] != sides[mod1(k + 1, 4)]]
        if length(crossed) == 2
            link!(edges[crossed[1]], edges[crossed[2]])
        elseif length(crossed) == 4
            # A saddle: the side of the bilinear interpolant's saddle value
            # joins its two corners (the asymptotic decider).
            z1, z2, z3, z4 = corners
            saddle_above = (z1 * z3 - z2 * z4) / ((z1 + z3) - (z2 + z4)) >= level
            if saddle_above == sides[1]
                link!(edges[1], edges[2]); link!(edges[3], edges[4])      # cut off corners 2 and 4
            else
                link!(edges[4], edges[1]); link!(edges[2], edges[3])      # cut off corners 1 and 3
            end
        end
    end
    used = falses(length(segments))
    curves = ContourLine[]
    function trace(start)
        chain = [start]
        e = start
        while true
            s = findfirst(k -> !used[k], links[e])
            s === nothing && break
            k = links[e][s]
            used[k] = true
            a, b = segments[k]
            e = a == e ? b : a
            push!(chain, e)
            e == start && break
        end
        pts = [edge_point(e) for e in chain]
        push!(curves, (level = level, x = first.(pts), y = last.(pts)))
    end
    for e in sort!(collect(keys(links)))                 # open lines start at an edge of the grid's boundary
        length(links[e]) == 1 && !used[only(links[e])] && trace(e)
    end
    for k in eachindex(segments)                         # then the closed loops
        used[k] || trace(segments[k][1])
    end
    return curves
end
