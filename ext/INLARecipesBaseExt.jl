# Plots.jl's recipes for the package's geometries (RecipesBase, which Plots
# reads): a Polygon as a shape of all its rings, a Polyline as a path of all
# its parts, a MultiPoint as a scatter of its points, in their first two
# coordinates. Docs: docs/src/guide/spatial.md.
module INLARecipesBaseExt

using IntegratedNestedLaplaceApproximation: Polygon, Polyline, MultiPoint
using RecipesBase: @recipe, @series

# The rows of the matrices as one series, NaN between them, a ring closed
# if it is not.
function coordinate_series(parts; closed::Bool)
    x, y = Float64[], Float64[]
    for (k, M) in enumerate(parts)
        k > 1 && (push!(x, NaN); push!(y, NaN))
        append!(x, view(M, :, 1))
        append!(y, view(M, :, 2))
        closed && size(M, 1) > 1 && view(M, 1, :) != view(M, size(M, 1), :) && (push!(x, M[1, 1]); push!(y, M[1, 2]))
    end
    return x, y
end

# Plots fills each ring of a shape, holes included, whose outlines show; a
# polygon's outlines alone are `seriestype = :path`.
@recipe function f(p::Polygon)
    seriestype --> :shape
    aspect_ratio --> :equal
    label --> ""
    coordinate_series(p.rings; closed = true)
end

@recipe function f(polygons::AbstractVector{Polygon})
    for p in polygons
        @series begin
            p
        end
    end
end

@recipe function f(l::Polyline)
    seriestype --> :path
    aspect_ratio --> :equal
    label --> ""
    coordinate_series(l.parts; closed = false)
end

@recipe function f(m::MultiPoint)
    seriestype --> :scatter
    aspect_ratio --> :equal
    label --> ""
    m.coordinates[:, 1], m.coordinates[:, 2]
end

end
