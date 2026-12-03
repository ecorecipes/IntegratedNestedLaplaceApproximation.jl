# Makie for the package's plots: its meshes, segments, polygons, lines,
# lattices and fields as Makie draws them (conversions for Makie's own plot
# functions), predictions with intervals (the recipe PredictionBand), and
# inlabru's convergence and timing plots (convergence_plot and
# timings_plot). Makie is MIT-licensed. The plots compute nothing beyond
# summaries of what they draw.
module INLAMakieExt

using Makie: Makie, Point2, Point3, Figure, Axis, Legend, LineElement, MarkerElement, band!, lines!, scatter!,
    linkxaxes!
using IntegratedNestedLaplaceApproximation: IntegratedNestedLaplaceApproximation as INLA, TriangleMesh, SphereMesh,
    IntervalMesh, Segments, Polygon, Polyline, Lattice2D, MeshEvaluator

const GB = Makie.GeometryBasics

# Meshes: `mesh(m; color = values)` fills the triangles with a field's
# values at the vertices, `wireframe(m)` (and `plot(m)`) draws the edges.
vertex_points(m::TriangleMesh) = [Point2(m.vertices[i, 1], m.vertices[i, 2]) for i in axes(m.vertices, 1)]
vertex_points(m::SphereMesh) = [Point3(m.vertices[i, 1], m.vertices[i, 2], m.vertices[i, 3]) for i in axes(m.vertices, 1)]
geometry(m::Union{TriangleMesh, SphereMesh}) =
    GB.Mesh(vertex_points(m), [GB.TriangleFace(m.triangles[t, 1], m.triangles[t, 2], m.triangles[t, 3])
                               for t in axes(m.triangles, 1)])

const TriangleMeshes = Union{TriangleMesh, SphereMesh}
Makie.convert_arguments(::Type{<:Makie.Mesh}, m::TriangleMeshes) = (geometry(m),)
Makie.convert_arguments(::Type{<:Makie.Wireframe}, m::TriangleMeshes) = (geometry(m),)
Makie.plottype(::TriangleMeshes) = Makie.Wireframe

# A 1-D mesh: its knots on the x axis.
Makie.convert_arguments(::Type{<:Makie.Scatter}, m::IntervalMesh) = ([Point2(k, 0.0) for k in m.knots],)
Makie.plottype(::IntervalMesh) = Makie.Scatter

# Segments: each one a line segment.
Makie.convert_arguments(::Type{<:Makie.LineSegments}, s::Segments) =
    ([Point2(s.loc[i, 1], s.loc[i, 2]) for k in axes(s.idx, 1) for i in (s.idx[k, 1], s.idx[k, 2])],)
Makie.plottype(::Segments) = Makie.LineSegments

# Polygons, with their holes.
ring_points(r::AbstractMatrix) = [Point2(r[i, 1], r[i, 2]) for i in axes(r, 1)]
shapes(p::Polygon) = [GB.Polygon(ring_points(outer), [ring_points(h) for h in holes])
                       for (outer, holes) in INLA.polygon_parts(p)]
Makie.convert_arguments(::Type{<:Makie.Poly}, p::Polygon) = (shapes(p),)
Makie.convert_arguments(::Type{<:Makie.Poly}, ps::AbstractVector{Polygon}) = (reduce(vcat, shapes.(ps)),)
Makie.plottype(::Polygon) = Makie.Poly

# Lines: their parts, separated by NaN.
function Makie.convert_arguments(::Type{<:Makie.Lines}, l::Polyline)
    points = Point2{Float64}[]
    for (k, part) in enumerate(l.parts)
        k > 1 && push!(points, Point2(NaN, NaN))
        append!(points, ring_points(part))
    end
    return (points,)
end
Makie.plottype(::Polyline) = Makie.Lines

# Lattices: their points, or values on them (a matrix, x along rows), and a
# mesh evaluator's lattice likewise.
Makie.convert_arguments(::Type{<:Makie.Scatter}, l::Lattice2D) = ([Point2(l.loc[i, 1], l.loc[i, 2]) for i in axes(l.loc, 1)],)
Makie.plottype(::Lattice2D) = Makie.Scatter
const GridPlots = Union{Makie.Heatmap, Makie.Contour, Makie.Contourf, Makie.Surface}
Makie.convert_arguments(P::Type{<:GridPlots}, l::Lattice2D, values::AbstractMatrix{<:Real}) =
    Makie.convert_arguments(P, l.x, l.y, values)
Makie.convert_arguments(P::Type{<:GridPlots}, ev::MeshEvaluator, values::AbstractMatrix{<:Real}) =
    Makie.convert_arguments(P, ev.lattice, values)

# Predictions with intervals: a line through the centre, a band between the
# bounds.
Makie.@recipe PredictionBand (x, center, lower, upper) begin
    "The colour of the line and the band."
    color = :steelblue
    "The opacity of the band."
    bandalpha = 0.3
    "The width of the line."
    linewidth = 2
end

function Makie.plot!(p::PredictionBand)
    band!(p, p[1], p[3], p[4]; color = p.color, alpha = p.bandalpha)
    lines!(p, p[1], p[2]; color = p.color, linewidth = p.linewidth)
    return p
end

prediction_column(prediction, c::Union{Symbol, AbstractString}) = collect(prediction[!, c])
prediction_column(::Any, v::AbstractVector) = v

function band_arguments(x, prediction, center, lower, upper)
    columns = map(c -> Float64.(prediction_column(prediction, c)), (center, lower, upper))
    return (Float64.(prediction_column(prediction, x)), columns...)
end

INLA.predictionband(x::Union{AbstractVector, Symbol, AbstractString}, prediction; center = :mean, lower = "q0.025",
                    upper = "q0.975", kwargs...) =
    predictionband(band_arguments(x, prediction, center, lower, upper)...; kwargs...)
INLA.predictionband!(x::Union{AbstractVector, Symbol, AbstractString}, prediction; center = :mean, lower = "q0.025",
                     upper = "q0.975", kwargs...) =
    predictionband!(band_arguments(x, prediction, center, lower, upper)...; kwargs...)
INLA.predictionband!(target, x::Union{AbstractVector, Symbol, AbstractString}, prediction; center = :mean,
                     lower = "q0.025", upper = "q0.975", kwargs...) =
    predictionband!(target, band_arguments(x, prediction, center, lower, upper)...; kwargs...)

# inlabru's colours for the largest, mean and smallest values, and its line
# styles for modes, linearisation points and standard deviations.
const ASPECTS = ("Max" => "#DC3220", "Mean" => "#000000", "Min" => "#005AB5")
const QUANTITIES = ("Mode" => :solid, "Lin" => :dash, "SD" => :dot)

# Summaries of an effect's values over its latent indices, by iteration.
summaries(f, values) = [f(v) for v in values]
rms(v) = sqrt(sum(abs2, v) / length(v))

function INLA.makie_convergence_plot(history, from::Integer, to)
    bm = history.model
    K = length(history.track)
    K >= 1 || throw(ArgumentError("the fit has no iterations to plot"))
    last_k = something(to, K)
    iterations = max(1, from):min(last_k, K)
    labels = INLA.component_labels(bm)
    fig = Figure(size = (300 * max(2, length(labels)), 900))
    titles = ("Tracks", "Mode - Lin", "|Change| / sd", "Change & sd")
    for (c, label) in enumerate(labels)
        block = bm.blocks[c]
        mode = [history.track[k].mode[block] for k in iterations]
        sd = [history.track[k].sd[block] for k in iterations]
        lin = [history.states[k + 1][block] for k in iterations]
        changed = [k > 1 for k in iterations]
        prev_mode = [k > 1 ? history.track[k - 1].mode[block] : fill(NaN, length(block)) for k in iterations]
        prev_lin = [history.states[k][block] for k in iterations]
        axes = [Axis(fig[row, c]; title = row == 1 ? String(label) : "", xlabel = row == 4 ? "Iteration" : "",
                     ylabel = c == 1 ? titles[row] : "") for row in 1:4]
        x = collect(iterations)
        for (aspect, colour) in ASPECTS
            f = aspect == "Max" ? maximum : aspect == "Min" ? minimum : (v -> sum(v) / length(v))
            lines!(axes[1], x, summaries(f, mode); color = colour, linestyle = :solid)
            lines!(axes[1], x, summaries(f, lin); color = colour, linestyle = :dash)
            lines!(axes[2], x, summaries(f, mode .- lin); color = colour, linestyle = :solid)
            lines!(axes[2], x, summaries(f, sd); color = colour, linestyle = :dot)
            lines!(axes[2], x, -summaries(f, sd); color = colour, linestyle = :dot)
            g = aspect == "Min" ? rms : f
            lines!(axes[3], x[changed], summaries(g, [abs.(m .- p) ./ s for (m, p, s) in zip(mode, prev_mode, sd)])[changed];
                   color = colour, linestyle = :solid)
            lines!(axes[3], x, summaries(g, [abs.(l .- p) ./ s for (l, p, s) in zip(lin, prev_lin, sd)]); color = colour,
                   linestyle = :dash)
            lines!(axes[4], x[changed], summaries(f, mode .- prev_mode)[changed]; color = colour, linestyle = :solid)
            lines!(axes[4], x, summaries(f, lin .- prev_lin); color = colour, linestyle = :dash)
            lines!(axes[4], x, summaries(f, sd); color = colour, linestyle = :dot)
            lines!(axes[4], x, -summaries(f, sd); color = colour, linestyle = :dot)
        end
        linkxaxes!(axes...)
    end
    colours = [LineElement(color = colour) for (_, colour) in ASPECTS]
    styles = [LineElement(color = :black, linestyle = style) for (_, style) in QUANTITIES]
    Legend(fig[1:4, length(labels) + 1], [colours, styles],
           [["Max", "Mean", "Min (|Change| / sd: RMS)"], first.(collect(QUANTITIES))], ["Aspect", "Quantity"])
    return fig
end

function INLA.makie_timings_plot(timings, log::Bool)
    fig = Figure(size = (700, 450))
    ax = Axis(fig[1, 1]; xlabel = "Iteration", ylabel = "Time (s)", yscale = log ? Makie.log10 : identity)
    tasks = unique(timings.Task)
    colours = Makie.wong_colors()
    styles = ("CPU" => (:Time, :solid), "System" => (:System, :dash), "Elapsed" => (:Elapsed, :dot))
    for (k, task) in enumerate(tasks)
        rows = timings.Task .== task
        colour = colours[mod1(k, length(colours))]
        for (_, (column, style)) in styles
            values = timings[rows, column]
            keep = isfinite.(values) .& (log ? values .> 0 : trues(length(values)))
            any(keep) || continue
            lines!(ax, timings.Iteration[rows][keep], values[keep]; color = colour, linestyle = style)
            scatter!(ax, timings.Iteration[rows][keep], values[keep]; color = colour)
        end
    end
    Legend(fig[1, 2], [[MarkerElement(color = colours[mod1(k, length(colours))], marker = :circle) for k in eachindex(tasks)],
                       [LineElement(color = :black, linestyle = style) for (_, (_, style)) in styles]],
           [tasks, first.(collect(styles))], ["Task", "Time"])
    return fig
end

function __init__()
    INLA.MAKIE_LOADED[] = true
    return nothing
end

end
