# Makie for the package's plots (the extension INLAMakieExt): meshes,
# segments, polygons, lines, lattices and fields as Makie draws them,
# predictions with intervals, and inlabru's convergence and timing plots. The
# plots are built without a backend.

using Makie: Makie
using DataFrames: DataFrame
using Random: Xoshiro

@testset "Makie plots (INLAMakieExt)" begin
    mesh = TriangleMesh([0.0 0; 1 0; 0 1; 1 1], [1 2 3; 2 4 3])
    fig, ax, p = Makie.mesh(mesh; color = [1.0, 2, 3, 4])
    @test p isa Makie.Mesh && length(Makie.GeometryBasics.faces(p[1][])) == 2
    @test Makie.plot(mesh).plot isa Makie.Wireframe
    globe = globe_mesh(1)
    @test length(Makie.GeometryBasics.coordinates(Makie.mesh(globe; color = globe.vertices[:, 3]).plot[1][])) ==
          size(globe.vertices, 1)
    @test Makie.plot(IntervalMesh([0.0, 1.0, 3.0])).plot isa Makie.Scatter
    # Segments, polygons (with holes) and lines of several parts.
    segments = Segments([0.0 0; 1 0; 1 1]; boundary = true)
    s = Makie.plot(segments).plot
    @test s isa Makie.LineSegments && length(s[1][]) == 2 * size(segments.idx, 1)
    square = Polygon([0.0 0; 2 0; 2 2; 0 2], [0.5 0.5; 1 0.5; 1 1])
    @test Makie.plot(square).plot isa Makie.Poly
    @test Makie.poly([square, Polygon([3.0 0; 4 0; 4 1])]).plot isa Makie.Poly
    line = Makie.plot(Polyline([0.0 0; 1 1], [2.0 0; 3 1])).plot
    @test line isa Makie.Lines && count(p -> isnan(p[1]), line[1][]) == 1 && length(line[1][]) == 5
    # Fields on lattices and evaluators' lattices.
    lattice = Lattice2D(0:0.5:1, 0:0.25:1)
    @test Makie.plot(lattice).plot isa Makie.Scatter
    values = [x + y for x in lattice.x, y in lattice.y]
    @test Makie.heatmap(lattice, values).plot isa Makie.Heatmap
    ev = MeshEvaluator(mesh; dims = (5, 4))
    @test Makie.contourf(ev, evaluate_field(ev, [1.0, 2, 3, 4])).plot isa Makie.Contourf
    # Predictions with intervals, from a table's columns.
    prediction = DataFrame(x = 1.0:5.0, mean = [1.0, 2, 3, 2, 1], var"q0.025" = [0.5, 1.5, 2.5, 1.5, 0.5],
                           var"q0.975" = [1.5, 2.5, 3.5, 2.5, 1.5], median = [1.0, 2, 3, 2, 1])
    band = predictionband(:x, prediction).plot
    @test length(band.plots) == 2 && band[2][] == prediction.mean
    @test predictionband(prediction.x, prediction; center = :median, color = :red).plot[2][] == prediction.median
    fig, ax, _ = predictionband(prediction.x, prediction)
    @test predictionband!(ax, :x, prediction; lower = :mean) isa Makie.Plot
    # inlabru's plots of an iterated fit.
    df = DataFrame(x = repeat(0.1:0.1:1.0, 4), t = repeat(1:10, 4))
    df.y = [rand(Xoshiro(k), 0:(1 + 2k % 5)) for k in 1:40]
    fit = inla(@inlaformula(~ Intercept(1) + beta(1) + field(t, RW1())),
               observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson()))
    @test length(fit.iterations.track) >= 2
    @test convergence_plot(fit) isa Makie.Figure
    @test convergence_plot(fit; from = 2, to = 3) isa Makie.Figure
    @test timings_plot(fit; log = true) isa Makie.Figure
    # Their former names warn and draw the same.
    @test (@test_deprecated r"convergence_plot" bru_convergence_plot(fit)) isa Makie.Figure
    @test (@test_deprecated r"timings_plot" bru_timings_plot(fit; log = true)) isa Makie.Figure
end
