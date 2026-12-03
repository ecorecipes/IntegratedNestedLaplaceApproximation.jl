# Rasters.jl's rasters (the package's extension INLARastersExt): fmesher's
# fm_pixels(format = "terra") (test/reference/R/fm_pixels_terra.R), and
# rasters and stacks as SpatialRasters: integration domains and covariates.

using Rasters: Rasters, Raster, RasterStack, X, Y, Band
using DataFrames: DataFrame

const PIXELS_TERRA = load_golden("fm_pixels_terra")

@testset "Rasters.jl rasters (INLARastersExt)" begin
    inp, o = PIXELS_TERRA.inputs, PIXELS_TERRA.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    boundary = Polygon(gmatrix(inp.boundary))
    numerics = INLACompat()
    for (r, ref) in ((pixels(mesh; dims = (40, 30), format = :raster, numerics), o.mesh),
                     (pixels(mesh; dims = (25, 35), mask = boundary, format = :raster, numerics), o.boundary))
        # terra's cells, rows from the top, each from the left; its extent to
        # rounding (fmesher takes it from sp's grid of the pixels).
        @test size(r) == (only(ref.ncol), only(ref.nrow))
        @test isequal([ismissing(v) ? NaN : Float64(v) for v in vec(Array(r))], gvec(ref.values))
        (x0, x1), (y0, y1) = Rasters.bounds(r)
        @test collect((x0, x1, y0, y1)) ≈ gvec(ref.extent) rtol = 1e-14
        @test Rasters.name(r) == :mask
    end

    # A raster of points (cell centres), y from the top, a missing value.
    xs, ys = 0.5:1.0:3.5, 2.5:-1.0:0.5
    A = reshape(Float64.(1:12), 4, 3)
    A[2, 2] = -9999.0
    r = Raster(A, (X(xs), Y(ys)); missingval = -9999.0, name = :elev)
    s = SpatialRaster(r)
    @test s.extent == (0.0, 4.0, 0.0, 3.0) && s.names == [:elev]
    @test isequal(s.values[:, :, 1], [A[i, j] == -9999.0 ? missing : A[i, j] for i in 1:4, j in 3:-1:1])
    where = DataFrame(x = [0.2, 1.7, 3.9, 5.0], y = [0.1, 1.2, 2.9, 1.0])
    @test isequal(evaluate_spatial(r, where), evaluate_spatial(s, where))
    @test isequal(evaluate_spatial(r, where), [9.0, missing, 4.0, missing])   # A[1, 3], a missing cell, A[4, 1], outside
    @test fill_missing(r, where, evaluate_spatial(r, where))[2] == fill_missing(s, where, evaluate_spatial(s, where))[2]
    @test isequal(fill_missing(r, where, evaluate_spatial(r, where)), fill_missing(r, where, evaluate_spatial(r, where)))
    # As integration domains, alone or with samplers.
    @test integration_points(r) == integration_points(s)
    square = Polygon([0.4 0.4; 2.6 0.4; 2.6 2.6; 0.4 2.6])
    @test integration_points((:x, :y) => r; samplers = square) == integration_points((:x, :y) => s; samplers = square)
    # Stacks and bands are layers.
    stack = RasterStack((elev = r, slope = Raster(2 .* A, (X(xs), Y(ys)); missingval = -9999.0)))
    @test SpatialRaster(stack).names == [:elev, :slope]
    @test isequal(evaluate_spatial(stack, where; layer = :slope), evaluate_spatial(SpatialRaster(stack), where; layer = :slope))
    bands = Raster(cat(A, 2A; dims = 3), (X(xs), Y(ys), Band(1:2)); missingval = -9999.0)
    @test size(SpatialRaster(bands).values, 3) == 2 && SpatialRaster(bands).names == [:layer1, :layer2]
    # Intervals: the cells' edges as given.
    cells = Raster(A, (X(Rasters.Lookups.Sampled(0.0:1.0:3.0; sampling = Rasters.Lookups.Intervals(Rasters.Lookups.Start()))),
                       Y(ys)); missingval = -9999.0)
    @test SpatialRaster(cells).extent == (0.0, 4.0, 0.0, 3.0)
    @test_throws ArgumentError SpatialRaster(Raster(rand(3, 3), (X([0.0, 1.0, 3.0]), Y(1:3))))
end
