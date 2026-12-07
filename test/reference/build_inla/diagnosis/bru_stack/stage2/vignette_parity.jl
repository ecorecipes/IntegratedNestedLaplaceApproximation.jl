# Historical: the vignettes named here were replaced in the tutorial suite (06 by 67, 07 by 64, 19 by 66 and 68); the paths are as they were then.
# vignettes/parity.jl, which it includes, was removed later with the old vignettes' other shared helpers (see git history).
# The INLACompat fits of vignettes 06, 07 and 19 and their parity tables
# against inlabru (the vignettes' own `parity` and R/results.json), as the
# vignettes should write them for bit-for-bit parity: in 06 the detection
# function with @inlafunction, and the distance mesh's knots as R computes
# them, collect(0:29) .* 8 ./ 29 (Julia's range arithmetic (0:29) .* 8 ./ 29
# differs from R's (0:29) * 8 / 29 in three knots). Every difference is 0.
#   julia --project=<environment with the package and CSV> vignette_parity.jl <out.txt> <package root>
using IntegratedNestedLaplaceApproximation, GSL, Rmath
using IntegratedNestedLaplaceApproximation: Polygon, Polyline
using DataFrames, JSON, CSV, Random, Printf
const OUT, ROOT = ARGS[1], ARGS[2]
const V = joinpath(ROOT, "vignettes")
include(joinpath(V, "parity.jl"))
IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
io = open(OUT, "w")
function report(label, table)
    println(io, "## ", label)
    show(io, MIME("text/plain"), table; allrows = true, allcols = true)
    println(io, "\n")
    flush(io)
end
add_row!(table, label, values) = push!(table, [label; [@sprintf("%.1e", v) for v in values]])
rows_sd_units(ours, rr) =
    maximum(maximum(abs.(ours[!, c] .- numbers(rr[Symbol(c)])) ./ numbers(rr[:sd])) for c in SUMMARY_COLUMNS)
function comparison(rr, fit, fields)
    table = parity(rr; INLACompat = fit)
    for name in fields
        rows = rr.summary_random_rows[Symbol(name)]
        add_row!(table, "Field $name, every fifth node (sd)", [rows_sd_units(fit.summary_random[name][Int.(rows[:row]), :], rows)])
    end
    push!(table, ["INLA runs (inlabru: $(rr.n_inla))"; string(length(fit.iterations.states))])
    return table
end
compat = INLACompat()
cd(joinpath(V, "06_distance_sampling")) do
    mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
    detections = CSV.read("detections.csv", DataFrame)
    segments = CSV.read("transects.csv", DataFrame)
    transects = [Polyline(Matrix(s[:, [:x, :y]])) for s in groupby(segments, :transect)]
    spde = spde2_pcmatern(mesh; prior_range = (50, 0.01), prior_sigma = (2, 0.01))
    effects = @inlaformula(~ mySPDE((x, y), spde) + sigma(1; prec_linear = 1, marginal = Exponential(8.0)) + Intercept(1))
    domain = [(:x, :y) => mesh, :distance => IntervalMesh(collect(0:29) .* 8 ./ 29)]
    obs = observation(@inlaformula(_ ~ mySPDE + log(hn(distance, sigma)) + Intercept + log(2)), detections;
                      family = :cp, domain, samplers = [(:x, :y) => transects])
    t = @elapsed fit = inla(effects, obs; numerics = compat, cmin = 0)
    r = r_results()
    table = parity(r.fit; INLACompat = fit)
    push!(table, ["INLA runs (inlabru: $(r.fit.n_inla))"; string(length(fit.iterations.states))])
    report(@sprintf("vignette 06 (%.0f s)", t), table)
end
cd(joinpath(V, "07_lgcp")) do
    mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
    nests = CSV.read("nests.csv", DataFrame)
    boundary = Polygon(Matrix(CSV.read("boundary.csv", DataFrame)))
    spde = spde2_pcmatern(mesh; prior_range = (0.01, 0.01), prior_sigma = (0.1, 0.01))
    effects = @inlaformula(~ field((x, y), spde) + Intercept(1))
    domain = [(:x, :y) => mesh]
    r = r_results()
    t = @elapsed fit = lgcp(effects, nests; domain, samplers = [(:x, :y) => boundary], cmin = 0, numerics = compat)
    table = parity(r.boundary; INLACompat = fit)
    push!(table, ["INLA runs (inlabru: $(r.boundary.n_inla))"; string(length(fit.iterations.states))])
    report(@sprintf("vignette 07 boundary (%.0f s)", t), table)
    plots = [Polygon(Matrix(p[:, [:x, :y]])) for p in groupby(CSV.read("plots.csv", DataFrame), :plot)]
    plot_nests = CSV.read("plot_nests.csv", DataFrame)
    t = @elapsed fit = lgcp(effects, plot_nests; domain, samplers = [(:x, :y) => plots], cmin = 0, numerics = compat)
    table = parity(r.plots; INLACompat = fit)
    push!(table, ["INLA runs (inlabru: $(r.plots.n_inla))"; string(length(fit.iterations.states))])
    report(@sprintf("vignette 07 plots (%.0f s)", t), table)
end
cd(joinpath(V, "19_inlabru_multilikelihood")) do
    mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
    nests = CSV.read("nests.csv", DataFrame)
    boundary = Polygon(Matrix(CSV.read("boundary.csv", DataFrame)))
    matern = spde2_pcmatern(mesh; prior_range = (0.1, 0.01), prior_sigma = (1.0, 0.01))
    effects = @inlaformula(~ Common((x, y), matern) + Difference((x, y), matern) + Intercept(1))
    major, minor = nests[nests.group .== "major", :], nests[nests.group .== "minor", :]
    obs_major = observation(@inlaformula((x, y) ~ Intercept + Common + Difference / 2), major; family = :cp,
                            domain = mesh, samplers = boundary)
    obs_minor = observation(@inlaformula((x, y) ~ Intercept + Common - Difference / 2), minor; family = :cp,
                            domain = mesh, samplers = boundary)
    r = r_results()
    t = @elapsed fit = inla(effects, obs_major, obs_minor; numerics = compat, cmin = 0)
    report(@sprintf("vignette 19 joint (%.0f s)", t), comparison(r.joint, fit, ("Common", "Difference")))
    nests.group_major = Float64.(nests.group .== "major")
    obs_product = observation(@inlaformula(_ ~ Intercept + Common + (group_major - 0.5) * Difference), nests;
                              family = :cp, domain = [(:x, :y) => mesh, :group_major => [0.0, 1.0]],
                              samplers = [(:x, :y) => boundary])
    t = @elapsed fit = inla(effects, obs_product; numerics = compat, cmin = 0)
    report(@sprintf("vignette 19 product (%.0f s)", t), comparison(r.product, fit, ("Common", "Difference")))
    counts = CSV.read("counts.csv", DataFrame)
    ips = CSV.read("plot_integration_points.csv", DataFrame)
    effects_counts = @inlaformula(~ field((x, y), matern) + Intercept(1))
    obs_counts = observation(@inlaformula(count ~ Intercept + field), ips; family = Poisson(), response_data = counts,
                             aggregate = :logsumexp, aggregate_block = :plot, aggregate_weights = :weight)
    t = @elapsed fit = inla(effects_counts, obs_counts; numerics = compat, cmin = 0)
    report(@sprintf("vignette 19 counts (%.0f s)", t), comparison(r.counts, fit, ("field",)))
end
close(io)
println("written ", OUT)
