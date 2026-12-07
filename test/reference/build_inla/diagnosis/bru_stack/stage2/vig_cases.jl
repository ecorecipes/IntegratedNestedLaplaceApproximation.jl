# Historical: the vignettes named here were replaced in the tutorial suite (06 by 67, 07 by 64, 19 by 66 and 68); the paths are as they were then.
# The inlabru models of vignettes 06, 07 and 19 as the Julia vignettes write
# them (06 with @inlafunction hn and R's distance knots, see
# vignette_parity.jl), for stack_compare.jl and trace_case.jl
# (CASES_FILE=vig_cases.jl; needs CSV in the environment).
using CSV
include(joinpath(@__DIR__, "cases.jl"))
const VIG = joinpath(ROOT, "vignettes")
IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
vmesh(dir) = TriangleMesh(Matrix(CSV.read(joinpath(dir, "mesh_vertices.csv"), DataFrame)),
                          Matrix(CSV.read(joinpath(dir, "mesh_triangles.csv"), DataFrame)))
function port_case(name::String)
    if name == "v06"
        d = joinpath(VIG, "06_distance_sampling")
        mesh = vmesh(d)
        detections = CSV.read(joinpath(d, "detections.csv"), DataFrame)
        segments = CSV.read(joinpath(d, "transects.csv"), DataFrame)
        transects = [Polyline(Matrix(s[:, [:x, :y]])) for s in groupby(segments, :transect)]
        spde = spde2_pcmatern(mesh; prior_range = (50, 0.01), prior_sigma = (2, 0.01))
        effects = @inlaformula(~ mySPDE((x, y), spde) + sigma(1; prec_linear = 1, marginal = Exponential(8.0)) + Intercept(1))
        domain = [(:x, :y) => mesh, :distance => IntervalMesh(collect(0:29) .* 8 ./ 29)]
        obs = observation(@inlaformula(_ ~ mySPDE + log(hn(distance, sigma)) + Intercept + log(2)), detections;
                          family = :cp, domain, samplers = [(:x, :y) => transects])
        return nothing, effects, [for_numerics(obs, C)]
    elseif startswith(name, "v07")
        d = joinpath(VIG, "07_lgcp")
        mesh = vmesh(d)
        spde = spde2_pcmatern(mesh; prior_range = (0.01, 0.01), prior_sigma = (0.1, 0.01))
        effects = @inlaformula(~ field((x, y), spde) + Intercept(1))
        if name == "v07_boundary"
            nests = CSV.read(joinpath(d, "nests.csv"), DataFrame)
            boundary = Polygon(Matrix(CSV.read(joinpath(d, "boundary.csv"), DataFrame)))
            return nothing, effects, [observation(nothing; family = :cp, data = nests, domain = [(:x, :y) => mesh], samplers = [(:x, :y) => boundary],
                                                  numerics = C)]
        end
        plots = [Polygon(Matrix(p[:, [:x, :y]])) for p in groupby(CSV.read(joinpath(d, "plots.csv"), DataFrame), :plot)]
        plot_nests = CSV.read(joinpath(d, "plot_nests.csv"), DataFrame)
        return nothing, effects, [observation(nothing; family = :cp, data = plot_nests, domain = [(:x, :y) => mesh], samplers = [(:x, :y) => plots],
                                              numerics = C)]
    elseif startswith(name, "v19")
        d = joinpath(VIG, "19_inlabru_multilikelihood")
        mesh = vmesh(d)
        nests = CSV.read(joinpath(d, "nests.csv"), DataFrame)
        boundary = Polygon(Matrix(CSV.read(joinpath(d, "boundary.csv"), DataFrame)))
        matern = spde2_pcmatern(mesh; prior_range = (0.1, 0.01), prior_sigma = (1.0, 0.01))
        effects = @inlaformula(~ Common((x, y), matern) + Difference((x, y), matern) + Intercept(1))
        if name == "v19_joint"
            major, minor = nests[nests.group .== "major", :], nests[nests.group .== "minor", :]
            obs_major = observation(@inlaformula((x, y) ~ Intercept + Common + Difference / 2), major; family = :cp,
                                    domain = mesh, samplers = boundary)
            obs_minor = observation(@inlaformula((x, y) ~ Intercept + Common - Difference / 2), minor; family = :cp,
                                    domain = mesh, samplers = boundary)
            return nothing, effects, [for_numerics(obs_major, C), for_numerics(obs_minor, C)]
        elseif name == "v19_product"
            nests.group_major = Float64.(nests.group .== "major")
            obs_product = observation(@inlaformula(_ ~ Intercept + Common + (group_major - 0.5) * Difference), nests;
                                      family = :cp, domain = [(:x, :y) => mesh, :group_major => [0.0, 1.0]],
                                      samplers = [(:x, :y) => boundary])
            return nothing, effects, [for_numerics(obs_product, C)]
        end
        counts = CSV.read(joinpath(d, "counts.csv"), DataFrame)
        ips = CSV.read(joinpath(d, "plot_integration_points.csv"), DataFrame)
        effects_counts = @inlaformula(~ field((x, y), matern) + Intercept(1))
        obs_counts = observation(@inlaformula(count ~ Intercept + field), ips; family = Poisson(), response_data = counts,
                                 aggregate = :logsumexp, aggregate_block = :plot, aggregate_weights = :weight)
        return nothing, effects_counts, [for_numerics(obs_counts, C)]
    end
    return invoke(port_case, Tuple{Any}, name)
end
