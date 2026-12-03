# A log-Gaussian Cox process: simulate a point pattern on a mesh, then fit an
# intercept and a Matérn field observed inside a polygon.
using IntegratedNestedLaplaceApproximation, DataFrames, Random
using IntegratedNestedLaplaceApproximation: Polygon

rng = Xoshiro(5)
boundary = [0.0 0; 1 0; 1 1; 0 1]
mesh = mesh_2d(boundary; max_edge = (0.08, 0.3), offset = (0.1, 0.3))
loglambda = 5 .+ sin.(3 .* mesh.vertices[:, 1]) .* cos.(2 .* mesh.vertices[:, 2])
points = lgcp_sample(rng, mesh, loglambda; samplers = Polygon(boundary))
println("simulated points: ", size(points, 1))

spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (1.0, 0.5))
effects = @inlaformula(~ Intercept(1) + field((x, y), spde))
fit = lgcp(effects, points; domain = (:x, :y) => mesh, samplers = Polygon(boundary))
println(fit.summary_fixed)
println(fit.summary_hyperpar)

# The estimated intensity at a few locations.
newdata = DataFrame(x = [0.2, 0.5, 0.8], y = [0.5, 0.5, 0.5])
println(predict(fit, newdata, @inlaformula(~ exp(Intercept + field)); n = 500))
