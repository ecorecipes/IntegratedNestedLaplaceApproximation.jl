# The benchmark's models in Julia, each as the vignettes write it (the R
# side is models.R, model for model). `MODELS[name](numerics)` reads the
# data and builds what the fit needs (graphs, meshes, stacks), untimed, and
# returns `fit()`, the timed call of `inla` (or `lgcp`), and the number of
# observations `n`.
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, SparseArrays

const VIGNETTES = joinpath(@__DIR__, "..", "vignettes")
const DATA = joinpath(@__DIR__, "data")

vignette_csv(dir, file) = CSV.read(joinpath(VIGNETTES, dir, file), DataFrame; missingstring = ["", "NA"])
data_csv(file) = CSV.read(joinpath(DATA, file), DataFrame)

# A graph's adjacency matrix from its edges i < j.
function graph_matrix(edges, n)
    return sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
end

# A mesh that meshes.R built with fmesher, the one the R side loads.
function fmesher_mesh(name)
    loc = Matrix{Float64}(data_csv("mesh_$(name)_loc.csv"))
    tv = Matrix{Int}(data_csv("mesh_$(name)_tv.csv"))
    return TriangleMesh(loc, tv)
end

const MODELS = Dict{String, Function}()

# 1. Seeds: a binomial GLMM, an iid effect of the plates (vignette 12).
MODELS["seeds"] = function (numerics)
    seeds = vignette_csv("12_glmm_binomial", "seeds.csv")
    formula = @inlaformula(r ~ x1 * x2 + f(plate, IID()))
    return (n = nrow(seeds), fit = () -> inla(formula, seeds; family = Binomial(), Ntrials = :n, numerics))
end

# 2. Epil: Poisson with iid effects of the patients and the visits, PC
# priors (vignette 04).
MODELS["epil"] = function (numerics)
    epil = vignette_csv("04_posterior_marginals", "epil.csv")
    effect = IID(; precision = PCPrecision(1, 0.01))
    formula = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, effect) + f(rand, effect))
    return (n = nrow(epil), fit = () -> inla(formula, epil; family = Poisson(), numerics))
end

# 3. Scottish lip cancer: BYM2 with its default priors (vignette 23).
MODELS["scotland"] = function (numerics)
    scotland = vignette_csv("23_quantile_regression", "scotland.csv")
    scotland.AFF = scotland.X ./ 100
    scotland.logE = log.(scotland.E)
    W = graph_matrix(vignette_csv("23_quantile_regression", "scotland_graph.csv"), nrow(scotland))
    formula = @inlaformula(Counts ~ AFF + f(Region, BYM2(W)))
    return (n = nrow(scotland),
            fit = () -> inla(formula, scotland; family = Poisson(), offset = :logE, numerics))
end

# 4. Germany's oral cavity cancer in 544 districts: BYM2 with PC priors and
# a linear effect of the covariate, or its RW2 effect (vignette 44).
function germany_model(numerics, rw2::Bool)
    germany = vignette_csv("44_disease_mapping", "germany.csv")
    W = graph_matrix(vignette_csv("44_disease_mapping", "germany_graph.csv"), nrow(germany))
    bym2 = BYM2(W; precision = PCPrecision(1, 0.01), phi = PCBYM2Phi(0.5, 2 / 3))
    smooth = RW2(; scale_model = true, precision = PCPrecision(1, 0.01))
    formula = rw2 ? @inlaformula(Y ~ 1 + f(region, bym2) + f(x, smooth)) : @inlaformula(Y ~ 1 + x + f(region, bym2))
    return (n = nrow(germany), fit = () -> inla(formula, germany; family = Poisson(), E = :E, numerics))
end
MODELS["germany"] = numerics -> germany_model(numerics, false)
MODELS["germany_rw2"] = numerics -> germany_model(numerics, true)

# 5. RW2 smoothing of 1,000 simulated points (generate_data.jl).
MODELS["rw2"] = function (numerics)
    d = data_csv("rw2.csv")
    formula = @inlaformula(y ~ 1 + f(x, RW2()))
    return (n = nrow(d), fit = () -> inla(formula, d; numerics))
end

# 6. An AR(1) series of 1,000 simulated points.
MODELS["ar1"] = function (numerics)
    d = data_csv("ar1.csv")
    formula = @inlaformula(y ~ 1 + f(t, AR1()))
    return (n = nrow(d), fit = () -> inla(formula, d; numerics))
end

# 7. SPDE geostatistics: SPDEtoy, Gaussian (vignette 52) ...
MODELS["spdetoy"] = function (numerics)
    spdetoy = vignette_csv("52_spde_intro", "spdetoy.csv")
    mesh = fmesher_mesh("spdetoy")
    n = nrow(spdetoy)
    spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01))
    A = basis(mesh, Matrix(spdetoy[:, [:s1, :s2]]); numerics)
    stack = INLAStack(; data = (y = spdetoy.y,), A = [A, 1], effects = [(i = 1:nbasis(mesh),), (beta0 = ones(n),)],
                      tag = "est")
    formula = @inlaformula(y ~ 0 + beta0 + f(i, spde))
    return (n = n, fit = () -> inla(formula, stack; numerics))
end

# ... and Paraná's January rainfall, Gamma, with a linear effect of the
# distance to the coast (vignette 55).
MODELS["parana"] = function (numerics)
    rain = vignette_csv("55_geostat_rainfall", "parana_rain.csv")
    mesh = fmesher_mesh("parana")
    n, nb = nrow(rain), nbasis(mesh)
    spde = spde2_pcmatern(mesh; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01))
    A = basis(mesh, Matrix(rain[:, [:longitude, :latitude]]); numerics)
    stack = INLAStack(; data = (y = rain.january,), A = [A, 1],
                      effects = [(s = 1:nb,), (Intercept = ones(n), ocean_distance = rain.ocean_distance)], tag = "est")
    formula = @inlaformula(y ~ 0 + Intercept + ocean_distance + f(s, spde))
    return (n = n, fit = () -> inla(formula, stack; family = Gamma(), control_predictor = (link = 1,), numerics))
end

# 8. A space-time field at Paraná's gauges on 12 days: SPDE × AR(1)
# (vignette 57, its simulated data).
MODELS["spacetime"] = function (numerics)
    stations = vignette_csv("57_spacetime_spde", "parana_stations.csv")
    coords = Matrix(stations[:, [:longitude, :latitude]])
    spacetime = vignette_csv("57_spacetime_spde", "spacetime.csv")
    k = maximum(spacetime.time)
    observed, held_out = spacetime[spacetime.observed, :], spacetime[.!spacetime.observed, :]
    mesh = fmesher_mesh("spacetime")
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.01), prior_sigma = (1.0, 0.01))
    index = basis(mesh, :i; ngroup = k)
    block(b, y, tag) = INLAStack(; data = (y = y,),
                                 A = [basis(mesh, coords[b.station, :]; group = b.time, ngroup = k, numerics), 1],
                                 effects = [index, (w = b.w,)], tag)
    stack = vcat(block(observed, observed.y, "observed"), block(held_out, missing, "held_out"))
    formula = @inlaformula(y ~ 0 + w + f(i, spde; group = i_group,
                                         control_group = GroupAR1(; rho = PCCorrelation1(0.0, 0.9))))
    noise = Likelihood(Normal; precision = PCPrecision(1.0, 0.01))
    return (n = nrow(spacetime),
            fit = () -> inla(formula, stack; family = noise, control_fixed = (expand_factor_strategy = "inla",),
                             numerics))
end

# 9. Survival of kidney infections: Weibull with an iid frailty, and a Cox
# model (R-INLA's Poisson expansion, 15 intervals) with it (vignette 38).
function kidney_model(numerics, cox::Bool)
    kidney = vignette_csv("38_frailty_recurrent", "kidney.csv")
    formula = @inlaformula(SurvivalTime(time, event) ~ age + sex + dis1 + dis2 + dis3 +
                                                       f(ID, IID(; precision = PCPrecision(1, 0.01))))
    family = cox ? CoxPH(; hazard = RW1(; precision = PCPrecision(0.5, 0.01)), n_intervals = 15) :
             Likelihood(Weibull; survival = true)
    return (n = nrow(kidney), fit = () -> inla(formula, kidney; family, numerics))
end
MODELS["kidney_weibull"] = numerics -> kidney_model(numerics, false)
MODELS["kidney_cox"] = numerics -> kidney_model(numerics, true)

# 10. Scaling: a Poisson GLM with an observation-level iid effect, n = 10⁴
# and 10⁵ (generate_data.jl).
function glm_model(numerics, file)
    d = data_csv(file)
    formula = @inlaformula(y ~ 1 + x + f(id, IID()))
    return (n = nrow(d), fit = () -> inla(formula, d; family = Poisson(), numerics))
end
MODELS["glm_1e4"] = numerics -> glm_model(numerics, "glm_1e4.csv")
MODELS["glm_1e5"] = numerics -> glm_model(numerics, "glm_1e5.csv")

# 11. inlabru's log-Gaussian Cox process: the 189 simulated points of
# vignette 72 on (0, 3)², a Matérn field and an intercept.
MODELS["lgcp"] = function (numerics)
    points = vignette_csv("72_lgcp_dual_mesh", "points.csv")
    mesh = fmesher_mesh("lgcp")
    matern = spde2_pcmatern(mesh; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01))
    components = @inlaformula(~ field((x, y), matern) + Intercept(1))
    square = Polygon([0.0 0.0; 3.0 0.0; 3.0 3.0; 0.0 3.0; 0.0 0.0])
    return (n = nrow(points),
            fit = () -> lgcp(components, points; domain = (:x, :y) => mesh, samplers = square, numerics))
end
