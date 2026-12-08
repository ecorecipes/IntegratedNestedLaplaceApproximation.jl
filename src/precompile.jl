# A few small, typical fits run while the package precompiles, so that a
# session's first fit finds most of the pipeline compiled: a Gaussian
# regression with an iid effect, a Poisson model with an rw1 and the
# criteria, a binomial GLMM, BYM2 disease mapping, rw2 and ar1 time series, a
# gamma regression, Weibull and Cox survival with a frailty, an SPDE through
# a stack on a tiny mesh, and an inlabru model with a nonlinear predictor;
# under ExactNumerics, without INLACompatGPL (whose extension, INLAGPLExt,
# runs them under INLACompat). PrecompileTools' preference
# `precompile_workload = false` skips them. `precompile_workload_data` builds
# their data, which the extension shares.
function precompile_workload_data()
    n = 24
    x = collect(range(-1.0, 1.0; length = n))
    wave = sin.(1.0:n)
    counts = round.(exp.(1.0 .+ 0.5 .* x .+ 0.4 .* wave))
    df = DataFrame(y = 0.5 .+ 0.8 .* x .+ 0.3 .* wave, x = x, g = repeat(1:6; inner = 4), t = 1:n, count = counts,
                   trials = fill(8.0, n), successes = min.(counts, 8.0), positive = exp.(0.3 .* wave .+ 0.2 .* x),
                   time = exp.(1.0 .- 0.3 .* x .+ 0.2 .* wave), event = Int.(isodd.(1:n)), E = fill(3.0, n),
                   area = repeat(1:12; outer = 2))
    # The unit square's 4 × 4 lattice, two triangles per cell, and the
    # adjacency of a 3 × 4 grid of areas, both numbered by rows of four.
    at(i, j) = 4i + j + 1
    vertices = reduce(vcat, [[j / 3 i / 3] for i in 0:3 for j in 0:3])
    triangles = reduce(vcat, [[at(i, j) at(i, j + 1) at(i + 1, j + 1);
                               at(i, j) at(i + 1, j + 1) at(i + 1, j)] for i in 0:2 for j in 0:2])
    locations = [(x .+ 1) ./ 2 (wave .+ 1) ./ 2]
    pairs = [(at(i, j), at(i2, j2)) for i in 0:2 for j in 0:3 for (i2, j2) in ((i + 1, j), (i, j + 1))
             if i2 <= 2 && j2 <= 3]
    W = sparse(vcat(first.(pairs), last.(pairs)), vcat(last.(pairs), first.(pairs)), 1.0, 12, 12)
    return (; n, x, wave, counts, df, vertices, triangles, locations, W)
end

# The workload's fits under `numerics`.
function precompile_workload_fits(data, numerics)
    (; n, counts, df, vertices, triangles, locations, W) = data
    inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; numerics)
    inla(@inlaformula(count ~ 1 + f(t, RW1())), df; family = Poisson(), dic = true, waic = true, cpo = true, numerics)
    inla(@inlaformula(successes ~ 1 + x + f(g, IID())), df; family = Binomial(), Ntrials = :trials, numerics)
    inla(@inlaformula(count ~ 1 + x + f(area, BYM2(W))), df; family = Poisson(), E = :E, numerics)
    inla(@inlaformula(y ~ 1 + f(t, RW2(; scale_model = true))), df; numerics)
    inla(@inlaformula(y ~ 1 + f(t, AR1())), df; numerics)
    inla(@inlaformula(positive ~ 1 + x), df; family = Gamma(), numerics)
    survival = @inlaformula(SurvivalTime(time, event) ~ 1 + x + f(g, IID()))
    inla(survival, df; family = Likelihood(Weibull; survival = true), numerics)
    inla(survival, df; family = CoxPH(; n_intervals = 5), numerics)
    mesh = TriangleMesh(vertices, triangles)
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    stack = INLAStack(; data = (y = counts,), A = [basis(mesh, locations; numerics), 1],
                      effects = [(s = 1:nbasis(mesh),), (Intercept = ones(n),)], tag = "workload")
    inla(@inlaformula(y ~ 0 + Intercept + f(s, spde)), stack; family = Poisson(), numerics)
    effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
    inla(effects, observation(@inlaformula(count ~ Intercept + exp(beta) * x + field), df; family = Poisson());
         numerics)
    return nothing
end

@setup_workload begin
    data = precompile_workload_data()
    @compile_workload begin
        precompile_workload_fits(data, ExactNumerics())
    end
end
