# A few small, typical fits run while the package precompiles, so that a
# session's first fit finds most of the pipeline compiled: a Gaussian
# regression with an iid effect, a Poisson model with an rw1 and the
# criteria, an SPDE through a stack on a tiny mesh, and an inlabru model
# with a nonlinear predictor; under ExactNumerics, without INLACompatGPL.
# PrecompileTools' preference `precompile_workload = false` skips them.
@setup_workload begin
    n = 24
    x = collect(range(-1.0, 1.0; length = n))
    wave = sin.(1.0:n)
    counts = round.(exp.(1.0 .+ 0.5 .* x .+ 0.4 .* wave))
    df = DataFrame(y = 0.5 .+ 0.8 .* x .+ 0.3 .* wave, x = x, g = repeat(1:6; inner = 4), t = 1:n, count = counts)
    # The unit square's 4 × 4 lattice, two triangles per cell.
    corner(i, j) = 4i + j + 1
    vertices = reduce(vcat, [[j / 3 i / 3] for i in 0:3 for j in 0:3])
    triangles = reduce(vcat, [[corner(i, j) corner(i, j + 1) corner(i + 1, j + 1);
                               corner(i, j) corner(i + 1, j + 1) corner(i + 1, j)] for i in 0:2 for j in 0:2])
    locations = [(x .+ 1) ./ 2 (wave .+ 1) ./ 2]
    @compile_workload begin
        inla(@inlaformula(y ~ 1 + x + f(g, IID())), df)
        inla(@inlaformula(count ~ 1 + f(t, RW1())), df; family = Poisson(), dic = true, waic = true, cpo = true)
        mesh = TriangleMesh(vertices, triangles)
        spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
        stack = INLAStack(; data = (y = counts,), A = [basis(mesh, locations), 1],
                          effects = [(s = 1:nbasis(mesh),), (Intercept = ones(n),)], tag = "workload")
        inla(@inlaformula(y ~ 0 + Intercept + f(s, spde)), stack; family = Poisson())
        effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
        inla(effects, observation(@inlaformula(count ~ Intercept + exp(beta) * x + field), df; family = Poisson()))
    end
end
