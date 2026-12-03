# spde3 and joint θ priors of SPDE models (test/reference/R/spde3.R).
# Uses test_bit_for_bit (golden.jl).

using IntegratedNestedLaplaceApproximation: precision, logdensity

function prior_model(name)
    g = load_golden(name)
    d = g.inputs
    mesh = TriangleMesh(gmatrix(d.loc), Int.(gmatrix(d.tv)))
    model = if name == "spde3_gaussian"
        fem = fem_matrices(mesh)
        M3 = gsparse(d.M3; symmetric = false)
        spde3_generic(mesh, (fem.c0, fem.g1, fem.g2, M3), ([0.0 1 0 0], [0.0 0 2 0], 1.0, [0.0 0 0 1]);
                      theta_mu = gvec(d.theta_mu), theta_Q = gmatrix(d.theta_Q))
    else
        spde2_matern(mesh; theta_prior_prec = gmatrix(d.theta_prior_prec))
    end
    return g, mesh, model, gsparse(d.A; symmetric = false)
end

function prior_fit(name)
    g, mesh, model, A = prior_model(name)
    df = DataFrame(y = gvec(g.inputs.data.y))
    r = inla(@inlaformula(y ~ 1 + f(field, model; A = A)), df; numerics = INLACompat(), cmin = 0)
    return g, mesh, model, r
end

@testset "spde3 and non-diagonal θ priors end to end, INLACompat ($name)" for name in
        ("spde3_gaussian", "spde2_matern_prec_matrix")
    g, mesh, model, r = prior_fit(name)
    o = g.output
    # Qprior at R-INLA's configurations.
    nobs = 1
    for c in o.configs.config[1:2]
        θ = gvec(c.theta)[(nobs + 1):end]
        Q = gsparse(c.Qprior)[1:nbasis(mesh), 1:nbasis(mesh)]
        @test maximum(abs, precision(model, θ) - Q) <= 1e-12 * maximum(abs, Q)
    end
    # The term given by its matrix A, compiled as R fits it (see compile):
    # R-INLA's fit bit for bit.
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    test_bit_for_bit(r, o)
end

# As R fits them, the response through control.predictor's A (field = 1:n),
# R-INLA's fits bit for bit (deterministic goldens).
@testset "spde3 and non-diagonal θ priors as R-INLA fits them ($name)" for name in
        ("spde3_gaussian", "spde2_matern_prec_matrix")
    g, mesh, model, A = prior_model(name)
    data = (y = gvec(g.inputs.data.y), field = collect(1:nbasis(mesh)))
    r = inla(@inlaformula(y ~ 1 + f(field, model)), data; control_predictor = (A = A,), numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, g.output)
end

@testset "MvNormalPrior is R-INLA's mvnorm prior" begin
    Q = [0.2 0.1; 0.1 0.5]
    p = MvNormalPrior([1.0, -2.0], Q)
    θ = [0.3, 0.4]
    x = θ .- [1.0, -2.0]
    @test logdensity(p, θ) ≈ -log(2π) + logdet(Q) / 2 - dot(x, Q * x) / 2
    # A diagonal precision gives independent normal priors.
    m = spde2_matern(TriangleMesh([0.0 0; 1 0; 0 1], [1 2 3]); theta_prior_prec = Diagonal([0.2, 0.5]))
    @test !(m.hyper[1].prior isa MvNormalPrior)
    @test_throws ArgumentError MvNormalPrior([0.0, 0.0], [1.0 2.0; 2.0 1.0])
end
