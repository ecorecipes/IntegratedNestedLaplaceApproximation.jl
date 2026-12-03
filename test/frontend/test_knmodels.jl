using IntegratedNestedLaplaceApproximation: KNMODEL_TYPES, OrderedDict, compat_constant_correction, knmodel_eigen,
    knmodel_interaction_eigen, rw1_scaled, besag_scaled

# R-INLA's inla.knmodels (test/reference/R/knmodels.R): the ten Knorr-Held
# interaction types on a 4 × 5 lattice of areas and 10 times, with BYM2
# effects of time and space, bit for bit under INLACompat (the marginal
# likelihoods with the constants R-INLA leaves out of BYM2 added).

function knmodels_golden()
    g = load_golden("knmodels")
    W = sparse(gmatrix(g.inputs.graph))
    m = Int(only(gvec(g.inputs.m)))
    time_graph = spdiagm(1 => ones(m - 1), -1 => ones(m - 1))
    df = (time = Int.(gvec(g.inputs.time)), space = Int.(gvec(g.inputs.space)),
          spacetime = Int.(gvec(g.inputs.spacetime)), y = gvec(g.inputs.y), e = gvec(g.inputs.e))
    return g, W, time_graph, df
end

knmodels_fits(df, W, time_graph, types, numerics) =
    knmodels(@inlaformula(y ~ f(time, BYM2(time_graph)) + f(space, BYM2(W))), df; family = Poisson(), E = :e,
             numerics = numerics, cmin = 0,
             control_st = (time = :time, space = :space, spacetime = :spacetime, graph = W, type = types))

@testset "knmodels: R-INLA's ten interaction types bit for bit" begin
    g, W, time_graph, df = knmodels_golden()
    fits = knmodels_fits(df, W, time_graph, collect(KNMODEL_TYPES), INLACompat())
    @test fits isa OrderedDict && collect(keys(fits)) == collect(KNMODEL_TYPES)
    for (type, r) in fits
        o = g.output[Symbol(type)]
        @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
        test_bit_for_bit(r, o; correction = compat_constant_correction(r.compiled.model, INLACompat()),
                         name = "knmodels")
        names = r.summary_lincomb_derived.name
        @test names == String.(get(o, :lincomb_names, String[]))
        isempty(names) || @test same_lincomb_table(r.summary_lincomb_derived, o.summary_lincomb_derived;
                                                   standalone = STANDALONE_FIT.summary)
    end
    # The names of types 2d and 3d, as 4d's (R-INLA with the fixes, fix/106-knmodels-2d-lincomb-names-collide;
    # the official "lc01", ... repeat when the areas' count has as many digits
    # as the cells').
    @test fits["2d"].summary_lincomb_derived.name[[1, 21]] == ["s01", "st001"]
    @test fits["3d"].summary_lincomb_derived.name[[1, 11]] == ["t01", "st001"]
    # One type is a fit, as in R-INLA; ExactNumerics agrees within a fraction
    # of a posterior sd.
    x = knmodels_fits(df, W, time_graph, "4c", ExactNumerics())
    r = fits["4c"]
    @test x isa INLAResult
    @test all(abs.(x.summary_lincomb_derived.mean .- r.summary_lincomb_derived.mean) .<
              0.1 .* r.summary_lincomb_derived.sd)
end

@testset "knmodels: options" begin
    g, W, time_graph, df = knmodels_golden()
    formula = @inlaformula(y ~ f(time, RW1()) + f(space, Besag(W)))
    fit(st) = knmodels(formula, df; family = Poisson(), E = :e, control_st = st)
    st = (time = :time, space = :space, spacetime = :spacetime, graph = W)
    @test_throws ArgumentError fit(merge(st, (types = "4",)))
    @test_throws ArgumentError fit(merge(st, (type = "5",)))
    @test_throws ArgumentError fit((time = :time, space = :space, spacetime = :spacetime, type = "3"))
    @test_throws ArgumentError knmodels(formula, (; (k => v[1:150] for (k, v) in pairs(df))...); family = Poisson(),
                                        E = :e, control_st = merge(st, (type = "1",)))
    # the added diagonal and the interaction's prior are the given ones
    r = fit(merge(st, (type = "2d", diagonal = 1e-3, precision = PCPrecision(0.5, 0.5))))
    term = r.compiled.model.terms[end]
    Rt = rw1_scaled(10)
    @test term.model.C ≈ kron(Rt, sparse(1.0I, 20, 20)) + 1e-3I
    @test term.model.precision.prior == PCPrecision(0.5, 0.5)
    @test term.rankdef == 20 && term.sumzero
end

@testset "vcat of linear combinations" begin
    a = LinearCombinations("x" => [1.0, 2.0], "u" => [1.0 0.0; 0.0 1.0])
    b = LinearCombinations("u" => sparse([0.0 3.0 4.0]))
    c = vcat(a, b)
    @test c.names == ["lc1", "lc2", "lc0000000001"]
    effects = Dict(c.effects)
    @test Matrix(effects["x"]) == reshape([1.0, 2.0, 0.0], 3, 1)
    @test Matrix(effects["u"]) == [1 0 0; 0 1 0; 0 3 4]
end

# R's random numbers cannot be reproduced; the distribution can: the scaled
# structure matrices' eigenvalues are R's, and the variances of R's draws and
# of ours agree with the exact ones within Monte Carlo error.
@testset "knmodels_sample: R-INLA's distribution" begin
    g, W, _, _ = knmodels_golden()
    s = g.output.sample
    et, es = knmodel_eigen(rw1_scaled(10, INLACompat())), knmodel_eigen(besag_scaled(W, INLACompat()))
    @test sort(et.values; rev = true) ≈ gvec(s.eigenvalues_t) rtol = 1e-12 atol = 1e-12
    @test sort(es.values; rev = true) ≈ gvec(s.eigenvalues_s) rtol = 1e-12 atol = 1e-12
    pinv_diag(λ, V) = (keep = λ .> sqrt(eps()); vec(sum(V[:, keep] .^ 2 ./ λ[keep]'; dims = 2)))
    vt, vs = pinv_diag(et.values, et.vectors), pinv_diag(es.values, es.vectors)
    params = (tau_t = 2, phi_t = 0.6, tau_s = 0.5, phi_s = 0.8, tau_st = 3)
    exact(type) = (time = [(params.phi_t .* vt .+ (1 - params.phi_t)) ./ params.tau_t; vt],
                   space = [(params.phi_s .* vs .+ (1 - params.phi_s)) ./ params.tau_s; vs],
                   spacetime = pinv_diag(knmodel_interaction_eigen(type, et, es)...) ./ params.tau_st)
    zmax(v, ref, N) = maximum(abs.(v ./ ref .- 1) ./ sqrt(2 / (N - 1)))
    rng = Random.MersenneTwister(20261203)
    for type in (2, 4)
        R = s[Symbol("type$type")]
        N = Int(only(gvec(R.N)))
        e = exact(type)
        for part in (:time, :space, :spacetime)
            @test zmax(gvec(R[part]), e[part], N) < 5
        end
        draws = [knmodels_sample(rng, nothing; type = type, eigen_t = et, eigen_s = es, params...).x for _ in 1:N]
        for part in (:time, :space, :spacetime)
            X = reduce(hcat, getproperty.(draws, part))
            @test zmax(vec(var(X; dims = 2)), e[part], N) < 5
        end
    end
    d = knmodels_sample(Random.MersenneTwister(1), W, 10; type = "1", intercept = 2.0)
    @test d.time == repeat(1:10; inner = 20) && d.space == repeat(1:20; outer = 10) && d.spacetime == 1:200
    @test d.x.eta == 2.0 .+ d.x.time[d.time] .+ d.x.space[d.space] .+ d.x.spacetime
    @test_throws ArgumentError knmodels_sample(W, 10; type = 5)
end
