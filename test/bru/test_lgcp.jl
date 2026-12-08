# Integration points (fmesher's fm_int) and log-Gaussian Cox processes
# (inlabru's lgcp) against the goldens of test/reference/R/lgcp.R.

lgcp_golden_mesh(g) = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))

function golden_ips_agree(ips, ref; x = :x, y = :y, rtol = 0.0)
    order = (gint.(ref.block), gvec(ref.x), gvec(ref.y))
    size(ips, 1) == length(order[1]) || return false
    ips.block == order[1] || return false
    return isapprox(ips[!, x], order[2]; rtol, atol = 0.0) && isapprox(ips[!, y], order[3]; rtol, atol = 0.0) &&
           isapprox(ips.weight, gvec(ref.weight); rtol, atol = 0.0)
end

@testset "Polygon membership" begin
    square = Polygon([0 0; 1 0; 1 1; 0 1], [0.25 0.25; 0.25 0.75; 0.75 0.75; 0.75 0.25])
    @test (0.1, 0.5) in square && (0.9, 0.9) in square
    @test !((0.5, 0.5) in square)                    # in the hole
    @test !((1.5, 0.5) in square)
    @test !((0.0, 0.5) in square) && !((0.25, 0.5) in square) && !((1.0, 1.0) in square)   # on the boundary
    closed = Polygon([0 0; 1 0; 0 1; 0 0])
    @test (0.2, 0.2) in closed && !((0.6, 0.6) in closed)
    # in(polygon) as a predicate, as for any collection.
    points = [(0.1, 0.5), (0.5, 0.5), (0.9, 0.9), (1.5, 0.5)]
    @test findall(in(square), points) == [1, 3] == findall(p -> p in square, points)
    @test filter(in(square), points) == points[[1, 3]] && count(in(square), points) == 2
end

@testset "Integration points: 1-D meshes (fm_int)" begin
    g = load_golden("fm_int_1d")
    for c in g.output.cases
        knots, interval = gvec(c.knots), Tuple(gvec(c.interval))
        mesh = only(c.cyclic) ? IntervalMesh(knots; interval, boundary = :cyclic) : IntervalMesh(knots)
        samplers = only(c.sampler_type) == "none" ? nothing :
                   only(c.sampler_type) == "intervals" ? gmatrix(c.samplers) : gvec(c.samplers)
        ips = integration_points(mesh; samplers, method = Symbol(only(c.method)), nsub = gint(c.nsub))
        @testset "$(only(c.name))" begin
            @test ips.x == gvec(c.x)
            @test ips.weight == gvec(c.weight)
            @test ips.block == gint.(c.block)
        end
    end
    # A cyclic mesh's direct rule covers the interval wrapping round from the
    # last knot to the first, as fmesher's does with its fork's fix 005
    # (test/reference/R/fmesher_bugs.R).
    o = load_golden("fmesher_bugs").output.cyclic_direct
    mesh = IntervalMesh(gvec(o.knots); interval = Tuple(gvec(o.interval)), boundary = :cyclic)
    shifted = IntervalMesh(gvec(o.shifted_knots); interval = Tuple(gvec(o.shifted_interval)), boundary = :cyclic)
    direct(mesh, numerics; samplers = nothing) = integration_points(mesh; samplers, method = :direct, nsub = 3, numerics)
    agree(ips, ref) = ips.x == gvec(ref.x) && ips.weight == gvec(ref.weight) && ips.block == gint.(ref.block)
    @test agree(direct(mesh, INLACompat()), o.full)
    @test agree(direct(mesh, INLACompat(); samplers = (3.5, 4.5)), o.wrap)
    @test agree(direct(mesh, INLACompat(); samplers = (1.25, 2.5)), o.inside)
    @test agree(direct(shifted, INLACompat()), o.shifted_full)
    @test sum(direct(mesh, ExactNumerics()).weight) ≈ 4
    @test sum(direct(shifted, ExactNumerics()).weight) ≈ 3.5
    for (s, samplers, g) in ((mesh, nothing, o.full), (mesh, (3.5, 4.5), o.wrap), (mesh, (1.25, 2.5), o.inside),
                             (shifted, nothing, o.shifted_full))
        @test agree(direct(s, ExactNumerics(); samplers), g)
    end
    # An observation model's integration points follow the numerics of the
    # fit: fmesher's last knot interval ends at -0.3 + 1.2, a rounding short
    # of 0.9.
    mesh = IntervalMesh([-0.3, 0.0, 0.4, 0.6]; interval = (-0.3, 0.9), boundary = :cyclic)
    points = DataFrame(x = [-0.2, 0.1, 0.5, 0.8])
    obs = observation(@inlaformula(x ~ _), points; family = :cp, domain = mesh, method = :direct, nsub = 3)
    compat = IntegratedNestedLaplaceApproximation.for_numerics(obs, INLACompat())
    @test compat.E == observation(nothing; family = :cp, data = points, domain = :x => mesh, method = :direct, nsub = 3, numerics = INLACompat()).E
    @test compat.E != obs.E
    fit = inla(@inlaformula(~ Intercept(1)), obs; numerics = INLACompat(), cmin = 0)
    @test fit.summary_fixed == lgcp(@inlaformula(~ Intercept(1)), points; domain = :x => mesh, method = :direct, nsub = 3,
                                    numerics = INLACompat(), cmin = 0).summary_fixed
    # Simpson's rule integrates cubics exactly.
    ips = integration_points(:t => IntervalMesh([0.0, 0.7, 2.0, 3.1]); samplers = (0.2, 2.9))
    @test sum(ips.weight .* ips.t .^ 3) ≈ (2.9^4 - 0.2^4) / 4
end

@testset "Integration points: 2-D meshes (fm_int)" begin
    g = load_golden("fm_int_2d")
    mesh = lgcp_golden_mesh(g)
    ring1, outer2, hole2 = gmatrix(g.inputs.ring1), gmatrix(g.inputs.outer2), gmatrix(g.inputs.hole2)
    polygons = [Polygon(ring1), Polygon(outer2, hole2)]
    full = integration_points(mesh)
    @test golden_ips_agree(full, g.output.full)
    @test full.weight ≈ gvec(g.output.c0) rtol = 1e-14         # the lumped mass matrix
    @test golden_ips_agree(integration_points((:sx, :sy) => mesh; samplers = polygons), g.output.polygons; x = :sx, y = :sy)
    @test golden_ips_agree(integration_points(mesh; method = :direct, nsub = 2), g.output.direct)
    @test golden_ips_agree(integration_points(mesh; samplers = polygons, method = :direct, nsub = 3),
                           g.output.polygons_direct)
end

@testset "Integration points: products (fm_cprod)" begin
    g = load_golden("fm_int_product")
    mesh = lgcp_golden_mesh(g)
    polygons = [Polygon(gmatrix(g.inputs.ring1)), Polygon(gmatrix(g.inputs.outer2), gmatrix(g.inputs.hole2))]
    tmesh = IntervalMesh(gvec(g.inputs.tknots))
    ips = integration_points([(:x, :y) => mesh, :time => tmesh];
                             samplers = [(:x, :y) => polygons, :time => [(0, 1.5), (1.5, 3)]])
    @test golden_ips_agree(ips, g.output)
    @test ips.time == gvec(g.output.time)
    # Discrete domains: unit weights, one block per sampled value.
    d = integration_points([:g => ["a", "b", "c"], :t => tmesh]; samplers = [:g => ["c", "a", "z"]])
    @test size(d, 1) == 2 * 7 && sort(unique(d.g)) == ["a", "c"] && sum(d.weight) ≈ 6
    @test d.block == repeat([1, 2], inner = 7)
end

@testset "Integration points: line samplers (fm_int)" begin
    split = IntegratedNestedLaplaceApproximation.split_at_edges
    square = TriangleMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0; 0.5 0.5], [1 2 5; 2 3 5; 3 4 5; 4 1 5])
    pieces = split(square, [((0.1, 0.3), (0.9, 0.35)), ((-0.5, 0.5), (0.4, 0.5)), ((0.2, 0.25), (0.3, 0.2))])
    @test [p.origin for p in pieces] == [1, 1, 1, 3, 3]       # a segment leaving the mesh is dropped
    @test [p.triangle for p in pieces] == [4, 1, 2, 4, 1]
    @test sum(hypot((p.finish .- p.start)...) for p in pieces if p.origin == 1) ≈ hypot(0.8, 0.05) rtol = 1e-15
    @test pieces[1].finish[1] == pieces[1].finish[2]          # on the diagonal edge

    # fmesher's points, bit for bit and in its order (LINESTRING features
    # before MULTILINESTRINGs).
    g = load_golden("fm_int_lines")
    inp, o = g.inputs, g.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    features = [[Polyline(gmatrix(l)) for l in inp.lines]; Polyline(gmatrix(inp.part1), gmatrix(inp.part2));
                Polyline(gmatrix(inp.outside))]
    samplers = (geometry = features, weight = gvec(inp.weight))
    frame(r) = (df = DataFrame(x = gvec(r.x), y = gvec(r.y), weight = gvec(r.weight), block = Int.(gvec(r.block)));
                haskey(r, :distance) && (df.distance = gvec(r.distance)); df)
    @test integration_points((:x, :y) => mesh; samplers, method = :direct) == frame(o.direct)
    # R's lengths rowSums((ep - sp)^2)^0.5, through the C library's pow.
    @test integration_points((:x, :y) => mesh; samplers, method = :direct, numerics = INLACompat()) == frame(o.direct)
    @test integration_points((:x, :y) => mesh; samplers = features) == frame(o.unweighted)
    # Sampler weights scale the projected weights, as inlabru's list domains
    # do (fm_int_multi_sampler): bit for bit there, within an ulp of fmesher's
    # single-mesh rule, which scales before projecting.
    stable = integration_points((:x, :y) => mesh; samplers)
    reference = frame(o.stable)
    @test stable.x == reference.x && stable.y == reference.y && stable.block == reference.block
    @test stable.weight ≈ reference.weight rtol = 1e-15
    product = integration_points([(:x, :y) => mesh, :distance => IntervalMesh(gvec(inp.distance_knots))];
                                 samplers = [(:x, :y) => samplers])
    columns = [:block, :x, :y, :distance, :weight]
    @test sort(product[:, columns], columns) == sort(frame(o.product)[:, columns], columns)

    # Polygon weights scale each block too.
    polygons = [Polygon([2.0 2.0; 6.0 2.0; 6.0 6.0; 2.0 6.0]), Polygon([5.0 5.0; 9.0 5.0; 9.0 9.0])]
    plain = integration_points((:x, :y) => mesh; samplers = polygons)
    weighted = integration_points((:x, :y) => mesh; samplers = (geometry = polygons, weight = [2.0, 0.5]))
    @test weighted.weight == plain.weight .* [2.0, 0.5][plain.block]
end

@testset "Integration points: point and mixed samplers (fm_int)" begin
    # fmesher's points, bit for bit: points as they are (even outside the
    # mesh), and mixed geometry types integrated one type at a time.
    g = load_golden("fm_int_points")
    inp, o = g.inputs, g.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    frame(r) = (df = DataFrame(x = gvec(r.x), y = gvec(r.y), weight = gvec(r.weight), block = Int.(gvec(r.block)));
                haskey(r, :distance) && (df.distance = gvec(r.distance)); df)
    xy = gmatrix(inp.points)
    point(i) = (xy[i, 1], xy[i, 2])
    outside = Tuple(gvec(inp.outside))
    multipoints = [MultiPoint(gmatrix(inp.mp1)), MultiPoint(gmatrix(inp.mp2))]
    points = (geometry = [point(1), point(2), point(3), point(4), outside], weight = gvec(inp.point_weight))
    @test integration_points((:x, :y) => mesh; samplers = points) == frame(o.points)
    @test integration_points((:x, :y) => mesh; samplers = (geometry = multipoints, weight = gvec(inp.multipoint_weight))) ==
          frame(o.multipoints)
    mixed = Any[point(1), multipoints[1], Polygon(gmatrix(inp.square)), point(2), Polyline(gmatrix(inp.line)),
                Polyline(gmatrix(inp.part1), gmatrix(inp.part2)), outside, multipoints[2], point(3)]
    @test integration_points((:x, :y) => mesh; samplers = mixed, method = :direct) == frame(o.mixed_direct)
    @test integration_points((:x, :y) => mesh; samplers = mixed) == frame(o.mixed_stable)
    # inlabru's path: a list domain, sampler weights applied after projection.
    weighted = (geometry = mixed, weight = gvec(inp.mixed_weight))
    @test integration_points([(:x, :y) => mesh]; samplers = [(:x, :y) => weighted]) == frame(o.mixed_list)
    distance = IntervalMesh(gvec(inp.distance_knots))
    product = integration_points([(:x, :y) => mesh, :distance => distance]; samplers = [(:x, :y) => weighted])
    @test product == frame(o.product)[:, [:x, :y, :distance, :weight, :block]]
end

@testset "Integration points: samplers over several domains (fm_int)" begin
    # A table whose rows sample space (geometry) and time together, crossed
    # block by block; bit for bit with fmesher, rows in its order.
    g = load_golden("fm_int_multi")
    inp, o = g.inputs, g.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    tmesh = IntervalMesh(gvec(inp.time_knots))
    intervals = gmatrix(inp.intervals)
    geometry = [Polygon(gmatrix(inp.square1)), Polygon(gmatrix(inp.square2)), Polyline(gmatrix(inp.line))]
    samplers = (effort = gvec(inp.effort), weight = gvec(inp.weight), geometry,
                time = [(intervals[i, 1], intervals[i, 2]) for i in 1:3])
    function frame(r)
        df = DataFrame(x = gvec(r.x), y = gvec(r.y))
        for k in (:time, :g, :effort)
            haskey(r, k) && (df[!, k] = gvec(r[k]))
        end
        df.weight = gvec(r.weight)
        df.block = Int.(gvec(r.block))
        return df
    end
    agrees(ours, r) = (ref = frame(r); ours[:, propertynames(ref)] == ref && issetequal(propertynames(ours), propertynames(ref)))
    domain = [(:x, :y) => mesh, :time => tmesh]
    @test agrees(integration_points(domain; samplers), o.intervals)
    @test agrees(integration_points(domain; samplers = merge(samplers, (time = gvec(inp.times),))), o.points)
    domain3 = [domain; :g => [1, 2, 3]]
    @test agrees(integration_points(domain3; samplers), o.whole)
    @test agrees(integration_points(domain3; samplers = [:g => [3, 1], samplers]), o.named)
    @test_throws ArgumentError integration_points(domain; samplers = (depth = [1.0],))

    # inlabru's space-time LGCP with such samplers; their extra column is
    # missing at the points.
    g = load_golden("lgcp_multi")
    inp, o = g.inputs, g.output
    windows = gmatrix(inp.windows)
    survey = (effort = gvec(inp.effort), weight = gvec(inp.weight),
              geometry = [Polygon(gmatrix(inp.square1)), Polygon(gmatrix(inp.square2)), Polygon(gmatrix(inp.square3))],
              time = [(windows[i, 1], windows[i, 2]) for i in 1:3])
    points = DataFrame(x = gvec(inp.x), y = gvec(inp.y), time = gvec(inp.time))
    fit = lgcp(@inlaformula(~ Intercept(1) + beta_t(time)), points; domain, samplers = survey, numerics = INLACompat(),
               cmin = 0)
    # inlabru's fit bit for bit: its stack, xpoisson in R-INLA's arithmetic.
    @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(2e-07, 3e-08)))
end

@testset "Poisson-process likelihood (xpoisson)" begin
    ℓ = Likelihood(XPoisson)
    @test loglik(ℓ, 2.5, 0.3, Float64[], (E = 0.0,)) ≈ 2.5 * 0.3 - log(2)          # E = 0 keeps y·η
    @test loglik(ℓ, 0.0, 0.3, Float64[], (E = 2.0,)) ≈ -2 * exp(0.3)
    @test loglik(ℓ, 3.0, 0.3, Float64[], (E = 2.0,)) ≈ 3 * log(2 * exp(0.3)) - 2 * exp(0.3) - log(6)   # the Poisson pmf
    # Under INLACompat, R-INLA's Poisson log-likelihood, which R-INLA evaluates
    # xpoisson with, in its arithmetic.
    for (y, E) in ((3.0, 2.0), (0.0, 0.7), (2.5, 0.0))
        @test loglik(ℓ, y, 0.3, Float64[], (E = E,), INLACompat()) ==
              loglik(Likelihood(Poisson), y, 0.3, Float64[], (E = E,), INLACompat())
    end
end

@testset "inlabru goldens: lgcp" begin
    g = load_golden("lgcp_1d")
    o = g.output
    df = DataFrame(x = gvec(g.inputs.x))
    mesh = IntervalMesh(gvec(g.inputs.knots))
    effects = @inlaformula(~ Intercept(1) + beta(x))
    fit = lgcp(effects, df; domain = :x => mesh, numerics = INLACompat(), cmin = 0)
    @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test fit.summary_fixed.name == String.(o.names_fixed)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(1e-12, 1e-12)))
    # The same model as an observation model, and in one formula whose
    # left-hand side names the domain.
    obs = observation(@inlaformula(x ~ Intercept + beta), df; family = :cp, domain = mesh)
    fit2 = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    @test fit2.summary_fixed.mean == fit.summary_fixed.mean
    fit3 = inla(@inlaformula(x ~ beta(x)), df; family = :cp, domain = mesh, numerics = INLACompat(), cmin = 0)
    @test fit3.summary_fixed == fit.summary_fixed

    # The compressed likelihood (inlabru's bru_compress_cp), unweighted and
    # with point weights. Its predictor is linear, but inlabru's is not
    # row-wise, so inlabru iterates (three INLA runs), as INLACompat does,
    # bit for bit; ExactNumerics fits it by one run.
    g = load_golden("lgcp_1d_compressed")
    @test gvec(g.inputs.x) == df.x
    points = DataFrame(x = df.x, w = gvec(g.inputs.w))
    for (case, weights) in ((:unweighted, 1.0), (:weighted, :w))
        o = g.output[case]
        fitc = lgcp(effects, points; domain = :x => mesh, weights, compress = true, numerics = INLACompat(), cmin = 0)
        TEST_GPL && @test length(fitc.iterations.states) == gint(o.bru.n_inla) == 3   # inlabru iterates it
        @test length(fitc.iterations.model.observation_blocks[1].y) == 1 + size(integration_points(:x => mesh), 1)
        @test isempty(bru_mismatches(fitc, o; tol = bru_tol(1e-06, 3e-07)))
        @test length(lgcp(effects, points; domain = :x => mesh, weights, compress = true, cmin = 0).iterations.states) == 1
    end
    # The same posterior as the full likelihood; the marginal likelihood
    # differs by log N!.
    fitc = inla(effects, observation(@inlaformula(x ~ Intercept + beta), df; family = :cp, domain = mesh, compress = true);
                cmin = 0)
    fit0 = lgcp(effects, df; domain = :x => mesh, cmin = 0)
    @test fitc.summary_fixed.mean ≈ fit0.summary_fixed.mean rtol = 1e-7
    @test fitc.summary_fixed.sd ≈ fit0.summary_fixed.sd rtol = 1e-7
    @test fitc.mlik.integration ≈ fit0.mlik.integration - sum(log, 1:size(df, 1)) atol = 1e-7
    # One row per block with points, its count the response and its average
    # of the weighted predictor the predictor; then the integration points.
    obs = observation(nothing; family = :cp, data = (x = [0.5, 1.5, 2.5], block = [1, 3, 3]), ips = (x = [0.0, 1.0], weight = [0.5, 0.25]),
                      weights = [1.0, 2.0, 4.0], compress = true)
    @test obs.response == [1.0, 2.0, 0.0, 0.0] && obs.E == [0.0, 0.0, 0.5, 0.25]
    @test obs.aggregation.block == [1, 2, 2, 3, 4] && obs.aggregation.weights == [1.0, 1.0, 2.0, 1.0, 1.0]

    g = load_golden("lgcp_1d_spde")
    o = g.output
    df = DataFrame(x = gvec(g.inputs.x))
    mesh = IntervalMesh(gvec(g.inputs.knots))
    spde = spde2_pcmatern(mesh; prior_range = Tuple(gvec(g.inputs.prior_range)), prior_sigma = Tuple(gvec(g.inputs.prior_sigma)))
    fit = lgcp(@inlaformula(~ Intercept(1) + field(x, spde)), df; domain = :x => mesh,
               samplers = gmatrix(g.inputs.samplers), numerics = INLACompat(), cmin = 0)
    # At one configuration near the long-range end (θ ≈ (8.23, 1.10)) R-INLA's
    # Newton iterations diverge and its trust region gives a low value, so that
    # the point is early-stopped; with the spde2 model in R-INLA's arithmetic
    # ours do so too. The fit is inlabru's bit for bit, the field's IDs
    # (0, …, n - 1) included. Without the companion the optimiser stops
    # elsewhere on the flat range (67 ± 102 on [0, 10]), and the field's upper
    # quantiles, mixtures over configurations that reach far along it, move by
    # up to 0.2 sds.
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.6, 0.02)))

    g = load_golden("lgcp_2d")
    o = g.output
    mesh = lgcp_golden_mesh(g)
    df = DataFrame(sx = gvec(g.inputs.sx), sy = gvec(g.inputs.sy))
    spde = spde2_pcmatern(mesh; prior_range = Tuple(gvec(g.inputs.prior_range)), prior_sigma = Tuple(gvec(g.inputs.prior_sigma)))
    fit = lgcp(@inlaformula(~ Intercept(1) + field((sx, sy), spde)), df; domain = (:sx, :sy) => mesh,
               samplers = Polygon(gmatrix(g.inputs.ring1)), numerics = INLACompat(), cmin = 0)
    # fmesher's integration points and projector, inlabru's stack: bit for bit.
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.1, 0.01)))
end

@testset "inlabru goldens: group-CPO by block and point-process criteria" begin
    # 1-D LGCPs on four sampler blocks with control_gcpo (type_cv = :joint):
    # each block's rows (points and integration points; a compressed model's
    # rows of counts) are each other's friends, and so R-INLA's groups.
    g = load_golden("bru_diagnostics_lgcp")
    o = g.output
    mesh, samplers = IntervalMesh(gvec(g.inputs.knots)), gmatrix(g.inputs.samplers)
    points = DataFrame(x = gvec(g.inputs.x), block = Int.(gvec(g.inputs.block)))
    fitted(effects; kwargs...) = lgcp(effects, points; domain = :x => mesh, samplers, control_gcpo = (type_cv = :joint,),
                                      numerics = INLACompat(), cmin = 0, dic = true, waic = true, kwargs...)
    fit_a = fitted(@inlaformula(~ Intercept(1)))
    fit_ac = fitted(@inlaformula(~ Intercept(1)); compress = true)
    fit_b = fitted(@inlaformula(~ Intercept(1) + beta(x)))
    for (fit, r, gcpo) in ((fit_a, o.fit_a, o.gcpo_a), (fit_ac, o.fit_ac, o.gcpo_ac), (fit_b, o.fit_b, o.gcpo_b))
        @test isempty(bru_mismatches(fit, r; tol = bru_tol(2e-7, 6e-8)))
        @test [gr.idx for gr in fit.gcpo.groups] == [Int.(gvec(gr.idx)) for gr in r.gcpo.groups]
        @test Float64.(fit.gcpo.gcpo) ≈ gvec(gcpo) rtol = parity(1e-13, 1.4e-6)
    end
    # One score per block, the mean of its rows'.
    b = block_gcpo(fit_a)
    @test b.observation == fill("lhood1", 4) && b.block == Int.(gvec(o.block_a))
    @test b.gcpo ≈ gvec(o.block_gcpo_a) rtol = parity(1e-13, 1.4e-6)
    @test block_gcpo(fit_ac).gcpo ≈ gvec(o.block_ac) rtol = parity(1e-13, 1.4e-6)
    table = gcpo_table("A" => fit_a, "B" => fit_b)
    @test names(table) == ["observation", "block", "A", "B"] && table.block == gint.(o.table.data.block)
    @test table.A ≈ gvec(o.table.data.A) rtol = parity(1e-13, 1.4e-6)
    @test table.B ≈ gvec(o.table.data.B) rtol = parity(1e-13, 1.4e-6)
    @test_throws ArgumentError gcpo_table("A" => fit_a)

    # lgcp_ic: R-INLA's criteria (INLA rows) are inlabru's; the Monte Carlo
    # ones within their standard errors of inlabru's.
    ic_a = lgcp_ic(Random.Xoshiro(1), fit_a, points, @inlaformula(~ Intercept); domain = :x => mesh, samplers)
    ic_b = lgcp_ic(Random.Xoshiro(2), fit_b, points, @inlaformula(~ Intercept + beta); domain = :x => mesh, samplers)
    @test names(ic_b) == String.(o.ic_b.columns) && ic_b.Criterion == String.(o.ic_b.data.Criterion) &&
          ic_b.Method == String.(o.ic_b.data.Method)
    exact = ic_b.Method .== "INLA"
    for (ic, r) in ((ic_a, o.ic_a.data), (ic_b, o.ic_b.data)), c in ("lppd", "p_eff", "IC")
        R = gvec(r[Symbol(c)])[exact]
        @test all(abs.(Float64.(ic[exact, c]) .- R) .<= parity(0.0, 7e-8) .* (1 .+ abs.(R)))
    end
    # An intercept takes its value at every point (official inlabru 2.15 gives
    # NaN, for which the inlabru fork's fix 015 gives values).
    for (ic, R) in ((ic_a, o.ic_a.data), (ic_b, o.ic_b.data))
        @test all(isfinite, ic.IC)
        @test all(abs.(ic.IC[.!exact] .- gvec(R.IC)[.!exact]) .<=
                  4 .* hypot.(ic[.!exact, "IC.std_err"], gvec(R[Symbol("IC.std_err")])[.!exact]))
    end
    delta = delta_ic("A" => ic_a, "B" => ic_b)
    rows = delta.Method .== "INLA"
    R = o.delta.data
    Rrows = String.(R.Method) .== "INLA"
    @test delta.Criterion[rows] == String.(R.Criterion)[Rrows] && delta.Model[rows] == String.(R.Model)[Rrows]
    @test all(abs.(delta.Delta_IC[rows] .- gvec(R.Delta_IC)[Rrows]) .<= parity(0.0, 7e-7))
end

@testset "inlabru goldens: distance sampling" begin
    # Detections from both sides of transects with half-normal detection:
    # integration over the lines crossed with the distance.
    g = load_golden("lgcp_distance")
    inp, o = g.inputs, g.output
    mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
    transects = [Polyline(gmatrix(l)) for l in inp.lines]
    detections = DataFrame(x = gvec(inp.x), y = gvec(inp.y), distance = gvec(inp.distance))
    domain = [(:x, :y) => mesh, :distance => IntervalMesh(gvec(inp.distance_knots))]
    obs = observation(@inlaformula(_ ~ Intercept - 0.5 * (distance / exp(lsig))^2 + log(2)), detections; family = :cp,
                      domain = domain, samplers = [(:x, :y) => transects])
    fit = inla(@inlaformula(~ Intercept(1) + lsig(1)), obs; numerics = INLACompat(), cmin = 0)
    # inlabru's six INLA runs bit for bit. The model has no hyperparameters,
    # so R-INLA starts each warm-started run from zeros: it reads control.mode's
    # x only together with a θ.
    @test fit.iterations.converged
    TEST_GPL && @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(2e-05, 1e-05)))
end

@testset "Simulating Poisson processes (lgcp_sample)" begin
    rng = Random.Xoshiro(11)
    # 1-D, constant intensity 20 on [0, 5]: counts are Poisson(100).
    mesh1 = IntervalMesh(0:0.5:5)
    counts = [size(lgcp_sample(rng, mesh1, fill(log(20.0), 11)), 1) for _ in 1:400]
    @test abs(mean(counts) - 100) < 4 * sqrt(100 / 400)
    pts = lgcp_sample(rng, mesh1, collect(range(1.0, 3.0; length = 11)); samplers = (1.0, 2.0))
    @test all(1 .<= pts.x .<= 2) && issorted(pts.x)
    # 2-D, varying intensity: the mean count is the integral of exp(ℓ).
    g = load_golden("fm_int_2d")
    mesh = lgcp_golden_mesh(g)
    ℓ = 3 .+ mesh.vertices[:, 1] .- mesh.vertices[:, 2] .^ 2
    ips = integration_points(mesh; method = :direct, nsub = 20)
    expected = sum(ips.weight .* exp.(basis(mesh, hcat(ips.x, ips.y)) * ℓ))
    counts = [size(lgcp_sample(rng, mesh, ℓ), 1) for _ in 1:200]
    @test abs(mean(counts) - expected) < 4 * sqrt(expected / 200)
    poly = Polygon(gmatrix(g.inputs.ring1))
    inside = lgcp_sample(rng, mesh, ℓ; samplers = poly, names = (:sx, :sy))
    @test all((x, y) in poly for (x, y) in zip(inside.sx, inside.sy))
    # Fitting a simulated pattern recovers its log-linear intensity.
    mesh1 = IntervalMesh(0:0.25:10)
    truth = 1.0 .+ 0.3 .* mesh1.knots
    points = lgcp_sample(rng, mesh1, truth)
    fit = lgcp(@inlaformula(~ Intercept(1) + beta(x)), points; domain = :x => mesh1)
    est, sd = fit.summary_fixed.mean, fit.summary_fixed.sd
    @test all(abs.(est .- [1.0, 0.3]) .< 4 .* sd)
end

@testset "Simulating Poisson processes on the sphere (lgcp_sample)" begin
    rng = Random.Xoshiro(17)
    mesh = globe_mesh(4; radius = 2.0)
    nv = size(mesh.vertices, 1)
    # Intensity 5 per unit area of the mesh's sphere (radius 2): Poisson(80π)
    # points on it, uniform, by either strategy.
    expected = 4π * 2.0^2 * 5
    for strategy in (:triangulated, :spherical)
        counts = [size(lgcp_sample(rng, mesh, fill(log(5.0), nv); strategy), 1) for _ in 1:100]
        @test abs(mean(counts) - expected) < 4 * sqrt(expected / 100)
    end
    many = lgcp_sample(rng, mesh, fill(log(200.0), nv))
    radii = sqrt.(many.x .^ 2 .+ many.y .^ 2 .+ many.z .^ 2)
    @test all(r -> isapprox(r, 2.0; rtol = 1e-12), radii)
    @test abs(mean(many.z .> 1.0) - 0.25) < 0.02 && abs(mean(many.z)) < 0.06     # a cap of a quarter of the area
    # Per unit area of a unit sphere (R = 1): a quarter of the points.
    counts = [size(lgcp_sample(rng, mesh, fill(log(5.0), nv); R = 1), 1) for _ in 1:100]
    @test abs(mean(counts) - expected / 4) < 4 * sqrt(expected / 4 / 100)
    # A varying intensity: the mean count is its integral.
    ℓ = 2 .+ 0.5 .* mesh.vertices[:, 3]
    ips = integration_points(mesh; method = :direct, nsub = 20)
    integral = sum(ips.weight .* exp.(basis(mesh, Matrix(ips[!, [:x, :y, :z]])) * ℓ))
    counts = [size(lgcp_sample(rng, mesh, ℓ), 1) for _ in 1:100]
    @test abs(mean(counts) - integral) < 4 * sqrt(integral / 100) + 0.005 * integral
    # A polygon sampler in longitude and latitude, bounded by the equator and
    # two meridians.
    box = Polygon([0 0; 90 0; 90 60; 0 60])
    inside = lgcp_sample(rng, mesh, fill(log(50.0), nv); samplers = box)
    @test size(inside, 1) > 0 && all(0 .< atand.(inside.y, inside.x) .< 90) && all(inside.z .> 0)
    @test_throws ArgumentError lgcp_sample(rng, mesh, fill(0.0, nv); strategy = :rectangle)
end

@testset "inlabru's goodness-of-fit and plot-sampling tools" begin
    rng = Random.Xoshiro(23)
    # bincount: with a constant intensity, a bin's count is binomial with the
    # bin's share of the length, whatever the sample.
    mesh = IntervalMesh(0:0.5:10)
    points = lgcp_sample(rng, mesh, fill(log(3.0), 21))
    fit = lgcp(@inlaformula(~ Intercept(1)), points; domain = :x => mesh)
    breaks = [0.0, 2.0, 3.5, 7.0, 10.0]
    bc = bincount(rng, fit, @inlaformula(~ exp(Intercept)), points.x, breaks; n = 20)
    nobs = size(points, 1)
    @test bc.mid == [1.0, 2.75, 5.25, 8.5] && bc.width == diff(breaks)
    @test bc.counts == [count(x -> (k == 1 ? breaks[1] <= x : breaks[k] < x) && x <= breaks[k + 1], points.x) for k in 1:4]
    for (column, p) in (("q0.025", 0.025), ("q0.5", 0.5), ("q0.975", 0.975))
        @test bc[!, column] == [quantile(Binomial(nobs, w / 10), p) for w in bc.width]
    end
    @test bc.inside == (bc[!, "q0.025"] .<= bc.counts .<= bc[!, "q0.975"])
    # devel_cvmeasure: the covariance and correlation of two parts from the
    # sds of their sum and of each.
    joint, a, b = DataFrame(sd = [2.0, 3.0]), DataFrame(sd = [1.0, 1.0]), DataFrame(sd = [1.0, 1.0])
    cv = devel_cvmeasure(joint, a, b)
    @test cv.cov == [1.0, 3.5] && isequal(cv.cor, [1.0, missing]) && cv[!, "var.joint"] == [4.0, 9.0]
    m = IntervalMesh(0:1:4)
    flat(s) = DataFrame(sd = fill(s, 5))
    whole = devel_cvmeasure(flat(2.0), flat(1.5), flat(1.0); samplers = (0.0, 4.0), mesh = m)
    @test whole[!, "var.joint"] ≈ [4.0] && whole.var1 ≈ [2.25] && whole.var2 ≈ [1.0]
    @test whole.cor ≈ [(4.0 - 2.25 - 1.0) / (2 * sqrt(2.25))]
    # point2count and plotsample.
    plots = [Polygon([0 0; 2 0; 2 2; 0 2]), Polygon([5 5; 6 5; 6 6; 5 6])]
    pts = DataFrame(x = [1.0, 1.5, 5.5, 9.0], y = [1.0, 0.5, 5.5, 9.0])
    @test point2count(plots, pts) == DataFrame(n = [2, 1], area = [4.0, 1.0], x = [1.0, 5.5], y = [1.0, 5.5])
    region = Polygon([0 0; 10 0; 10 10; 0 10])
    cloud = DataFrame(x = 10 .* rand(rng, 400), y = 10 .* rand(rng, 400))
    sample = plotsample(rng, cloud, region; x_ppn = 0.4, y_ppn = 0.4)
    @test !isempty(sample.plots) && all(p -> all(0 .<= first(p.rings) .<= 10), sample.plots)
    counts = point2count(sample.plots, sample.dets)
    @test sum(counts.n) == size(sample.dets, 1) && all(counts.area .<= (10 / 12)^2 + 1e-12)
    @test all(any((x, y) in p for p in sample.plots) for (x, y) in zip(sample.dets.x, sample.dets.y))
end

# A ring as a canonical vertex matrix (open, counter-clockwise, from its
# lowest point by x, then y), and a piece's rings in a canonical order.
function canonical_ring(R::AbstractMatrix)
    M = Matrix{Float64}(R)
    size(M, 1) > 1 && M[1, :] == M[end, :] && (M = M[1:(end - 1), :])
    IntegratedNestedLaplaceApproximation.ring_area2(M) < 0 && (M = M[end:-1:1, :])
    return circshift(M, (1 - argmin([(M[i, 1], M[i, 2]) for i in axes(M, 1)]), 0))
end
canonical_rings(rings) = sort(canonical_ring.(rings); by = R -> (R[1, 1], R[1, 2], size(R, 1)))

# The pieces as sf's: the rings of GEOS's overlay bit for bit (up to their
# order, first points and orientation), as many polygons, and the areas.
function same_pieces(ours::AbstractVector{Polygon}, r)
    length(ours) == length(r.rings) || return false
    for (p, rings, type) in zip(ours, r.rings, r.type)
        canonical_rings(p.rings) == canonical_rings(gmatrix.(rings)) || return false
        outer = count(R -> IntegratedNestedLaplaceApproximation.ring_area2(R) > 0, p.rings)
        (outer > 1) == (type == "MULTIPOLYGON") || return false
    end
    areas = [sum(IntegratedNestedLaplaceApproximation.ring_area2, p.rings) / 2 for p in ours]
    return all(abs.(areas .- gvec(r.area)) .<= 1e-13)
end

@testset "inlabru goldens: cross-validation partitions (cv_partition, cv_hex)" begin
    INLA = IntegratedNestedLaplaceApproximation
    g = load_golden("bru_cv_partition")
    samplers = [Polygon([gmatrix(r) for r in s]) for s in g.inputs.samplers]
    compat = INLACompat()
    area(p) = sum(INLA.ring_area2, p.rings) / 2
    # The hull's extent: fmesher's bit for bit with INLACompatGPL.
    extent_tol = parity(0.0, 1e-12)
    for (name, c) in pairs(g.output.partitions)
        a = c.args
        chess = haskey(a, :chess) ? only(a.chess) : true
        # The grid arguments given (the inlabru fork's fix 019: terra's
        # defaults for the others, a resolution before nrows and ncols).
        grid_value(k) = k == :resolution ? (length(a[k]) == 1 ? gscalar(a[k]) : Tuple(gvec(a[k]))) : gint(a[k])
        grid = (; (k => grid_value(k) for k in (:nrows, :ncols, :resolution) if haskey(a, k))...)
        hull = haskey(a, :convex) ? (; convex = gscalar(a.convex)) : (;)
        extent = Tuple(gvec(c.extent))
        @test all(abs.(INLA.hull_extent(samplers, compat; hull...) .- extent) .<= extent_tol)
        # On R's extent, terra's cells bit for bit, cut as sf and terra cut them.
        nr, nc = Int.(c.dim)
        cells, colours = INLA.partition_cells(extent..., nr, nc; chess)
        @test cells == [gmatrix(R)[1:4, :] for R in c.cells]
        pieces = INLA.grid_cells_cut(cells, samplers; by_sampler = chess)
        if chess
            @test colours == Int.(c.colours)
            for (part, value) in ((:white, 1), (:black, 0))
                @test same_pieces([p for (i, _, p) in pieces if colours[i] == value], c[part])
            end
        else
            @test same_pieces([p for (_, _, p) in pieces], c.pieces)
        end
        # The whole partition: inlabru's with INLACompatGPL.
        result = cv_partition(samplers; chess, numerics = compat, grid..., hull...)
        parts = chess ? (result.white, result.black) : (result,)
        if TEST_GPL
            if chess
                @test result.white.chess == Int.(c.white.chess) && result.black.chess == Int.(c.black.chess)
                @test same_pieces(result.white.geometry, c.white) && same_pieces(result.black.geometry, c.black)
            else
                @test names(result) == ["geometry"] && same_pieces(result.geometry, c.pieces)
            end
        end
        # The pieces partition the samplers.
        @test sum(sum(area, t.geometry) for t in parts) ≈ sum(p -> area(Polygon(INLA.oriented_rings(p))), samplers) rtol = 1e-12
    end
    # cv_hex's hull (convex = -0.01) warns of its lattice's resolution, as fmesher's does.
    coarse = (:warn, r"too small for the hull's radii")
    for (name, c) in pairs(g.output.hex)
        extent = Tuple(gvec(c.extent))
        box = @test_logs coarse match_mode = :any INLA.hull_extent(samplers, compat; convex = -0.01)
        @test all(abs.(box .- extent) .<= extent_tol)
        # On R's extent, sf's hexagons bit for bit, inlabru's groups of them,
        # and the hexagons cut as sf cuts them.
        hexagons, columns = INLA.hexagon_grid(extent..., gscalar(c.cellsize))
        @test hexagons == [gmatrix(H)[1:6, :] for H in c.hexagons]
        @test INLA.column_groups(columns, gint(c.n_group)) == Int.(c.groups)
        pieces = INLA.grid_cells_cut(hexagons, samplers; by_sampler = true)
        @test same_pieces([p for (_, _, p) in pieces], c.pieces)
        result = @test_logs coarse match_mode = :any cv_hex(samplers; cellsize = gscalar(c.cellsize),
                                                             n_group = gint(c.n_group), numerics = compat)
        TEST_GPL && @test result.group == Int.(c.pieces.group) && same_pieces(result.geometry, c.pieces)
    end
    # As inlabru with its fork's fix 019 (official inlabru fails here): each
    # of nrows and ncols not given is 10, terra's default, and a resolution
    # takes precedence over them.
    rings(t) = [p.rings for p in t.geometry]
    same(a, b) = rings(a) == rings(b)
    @test same(cv_partition(samplers; chess = false), cv_partition(samplers; nrows = 10, ncols = 10, chess = false))
    @test same(cv_partition(samplers; nrows = 2, chess = false), cv_partition(samplers; nrows = 2, ncols = 10, chess = false))
    @test same(cv_partition(samplers; ncols = 3, chess = false), cv_partition(samplers; nrows = 10, ncols = 3, chess = false))
    with, without = cv_partition(samplers; resolution = 0.5, nrows = 2), cv_partition(samplers; resolution = 0.5)
    @test same(with.white, without.white) && same(with.black, without.black)
    @test_throws ArgumentError cv_partition(samplers; resolution = 0.0)
    @test_throws ArgumentError cv_partition(samplers; nrows = 0)
end

@testset "Cutting polygons to convex cells (cv_partition's pieces)" begin
    INLA = IntegratedNestedLaplaceApproximation
    area(p) = sum(INLA.ring_area2, p.rings) / 2
    outer(p) = count(R -> INLA.ring_area2(R) > 0, p.rings)
    cell = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
    cut(polygon) = [p for (_, _, p) in INLA.grid_cells_cut([cell], [polygon]; by_sampler = true)]
    big = [-1.0 -1.0; 2.0 -1.0; 2.0 2.0; -1.0 2.0]
    # A U whose arms the cell cuts off: two polygons (sf's multipolygon).
    u = only(cut(Polygon([0.2 -1; 0.8 -1; 0.8 2; 0.6 2; 0.6 -0.5; 0.4 -0.5; 0.4 2; 0.2 2])))
    @test length(u.rings) == 2 && outer(u) == 2 && area(u) ≈ 0.4
    # A hole that the cell's side cuts: one ring, round the cell and into the hole.
    bitten = only(cut(Polygon(big, [0.8 0.4; 1.5 0.4; 1.5 0.6; 0.8 0.6])))
    @test length(bitten.rings) == 1 && area(bitten) ≈ 0.96
    # The cell inside the polygon, round a hole, and inside a hole.
    @test only(cut(Polygon(big))).rings == [cell]
    around = only(cut(Polygon(big, [0.4 0.4; 0.6 0.4; 0.6 0.6; 0.4 0.6])))
    @test length(around.rings) == 2 && outer(around) == 1 && area(around) ≈ 0.96
    @test isempty(cut(Polygon(big, [-0.5 -0.5; 1.5 -0.5; 1.5 1.5; -0.5 1.5])))
    # Vertices on the cell's sides: the ring cut on its own (the same region).
    diamond = only(cut(Polygon([0.5 0.0; 1.5 0.5; 0.5 1.0; -0.5 0.5])))
    @test area(diamond) ≈ 0.75
end
