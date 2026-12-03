# The models of the LGCP and aggregation goldens as test/bru/test_lgcp.jl and
# test_bru.jl fit them, for stack_compare.jl and trace_case.jl.
using IntegratedNestedLaplaceApproximation: for_numerics, effect_components, Polygon, Polyline
const C = INLACompat()
golden_column(v) = [isnan(x) ? missing : x for x in gvec(v)]
lgcp_golden_mesh(g) = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))

function port_case(name)
    if name == "lgcp_1d"
        g = load_golden(name)
        df = DataFrame(x = gvec(g.inputs.x))
        mesh = IntervalMesh(gvec(g.inputs.knots))
        return g, @inlaformula(~ Intercept(1) + beta(x)), [observation(nothing; family = :cp, data = df, domain = :x => mesh, numerics = C)]
    elseif startswith(name, "lgcp_1d_compressed")
        g = load_golden("lgcp_1d_compressed")
        points = DataFrame(x = gvec(g.inputs.x), w = gvec(g.inputs.w))
        mesh = IntervalMesh(gvec(g.inputs.knots))
        weights = endswith(name, "_weighted") ? :w : 1.0
        return g, @inlaformula(~ Intercept(1) + beta(x)),
               [observation(nothing; family = :cp, data = points, domain = :x => mesh, weights, compress = true, numerics = C)]
    elseif name == "lgcp_1d_spde"
        g = load_golden(name)
        df = DataFrame(x = gvec(g.inputs.x))
        mesh = IntervalMesh(gvec(g.inputs.knots))
        spde = spde2_pcmatern(mesh; prior_range = Tuple(gvec(g.inputs.prior_range)), prior_sigma = Tuple(gvec(g.inputs.prior_sigma)))
        return g, @inlaformula(~ Intercept(1) + field(x, spde)),
               [observation(nothing; family = :cp, data = df, domain = :x => mesh, samplers = gmatrix(g.inputs.samplers), numerics = C)]
    elseif name == "lgcp_2d"
        g = load_golden(name)
        mesh = lgcp_golden_mesh(g)
        df = DataFrame(sx = gvec(g.inputs.sx), sy = gvec(g.inputs.sy))
        spde = spde2_pcmatern(mesh; prior_range = Tuple(gvec(g.inputs.prior_range)), prior_sigma = Tuple(gvec(g.inputs.prior_sigma)))
        return g, @inlaformula(~ Intercept(1) + field((sx, sy), spde)),
               [observation(nothing; family = :cp, data = df, domain = (:sx, :sy) => mesh, samplers = Polygon(gmatrix(g.inputs.ring1)), numerics = C)]
    elseif name == "lgcp_distance"
        g = load_golden(name)
        inp = g.inputs
        mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
        transects = [Polyline(gmatrix(l)) for l in inp.lines]
        detections = DataFrame(x = gvec(inp.x), y = gvec(inp.y), distance = gvec(inp.distance))
        domain = [(:x, :y) => mesh, :distance => IntervalMesh(gvec(inp.distance_knots))]
        obs = observation(@inlaformula(_ ~ Intercept - 0.5 * (distance / exp(lsig))^2 + log(2)), detections; family = :cp,
                          domain = domain, samplers = [(:x, :y) => transects])
        return g, @inlaformula(~ Intercept(1) + lsig(1)), [for_numerics(obs, C)]
    elseif name == "lgcp_multi"
        g = load_golden(name)
        inp = g.inputs
        mesh = TriangleMesh(gmatrix(inp.loc), Int.(gmatrix(inp.tv)))
        tmesh = IntervalMesh(gvec(inp.time_knots))
        windows = gmatrix(inp.windows)
        survey = (effort = gvec(inp.effort), weight = gvec(inp.weight),
                  geometry = [Polygon(gmatrix(inp.square1)), Polygon(gmatrix(inp.square2)), Polygon(gmatrix(inp.square3))],
                  time = [(windows[i, 1], windows[i, 2]) for i in 1:3])
        points = DataFrame(x = gvec(inp.x), y = gvec(inp.y), time = gvec(inp.time))
        return g, @inlaformula(~ Intercept(1) + beta_t(time)),
               [observation(nothing; family = :cp, data = points, domain = [(:x, :y) => mesh, :time => tmesh], samplers = survey, numerics = C)]
    else
        g = load_golden(name)
        pix, blk = g.inputs.pixels, g.inputs.blocks
        pixels = DataFrame(x = gvec(pix.x), block = Int.(gvec(pix[Symbol(".block")])), weight = gvec(pix.weight))
        blocks = DataFrame((k => gvec(blk[k]) for k in keys(blk) if k != Symbol(".block"))...)
        obs = if name == "bru_aggregate"
            observation(@inlaformula(y ~ Intercept + beta), pixels; response_data = blocks, aggregate = :average)
        elseif name == "bru_logsumexp"
            observation(@inlaformula(count ~ Intercept + beta), pixels; family = Poisson(), response_data = blocks, aggregate = :logsumexp)
        elseif name == "bru_logitaverage"
            observation(@inlaformula(y ~ Intercept + beta), pixels; family = Binomial(), Ntrials = :Ntrials, response_data = blocks,
                        aggregate = :logitaverage)
        elseif name == "bru_logitsum_log"
            observation(@inlaformula(count ~ Intercept + beta), pixels; family = Poisson(), response_data = blocks,
                        aggregate = :logitsum_log)
        else
            observation(@inlaformula(z ~ Intercept + beta), pixels; response_data = blocks, aggregate = :logitsum_identity)
        end
        return g, @inlaformula(~ Intercept(1) + beta(x)), [for_numerics(obs, C)]
    end
end

