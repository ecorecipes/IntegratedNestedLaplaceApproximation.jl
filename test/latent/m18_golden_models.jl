# Models matching the goldens of the M18 latent models
# (test/reference/R/latent_models_m18.R).

using IntegratedNestedLaplaceApproximation: LatentGaussianModel, ObservationBlock, bind, bind_values

const M18_GOLDENS = ("latent_fgn", "latent_fgn2", "latent_matern2d", "latent_matern2d_nu2", "latent_slm", "latent_mec", "latent_mec_default", "latent_meb", "latent_prw2", "latent_clinear", "latent_sigm", "latent_revsigm", "latent_log1exp", "latent_logdist", "latent_group_rw1_cyclic", "latent_group_rw2_cyclic", "latent_group_besag")

# A lattice's 4-neighbour adjacency, nodes i + (j - 1) nrow (as the R script).
function lattice_adjacency(nrow, ncol)
    node(i, j) = i + (j - 1) * nrow
    edges = [[(node(i, j), node(i + 1, j)) for j in 1:ncol for i in 1:(nrow - 1)];
             [(node(i, j), node(i, j + 1)) for j in 1:(ncol - 1) for i in 1:nrow]]
    n = nrow * ncol
    return sparse([first.(edges); last.(edges)], [last.(edges); first.(edges)], ones(2length(edges)), n, n)
end

# The mec of the golden: β, τ_u and τ_x free, with the golden's priors.
golden_mec(s) = MEC(; scale = s, beta = (prior = GaussianPrior(0.0, 1e-4), fixed = false),
                    prec_u = (prior = LogGamma(10.0, 9.0), initial = 0.0, fixed = false),
                    prec_x = (prior = LogGamma(10.0, 9.0), initial = 0.0, fixed = false))

# The graph of the grouped besag goldens: two components.
golden_group_graph(g) = sparse(Int.([gvec(g.inputs.edges.i); gvec(g.inputs.edges.j)]),
                               Int.([gvec(g.inputs.edges.j); gvec(g.inputs.edges.i)]),
                               ones(2length(gvec(g.inputs.edges.i))), gint(g.inputs.n), gint(g.inputs.n))

const M18_PARAMETRIC = Dict("latent_clinear" => () -> CLinear(; range = (0, Inf)), "latent_sigm" => Sigm,
                            "latent_revsigm" => RevSigm, "latent_log1exp" => Log1Exp, "latent_logdist" => LogDist)

# The slm of the golden: W = adjacency/4, ρ ∈ (-1, 1).
golden_slm(g) = SLM(gmatrix(g.inputs.X), lattice_adjacency(gint(g.inputs.nrow), gint(g.inputs.ncol)) ./ 4;
                    Qbeta = [0.5 0.0; 0.0 0.25], rho_min = -1, rho_max = 1)

"""
    m18_terms(name, g; numerics)

The latent terms, likelihood and fixed effects of an M18 golden.
"""
function m18_terms(name, g; numerics = ExactNumerics())
    d = g.inputs.data
    intercept = FixedEffects(["(Intercept)"])
    gaussian(initial) = Likelihood(Normal; precision = (initial = initial, fixed = true))
    if name == "latent_fgn"
        n = length(gvec(d.idx))
        return [LatentTerm("idx", bind_values(FGN(), 1:n))], gaussian(1.5), intercept
    elseif name == "latent_fgn2"
        n = length(gvec(d.idx))
        return [LatentTerm("idx", bind_values(FGN2(; order = 3), 1:n))], Likelihood(Poisson), intercept
    elseif name == "latent_matern2d"
        return [LatentTerm("node", Matern2D(gint(g.inputs.nrow), gint(g.inputs.ncol)))], Likelihood(Poisson), intercept
    elseif name == "latent_matern2d_nu2"
        return [LatentTerm("node", Matern2D(gint(g.inputs.nrow), gint(g.inputs.ncol); nu = 2))], Likelihood(Poisson), intercept
    elseif name == "latent_slm"
        return [LatentTerm("idx", golden_slm(g))], Likelihood(Poisson), intercept
    elseif name == "latent_mec"
        model = bind_values(golden_mec(gvec(d.s)), gvec(d.w); numerics = numerics)
        return [LatentTerm("w", model)], gaussian(1.4), intercept
    elseif name == "latent_mec_default"
        return [LatentTerm("w", bind_values(MEC(), sort(gvec(d.w)); numerics = numerics))], Likelihood(Normal), intercept
    elseif name == "latent_meb"
        return [LatentTerm("w", bind_values(MEB(; scale = gvec(d.s)), gvec(d.w)))], gaussian(2.0), intercept
    elseif name == "latent_prw2"
        return [LatentTerm("loc", bind_values(PRW2(), gvec(d.loc); numerics = numerics))], gaussian(2.0), intercept
    elseif haskey(M18_PARAMETRIC, name)
        model = bind_values(M18_PARAMETRIC[name](), sort(unique(gvec(d.x))))
        return [LatentTerm("x", model)], Likelihood(Normal), name == "latent_clinear" ? intercept : FixedEffects(String[])
    elseif name in ("latent_group_rw1_cyclic", "latent_group_rw2_cyclic")
        # The group models' rank deficiencies, as R-INLA with the fixes counts
        # them (fix/039-group-rank-deficiency): 1 for the cyclic rw2.
        group = name == "latent_group_rw1_cyclic" ? GroupRW1(; cyclic = true, scale_model = false) :
            GroupRW2(; cyclic = true, scale_model = false)
        group = bind(group, Int(maximum(gvec(d.g))); numerics = numerics)
        return [LatentTerm("i", IID(Int(maximum(gvec(d.i)))); constr = true, group = group)], Likelihood(Poisson), intercept
    elseif name == "latent_group_besag"
        # 2 for the besag graph with two components.
        group = GroupBesag(golden_group_graph(g))
        group = bind(group, gint(g.inputs.n); numerics = numerics)
        return [LatentTerm("i", RW1(1:4); group = group)], Likelihood(Poisson), intercept
    end
    error("unknown golden $name")
end

function m18_model(name; numerics = ExactNumerics())
    g = load_golden(name)
    cf = g.output.configs
    terms, likelihood, fixed = m18_terms(name, g; numerics = numerics)
    A = gsparse(cf.A; symmetric = false)
    y = gvec(g.inputs.data.y)
    obs = ObservationBlock(likelihood, 1:length(y), y)
    return g, LatentGaussianModel(terms, fixed, A, [obs])
end
