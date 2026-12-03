# Models matching the goldens of the M14 latent models and priors
# (test/reference/R/extended_models.R and extended_priors.R).

using IntegratedNestedLaplaceApproximation: LatentGaussianModel, ObservationBlock, bind
using Distributions: logpdf

const EXTENDED_PRIOR_GOLDENS = ("prior_pc_cor1", "prior_logtnormal", "prior_laplace", "prior_logiflat", "prior_logflat")
const EXTENDED_GOLDENS = ("latent_ou", "latent_crw2", "latent_rw2d", "latent_rw2d_scaled", "latent_rw2d_cyclic",
                          "latent_generic3", "latent_group_exchangeablepos", "latent_iid2d", "latent_iid3d",
                          "latent_iidkd", "latent_dmatern", "latent_dmatern_fixed", "latent_copy_sameas",
                          "latent_rgeneric", "latent_rgeneric_numerical", "latent_scopy", "latent_rw2diid",
                          "latent_generic2", "latent_besag2", "latent_ar1c")

# The adjacency matrix of a golden's graph (edge list and size).
function edge_graph(g)
    i, j = Int.(gvec(g.inputs.edges.i)), Int.(gvec(g.inputs.edges.j))
    n = gint(g.inputs.n)
    return sparse(vcat(i, j), vcat(j, i), ones(2length(i)), n, n)
end

# generic2's Cmatrix.
generic2_matrix(m) = sparse(SymTridiagonal(fill(2.1, m), fill(-1.0, m - 1)))

# The rw1 structure of generic3's first matrix.
generic3_matrices(m) = (sparse(SymTridiagonal([1.0; fill(2.0, m - 2); 1.0], fill(-1.0, m - 1))), sparse(1.0I, m, m))

# R-INLA's inla.rgeneric.ar1.model: θ = (log κ, log((1 + ρ)/(1 - ρ))), κ the
# marginal precision, a Gamma(1, 1) prior on κ and N(0, 1) on θ₂.
function rgeneric_ar1(n; constant = true)
    # in the arithmetic of the golden's R functions (r_exp, r_log and r_dnorm_log, test/golden.jl)
    function Q(θ)
        κ, ρ = r_exp(θ[1]), 2 * r_exp(θ[2]) / (1 + r_exp(θ[2])) - 1
        q = κ / (1 - ρ^2)
        d = [q; fill(q * (1 + ρ^2), n - 2); q]
        return spdiagm(0 => d, 1 => fill(-q * ρ, n - 1), -1 => fill(-q * ρ, n - 1))
    end
    log_prior(θ) = logpdf(Gamma(1, 1), r_exp(θ[1])) + θ[1] + r_dnorm_log(θ[2])
    function log_constant(θ)
        κ, ρ = r_exp(θ[1]), 2 * r_exp(θ[2]) / (1 + r_exp(θ[2])) - 1
        return n * (-0.5 * r_log(2π) + 0.5 * r_log(κ / (1 - ρ^2))) + 0.5 * r_log(1 - ρ^2)
    end
    return UserLatent(n, Q, [1.0, 1.0]; log_prior = log_prior, log_normalizing_constant = constant ? log_constant : nothing)
end

# The scopy of the golden, with R's basis W (eigenvector signs from R's eigen).
golden_scopy(g) = SCopy("a"; covariate = gvec(g.inputs.z), nbeta = gint(g.inputs.nbeta), basis = gmatrix(g.inputs.W),
                        spline = GaussianPrior(0.0, 10.0))

"""
    extended_terms(name, g; numerics)

The latent terms, likelihood and fixed effects of an M14 golden.
"""
function extended_terms(name, g; numerics = ExactNumerics())
    d = g.inputs.data
    intercept = FixedEffects(["(Intercept)"])
    if name == "prior_pc_cor1"
        return [LatentTerm("t", AR1(length(gvec(d.t)); rho = PCCorrelation1(0.5, 0.7)))], Likelihood(Poisson), intercept
    elseif name in ("prior_logtnormal", "prior_laplace", "prior_logiflat")
        prior = name == "prior_logtnormal" ? LogTNormal(0.5, 2) : name == "prior_laplace" ? LaplacePrior(3, 0.5) : LogIFlat()
        m = Int(maximum(gvec(d.g)))
        return [LatentTerm("g", IID(m; precision = prior))], Likelihood(Poisson), intercept
    elseif name == "prior_logflat"
        return LatentTerm[], Likelihood(Normal; precision = LogFlat()),
               FixedEffects(["(Intercept)", "x"]; precision = [0.0, 0.001])
    elseif name == "latent_ou"
        return [LatentTerm("s", OU(gvec(d.s)))], Likelihood(Poisson), intercept
    elseif name == "latent_crw2"
        return [LatentTerm("s", CRW2(gvec(d.s)))], Likelihood(Poisson), intercept
    elseif name in ("latent_rw2d", "latent_rw2d_scaled", "latent_rw2d_cyclic")
        model = RW2D(gint(g.inputs.nrow), gint(g.inputs.ncol); scale_model = name == "latent_rw2d_scaled",
                     cyclic = name == "latent_rw2d_cyclic", numerics = numerics)
        return [LatentTerm("node", model)], Likelihood(Poisson), intercept
    elseif name == "latent_generic3"
        return [LatentTerm("idx", Generic3(generic3_matrices(gint(g.inputs.m))...))], Likelihood(Poisson), intercept
    elseif name == "latent_group_exchangeablepos"
        i, gr = gvec(d.i), gvec(d.g)
        group = GroupExchangeablePos()                  # R-INLA's default prior
        term = LatentTerm("i", IID(Int(maximum(i))); group = bind(group, Int(maximum(gr))))
        return [term], Likelihood(Poisson), intercept
    elseif name in ("latent_iid2d", "latent_iid3d")
        dim = name == "latent_iid2d" ? 2 : 3
        return [LatentTerm("idx", IIDWishart(dim, dim * gint(g.inputs.m)))], Likelihood(Poisson), intercept
    elseif name == "latent_iidkd"
        k = gint(g.inputs.order)
        return [LatentTerm("idx", IIDKD(k, k * gint(g.inputs.m)))], Likelihood(Poisson), intercept
    elseif name in ("latent_dmatern", "latent_dmatern_fixed")
        loc = gmatrix(g.inputs.locations)
        model = name == "latent_dmatern" ? DMatern(loc) :
            DMatern(loc; precision = (initial = gscalar(g.inputs.log_precision), fixed = true))
        return [LatentTerm("idx", model)], Likelihood(Poisson), intercept
    elseif name == "latent_copy_sameas"
        n = Int(maximum(gvec(d.i)))
        terms = [LatentTerm("i", IID(n)), LatentTerm("j", bind(Copy("i"; fixed = false), n)),
                 LatentTerm("k", bind(Copy("i"; same_as = "j"), n))]
        return terms, Likelihood(Poisson), intercept
    elseif name in ("latent_rgeneric", "latent_rgeneric_numerical")
        n = length(gvec(d.idx))
        return [LatentTerm("idx", rgeneric_ar1(n; constant = name == "latent_rgeneric"))], Likelihood(Poisson), intercept
    elseif name == "latent_ar1c"
        return [LatentTerm("idx", AR1C(gmatrix(g.inputs.Z); Qbeta = gmatrix(g.inputs.Qbeta)))], Likelihood(Poisson), intercept
    elseif name == "latent_besag2"
        return [LatentTerm("idx", Besag2(edge_graph(g)))], Likelihood(Poisson), intercept
    elseif name == "latent_generic2"
        return [LatentTerm("idx", Generic2(generic2_matrix(gint(g.inputs.m))))], Likelihood(Poisson), intercept
    elseif name == "latent_rw2diid"
        model = RW2DIID(gint(g.inputs.nrow), gint(g.inputs.ncol); numerics = numerics)
        return [LatentTerm("node", model)], Likelihood(Poisson), intercept
    elseif name == "latent_scopy"
        z = gvec(g.inputs.z)
        return [LatentTerm("a", IID(length(z))), LatentTerm("b", bind(golden_scopy(g), length(z)))], Likelihood(Poisson), intercept
    end
    error("unknown golden $name")
end

function extended_model(name; numerics = ExactNumerics())
    g = load_golden(name)
    cf = g.output.configs
    terms, likelihood, fixed = extended_terms(name, g; numerics = numerics)
    A = gsparse(cf.A; symmetric = false)
    y = gvec(g.inputs.data.y)
    obs = ObservationBlock(likelihood, 1:length(y), y)
    return g, LatentGaussianModel(terms, fixed, A, [obs])
end
