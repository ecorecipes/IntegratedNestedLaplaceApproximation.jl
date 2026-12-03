# Models matching the golden reference runs, built with the package API.

using IntegratedNestedLaplaceApproximation: LatentGaussianModel, ObservationBlock

golden_model_for_design(name) = golden_model(name)

function golden_model(name; numerics = ExactNumerics())
    g = load_golden(name)
    cf = haskey(g.output, :configs) ? g.output.configs : g.output.fit.configs
    d = g.inputs.data
    A = gsparse(cf.A; symmetric = false)
    y = gvec(d.y)
    if name in ("poisson_iid_rw1", "taucs_poisson_iid_rw1")
        terms = [LatentTerm("g", IID(4)), LatentTerm("t", RW1(1:20))]
        fixed = FixedEffects(["(Intercept)", "x"])
        obs = ObservationBlock(Likelihood(Poisson), 1:length(y), y; aux = (E = gvec(d.E),))
    elseif name == "gaussian_regression"
        terms, fixed = LatentTerm[], FixedEffects(["(Intercept)", "x"])
        obs = ObservationBlock(Likelihood(Normal), 1:length(y), y)
    elseif name == "latent_rw2_irregular"
        terms = [LatentTerm("s", RW2(sort(unique(gvec(d.s)))))]
        fixed = FixedEffects(["(Intercept)"])
        obs = ObservationBlock(Likelihood(Normal), 1:length(y), y)
    elseif name == "latent_rw_scaled"
        terms = [LatentTerm("t", RW1(1:12; scale_model = true, numerics = numerics)),
                 LatentTerm("s", RW2(sort(unique(gvec(d.s))); scale_model = true, numerics = numerics))]
        fixed = FixedEffects(["(Intercept)"])
        obs = ObservationBlock(Likelihood(Normal), 1:length(y), y)
    elseif name == "latent_ar1"
        terms, fixed = [LatentTerm("t", AR1(30))], FixedEffects(["(Intercept)"])
        obs = ObservationBlock(Likelihood(Normal), 1:length(y), y)
    elseif name == "criteria_binomial"
        terms, fixed = [LatentTerm("t", RW1(1:30))], FixedEffects(["(Intercept)", "x"])
        observed = findall(!isnan, y)
        obs = ObservationBlock(Likelihood(Binomial), observed, y[observed]; aux = (Ntrials = gvec(d.Ntrials)[observed],))
    elseif name == "gcpo_overlap"
        terms, fixed = [LatentTerm("t", RW1(1:30))], FixedEffects(["(Intercept)", "x"])
        obs = ObservationBlock(Likelihood(Poisson), 1:length(y), y)
    elseif name in ("gcpo_single", "gcpo_joint", "gcpo_prior")
        terms = [LatentTerm("g", IID(6)), LatentTerm("t", RW1(1:24))]
        fixed = FixedEffects(["(Intercept)", "x"])
        obs = ObservationBlock(Likelihood(Poisson), 1:length(y), y)
    end
    return g, LatentGaussianModel(terms, fixed, A, [obs])
end

