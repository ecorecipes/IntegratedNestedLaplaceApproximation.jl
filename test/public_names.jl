# The engine's names, the geometry types (which GeometryBasics and LibGEOS
# also define) and the deprecated macros are public, not
# exported; the test files use them by name.
using IntegratedNestedLaplaceApproximation: laplace, LaplaceResult, ThetaMode, find_theta_mode, LogPosterior,
    FiniteDifferenceGradient, ImplicitGradient, INLAOptimizer, ThetaPosterior, theta_posterior, LatentPosterior,
    latent_posterior, GaussianMixtureMarginal, ObservationBlock, LatentGaussianModel, LatentTerm, FixedEffects, ntheta,
    initial_theta, theta_names, compile, CompiledModel, model_criteria, model_gcpo, GCPOGroup, INLADensity,
    tabulated_summary, exact_summary, loglik, logdensity, stored_sum, scale_model_internal, wishart_logdensity,
    Generic2Prior, PREDEFINED_CRS, to_user, to_internal, override, AnalyticDerivatives, AutomaticDerivatives,
    FiniteDifferenceDerivatives, MarginalVector, JointMarginalSamples, IterationHistory, BruObservation, BruModel,
    AbstractCopy, SpatialCovariate, WKTItem, wkt_tree, wkt_text, wkt_item, set_wkt_item, Polygon, Polyline,
    MultiPoint, @inla, @bru, @bru_components, @bru_obs, @bru_predict, @bru_generate
