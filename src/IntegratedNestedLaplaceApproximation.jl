"""
    IntegratedNestedLaplaceApproximation

Bayesian inference for latent Gaussian models by integrated nested Laplace
approximation (INLA), in pure Julia. A port of the algorithms in R-INLA and
inlabru.
"""
module IntegratedNestedLaplaceApproximation

using ADTypes: AbstractADType, AutoForwardDiff
using DifferentiationInterface: value_derivative_and_second_derivative
using Distributions
using Distributions: expectation
using ForwardDiff
import GLM
# GeoInterface: `crs` is its, and its geometries are boundaries, samplers and domains.
import GeoInterface
import GeoInterface: crs
import GeoFormatTypes
using GLM: Link, IdentityLink, LogLink, LogitLink, ProbitLink, CloglogLink, CauchitLink, linkinv, linkfun,
    canonicallink, mueta
using LinearAlgebra
using LogExpFunctions: LogExpFunctions, log1pexp, logaddexp, logit, logsumexp
using Optimization: OptimizationFunction, OptimizationProblem, solve
using PrecompileTools: @setup_workload, @compile_workload
using QuadGK: quadgk
using OptimizationOptimJL
using Random
using SelectedInversion: selinv
using SparseArrays
using SpecialFunctions: besselix, besselj, besselk, besselkx, digamma, erf, expint, gamma, logabsgamma, loggamma, logbeta, logfactorial, trigamma, zeta
using Statistics
import StatsAPI
using StatsAPI: predict
# StatsAPI's methods for fits, re-exported: the same bindings as
# StatsBase's and GLM's.
using StatsAPI: coef, coefnames, stderror, confint, vcov, coeftable, nobs, fitted, linearpredictor, response,
    modelmatrix, weights, offset, residuals
# The table coeftable returns, as GLM.jl's and MixedModels.jl's.
using StatsBase: CoefTable
import StatsModels
# StatsModels' @formula, re-exported for JointModel's submodels: the same
# binding as GLM.jl's and MixedModels.jl's.
using StatsModels: @formula
import Tables
using DataFrames: DataFrame, nrow
using DataStructures: BinaryHeap, OrderedDict

include("numerics/derivatives.jl")
include("numerics/strategies.jl")
include("numerics/system_libm.jl")
include("numerics/numerical_libraries.jl")
include("numerics/dense_linear_algebra.jl")
include("numerics/r_numerics.jl")
include("numerics/fmm_splines.jl")
include("numerics/amath.jl")
include("numerics/normal_cdf.jl")
include("numerics/serial_blas.jl")
include("numerics/lapack_eigen.jl")
# Reference LAPACK's dgesv, as R's solve computes.
include("numerics/reference_lapack.jl")
include("numerics/brent.jl")
include("numerics/gauss_hermite.jl")
include("numerics/normal_quantile.jl")
include("numerics/selection.jl")
include("numerics/incomplete_beta_fraction.jl")

include("gmrf/cholesky.jl")
include("gmrf/metis/Metis521.jl")
include("gmrf/reordering.jl")
include("gmrf/armpl_kernels.jl")
include("gmrf/taucs.jl")
include("gmrf/constraints.jl")
include("gmrf/conditioned_gaussian.jl")
include("gmrf/gmrflib_problem.jl")
include("gmrf/numerical_constant.jl")
# R-INLA's inla.qinv, inla.qsolve, inla.qsample and inla.qreordering.
include("gmrf/qtools.jl")

include("hyper/transforms.jl")
include("hyper/priors.jl")
include("hyper/pc_matern.jl")
include("hyper/hyperparameter.jl")
include("hyper/likelihood_priors.jl")
include("hyper/extended_priors.jl")
include("hyper/wishart.jl")
# M16: priors of link hyperparameters.
include("hyper/link_priors.jl")
# M19: R-INLA's mvnorm prior (spde2 θ priors with a full precision matrix).
include("hyper/mvnorm_prior.jl")

include("latent/interface.jl")
include("latent/scaling.jl")
include("latent/iid.jl")
include("latent/random_walk.jl")
include("latent/ar1.jl")
include("latent/graph.jl")
# R-INLA's graph files.
include("latent/graph_files.jl")
include("latent/besag.jl")
include("latent/bym.jl")
include("latent/pc_bym2.jl")
include("latent/generic.jl")
include("latent/seasonal.jl")
include("latent/durbin_levinson.jl")
include("latent/ar.jl")
include("latent/z.jl")
include("latent/copy.jl")
include("latent/group.jl")
include("latent/fixed_effects.jl")
include("latent/term.jl")
include("latent/compat_constants.jl")
include("latent/ou.jl")
include("latent/crw2.jl")
include("latent/rw2d.jl")
include("latent/generic3.jl")
include("latent/multivariate_iid.jl")
include("latent/dmatern.jl")
include("latent/user_defined.jl")
include("latent/scopy.jl")
include("latent/besag2.jl")
include("latent/intslope.jl")
# M18: remaining latent models.
include("latent/fgn.jl")
# R-INLA's helpers of the AR(p) and FGN models (inla.ar.*, inla.fgn).
include("latent/model_helpers.jl")
include("latent/matern2d.jl")
include("latent/slm.jl")
include("latent/measurement_error.jl")
include("latent/parametric_effects.jl")
include("latent/prw2.jl")
# R-INLA's inla.scale.model for a user's structure matrix.
include("latent/scale_model.jl")

include("likelihoods/links.jl")
include("likelihoods/binomial_logit.jl")
include("likelihoods/likelihood.jl")
include("likelihoods/family.jl")
include("likelihoods/families.jl")
include("likelihoods/count_families.jl")
include("likelihoods/continuous_families.jl")
include("likelihoods/survival.jl")
include("likelihoods/survival_families.jl")
include("likelihoods/zero_inflated.jl")
include("likelihoods/xpoisson.jl")
include("likelihoods/special_functions.jl")
include("likelihoods/parameterised_links.jl")
include("likelihoods/gompertz.jl")
include("likelihoods/censored_poisson.jl")
include("likelihoods/stochvol.jl")
include("likelihoods/generalized_pareto.jl")
include("likelihoods/skew_normal.jl")
include("likelihoods/tweedie.jl")
include("likelihoods/ordinal.jl")
include("likelihoods/blended_gev.jl")
# M16: probability links (sslogit, powerlogit, sn, gevit, cgevit, loga).
include("likelihoods/probability_links.jl")
include("likelihoods/inla_link_tables.jl")
# M17: further likelihood families.
include("likelihoods/binomial_families.jl")
include("likelihoods/poisson_families.jl")
include("likelihoods/unit_interval_families.jl")
include("likelihoods/real_line_families.jl")
include("likelihoods/quantile_links.jl")
# Vector-valued responses (inla.mdata): 0/1-inflated, N-mixture and occupancy families.
include("likelihoods/mdata.jl")
include("likelihoods/inflated.jl")
include("likelihoods/nmixture.jl")
include("likelihoods/occupancy.jl")
# R-INLA's remaining families and control.mix.
include("likelihoods/extended_pareto.jl")
include("likelihoods/noncentral_chi.jl")
include("likelihoods/binomial_mixture.jl")
# R-INLA's arithmetic for the distribution functions and log-likelihoods, under INLACompat.
include("likelihoods/compat_cdfs.jl")
include("likelihoods/compat_logliks.jl")
include("likelihoods/fancy_likelihood.jl")
include("likelihoods/predictor_densities.jl")
include("likelihoods/mix.jl")
# Modular likelihood families: Family(...) and the type-based interface.
include("likelihoods/user_family.jl")
include("likelihoods/user_likelihood.jl")
# The PC priors as distributions on their user scales (R-INLA's inla.pc.d*/p*/q*/r*).
include("hyper/pc_distributions.jl")
# Joint priors given on the user scale (R-INLA's pc.ar and ref.ar), and the
# helpers of R-INLA's PC priors that its models don't take.
include("hyper/joint_user_priors.jl")
include("hyper/pc_helper_distributions.jl")

include("model/observations.jl")
include("model/precision_structure.jl")
include("model/latent_gaussian_model.jl")
include("model/model_ini.jl")

include("inference/control_inla.jl")
include("inference/laplace.jl")
include("inference/compat_engine.jl")
include("inference/initial_values.jl")
include("inference/theta_mode.jl")
include("inference/designs.jl")
include("inference/optimize.jl")
include("inference/implicit_gradient.jl")
include("inference/inla_linesearch.jl")
include("inference/inla_optimizer.jl")

include("marginals/splines.jl")
include("marginals/inla_density.jl")
include("marginals/inla_summaries.jl")
include("marginals/exact_summaries.jl")
include("marginals/tabulated_marginal.jl")

include("inference/theta_interpolators.jl")
include("inference/theta_posterior.jl")
include("inference/control_mode.jl")
include("inference/latent_posterior.jl")
include("inference/compat_latent.jl")

include("spde/wkt.jl")
include("spde/crs.jl")
include("spde/meshes.jl")
include("spde/fem.jl")
include("spde/fmesher_locator.jl")
include("spde/basis.jl")
include("spde/fmesher/FmesherRCDT.jl")
include("spde/spde2.jl")
# M19: meshes on the sphere, quadratic B-splines on 1-D meshes, spde3.
include("spde/sphere.jl")
# fmesher's 3-D meshes (fm_mesh_3d).
include("spde/mesh_3d.jl")
include("spde/split_lines.jl")
include("spde/fem_extras.jl")
include("spde/basis_extras.jl")
include("spde/bspline.jl")
include("spde/spde3.jl")
include("spde/tensor.jl")
include("spde/raw_basis.jl")
include("spde/matern.jl")
# R-INLA's barrier model (inla.barrier.*).
include("spde/barrier.jl")
# R-INLA's SPDE helpers (inla.spde.precision, inla.spde2.theta2phi*, ...).
include("spde/spde_helpers.jl")
# R-INLA's mesh helpers: inla.mesh.query and inla.mesh.assessment.
include("spde/mesh_helpers.jl")
# fmesher's segments and lattices.
include("spde/segments.jl")
include("spde/lattice.jl")
include("spde/lattice_basis.jl")
include("spde/contour_lines.jl")
include("spde/simplify.jl")

include("criteria/criteria.jl")
include("criteria/gcpo.jl")
include("inference/sampling.jl")

include("bru/mappers.jl")
include("bru/harmonics.jl")
include("bru/components.jl")
include("bru/observations.jl")
include("bru/model.jl")

include("frontend/factors.jl")
# inla()'s contrasts (R's contrasts by name).
include("frontend/contrasts.jl")
# The joint approximation of selected latent nodes (inla()'s selection).
include("frontend/joint_marginal.jl")
include("frontend/inla.jl")
include("frontend/marginals.jl")
include("frontend/coxph.jl")
# INLAjoint's joint models of longitudinal and time-to-event data.
include("frontend/joint_models.jl")
include("frontend/joint_predict.jl")
include("spde/frontend.jl")
# R-INLA's inla.spde.make.A, .make.index and .make.block.A as methods of basis.
include("spde/spde_basis.jl")
include("spde/spde_result.jl")
include("spde/matern_cov.jl")
include("frontend/sampling.jl")
include("frontend/predictive.jl")
# M19: inla.stack and control.predictor A.
include("frontend/stack.jl")
# R-INLA's inla.group and inla.idx.
include("frontend/inla_group.jl")
# control.fixed's correlation.matrix and the lincombs' correlation matrix.
include("frontend/lincomb_correlation.jl")
# control.expert's globalconstr.
include("frontend/global_constraints.jl")
# R-INLA's inla.cpo: refits without the observations.
include("frontend/inla_cpo.jl")
# inla()'s selection: the joint approximation of the selected nodes.
include("frontend/selection.jl")
# R-INLA's control.update and inla.cut.
include("frontend/control_update.jl")
include("frontend/inla_cut.jl")
# R-INLA's inla.rerun.
include("frontend/inla_rerun.jl")
# control.compute's graph and q, and R-INLA's helpers of fits.
include("frontend/latent_graph.jl")
include("frontend/result_helpers.jl")
# Bayesian model averaging and INLA within Metropolis–Hastings (R's INLABMA).
include("frontend/model_averaging.jl")

include("frontend/expressions.jl")
include("frontend/formula.jl")

include("bru/line_search.jl")
include("bru/iinla.jl")
include("bru/predict.jl")
# The package's polygons, lines and point sets (integration samplers).
include("bru/geometry.jl")
include("bru/integration.jl")
include("bru/spatial_covariates.jl")
include("bru/lgcp.jl")
include("bru/sphere_integration.jl")
include("bru/grid_integration.jl")
include("bru/spde_posterior.jl")
include("bru/diagnostics.jl")
include("bru/utilities.jl")
include("bru/blocks.jl")
# fmesher's evaluators and pixel grids, segments from polygons, non-convex hulls
# (after bru's Polygon samplers, which they take).
include("spde/evaluator.jl")
include("spde/segment_polygons.jl")
include("spde/nonconvex_hull.jl")
include("spde/mesh_domain.jl")
include("spde/reproject.jl")
include("spde/mesh_generation.jl")
# fmesher's fm_delaunay_2d (R-INLA's inla.delaunay), with R's chull.
include("spde/delaunay.jl")
include("spde/mesh_utilities.jl")
include("spde/mesh_intersection.jl")
# fmesher's barycentric coordinates and manifolds (after the spaces they take).
include("spde/barycentric.jl")
include("spde/manifold.jl")
# GeoInterface for the geometries and CRSs (after the functions that take them).
include("spde/geointerface.jl")
# inlabru's mapper algebra (after fmesher's collections of spaces, which it maps).
include("bru/mapper_algebra.jl")
# inlabru's goodness-of-fit and plot-sampling tools.
include("bru/gof.jl")
include("bru/plot_sampling.jl")
# inlabru's cross-validation partitions and hierarchical mesh bases.
include("bru/cv_partition.jl")
include("bru/hierarchical_basis.jl")

include("frontend/models.jl")
# R-INLA's inla.knmodels: Knorr-Held's space-time interactions.
include("frontend/knmodels.jl")
# Small R-INLA helpers (inla.link.invqpoisson).
include("frontend/rinla_helpers.jl")
include("frontend/rinla_names.jl")
# Excursion sets, contour credible regions and contour maps (the R package
# excursions), after the fits and stacks they take.
include("excursions/gaussian_integration.jl")
include("excursions/excursion_sets.jl")
include("excursions/contour_maps.jl")
include("excursions/fits.jl")
include("excursions/continuous.jl")
include("frontend/deprecated.jl")

# MIT implementations that replace GPL-derived and Numerical Recipes code
# (INLACompatGPL.jl/notes/PLAN.md, decisions 1 and 5): the splines are not called yet.
include("marginals/interpolants.jl")
include("bru/exact_line_search.jl")
# Plotting with Makie (the extension INLAMakieExt).
include("plotting.jl")

# StatsAPI's methods for fits, and the public names' methods.
include("frontend/statsapi.jl")
include("frontend/api_names.jl")
# The former names of renamed functions, deprecated until 1.0.
include("frontend/deprecated_names.jl")

export ExactNumerics, INLACompat
export LogTransform, CorrelationTransform, IdentityTransform, LogitTransform, ShiftedLogTransform, ScaledLogTransform
export LogGamma, GaussianPrior, FlatPrior, PCPrecision, PCCorrelation0, PCPositiveCorrelation, UserScalePrior
export UserScale, PCPacf
export JointUserScalePrior, RefPacf, PCVonMises0, PCVonMisesInf, PCSimplex, PCSphere, PCCorrelationAngles,
       correlation_from_angles, angles_from_correlation, pc_default_distance
export PCMGamma, PCDof, PCAlphaW, JeffreysTDf
export Hyperparameter
export IID, RW1, RW2, AR1
export Besag, BesagProper, BesagProper2, BYM, BYM2, Generic0, Generic1, Seasonal, AR, ZModel, Copy,
    GroupExchangeable, GroupAR1, GroupAR, GroupRW1, GroupRW2, GroupBesag, GroupIID,
    LogitTransform, ExchangeableTransform, RangeTransform, TablePrior, PCBYM2Phi, LinearConstraints
export Likelihood, SurvivalTime, ZeroInflated, Hurdle
export GridDesign, CCDDesign, EmpiricalBayes, UserDesign
export summarise
export TabulatedMarginal, PosteriorMarginal, expectation, transform_marginal, marginal_table
export pdf, logpdf, cdf, quantile, mean, std, var, mode, median, insupport
export GCPOOptions
export PosteriorSamples, posterior_sample, hyperparameter_sample
export JointMarginal, joint_marginal_eval, joint_marginal_densities
export inla, @inlaformula, INLAFormula, observation, RandomTerm, INLAResult, LinearCombinations
export AbstractMapper, LinearMapper, IndexMapper, FactorMapper, ConstMapper, MatrixMapper, Mesh1DMapper, MeshMapper,
    KroneckerMapper, HarmonicsMapper, SumMapper, RepeatMapper, ReparamMapper, PipeMapper, ScaleMapper, ShiftMapper,
    MultiMapper, CollectMapper, AbstractNonlinearMapper, mapper_value, mapper_jacobian
export Component, LineSearch, bru
export predictionband, predictionband!, convergence_plot, timings_plot
# inlabru's functions, by the package's names.
export iteration_timings, iteration_log, observation_rows, fit_state, set_missing, fill_missing, block_gcpo, gcpo_table,
    normal_to_marginal, marginal_to_normal, lgcp_sample
export tidy, glance, augment, block_weights, block_log_weights, block_matrix
export generate, predict
# Deprecated front ends, to be removed before version 1.0: public, no longer
# exported.
public @inla, @bru, @bru_components, @bru_obs, @bru_predict, @bru_generate
export integration_points, lgcp, XPoisson
# The geometry types: public, not exported, as GeometryBasics and LibGEOS
# define their own; any GeoInterface geometry serves where they do.
public Polygon, Polyline, MultiPoint
export bincount, devel_cvmeasure, plotsample, point2count, cv_partition, cv_hex, hierarchical_mesh_basis, ReparamSpace
export SpatialRaster, PolygonCovariate
export TriangleMesh, IntervalMesh, TetrahedronMesh, mesh_2d, rcdt_2d, refine_mesh, fem_matrices, basis,
    basis_derivatives, raw_basis, matern_precision, matern_sample, qcovariance, submesh, mesh_components,
    bounding_box, centroids, mesh_contains, mesh_sizes, hexagon_lattice, SpaceCollection, mesh_intersection, SPDE2,
    spde2_matern, spde2_pcmatern, integrate_to_zero, spde_result, spde_blc, matern_cov, matern_cov_s2,
    spde_posterior
export PCRange, PCStdev
# M14: extended latent models and priors.
export PCCorrelation1, LogTNormal, LogFlat, LogIFlat, UniformSD, LaplacePrior, JointPrior, NoPrior, WishartPrior,
    WishartCholeskyPrior, UserPrior
# The priors' log densities on the internal scale, and the Wishart's, for
# writing joint priors.
export logdensity, wishart_logdensity
export OU, AR1C, CRW2, RW2D, RW2DIID, Besag2, Generic2, Generic3, IIDWishart, IID1D, IID2D, IID3D, IID4D, IID5D, IIDKD,
    DMatern, UserLatent, GroupExchangeablePos, SCopy, IntSlope
# Supported Distributions.jl families and GLM.jl links, re-exported (same bindings).
export Normal, Poisson, Binomial, NegativeBinomial, BetaBinomial, Gamma, Beta, TDist, LogNormal, Exponential,
    Weibull, LogLogistic
export IdentityLink, LogLink, LogitLink, ProbitLink, CloglogLink, CauchitLink, NegLogLink, LogLogLink, linkinv, linkfun

# M15: further links and likelihood families.
export LogOffsetLink, LogitOffsetLink, RobitLink, QuantileLink, PopulationQuantileLink
export Gompertz, CensoredPoisson, MeanZeroInflated, StochVol, PCGevTail
export GeneralizedPareto, NormalInverseGaussian, SkewNormal, PCSkewNormal, Tweedie, CumulativeOrdinal, DirichletCutpoints,
    BlendedGEV
export CoxPH, coxph, coxph_expansion
export JointModel, Longitudinal, TimeToEvent, @formula

# M16: probability links and their priors.
export SSLogitLink, PowerLogitLink, SkewNormalLink, GEVitLink, CGEVitLink, LogaLink, PCEgpTail, LinkSNIntercept
# M19: inla.stack, SPDE index and projector helpers.
export INLAStack, stack_data, stack_lhs, stack_rhs, stack_index, stack_compress, stack_remove_unused, nbasis,
    MvNormalPrior, SphereMesh, globe_points, globe_mesh, SPDE3, spde3_generic
# M17: further likelihood families.
export XBinomial, ClusteredBinomial, NegativeBinomial2, ZeroNInflated, GeneralizedPoisson, RoundedNormal, OneInflated,
    Bell, GammaCount, PCGammaCount, CensoredNegativeBinomial, ThinnedPoisson, RandomlyCensoredPoisson
export SimplexDistribution, OrderedBeta, DiscreteGeneralizedPareto, AGaussian, GGaussian, GGaussianS, GaussianJW,
    LogPeriodogram
# Distributions.jl's, re-exported: truncated, for the zero-truncated Poisson
# truncated(Poisson(); lower = 1), and the families Logistic, Kumaraswamy and
# PGeneralizedGaussian.
export truncated, Logistic, Kumaraswamy, PGeneralizedGaussian
# M18: remaining latent models.
export FGN, FGN2, PCHurst, Matern2D, SLM, MEC, MEB, CLinear, Sigm, RevSigm, Log1Exp, LogDist, PRW2, PCPRW2Range,
    pc_prw2_range
# Vector-valued responses and their families: 0/1-inflated counts, N-mixtures and occupancy.
export MData, mdata, Inflated, NMixture, Occupancy, PCGamma
# R-INLA's remaining families: egp, fmri and fmrisurv, binomialmix, fl, iidlogitbeta, iidgamma, loggammafrailty,
# control.mix.
export ExtendedGeneralizedPareto, NoncentralChi, BinomialMixture, FancyLikelihood, IIDLogitBeta, IIDGamma,
    LogGammaFrailty, Mix
# R-INLA's cloglike: a likelihood given by user functions.
export UserLikelihood
# Modular likelihood families.
export Family, AbstractFamily, posterior_predictive
# R-INLA's likelihood and link names, for porting R code.
export rinla_family, rinla_link
# fmesher's segments, lattices, evaluators and pixel grids.
export Segments, Lattice2D, LatticeND, mesh_2d_map, MeshEvaluator, evaluate_field, is_within, pixels
# fmesher's segment operations and domain boundaries.
export join_segments, polygons, simplify_segments, nonconvex_hull
# fmesher's coordinate reference systems, WKT tools and transformations.
export CRS, crs, set_crs, proj4string, is_geocentric, projection_type, ellipsoid_radius, set_ellipsoid_radius,
    length_unit, set_length_unit, crs_bounds, detect_manifold
# fmesher's tensor product function spaces.
export TensorSpace
# fmesher's barycentric coordinates and manifolds: the short nouns public, not
# exported, as geometry packages (Meshes.jl, Manifolds.jl) have names like them.
export barycentric_coordinates, barycentric_points
public simplices, manifold, is_manifold, manifold_type, manifold_dim
# R-INLA's sparse-matrix tools, inla.scale.model and inla.scale.model.internal.
export qinv, qsolve, qsample, qreordering, scale_model, scale_model_internal
# R-INLA's inla.cpo, control.update and inla.cut.
export ThetaUpdatePrior
export latent_graph, priors_used, scopy_summary, nmix_lambda_fitted, iidkd_sample, MergedFits, agaussian
# R's INLABMA: Bayesian model averaging and INLA within Metropolis–Hastings.
export AveragedFits, MetropolisFits, GridMarginal
# R-INLA's barrier model.
export barrier_pcmatern, barrier_fem, barrier_q, barrier_polygon, BarrierFEM
# R-INLA's inla.knmodels and inla.knmodels.sample.
export knmodels, knmodels_sample
# The excursions package's excursion sets, contour credible regions, contour
# maps, their continuous-domain sets and Gaussian integrals.
export excursions, Excursions, contour_map, ContourMap, continuous_sets, ContinuousSets, gaussian_probability
# R-INLA's graph files.
export read_graph, write_graph, debug_graph, geobugs2inla
# R-INLA's model and SPDE helpers.
export ar_pacf2phi, ar_phi2pacf, ar_phi2acf, ar_pacf2acf, fgn
export spde2_theta2phi0, spde2_theta2phi1, spde2_theta2phi2, spde_precision, spde_sample, spde2_matern_sd_basis
# R-INLA's mesh helpers and inla.link.invqpoisson.
export mesh_query, mesh_assessment, link_invqpoisson, delaunay_2d
# fmesher's helpers behind R-INLA's inla.diameter, inla.mesh.map.lim,
# inla.simplify.curve and inla.contour.segment: public, not exported
# (Graphs.jl exports `diameter`).
public diameter, map_limits, simplify_curve, contour_segments
# fmesher's neighbours of a 3-D mesh's tetrahedra (fm_mesh_3d's graph).
public tetrahedron_graph
# R's contrasts for inla()'s `contrasts`.
export RContrasts
# StatsAPI's methods for fits.
export coef, coefnames, stderror, confint, vcov, coeftable, nobs, fitted, linearpredictor, response, modelmatrix,
    weights, offset, residuals
# The public names (docs/src/design.md, "Public names";
# src/frontend/deprecated_names.jl keeps the former ones until 1.0; summarise,
# MergedFits, LinearCombinations, INLAStack, observation, transform_marginal and
# basis have methods for them, and rand and vcat are Base's).
export refit, refit_cpo, conflict_pvalues, delta_ic, lgcp_ic, hpd_interval, smoothed_density, bin_covariate,
    node_index, matern_cov_bands, transform_crs, subdivide_mesh, split_segments, nonconvex_hulls, block_sum,
    block_logsumexp, evaluate_spatial

# The engine's names: public, not exported (docs/src/design.md, "Public names").
public laplace, LaplaceResult, ThetaMode, find_theta_mode, LogPosterior, FiniteDifferenceGradient, ImplicitGradient,
    INLAOptimizer, ThetaPosterior, theta_posterior, LatentPosterior, latent_posterior, GaussianMixtureMarginal,
    ObservationBlock, LatentGaussianModel, LatentTerm, FixedEffects, ntheta, initial_theta, theta_names, compile,
    CompiledModel, model_criteria, model_gcpo, GCPOGroup, INLADensity, tabulated_summary, exact_summary, loglik,
    stored_sum, Generic2Prior, PREDEFINED_CRS, to_user, to_internal, override, AnalyticDerivatives, AutomaticDerivatives, FiniteDifferenceDerivatives, MarginalVector,
    JointMarginalSamples, IterationHistory, BruObservation, BruModel, AbstractCopy, SpatialCovariate, WKTItem, wkt_tree,
    wkt_text, wkt_item, set_wkt_item


# A session's first fits, compiled while the package precompiles.
include("precompile.jl")

end
