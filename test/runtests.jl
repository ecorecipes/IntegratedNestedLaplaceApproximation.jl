using IntegratedNestedLaplaceApproximation
include("public_names.jl")
# INLACompat's GPL-licensed numerics (R-INLA's GSL, its Rmath and R's): the
# companion package INLACompatGPL, as in a session that reproduces R-INLA bit
# for bit. With INLA_TEST_GPL=false, the standalone run: the MIT core alone,
# opted in to its MIT implementations, whose INLACompat parity checks hold
# within measured tolerances (`parity`, test/golden.jl; INLACompatGPL.jl/notes/DESIGN.md, "Tests").
const TEST_GPL = get(ENV, "INLA_TEST_GPL", "true") != "false"
if TEST_GPL
    using INLACompatGPL: INLACompatGPL
end
# PROJ, for coordinate reference systems (the package's extension INLAProjExt).
using Proj: Proj
# CategoricalArrays, for R's ordered factors (INLACategoricalArraysExt).
using CategoricalArrays: CategoricalArrays
using LinearAlgebra
using Random
using SparseArrays
using Statistics
using Test

# The standalone run: INLACompat refuses to run without INLACompatGPL unless
# opted in to the package's MIT implementations, which the suite does for the
# session; its INLACompat parity checks then hold within the tolerances
# measured without the companion (test/golden.jl), and every failure is one.
TEST_GPL || IntegratedNestedLaplaceApproximation.inlacompat_fallbacks!(true)

include("golden.jl")
include("rinla_bugs.jl")
# Which test files run (INLA_TEST_FILES, INLA_TEST_SKIP_SLOW), their timings
# and coverage: each goes through `include_test` (test/impact/include_test.jl).
include("impact/include_test.jl")

@testset "IntegratedNestedLaplaceApproximation.jl" begin
    @testset "golden I/O" begin
        include_test("test_golden_io.jl")
    end
    @testset "GSL and Rmath ($(TEST_GPL ? "INLACompatGPL" : "standalone"))" begin
        include_test("numerics/test_numerical_libraries.jl")
    end
    @testset "MIT replacements for GPL-derived code" begin
        include_test("numerics/test_mit_replacements.jl")
    end
    @testset "GMRF layer" begin
        include_test("gmrf/test_conditioned_gaussian.jl")
        include_test("gmrf/test_golden_gmrf.jl")
        include_test("gmrf/test_taucs.jl")
        include_test("gmrf/test_armpl_kernels.jl")
        include_test("gmrf/test_reordering.jl")
        # R-INLA's inla.qinv, inla.qsolve, inla.qsample, inla.qreordering and inla.scale.model
        include_test("gmrf/test_qtools.jl")
    end
    @testset "hyperparameters and latent models" begin
        include_test("latent/test_latent_models.jl")
        include_test("latent/test_golden_latent.jl")
        include_test("latent/test_structured_latent.jl")
        # R-INLA's graph files: inla.read.graph, inla.write.graph, inla.debug.graph, inla.geobugs2inla
        include_test("latent/test_graph_files.jl")
        # R-INLA's helpers of the AR(p) and FGN models: inla.ar.*, inla.fgn
        include_test("latent/test_model_helpers.jl")
        include_test("latent/test_extended_latent.jl")          # M14
        # M18: the remaining R-INLA latent models
        include_test("latent/test_latent_m18.jl")
        # The PC priors as distributions on the user scale: R-INLA's inla.pc.[dpqr]* functions
        include_test("latent/test_pc_prior_functions.jl")
        # R-INLA's remaining prior names in fits: ref.ar, pc.ar, jeffreystdf, pc.spde.GA
        include_test("latent/test_prior_gaps.jl")
    end
    @testset "likelihoods" begin
        include_test("likelihoods/test_likelihoods.jl")
        include_test("likelihoods/test_golden_likelihoods.jl")
        include_test("likelihoods/test_families.jl")
        include_test("likelihoods/test_golden_families.jl")
        include_test("likelihoods/test_families_m15.jl")
        include_test("likelihoods/test_golden_families_m15.jl")
        # M16: links for probabilities and bgev covariates.
        include_test("likelihoods/test_links_m16.jl")
        # M17: R-INLA's remaining likelihood families
        include_test("likelihoods/test_families_m17.jl")
        # Vector-valued (MData) responses and their families
        include_test("likelihoods/test_families_mdata.jl")
        # R-INLA's remaining families (egp, fmri, binomialmix, fl, ...) and control.mix
        include_test("likelihoods/test_families_gaps.jl")
        # Modular families: Family(...) and the type-based interface
        include_test("likelihoods/test_family_api.jl")
        # The quantile links of xpoisson, xbinomial and exppower, iidlogitbeta's loga link, iidgamma
        include_test("likelihoods/test_links_gaps.jl")
    end
    @testset "inner Laplace step" begin
        include_test("inference/test_laplace.jl")
        include_test("inference/test_golden_laplace.jl")
    end
    @testset "θ level" begin
        include_test("inference/test_designs.jl")
        include_test("inference/test_theta_mode.jl")
        include_test("inference/test_inla_optimizer.jl")
        include_test("inference/test_theta_posterior.jl")
        include_test("inference/test_theta_interpolators.jl")
    end
    @testset "latent marginals" begin
        include_test("inference/test_latent_posterior.jl")
        include_test("inference/test_structured_posterior.jl")
    end
    @testset "front end" begin
        include_test("frontend/test_inla.jl")
        include_test("frontend/test_control_mode.jl")
        include_test("frontend/test_control_inla.jl")
        include_test("frontend/test_formula.jl")
        include_test("frontend/test_deprecated.jl")
        include_test("frontend/test_structured_inla.jl")
        include_test("frontend/test_families_inla.jl")
        # R-INLA's survival likelihoods in their tails (its fork's fixes 126 and 127)
        include_test("frontend/test_survival_tails_inla.jl")
        include_test("frontend/test_marginals.jl")
        include_test("frontend/test_extended_inla.jl")          # M14
        include_test("frontend/test_families_m15_inla.jl")      # M15
        # M16: links for probabilities and bgev covariates.
        include_test("frontend/test_links_m16_inla.jl")
        # M17: R-INLA's remaining likelihood families
        include_test("frontend/test_families_m17_inla.jl")
        # Vector-valued (MData) responses and their families
        include_test("frontend/test_families_mdata_inla.jl")
        # M18: the remaining R-INLA latent models
        include_test("frontend/test_latent_m18_inla.jl")
        # Areal models of vignettes 12-16: UniformSD, UserLatent graphs, LinearCombinations
        include_test("frontend/test_areal_inla.jl")
        # R-INLA's remaining families and control.mix, end to end
        include_test("frontend/test_families_gaps_inla.jl")
        # UserLatent with a mean (rgeneric's mu)
        include_test("latent/test_user_latent_mean.jl")
        # ar1's mean hyperparameter, free and fixed, end to end
        include_test("latent/test_ar1_mean.jl")
        # UserLikelihood: R-INLA's cloglike
        include_test("frontend/test_user_likelihood.jl")
        # R-INLA's families re-expressed with Family(...): parity with the built-ins and R-INLA
        include_test("frontend/test_family_parity.jl")
        # The links that R-INLA fits and the package lacked, and iidgamma, against R-INLA
        include_test("frontend/test_links_gaps_inla.jl")
        # rinla_family and rinla_link: R-INLA's likelihood and link names
        include_test("frontend/test_rinla_names.jl")
        # R-INLA's inla.group and inla.idx, and f(bin_covariate(x), ...) terms
        include_test("frontend/test_inla_group.jl")
        # control.fixed's correlation.matrix and inla()'s contrasts
        include_test("frontend/test_fixed_effects_options.jl")
        # control.expert's globalconstr
        include_test("frontend/test_global_constraints.jl")
        # inla.cpo: refits without the observations
        include_test("frontend/test_inla_cpo.jl")
        # inla()'s selection: the joint approximation of selected nodes and its functions
        include_test("frontend/test_selection.jl")
        # control.update and inla.cut
        include_test("frontend/test_control_update.jl")
        # inla()'s lp_scale: hyperparameters scaling groups of linear predictors
        include_test("frontend/test_lp_scale.jl")
        # R-INLA's smaller options: disable.gaussian.check, vb.correct, remove.names, graph and q
        include_test("frontend/test_smaller_options.jl")
        # R-INLA's helpers of fits: priors.used, merge, scopy.summary, nmix.lambda.fitted, iidkd.sample, agaussian
        include_test("frontend/test_result_helpers.jl")
        # Bayesian model averaging and INLA within Metropolis–Hastings (R's INLABMA)
        include_test("frontend/test_model_averaging.jl")
        # inla.knmodels: Knorr-Held's space-time interactions
        include_test("frontend/test_knmodels.jl")
        # R-INLA's small helpers: inla.stack.LHS/RHS and inla.link.invqpoisson
        include_test("frontend/test_rinla_helpers.jl")
        # INLAjoint's joint models of longitudinal and time-to-event data
        include_test("frontend/test_joint_models.jl")
    end
    @testset "model criteria" begin
        include_test("criteria/test_criteria.jl")
        include_test("criteria/test_criteria_m15.jl")
        include_test("criteria/test_criteria_survival.jl")
        include_test("criteria/test_criteria_mdata.jl")
        include_test("criteria/test_criteria_pit.jl")
    end
    @testset "posterior sampling" begin
        include_test("inference/test_sampling.jl")
    end
    # The excursions package's excursion sets, contour credible regions, contour maps and Gaussian integrals
    @testset "excursion sets and contour maps" begin
        include_test("excursions/test_excursions.jl")
    end
    @testset "inlabru" begin
        include_test("bru/test_bru.jl")
        include_test("bru/test_lgcp.jl")
        # fmesher's integration on sphere meshes; lattices and rasters
        include_test("bru/test_integration_spaces.jl")
        include_test("bru/test_sphere_lines.jl")
        # inlabru's mapper algebra
        include_test("bru/test_mappers.jl")
    end
    @testset "SPDE models and meshes" begin
        include_test("spde/test_meshes.jl")
        # fmesher's mesh generator (fmesher_rcdt)
        include_test("spde/test_fmesher_rcdt.jl")
        include_test("spde/test_mesh_generation.jl")
        # fmesher's lattices, evaluators and pixel grids
        include_test("spde/test_lattice.jl")
        # fmesher's domain boundaries: contours, non-convex hulls, segments
        include_test("spde/test_nonconvex_hull.jl")
        # fmesher's coordinate reference systems, with Proj.jl
        include_test("spde/test_crs.jl")
        # fmesher's tensor product function spaces; inlabru's space-time fit
        include_test("spde/test_tensor.jl")
        # fmesher's finite element and basis extras
        include_test("spde/test_fem_extras.jl")
        # fmesher's raw bases and Matérn tools
        include_test("spde/test_matern.jl")
        # fmesher's mesh utilities
        include_test("spde/test_mesh_utilities.jl")
        include_test("spde/test_mesh_intersection.jl")
        # fmesher's barycentric coordinates, manifolds and fm_assess
        include_test("spde/test_barycentric.jl")
        # GeoInterface: its geometries and CRSs as the package's
        include_test("spde/test_geointerface.jl")
        include_test("spde/test_spde_models.jl")
        # R-INLA's barrier model
        include_test("spde/test_barrier.jl")
        # R-INLA's SPDE helpers: inla.spde.precision, inla.spde2.theta2phi*, inla.spde.make.block.A,
        # inla.spde2.matern.sd.basis, and inla.matern.cov's oscillating models
        include_test("spde/test_spde_helpers.jl")
        # R-INLA's mesh helpers: inla.mesh.query and inla.mesh.assessment
        include_test("spde/test_mesh_helpers.jl")
        # fmesher's fm_delaunay_2d (R-INLA's inla.delaunay), with R's chull
        include_test("spde/test_delaunay.jl")
        include_test("frontend/test_spde_inla.jl")
    end
    # M19: inla.stack, SPDE groups, spherical and degree-2 meshes, spde3.
    @testset "stacks and SPDE extensions" begin
        include_test("frontend/test_stack.jl")
        # Stacks with several likelihoods (a response matrix)
        include_test("frontend/test_stack_families.jl")
        include_test("spde/test_spde_groups.jl")
        include_test("spde/test_sphere.jl")
        include_test("spde/test_mesh_3d.jl")
        include_test("spde/test_degree2.jl")
        include_test("spde/test_spde3.jl")
    end
    # The public names beside the former ones, and StatsAPI's methods for fits.
    @testset "public API names" begin
        include_test("frontend/test_api_names.jl")
    end
    # Makie's and Rasters.jl's tests (the extensions INLAMakieExt and
    # INLARastersExt) are opt-in groups, in environments of their own, as
    # their precompilation takes tens of minutes (test/optional/runtests.jl):
    # INLA_TEST_PLOTS=true and INLA_TEST_RASTERS=true run them here too.
    @testset "opt-in groups" begin
        include_test("optional/test_unloaded.jl")
    end
    # ExactNumerics reaches no GPL hook (counted in the standalone run).
    @test IntegratedNestedLaplaceApproximation.EXACT_HOOK_CALLS[] == 0
end
