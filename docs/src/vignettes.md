# [Vignettes](@id vignettes)

Eighty-two worked vignettes, a course in INLA in fourteen parts, live in
the repository's [`vignettes/`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes)
directory. Each is a pair of Quarto documents, with their rendered
Markdown checked in: a Julia vignette, and an R companion in its `R/`
subdirectory that runs the same analysis with R-INLA, inlabru and
fmesher on the *same* data, under the same headings, so that the results
can be compared side by side.

Each R companion fits its models twice, with the official builds of
R-INLA, fmesher and inlabru and with forked builds that carry the fixes
of the bugs that this package fixes ([Upstream bugs and fixes](@ref)),
and names the fix behind each difference in its section "Official and
forked R-INLA". Each Julia vignette sets its fits, with the default
numerics and with `INLACompat()`, beside both builds' in its section
"Comparison with R-INLA" ([Numerics and parity](@ref)).

Simulated data are produced by `vignettes/generate_data.jl` with fixed
seeds, and data from R packages and other sources are exported to CSV by
`vignettes/export_data.R`, so that both languages read the same inputs.
Data distributed under the GNU General Public License, or without a
licence for redistribution, are not checked in: the R vignettes download
or write them when they are rendered. The rest are included for the
vignettes only; they are not part of the package. Each vignette's own
`README.md` gives the provenance and licence of its data.

Each vignette below is a page of this documentation, and so is its R
companion, linked from the vignette and from the table.

[`vignettes/README.md`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/README.md)
explains how to render the vignettes, including how to point the R
companions at the forked builds, and lists the data;
[`vignettes/STYLE.md`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/STYLE.md) is the
house style, with the render recipe in its section
[Rendering](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/STYLE.md#rendering).

## Part I. Foundations

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`01_inla_basics`](tutorials/01_inla_basics.md) | Latent Gaussian models and a first INLA fit | [R](tutorials/R/01_inla_basics.md) |
| [`02_linear_regression`](tutorials/02_linear_regression.md) | Bayesian linear regression | [R](tutorials/R/02_linear_regression.md) |
| [`03_glm`](tutorials/03_glm.md) | Generalised linear models: logistic and Poisson regression | [R](tutorials/R/03_glm.md) |
| [`04_posterior_marginals`](tutorials/04_posterior_marginals.md) | Posterior marginals, transformations and posterior sampling | [R](tutorials/R/04_posterior_marginals.md) |
| [`05_predictor_matrix`](tutorials/05_predictor_matrix.md) | The predictor matrix, linear combinations, constraints and stacks | [R](tutorials/R/05_predictor_matrix.md) |

## Part II. Priors and posteriors

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`06_priors`](tutorials/06_priors.md) | Choosing priors | [R](tutorials/R/06_priors.md) |
| [`07_scaling_igmrf`](tutorials/07_scaling_igmrf.md) | Scaling intrinsic GMRFs and their priors | [R](tutorials/R/07_scaling_igmrf.md) |
| [`08_prior_sensitivity`](tutorials/08_prior_sensitivity.md) | Prior sensitivity, updating and joint priors | [R](tutorials/R/08_prior_sensitivity.md) |

## Part III. Model checking, comparison and cross-validation

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`09_model_criteria`](tutorials/09_model_criteria.md) | Marginal likelihood, DIC, WAIC, CPO and PIT | [R](tutorials/R/09_model_criteria.md) |
| [`10_cross_validation`](tutorials/10_cross_validation.md) | Leave-one-out and leave-group-out cross-validation | [R](tutorials/R/10_cross_validation.md) |
| [`11_model_criticism`](tutorials/11_model_criticism.md) | Group-wise model criticism and conflict diagnostics | [R](tutorials/R/11_model_criticism.md) |

## Part IV. Mixed models (GLMMs)

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`12_glmm_binomial`](tutorials/12_glmm_binomial.md) | A binomial GLMM with overdispersion | [R](tutorials/R/12_glmm_binomial.md) |
| [`13_lmm_designs`](tutorials/13_lmm_designs.md) | Linear mixed models for designed experiments | [R](tutorials/R/13_lmm_designs.md) |
| [`14_longitudinal_mixed`](tutorials/14_longitudinal_mixed.md) | Random intercepts and slopes for longitudinal data | [R](tutorials/R/14_longitudinal_mixed.md) |
| [`15_glmm_counts_binary`](tutorials/15_glmm_counts_binary.md) | Poisson and binary GLMMs, and replicated AR(1) effects | [R](tutorials/R/15_glmm_counts_binary.md) |
| [`16_crossed_effects`](tutorials/16_crossed_effects.md) | Crossed random effects: salamander mating | [R](tutorials/R/16_crossed_effects.md) |
| [`17_meta_analysis`](tutorials/17_meta_analysis.md) | Bivariate meta-analysis of diagnostic test accuracy | [R](tutorials/R/17_meta_analysis.md) |
| [`18_conditional_logit`](tutorials/18_conditional_logit.md) | Conditional logistic regression and step-selection functions | [R](tutorials/R/18_conditional_logit.md) |

## Part V. Likelihood families

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`19_overdispersion`](tutorials/19_overdispersion.md) | Overdispersed counts | [R](tutorials/R/19_overdispersion.md) |
| [`20_zero_inflation`](tutorials/20_zero_inflation.md) | Zero-inflated and hurdle models | [R](tutorials/R/20_zero_inflation.md) |
| [`21_ordinal_multinomial`](tutorials/21_ordinal_multinomial.md) | Ordinal and multinomial responses | [R](tutorials/R/21_ordinal_multinomial.md) |
| [`22_continuous_families`](tutorials/22_continuous_families.md) | Gamma, log-normal, beta and Tweedie responses | [R](tutorials/R/22_continuous_families.md) |
| [`23_quantile_regression`](tutorials/23_quantile_regression.md) | Quantile regression for counts | [R](tutorials/R/23_quantile_regression.md) |
| [`24_measurement_error`](tutorials/24_measurement_error.md) | Measurement error in covariates: classical and Berkson models | [R](tutorials/R/24_measurement_error.md) |
| [`25_missing_data`](tutorials/25_missing_data.md) | Missing responses and covariates | [R](tutorials/R/25_missing_data.md) |
| [`26_nmixture_occupancy`](tutorials/26_nmixture_occupancy.md) | Abundance and occupancy from repeated counts | [R](tutorials/R/26_nmixture_occupancy.md) |

## Part VI. Smoothing and time series

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`27_random_walk_smoothing`](tutorials/27_random_walk_smoothing.md) | Smoothing with random walks | [R](tutorials/R/27_random_walk_smoothing.md) |
| [`28_additive_models`](tutorials/28_additive_models.md) | Generalised additive models | [R](tutorials/R/28_additive_models.md) |
| [`29_gp_regression`](tutorials/29_gp_regression.md) | Gaussian process regression in one dimension | [R](tutorials/R/29_gp_regression.md) |
| [`30_seasonal_time_series`](tutorials/30_seasonal_time_series.md) | Cyclic and seasonal effects: rain in Tokyo and road casualties in Great Britain | [R](tutorials/R/30_seasonal_time_series.md) |
| [`31_dynamic_linear_models`](tutorials/31_dynamic_linear_models.md) | Dynamic linear models and forecasting | [R](tutorials/R/31_dynamic_linear_models.md) |
| [`32_dynamic_regression`](tutorials/32_dynamic_regression.md) | Structural time series and dynamic regression | [R](tutorials/R/32_dynamic_regression.md) |
| [`33_count_time_series`](tutorials/33_count_time_series.md) | Dynamic models for count time series | [R](tutorials/R/33_count_time_series.md) |
| [`34_stochastic_volatility`](tutorials/34_stochastic_volatility.md) | Stochastic volatility | [R](tutorials/R/34_stochastic_volatility.md) |
| [`35_long_memory`](tutorials/35_long_memory.md) | Long memory with fractional Gaussian noise | [R](tutorials/R/35_long_memory.md) |

## Part VII. Survival, cure and joint models

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`36_parametric_survival`](tutorials/36_parametric_survival.md) | Parametric survival models: proportional hazards and accelerated failure times | [R](tutorials/R/36_parametric_survival.md) |
| [`37_cox_models`](tutorials/37_cox_models.md) | Cox models: piecewise baselines, strata, time-varying covariates and interval censoring | [R](tutorials/R/37_cox_models.md) |
| [`38_frailty_recurrent`](tutorials/38_frailty_recurrent.md) | Frailty models and recurrent events | [R](tutorials/R/38_frailty_recurrent.md) |
| [`39_cure_models`](tutorials/39_cure_models.md) | Mixture cure models and defective distributions | [R](tutorials/R/39_cure_models.md) |
| [`40_competing_risks_multistate`](tutorials/40_competing_risks_multistate.md) | Competing risks and multi-state models | [R](tutorials/R/40_competing_risks_multistate.md) |
| [`41_spatial_survival`](tutorials/41_spatial_survival.md) | Survival with a spatial field: leukaemia in north-west England | [R](tutorials/R/41_spatial_survival.md) |
| [`42_longitudinal_markers`](tutorials/42_longitudinal_markers.md) | Longitudinal models for non-Gaussian markers | [R](tutorials/R/42_longitudinal_markers.md) |
| [`43_joint_models`](tutorials/43_joint_models.md) | Joint models of longitudinal and time-to-event data | [R](tutorials/R/43_joint_models.md) |

## Part VIII. Areal data: disease mapping, space–time models and confounding

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`44_disease_mapping`](tutorials/44_disease_mapping.md) | Disease mapping with the BYM2 model | [R](tutorials/R/44_disease_mapping.md) |
| [`45_areal_models`](tutorials/45_areal_models.md) | Areal and lattice models compared | [R](tutorials/R/45_areal_models.md) |
| [`46_spacetime_disease_mapping`](tutorials/46_spacetime_disease_mapping.md) | Spatio-temporal disease mapping | [R](tutorials/R/46_spacetime_disease_mapping.md) |
| [`47_spatial_confounding`](tutorials/47_spatial_confounding.md) | Spatial confounding and restricted regression | [R](tutorials/R/47_spatial_confounding.md) |

## Part IX. Multivariate models

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`48_multiple_likelihoods`](tutorials/48_multiple_likelihoods.md) | Several likelihoods, shared effects and copies | [R](tutorials/R/48_multiple_likelihoods.md) |
| [`49_multivariate_areal`](tutorials/49_multivariate_areal.md) | Multivariate CAR and shared component models | [R](tutorials/R/49_multivariate_areal.md) |
| [`50_coregionalisation`](tutorials/50_coregionalisation.md) | Multivariate geostatistics with the linear model of coregionalisation | [R](tutorials/R/50_coregionalisation.md) |
| [`51_compositional`](tutorials/51_compositional.md) | Compositional data with the logistic-normal Dirichlet model | [R](tutorials/R/51_compositional.md) |

## Part X. SPDE geostatistics

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`52_spde_intro`](tutorials/52_spde_intro.md) | Gaussian fields through the SPDE | [R](tutorials/R/52_spde_intro.md) |
| [`53_meshes`](tutorials/53_meshes.md) | Building and checking meshes | [R](tutorials/R/53_meshes.md) |
| [`54_geostat_binomial`](tutorials/54_geostat_binomial.md) | Binomial geostatistics: malaria in The Gambia | [R](tutorials/R/54_geostat_binomial.md) |
| [`55_geostat_rainfall`](tutorials/55_geostat_rainfall.md) | Non-Gaussian geostatistics: rainfall in Paraná | [R](tutorials/R/55_geostat_rainfall.md) |
| [`56_geostat_prediction`](tutorials/56_geostat_prediction.md) | Geostatistical prediction and its assessment: PM2.5 in the USA | [R](tutorials/R/56_geostat_prediction.md) |
| [`57_spacetime_spde`](tutorials/57_spacetime_spde.md) | Space-time SPDE models | [R](tutorials/R/57_spacetime_spde.md) |
| [`58_barrier`](tutorials/58_barrier.md) | Physical barriers: the Barrier model | [R](tutorials/R/58_barrier.md) |
| [`59_nonstationary_spde`](tutorials/59_nonstationary_spde.md) | Non-stationary fields: covariates in the covariance | [R](tutorials/R/59_nonstationary_spde.md) |
| [`60_spatially_varying_coefficients`](tutorials/60_spatially_varying_coefficients.md) | Spatially varying coefficients | [R](tutorials/R/60_spatially_varying_coefficients.md) |
| [`61_preferential_sampling`](tutorials/61_preferential_sampling.md) | Geostatistics under preferential sampling | [R](tutorials/R/61_preferential_sampling.md) |
| [`62_change_of_support`](tutorials/62_change_of_support.md) | Misaligned data and change of support | [R](tutorials/R/62_change_of_support.md) |

## Part XI. Point processes and inlabru

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`63_inlabru_1d`](tutorials/63_inlabru_1d.md) | inlabru in one dimension: components, random fields and a Cox process | [R](tutorials/R/63_inlabru_1d.md) |
| [`64_lgcp_2d`](tutorials/64_lgcp_2d.md) | Log-Gaussian Cox processes in two dimensions | [R](tutorials/R/64_lgcp_2d.md) |
| [`65_lgcp_covariates`](tutorials/65_lgcp_covariates.md) | Point processes with spatial covariates | [R](tutorials/R/65_lgcp_covariates.md) |
| [`66_plot_sampling`](tutorials/66_plot_sampling.md) | Plot sampling and aggregated counts | [R](tutorials/R/66_plot_sampling.md) |
| [`67_distance_sampling`](tutorials/67_distance_sampling.md) | Distance sampling | [R](tutorials/R/67_distance_sampling.md) |
| [`68_joint_point_processes`](tutorials/68_joint_point_processes.md) | Several point patterns with shared fields | [R](tutorials/R/68_joint_point_processes.md) |
| [`69_spatiotemporal_lgcp`](tutorials/69_spatiotemporal_lgcp.md) | A space-time log-Gaussian Cox process | [R](tutorials/R/69_spatiotemporal_lgcp.md) |
| [`70_point_process_checking`](tutorials/70_point_process_checking.md) | Residuals, cross-validation and scores for point processes | [R](tutorials/R/70_point_process_checking.md) |
| [`71_nonlinear_predictors`](tutorials/71_nonlinear_predictors.md) | Non-linear predictors and iterated INLA | [R](tutorials/R/71_nonlinear_predictors.md) |
| [`72_lgcp_dual_mesh`](tutorials/72_lgcp_dual_mesh.md) | Log-Gaussian Cox processes with plain INLA | [R](tutorials/R/72_lgcp_dual_mesh.md) |
| [`73_data_integration`](tutorials/73_data_integration.md) | Integrating presence-absence and presence-only data | [R](tutorials/R/73_data_integration.md) |

## Part XII. Extremes

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`74_extremes`](tutorials/74_extremes.md) | Block maxima and threshold exceedances | [R](tutorials/R/74_extremes.md) |
| [`75_spatial_extremes`](tutorials/75_spatial_extremes.md) | Spatial threshold exceedances | [R](tutorials/R/75_spatial_extremes.md) |

## Part XIII. Custom models

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`76_user_latent_models`](tutorials/76_user_latent_models.md) | User-defined latent models | [R](tutorials/R/76_user_latent_models.md) |
| [`77_custom_likelihood`](tutorials/77_custom_likelihood.md) | A likelihood R-INLA lacks: the Conway–Maxwell–Poisson | [R](tutorials/R/77_custom_likelihood.md) |
| [`78_bma_inla_mcmc`](tutorials/78_bma_inla_mcmc.md) | Bayesian model averaging and INLA within MCMC | [R](tutorials/R/78_bma_inla_mcmc.md) |
| [`79_spatial_econometrics`](tutorials/79_spatial_econometrics.md) | Spatial econometric models with the slm latent model | [R](tutorials/R/79_spatial_econometrics.md) |

## Part XIV. Numerical strategies

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`80_integration_strategies`](tutorials/80_integration_strategies.md) | Integrating over the hyperparameters | [R](tutorials/R/80_integration_strategies.md) |
| [`81_compact_mode_vb`](tutorials/81_compact_mode_vb.md) | Compact mode and the variational Bayes correction | [R](tutorials/R/81_compact_mode_vb.md) |
| [`82_gmrf_toolbox`](tutorials/82_gmrf_toolbox.md) | Gaussian Markov random fields: sampling, solving and reordering | [R](tutorials/R/82_gmrf_toolbox.md) |
