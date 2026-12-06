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

[`vignettes/README.md`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/README.md)
explains how to render the vignettes, including how to point the R
companions at the forked builds, and lists the data;
[`vignettes/STYLE.md`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/STYLE.md) is the
house style, with the render recipe in its section
[Rendering](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/STYLE.md#rendering).

## Part I. Foundations

| Vignette | Topic |
|:---|:---|
| [`01_inla_basics`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/01_inla_basics) | Latent Gaussian models and a first INLA fit |
| [`02_linear_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/02_linear_regression) | Bayesian linear regression |
| [`03_glm`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/03_glm) | Generalised linear models: logistic and Poisson regression |
| [`04_posterior_marginals`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/04_posterior_marginals) | Posterior marginals, transformations and posterior sampling |
| [`05_predictor_matrix`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/05_predictor_matrix) | The predictor matrix, linear combinations, constraints and stacks |

## Part II. Priors and posteriors

| Vignette | Topic |
|:---|:---|
| [`06_priors`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/06_priors) | Choosing priors |
| [`07_scaling_igmrf`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/07_scaling_igmrf) | Scaling intrinsic GMRFs and their priors |
| [`08_prior_sensitivity`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/08_prior_sensitivity) | Prior sensitivity, updating and joint priors |

## Part III. Model checking, comparison and cross-validation

| Vignette | Topic |
|:---|:---|
| [`09_model_criteria`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/09_model_criteria) | Marginal likelihood, DIC, WAIC, CPO and PIT |
| [`10_cross_validation`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/10_cross_validation) | Leave-one-out and leave-group-out cross-validation |
| [`11_model_criticism`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/11_model_criticism) | Group-wise model criticism and conflict diagnostics |

## Part IV. Mixed models (GLMMs)

| Vignette | Topic |
|:---|:---|
| [`12_glmm_binomial`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/12_glmm_binomial) | A binomial GLMM with overdispersion |
| [`13_lmm_designs`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/13_lmm_designs) | Linear mixed models for designed experiments |
| [`14_longitudinal_mixed`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/14_longitudinal_mixed) | Random intercepts and slopes for longitudinal data |
| [`15_glmm_counts_binary`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/15_glmm_counts_binary) | Poisson and binary GLMMs, and replicated AR(1) effects |
| [`16_crossed_effects`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/16_crossed_effects) | Crossed random effects: salamander mating |
| [`17_meta_analysis`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/17_meta_analysis) | Bivariate meta-analysis of diagnostic test accuracy |
| [`18_conditional_logit`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/18_conditional_logit) | Conditional logistic regression and step-selection functions |

## Part V. Likelihood families

| Vignette | Topic |
|:---|:---|
| [`19_overdispersion`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/19_overdispersion) | Overdispersed counts |
| [`20_zero_inflation`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/20_zero_inflation) | Zero-inflated and hurdle models |
| [`21_ordinal_multinomial`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/21_ordinal_multinomial) | Ordinal and multinomial responses |
| [`22_continuous_families`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/22_continuous_families) | Gamma, log-normal, beta and Tweedie responses |
| [`23_quantile_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/23_quantile_regression) | Quantile regression for counts |
| [`24_measurement_error`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/24_measurement_error) | Measurement error in covariates: classical and Berkson models |
| [`25_missing_data`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/25_missing_data) | Missing responses and covariates |
| [`26_nmixture_occupancy`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/26_nmixture_occupancy) | Abundance and occupancy from repeated counts |

## Part VI. Smoothing and time series

| Vignette | Topic |
|:---|:---|
| [`27_random_walk_smoothing`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/27_random_walk_smoothing) | Smoothing with random walks |
| [`28_additive_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/28_additive_models) | Generalised additive models |
| [`29_gp_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/29_gp_regression) | Gaussian process regression in one dimension |
| [`30_seasonal_time_series`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/30_seasonal_time_series) | Cyclic and seasonal effects: rain in Tokyo and road casualties in Great Britain |
| [`31_dynamic_linear_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/31_dynamic_linear_models) | Dynamic linear models and forecasting |
| [`32_dynamic_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/32_dynamic_regression) | Structural time series and dynamic regression |
| [`33_count_time_series`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/33_count_time_series) | Dynamic models for count time series |
| [`34_stochastic_volatility`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/34_stochastic_volatility) | Stochastic volatility |
| [`35_long_memory`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/35_long_memory) | Long memory with fractional Gaussian noise |

## Part VII. Survival, cure and joint models

| Vignette | Topic |
|:---|:---|
| [`36_parametric_survival`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/36_parametric_survival) | Parametric survival models: proportional hazards and accelerated failure times |
| [`37_cox_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/37_cox_models) | Cox models: piecewise baselines, strata, time-varying covariates and interval censoring |
| [`38_frailty_recurrent`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/38_frailty_recurrent) | Frailty models and recurrent events |
| [`39_cure_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/39_cure_models) | Mixture cure models and defective distributions |
| [`40_competing_risks_multistate`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/40_competing_risks_multistate) | Competing risks and multi-state models |
| [`41_spatial_survival`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/41_spatial_survival) | Survival with a spatial field: leukaemia in north-west England |
| [`42_longitudinal_markers`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/42_longitudinal_markers) | Longitudinal models for non-Gaussian markers |
| [`43_joint_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/43_joint_models) | Joint models of longitudinal and time-to-event data |

## Part VIII. Areal data: disease mapping, space–time models and confounding

| Vignette | Topic |
|:---|:---|
| [`44_disease_mapping`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/44_disease_mapping) | Disease mapping with the BYM2 model |
| [`45_areal_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/45_areal_models) | Areal and lattice models compared |
| [`46_spacetime_disease_mapping`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/46_spacetime_disease_mapping) | Spatio-temporal disease mapping |
| [`47_spatial_confounding`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/47_spatial_confounding) | Spatial confounding and restricted regression |

## Part IX. Multivariate models

| Vignette | Topic |
|:---|:---|
| [`48_multiple_likelihoods`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/48_multiple_likelihoods) | Several likelihoods, shared effects and copies |
| [`49_multivariate_areal`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/49_multivariate_areal) | Multivariate CAR and shared component models |
| [`50_coregionalisation`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/50_coregionalisation) | Multivariate geostatistics with the linear model of coregionalisation |
| [`51_compositional`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/51_compositional) | Compositional data with the logistic-normal Dirichlet model |

## Part X. SPDE geostatistics

| Vignette | Topic |
|:---|:---|
| [`52_spde_intro`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/52_spde_intro) | Gaussian fields through the SPDE |
| [`53_meshes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/53_meshes) | Building and checking meshes |
| [`54_geostat_binomial`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/54_geostat_binomial) | Binomial geostatistics: malaria in The Gambia |
| [`55_geostat_rainfall`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/55_geostat_rainfall) | Non-Gaussian geostatistics: rainfall in Paraná |
| [`56_geostat_prediction`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/56_geostat_prediction) | Geostatistical prediction and its assessment: PM2.5 in the USA |
| [`57_spacetime_spde`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/57_spacetime_spde) | Space-time SPDE models |
| [`58_barrier`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/58_barrier) | Physical barriers: the Barrier model |
| [`59_nonstationary_spde`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/59_nonstationary_spde) | Non-stationary fields: covariates in the covariance |
| [`60_spatially_varying_coefficients`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/60_spatially_varying_coefficients) | Spatially varying coefficients |
| [`61_preferential_sampling`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/61_preferential_sampling) | Geostatistics under preferential sampling |
| [`62_change_of_support`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/62_change_of_support) | Misaligned data and change of support |

## Part XI. Point processes and inlabru

| Vignette | Topic |
|:---|:---|
| [`63_inlabru_1d`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/63_inlabru_1d) | inlabru in one dimension: components, random fields and a Cox process |
| [`64_lgcp_2d`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/64_lgcp_2d) | Log-Gaussian Cox processes in two dimensions |
| [`65_lgcp_covariates`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/65_lgcp_covariates) | Point processes with spatial covariates |
| [`66_plot_sampling`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/66_plot_sampling) | Plot sampling and aggregated counts |
| [`67_distance_sampling`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/67_distance_sampling) | Distance sampling |
| [`68_joint_point_processes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/68_joint_point_processes) | Several point patterns with shared fields |
| [`69_spatiotemporal_lgcp`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/69_spatiotemporal_lgcp) | A space-time log-Gaussian Cox process |
| [`70_point_process_checking`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/70_point_process_checking) | Residuals, cross-validation and scores for point processes |
| [`71_nonlinear_predictors`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/71_nonlinear_predictors) | Non-linear predictors and iterated INLA |
| [`72_lgcp_dual_mesh`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/72_lgcp_dual_mesh) | Log-Gaussian Cox processes with plain INLA |
| [`73_data_integration`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/73_data_integration) | Integrating presence-absence and presence-only data |

## Part XII. Extremes

| Vignette | Topic |
|:---|:---|
| [`74_extremes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/74_extremes) | Block maxima and threshold exceedances |
| [`75_spatial_extremes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/75_spatial_extremes) | Spatial threshold exceedances |

## Part XIII. Custom models

| Vignette | Topic |
|:---|:---|
| [`76_user_latent_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/76_user_latent_models) | User-defined latent models |
| [`77_custom_likelihood`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/77_custom_likelihood) | A likelihood R-INLA lacks: the Conway–Maxwell–Poisson |
| [`78_bma_inla_mcmc`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/78_bma_inla_mcmc) | Bayesian model averaging and INLA within MCMC |
| [`79_spatial_econometrics`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/79_spatial_econometrics) | Spatial econometric models with the slm latent model |

## Part XIV. Numerical strategies

| Vignette | Topic |
|:---|:---|
| [`80_integration_strategies`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/80_integration_strategies) | Integrating over the hyperparameters |
| [`81_compact_mode_vb`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/81_compact_mode_vb) | Compact mode and the variational Bayes correction |
| [`82_gmrf_toolbox`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/tree/main/vignettes/82_gmrf_toolbox) | Gaussian Markov random fields: sampling, solving and reordering |
