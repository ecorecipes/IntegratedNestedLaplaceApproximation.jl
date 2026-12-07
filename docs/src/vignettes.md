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

The links below open the rendered Markdown on GitHub: the Julia vignette,
and its R companion.

[`vignettes/README.md`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/README.md)
explains how to render the vignettes, including how to point the R
companions at the forked builds, and lists the data;
[`vignettes/STYLE.md`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/STYLE.md) is the
house style, with the render recipe in its section
[Rendering](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/STYLE.md#rendering).

## Part I. Foundations

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`01_inla_basics`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/01_inla_basics/01_inla_basics.md) | Latent Gaussian models and a first INLA fit | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/01_inla_basics/R/01_inla_basics.md) |
| [`02_linear_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/02_linear_regression/02_linear_regression.md) | Bayesian linear regression | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/02_linear_regression/R/02_linear_regression.md) |
| [`03_glm`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/03_glm/03_glm.md) | Generalised linear models: logistic and Poisson regression | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/03_glm/R/03_glm.md) |
| [`04_posterior_marginals`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/04_posterior_marginals/04_posterior_marginals.md) | Posterior marginals, transformations and posterior sampling | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/04_posterior_marginals/R/04_posterior_marginals.md) |
| [`05_predictor_matrix`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/05_predictor_matrix/05_predictor_matrix.md) | The predictor matrix, linear combinations, constraints and stacks | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/05_predictor_matrix/R/05_predictor_matrix.md) |

## Part II. Priors and posteriors

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`06_priors`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/06_priors/06_priors.md) | Choosing priors | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/06_priors/R/06_priors.md) |
| [`07_scaling_igmrf`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/07_scaling_igmrf/07_scaling_igmrf.md) | Scaling intrinsic GMRFs and their priors | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/07_scaling_igmrf/R/07_scaling_igmrf.md) |
| [`08_prior_sensitivity`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/08_prior_sensitivity/08_prior_sensitivity.md) | Prior sensitivity, updating and joint priors | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/08_prior_sensitivity/R/08_prior_sensitivity.md) |

## Part III. Model checking, comparison and cross-validation

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`09_model_criteria`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/09_model_criteria/09_model_criteria.md) | Marginal likelihood, DIC, WAIC, CPO and PIT | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/09_model_criteria/R/09_model_criteria.md) |
| [`10_cross_validation`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/10_cross_validation/10_cross_validation.md) | Leave-one-out and leave-group-out cross-validation | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/10_cross_validation/R/10_cross_validation.md) |
| [`11_model_criticism`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/11_model_criticism/11_model_criticism.md) | Group-wise model criticism and conflict diagnostics | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/11_model_criticism/R/11_model_criticism.md) |

## Part IV. Mixed models (GLMMs)

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`12_glmm_binomial`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/12_glmm_binomial/12_glmm_binomial.md) | A binomial GLMM with overdispersion | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/12_glmm_binomial/R/12_glmm_binomial.md) |
| [`13_lmm_designs`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/13_lmm_designs/13_lmm_designs.md) | Linear mixed models for designed experiments | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/13_lmm_designs/R/13_lmm_designs.md) |
| [`14_longitudinal_mixed`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/14_longitudinal_mixed/14_longitudinal_mixed.md) | Random intercepts and slopes for longitudinal data | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/14_longitudinal_mixed/R/14_longitudinal_mixed.md) |
| [`15_glmm_counts_binary`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/15_glmm_counts_binary/15_glmm_counts_binary.md) | Poisson and binary GLMMs, and replicated AR(1) effects | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/15_glmm_counts_binary/R/15_glmm_counts_binary.md) |
| [`16_crossed_effects`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/16_crossed_effects/16_crossed_effects.md) | Crossed random effects: salamander mating | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/16_crossed_effects/R/16_crossed_effects.md) |
| [`17_meta_analysis`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/17_meta_analysis/17_meta_analysis.md) | Bivariate meta-analysis of diagnostic test accuracy | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/17_meta_analysis/R/17_meta_analysis.md) |
| [`18_conditional_logit`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/18_conditional_logit/18_conditional_logit.md) | Conditional logistic regression and step-selection functions | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/18_conditional_logit/R/18_conditional_logit.md) |

## Part V. Likelihood families

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`19_overdispersion`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/19_overdispersion/19_overdispersion.md) | Overdispersed counts | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/19_overdispersion/R/19_overdispersion.md) |
| [`20_zero_inflation`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/20_zero_inflation/20_zero_inflation.md) | Zero-inflated and hurdle models | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/20_zero_inflation/R/20_zero_inflation.md) |
| [`21_ordinal_multinomial`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/21_ordinal_multinomial/21_ordinal_multinomial.md) | Ordinal and multinomial responses | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/21_ordinal_multinomial/R/21_ordinal_multinomial.md) |
| [`22_continuous_families`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/22_continuous_families/22_continuous_families.md) | Gamma, log-normal, beta and Tweedie responses | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/22_continuous_families/R/22_continuous_families.md) |
| [`23_quantile_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/23_quantile_regression/23_quantile_regression.md) | Quantile regression for counts | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/23_quantile_regression/R/23_quantile_regression.md) |
| [`24_measurement_error`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/24_measurement_error/24_measurement_error.md) | Measurement error in covariates: classical and Berkson models | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/24_measurement_error/R/24_measurement_error.md) |
| [`25_missing_data`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/25_missing_data/25_missing_data.md) | Missing responses and covariates | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/25_missing_data/R/25_missing_data.md) |
| [`26_nmixture_occupancy`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/26_nmixture_occupancy/26_nmixture_occupancy.md) | Abundance and occupancy from repeated counts | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/26_nmixture_occupancy/R/26_nmixture_occupancy.md) |

## Part VI. Smoothing and time series

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`27_random_walk_smoothing`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/27_random_walk_smoothing/27_random_walk_smoothing.md) | Smoothing with random walks | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/27_random_walk_smoothing/R/27_random_walk_smoothing.md) |
| [`28_additive_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/28_additive_models/28_additive_models.md) | Generalised additive models | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/28_additive_models/R/28_additive_models.md) |
| [`29_gp_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/29_gp_regression/29_gp_regression.md) | Gaussian process regression in one dimension | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/29_gp_regression/R/29_gp_regression.md) |
| [`30_seasonal_time_series`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/30_seasonal_time_series/30_seasonal_time_series.md) | Cyclic and seasonal effects: rain in Tokyo and road casualties in Great Britain | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/30_seasonal_time_series/R/30_seasonal_time_series.md) |
| [`31_dynamic_linear_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/31_dynamic_linear_models/31_dynamic_linear_models.md) | Dynamic linear models and forecasting | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/31_dynamic_linear_models/R/31_dynamic_linear_models.md) |
| [`32_dynamic_regression`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/32_dynamic_regression/32_dynamic_regression.md) | Structural time series and dynamic regression | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/32_dynamic_regression/R/32_dynamic_regression.md) |
| [`33_count_time_series`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/33_count_time_series/33_count_time_series.md) | Dynamic models for count time series | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/33_count_time_series/R/33_count_time_series.md) |
| [`34_stochastic_volatility`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/34_stochastic_volatility/34_stochastic_volatility.md) | Stochastic volatility | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/34_stochastic_volatility/R/34_stochastic_volatility.md) |
| [`35_long_memory`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/35_long_memory/35_long_memory.md) | Long memory with fractional Gaussian noise | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/35_long_memory/R/35_long_memory.md) |

## Part VII. Survival, cure and joint models

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`36_parametric_survival`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/36_parametric_survival/36_parametric_survival.md) | Parametric survival models: proportional hazards and accelerated failure times | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/36_parametric_survival/R/36_parametric_survival.md) |
| [`37_cox_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/37_cox_models/37_cox_models.md) | Cox models: piecewise baselines, strata, time-varying covariates and interval censoring | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/37_cox_models/R/37_cox_models.md) |
| [`38_frailty_recurrent`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/38_frailty_recurrent/38_frailty_recurrent.md) | Frailty models and recurrent events | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/38_frailty_recurrent/R/38_frailty_recurrent.md) |
| [`39_cure_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/39_cure_models/39_cure_models.md) | Mixture cure models and defective distributions | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/39_cure_models/R/39_cure_models.md) |
| [`40_competing_risks_multistate`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/40_competing_risks_multistate/40_competing_risks_multistate.md) | Competing risks and multi-state models | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/40_competing_risks_multistate/R/40_competing_risks_multistate.md) |
| [`41_spatial_survival`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/41_spatial_survival/41_spatial_survival.md) | Survival with a spatial field: leukaemia in north-west England | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/41_spatial_survival/R/41_spatial_survival.md) |
| [`42_longitudinal_markers`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/42_longitudinal_markers/42_longitudinal_markers.md) | Longitudinal models for non-Gaussian markers | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/42_longitudinal_markers/R/42_longitudinal_markers.md) |
| [`43_joint_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/43_joint_models/43_joint_models.md) | Joint models of longitudinal and time-to-event data | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/43_joint_models/R/43_joint_models.md) |

## Part VIII. Areal data: disease mapping, space–time models and confounding

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`44_disease_mapping`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/44_disease_mapping/44_disease_mapping.md) | Disease mapping with the BYM2 model | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/44_disease_mapping/R/44_disease_mapping.md) |
| [`45_areal_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/45_areal_models/45_areal_models.md) | Areal and lattice models compared | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/45_areal_models/R/45_areal_models.md) |
| [`46_spacetime_disease_mapping`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/46_spacetime_disease_mapping/46_spacetime_disease_mapping.md) | Spatio-temporal disease mapping | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/46_spacetime_disease_mapping/R/46_spacetime_disease_mapping.md) |
| [`47_spatial_confounding`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/47_spatial_confounding/47_spatial_confounding.md) | Spatial confounding and restricted regression | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/47_spatial_confounding/R/47_spatial_confounding.md) |

## Part IX. Multivariate models

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`48_multiple_likelihoods`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/48_multiple_likelihoods/48_multiple_likelihoods.md) | Several likelihoods, shared effects and copies | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/48_multiple_likelihoods/R/48_multiple_likelihoods.md) |
| [`49_multivariate_areal`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/49_multivariate_areal/49_multivariate_areal.md) | Multivariate CAR and shared component models | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/49_multivariate_areal/R/49_multivariate_areal.md) |
| [`50_coregionalisation`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/50_coregionalisation/50_coregionalisation.md) | Multivariate geostatistics with the linear model of coregionalisation | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/50_coregionalisation/R/50_coregionalisation.md) |
| [`51_compositional`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/51_compositional/51_compositional.md) | Compositional data with the logistic-normal Dirichlet model | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/51_compositional/R/51_compositional.md) |

## Part X. SPDE geostatistics

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`52_spde_intro`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/52_spde_intro/52_spde_intro.md) | Gaussian fields through the SPDE | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/52_spde_intro/R/52_spde_intro.md) |
| [`53_meshes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/53_meshes/53_meshes.md) | Building and checking meshes | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/53_meshes/R/53_meshes.md) |
| [`54_geostat_binomial`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/54_geostat_binomial/54_geostat_binomial.md) | Binomial geostatistics: malaria in The Gambia | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/54_geostat_binomial/R/54_geostat_binomial.md) |
| [`55_geostat_rainfall`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/55_geostat_rainfall/55_geostat_rainfall.md) | Non-Gaussian geostatistics: rainfall in Paraná | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/55_geostat_rainfall/R/55_geostat_rainfall.md) |
| [`56_geostat_prediction`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/56_geostat_prediction/56_geostat_prediction.md) | Geostatistical prediction and its assessment: PM2.5 in the USA | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/56_geostat_prediction/R/56_geostat_prediction.md) |
| [`57_spacetime_spde`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/57_spacetime_spde/57_spacetime_spde.md) | Space-time SPDE models | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/57_spacetime_spde/R/57_spacetime_spde.md) |
| [`58_barrier`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/58_barrier/58_barrier.md) | Physical barriers: the Barrier model | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/58_barrier/R/58_barrier.md) |
| [`59_nonstationary_spde`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/59_nonstationary_spde/59_nonstationary_spde.md) | Non-stationary fields: covariates in the covariance | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/59_nonstationary_spde/R/59_nonstationary_spde.md) |
| [`60_spatially_varying_coefficients`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/60_spatially_varying_coefficients/60_spatially_varying_coefficients.md) | Spatially varying coefficients | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/60_spatially_varying_coefficients/R/60_spatially_varying_coefficients.md) |
| [`61_preferential_sampling`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/61_preferential_sampling/61_preferential_sampling.md) | Geostatistics under preferential sampling | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/61_preferential_sampling/R/61_preferential_sampling.md) |
| [`62_change_of_support`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/62_change_of_support/62_change_of_support.md) | Misaligned data and change of support | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/62_change_of_support/R/62_change_of_support.md) |

## Part XI. Point processes and inlabru

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`63_inlabru_1d`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/63_inlabru_1d/63_inlabru_1d.md) | inlabru in one dimension: components, random fields and a Cox process | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/63_inlabru_1d/R/63_inlabru_1d.md) |
| [`64_lgcp_2d`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/64_lgcp_2d/64_lgcp_2d.md) | Log-Gaussian Cox processes in two dimensions | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/64_lgcp_2d/R/64_lgcp_2d.md) |
| [`65_lgcp_covariates`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/65_lgcp_covariates/65_lgcp_covariates.md) | Point processes with spatial covariates | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/65_lgcp_covariates/R/65_lgcp_covariates.md) |
| [`66_plot_sampling`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/66_plot_sampling/66_plot_sampling.md) | Plot sampling and aggregated counts | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/66_plot_sampling/R/66_plot_sampling.md) |
| [`67_distance_sampling`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/67_distance_sampling/67_distance_sampling.md) | Distance sampling | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/67_distance_sampling/R/67_distance_sampling.md) |
| [`68_joint_point_processes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/68_joint_point_processes/68_joint_point_processes.md) | Several point patterns with shared fields | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/68_joint_point_processes/R/68_joint_point_processes.md) |
| [`69_spatiotemporal_lgcp`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/69_spatiotemporal_lgcp/69_spatiotemporal_lgcp.md) | A space-time log-Gaussian Cox process | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/69_spatiotemporal_lgcp/R/69_spatiotemporal_lgcp.md) |
| [`70_point_process_checking`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/70_point_process_checking/70_point_process_checking.md) | Residuals, cross-validation and scores for point processes | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/70_point_process_checking/R/70_point_process_checking.md) |
| [`71_nonlinear_predictors`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/71_nonlinear_predictors/71_nonlinear_predictors.md) | Non-linear predictors and iterated INLA | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/71_nonlinear_predictors/R/71_nonlinear_predictors.md) |
| [`72_lgcp_dual_mesh`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/72_lgcp_dual_mesh/72_lgcp_dual_mesh.md) | Log-Gaussian Cox processes with plain INLA | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/72_lgcp_dual_mesh/R/72_lgcp_dual_mesh.md) |
| [`73_data_integration`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/73_data_integration/73_data_integration.md) | Integrating presence-absence and presence-only data | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/73_data_integration/R/73_data_integration.md) |

## Part XII. Extremes

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`74_extremes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/74_extremes/74_extremes.md) | Block maxima and threshold exceedances | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/74_extremes/R/74_extremes.md) |
| [`75_spatial_extremes`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/75_spatial_extremes/75_spatial_extremes.md) | Spatial threshold exceedances | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/75_spatial_extremes/R/75_spatial_extremes.md) |

## Part XIII. Custom models

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`76_user_latent_models`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/76_user_latent_models/76_user_latent_models.md) | User-defined latent models | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/76_user_latent_models/R/76_user_latent_models.md) |
| [`77_custom_likelihood`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/77_custom_likelihood/77_custom_likelihood.md) | A likelihood R-INLA lacks: the Conway–Maxwell–Poisson | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/77_custom_likelihood/R/77_custom_likelihood.md) |
| [`78_bma_inla_mcmc`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/78_bma_inla_mcmc/78_bma_inla_mcmc.md) | Bayesian model averaging and INLA within MCMC | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/78_bma_inla_mcmc/R/78_bma_inla_mcmc.md) |
| [`79_spatial_econometrics`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/79_spatial_econometrics/79_spatial_econometrics.md) | Spatial econometric models with the slm latent model | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/79_spatial_econometrics/R/79_spatial_econometrics.md) |

## Part XIV. Numerical strategies

| Vignette | Topic | R companion |
|:---|:---|:---|
| [`80_integration_strategies`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/80_integration_strategies/80_integration_strategies.md) | Integrating over the hyperparameters | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/80_integration_strategies/R/80_integration_strategies.md) |
| [`81_compact_mode_vb`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/81_compact_mode_vb/81_compact_mode_vb.md) | Compact mode and the variational Bayes correction | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/81_compact_mode_vb/R/81_compact_mode_vb.md) |
| [`82_gmrf_toolbox`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/82_gmrf_toolbox/82_gmrf_toolbox.md) | Gaussian Markov random fields: sampling, solving and reordering | [R](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/vignettes/82_gmrf_toolbox/R/82_gmrf_toolbox.md) |
