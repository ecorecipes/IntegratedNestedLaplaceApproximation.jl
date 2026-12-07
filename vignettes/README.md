# Vignettes

The vignettes are tutorials on Bayesian inference with integrated nested
Laplace approximations (INLA) in IntegratedNestedLaplaceApproximation.jl.
Each follows a published tutorial or book, and each numbered directory
contains a Quarto vignette (`.qmd`), its dataset(s) as CSV files, and an
`R/` subdirectory with a vignette that runs the same analysis with R-INLA,
under the same headings, on the **same** data. They cite their sources
from the shared, checked bibliography `references.bib`, and follow the
style guide `STYLE.md`.

The R vignette also runs its models with a forked build of R-INLA that
carries the fixes of the R-INLA bugs that the Julia package fixes (below),
and writes both builds' results to `R/results_official.json` and
`R/results_fixes.json`. The Julia vignette ends with a short table that
sets its fits, with the default numerics and with `INLACompat()`, beside
those results.

GFM renders (`.md` plus `*_files/` figures) and the R vignettes' results
are checked in so the vignettes can be browsed on GitHub; re-render them
after changing a `.qmd` or the package. HTML and PDF renders are
local-only build artifacts.

## Rendering

From this directory (requires [Quarto](https://quarto.org), a LaTeX
installation for PDF with the JuliaMono font (TeX Live's `juliamono`), an
instantiated Julia environment, and R with R-INLA, fmesher, inlabru,
Matrix, ggplot2, sf, spdep, ragg, callr, jsonlite, knitr and rmarkdown,
and, for some vignettes, survival, lme4, smcure, boot, mgcv, scales,
readxl, faraway (1.0.9), glmm (1.4.5), ordinal, betareg (3.2.4), INLAjoint,
INLABMA, mice, spatstat.data, terra, excursions, geoR (1.9.6), geodata (0.6.9),
rnaturalearth (1.2.0), rnaturalearthdata (1.0.0), patchwork (1.3.2),
spData and rjags with JAGS (4.3.1) installed on the system;
`export_data.R` also needs sp; INLAspacetime is optional, as 58 runs
R-INLA's own barrier code without it):

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
quarto render _warmup.qmd --output -    # warm up; see below
quarto call engine julia stop
quarto render 44_disease_mapping/R/44_disease_mapping.qmd   # first: it writes R/results_*.json
quarto render 44_disease_mapping/44_disease_mapping.qmd
quarto call engine julia stop
```

Each render produces Markdown (GFM), HTML and PDF. Render the R vignette
first, as the Julia vignette's comparison reads its results. `STYLE.md`
("Rendering") has the checks to make before committing a render.

If terra reports "Cannot find proj.db" (its macOS binary for R 4.6 does
not bring PROJ's database), it misreads the coordinate reference systems
of rasters, and inlabru then evaluates them as missing: point `PROJ_DATA`
in `_environment.local` (below) at a PROJ database directory, such as
sf's, `system.file("proj", package = "sf")`.

Warm up before rendering. Quarto captures whatever the first cell prints,
so a `using` that triggers precompilation writes Julia's `Precompiling
packages...` progress into the checked-in `.md`. Rendering `_warmup.qmd`
loads every package in a Quarto worker, which precompiles them and the
worker's extensions for them (such as `QuartoNotebookWorkerPlotsExt`,
which a plain `julia` warm-up does not reach), and writes nothing to disk.
It only matters for the first vignette rendered after the package, Quarto
or the environment changes, which makes it easy to miss in a batch.

Stop Quarto's Julia server after rendering (`quarto call engine julia
stop`, or `kill` if a notebook is busy). Otherwise it stays up for five
minutes, and the next render reuses it with the environment it was started
with.

`Project.toml` takes the package from this repository and, until they are
in a registry, its companion package INLACompatGPL (R-INLA's GPL-licensed
numerics, which `INLACompat()` needs) and INLACompatGPL_jll from their
public repositories.

### R-INLA's official and forked builds

The R vignettes fit their models with R-INLA as installed, the official
build. To use another installation, point `R_LIBS` at its library, and
R-INLA's own `INLA_CALL` at its program if that is not installed with it.

Their section "Official and forked R-INLA" refits the models with the
forked build: R-INLA from the `fixes` branch of
[ecorecipes/r-inla](https://github.com/ecorecipes/r-inla), fmesher from the
`reference` branch of [ecorecipes/fmesher](https://github.com/ecorecipes/fmesher)
and inlabru from the `fixes` branch of
[ecorecipes/inlabru](https://github.com/ecorecipes/inlabru), built as
[`../test/reference/README.md`](../test/reference/README.md) describes. The fixes are listed in
[upstream bugs and fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and `INLACompat()` follows this build. The helper `rinla_builds.R` runs
the fits in a child R process (callr), so that the two builds never share
a session, and finds the forked build through two environment variables:

* `INLA_FORK_LIB`: the R library holding the forked INLA package, and the
  forked fmesher and inlabru; several libraries are separated by `:`, as
  in `R_LIBS`;
* `INLA_FORK_CALL`: the forked `inla.run`, unless it is installed in the
  library, as `INLA/bin/<version>/bin/inla.run`.

Quarto reads them from `_environment.local` in this directory, which is
not checked in:

```
INLA_FORK_LIB=/path/to/Rlib-fork:/path/to/Rlib-fmesher-fork
INLA_FORK_CALL=/path/to/Version_26.11.21-fixes/bin/inla.run
```

Without them the R vignette skips that section with a note, and the Julia
vignette's table shows the official build only. The results record each
build's R-INLA version, its program's build tag (from the `BUILDINFO` file
beside the program, if there is one), and the builds of fmesher and
inlabru (from the `BUILDS.txt` file beside them, if there is one).

The checked-in renders used R-INLA 26.11.21 as the official build. As the
forked build they used `26.11.21+fixes-0a32e95` or `26.11.21+fixes-8a9f5a1`.
These two differ only by fix 134, which lets the Newton iterations stop at
the rounding floor, and it changes none of the vignettes' fits. Each
vignette's `R/results_fixes.json` records its build. The forked build does
not yet carry fixes 135 to 139, so neither does `INLACompat()`; they are
listed under "Known R-INLA bugs not yet followed" in
[upstream bugs and fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/).
Because of one of them, 137, vignette 73 switches off the VB correction of
the means.

## Data

Datasets from R packages are exported to CSV by `export_data.R`, for
every vignette or for those named:

```bash
Rscript export_data.R 44_disease_mapping
```

Data that are distributed under the GNU General Public License, or
without a licence for redistribution, are not checked in: the R vignettes
download or write them when they are rendered, and they are git-ignored.
The rest are included for the vignettes only; they are not part of the
Julia package.

| File | Source | Licence |
|---|---|---|
| `44_disease_mapping/germany.csv` | R-INLA's `Germany`: deaths from oral cavity cancer in the 544 districts of Germany, 1986–1990 (Knorr-Held and Raßer, 2000, *Biometrics* 56, 13–21; Rue and Held, 2005, *Gaussian Markov Random Fields*) | MIT (R-INLA) |
| `44_disease_mapping/germany_graph.csv` | R-INLA's `demodata/germany.graph`, the districts' neighbours, as its edges `i < j` | MIT (R-INLA) |
| `44_disease_mapping/germany_map.csv` | R-INLA's `demodata/Bym.map`, the districts' boundaries, one row per vertex | MIT (R-INLA) |
| `01_inla_basics/surg.csv` | R-INLA's `Surg`: operations and deaths in cardiac surgery on babies at 12 hospitals, the "Surgical" example of the WinBUGS/OpenBUGS examples, volume I | MIT (R-INLA) |
| `04_posterior_marginals/epil.csv`, `09_model_criteria/epil.csv` | R-INLA's `Epil`: seizure counts of 59 patients in a trial of progabide (Thall and Vail, 1990, *Biometrics* 46, 657–671), with centred covariates | MIT (R-INLA) |
| `05_predictor_matrix/tokyo.csv`, `30_seasonal_time_series/tokyo.csv` | R-INLA's `Tokyo`: days with more than 1 mm of rain in Tokyo, 1983–1984 (Kitagawa, 1987, *JASA* 82, 1032–1041) | MIT (R-INLA) |
| `05_predictor_matrix/lagged.csv`, `years.csv`, `factors.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `09_model_criteria/sids.csv` | spData's `nc.sids`: sudden infant deaths in the counties of North Carolina, 1974–78 (Symons, Grimson and Yuan, 1983, *Biometrics* 39, 193–205; Cressie and Chan, 1989, *JASA* 84, 393–401) | CC0 (spData) |
| `12_glmm_binomial/seeds.csv` | R-INLA's `Seeds`: germination of seeds on 21 plates (Crowder, 1978, *Applied Statistics* 27, 34–37) | MIT (R-INLA) |
| `30_seasonal_time_series/drivers.csv` | R-INLA's `Drivers`: car drivers killed or seriously injured in Great Britain, 1969–1984 (Harvey and Durbin, 1986, *JRSS A* 149, 187–210) | MIT (R-INLA) |
| `48_multiple_likelihoods/joint.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `52_spde_intro/spdetoy.csv` | R-INLA's `SPDEtoy`, simulated for R-INLA's SPDE tutorial (Krainski et al., 2019, section 2.3) | MIT (R-INLA) |
| `10_cross_validation/temperature.csv` | simulated by `export_data.R`, after the temporal example of Adin et al. (2024, section 3.1) | MIT (this repository) |
| `15_glmm_counts_binary/nitrofen.csv` | boot's `nitrofen`: live offspring of 50 water fleas in three broods at five concentrations of nitrofen (Bailer and Oris, 1994; Davison and Hinkley, 1997) | Unlimited (boot) |
| `23_quantile_regression/scotland.csv`, `scotland_graph.csv` | R-INLA's `Scotland` and `demodata/scotland.graph`: lip cancer in the 56 districts of Scotland, 1975–1980 (Clayton and Kaldor, 1987, *Biometrics* 43, 671–681), and the districts' neighbours | MIT (R-INLA) |
| `29_gp_regression/nonstationary.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `38_frailty_recurrent/kidney.csv` | R-INLA's `Kidney`: infections at the catheter insertion site of 38 patients on portable dialysis (McGilchrist and Aisbett, 1991, *Biometrics* 47, 461–466) | MIT (R-INLA) |
| `41_spatial_survival/leuk.csv`, `nwengland.csv` | R-INLA's `Leuk` and `nwEngland`: survival of 1043 adults with acute myeloid leukaemia in north-west England (Henderson, Shimakura and Gorst, 2002, *JASA* 97, 965–972), and the region's outline | MIT (R-INLA) |
| `49_multivariate_areal/sids.csv`, `sids_graph.csv`, `nc_map.csv` | spData's `sids.gpkg`: sudden infant deaths in the counties of North Carolina, 1974–78 and 1979–84 (Symons, Grimson and Yuan, 1983; Cressie and Chan, 1989), the counties' neighbours and their boundaries | CC0 (spData) |
| `53_meshes/spdetoy.csv`, `parana_stations.csv`, `parana_border.csv` | R-INLA's `SPDEtoy`, and its `PRprec` and `PRborder`: the 616 rain gauges of Paraná, Brazil, from Brazil's National Water Agency, and the state's border (Krainski et al., 2019, section 2.8) | MIT (R-INLA) |
| `55_geostat_rainfall/parana_rain.csv`, `parana_border.csv`, `parana_grid.csv` | R-INLA's `PRprec` and `PRborder`: the gauges' January rainfall and distance to the ocean, the border with its coast, and a grid of the state for prediction | MIT (R-INLA) |
| `57_spacetime_spde/parana_stations.csv`, `parana_border.csv` | R-INLA's `PRprec` and `PRborder`, as for 53 | MIT (R-INLA) |
| `57_spacetime_spde/spacetime.csv` | a space-time field simulated at the Paraná gauges by `export_data.R`, after Krainski et al. (2019, section 7.1) | MIT (this repository) |
| `03_glm/sids.csv` | spData's `nc.sids`: births, sudden infant deaths and births to non-white mothers in the counties of North Carolina, 1974–78 and 1979–84 (Symons, Grimson and Yuan, 1983; Cressie and Chan, 1989), one row per county and period | CC0 (spData) |
| `07_scaling_igmrf/smooth.csv`, `21_ordinal_multinomial/choices.csv`, `22_continuous_families/cover.csv`, `rain.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `07_scaling_igmrf/munich.csv`, `munich_graph.csv`, `28_additive_models/munich.csv`, `munich.graph` | R-INLA's `Munich` (names with `_`) and `demodata/munich.graph`: rents of 2035 flats in Munich in 1999, and the neighbouring districts (Rue and Held, 2005, §4.2.2; Fahrmeir et al., 2013) | MIT (R-INLA) |
| `08_prior_sensitivity/salm.csv`, `19_overdispersion/salm.csv` | R-INLA's `Salm`: revertant colonies of TA98 salmonella on three plates at each of six doses of quinoline (Breslow, 1984, *Applied Statistics* 33, 38–44; the "Salm" example of the WinBUGS/OpenBUGS examples, volume I) | MIT (R-INLA) |
| `17_meta_analysis/bivmeta.csv` | R-INLA's `BivMetaAnalysis`: 46 studies of the detection of lymph node metastases in cervical cancer by three imaging tests (Scheidler et al., 1997, *JAMA* 278, 1096–1101; Paul et al., 2010) | MIT (R-INLA) |
| `18_conditional_logit/fisher.csv` | R-INLA's `demodata/data_fisher2.rds`: 1800 used and available steps of six fishers (LaPoint et al., 2013, *Landscape Ecology* 28, 1615–1630), as reduced for the R-INLA vignette of Muff, Signer and Fieberg | MIT (R-INLA) |
| `24_measurement_error/simulated.csv`, `26_nmixture_occupancy/simulated.csv`, `27_random_walk_smoothing/simulated.csv`, `31_dynamic_linear_models/local_level.csv`, `ar2.csv`, `irregular.csv`, `34_stochastic_volatility/simulated.csv`, `35_long_memory/fgn.csv`, `71_nonlinear_predictors/counts.csv`, `dose.csv`, `74_extremes/maxima.csv`, `exceedances.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `33_count_time_series/day.csv` | UCI's Bike Sharing `day.csv`, unchanged: daily rentals of Capital Bikeshare in Washington, DC, 2011–2012, by casual and registered users, with the weather and calendar (Fanaee-T, 2013, doi:10.24432/C5W894; Fanaee-T and Gama, 2014, *Progress in Artificial Intelligence* 2, 113–127) | CC BY 4.0 (UCI) |
| `45_areal_models/boston.csv`, `boston_graph.csv`, `boston_map.csv` | spData's `boston_tracts.gpkg`: the corrected Boston housing data on 506 census tracts (Harrison and Rubinfeld, 1978; Gilley and Pace, 1996), the tracts' neighbours (queen contiguity, edges `i < j`) and boundaries | CC0 (spData) |
| `45_areal_models/wheat.csv` | spData's `wheat.gpkg`: grain yields of wheat on a lattice of 20 × 25 plots (Mercer and Hall, 1911; Cressie, 1993), with each plot's row, column and node in R-INLA's lattice ordering | CC0 (spData) |
| `79_spatial_econometrics/columbus.csv`, `columbus_graph.csv`, `columbus_map.csv` | spData's `columbus`, `col.gal.nb` and `columbus.gpkg`: crime, income and housing values in 49 neighbourhoods of Columbus, Ohio, in 1980 (Anselin, 1988), with the neighbours' averages of income and housing value under row-standardised weights, the original contiguities (edges `i < j`) and the boundaries | CC0 (spData) |
| `40_competing_risks_multistate/competing.csv`, `illness_death.csv`, `42_longitudinal_markers/markers.csv`, `43_joint_models/long.csv`, `surv.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `78_bma_inla_mcmc/sids.csv`, `sids_graph.csv` | spData's `sids.gpkg`: births and sudden infant deaths in the counties of North Carolina, 1974–78 (Symons, Grimson and Yuan, 1983; Cressie and Chan, 1989), with the expected deaths, and the counties' neighbours (queen contiguity, edges `i < j`) with the weight `1/λ` of the adjacency matrix scaled by its largest eigenvalue | CC0 (spData) |
| `32_dynamic_regression/traffic.csv` | Hourly westbound traffic on I-94 at ATR station 301, between Minneapolis and St Paul, for the 90 days from 3 October 2012, with the weather (Hogue, 2019, *Metro Interstate Traffic Volume*, UCI Machine Learning Repository, doi:10.24432/C5X60B), subset and reshaped by `export_data.R` | CC BY 4.0 (UCI) |
| `32_dynamic_regression/ar1c.csv`, `dynamic.csv`, `50_coregionalisation/coregional.csv`, `51_compositional/compositions.csv`, `58_barrier/truth.csv`, `points.csv`, `59_nonstationary_spde/nodes.csv`, `points.csv`, `61_preferential_sampling/points.csv`, `field.csv`, `62_change_of_support/stations.csv`, `cases.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `62_change_of_support/counties.csv` | spData's `sids.gpkg`: the boundaries of the 100 counties of North Carolina, one row per vertex, in kilometres in NAD83 / North Carolina (EPSG:32119) | CC0 (spData) |
| `76_user_latent_models/sids.csv`, `sids_graph.csv`, `nc_map.csv` | spData's `sids.gpkg`: births, sudden infant deaths and births to non-white mothers in the counties of North Carolina, 1974–78 (Symons, Grimson and Yuan, 1983; Cressie and Chan, 1989), the counties' neighbours (queen contiguity, edges `i < j`) and their boundaries | CC0 (spData) |
| `77_custom_likelihood/counts.csv`, `overdispersed.csv`, `80_integration_strategies/ar1.csv`, `regression.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `80_integration_strategies/epil.csv` | R-INLA's `Epil` (as 04 and 09) | MIT (R-INLA) |
| `82_gmrf_toolbox/mesh_vertices.csv`, `mesh_triangles.csv` | a triangulation that fmesher builds from the 200 locations of R-INLA's `SPDEtoy` (696 vertices, 1340 triangles) | MIT (R-INLA) |
| `82_gmrf_toolbox/germany_graph.csv` | R-INLA's `demodata/germany.graph`, the districts' neighbours, as its edges `i < j` (as 44) | MIT (R-INLA) |
| `72_lgcp_dual_mesh/points.csv`, `lattice.csv`, `75_spatial_extremes/exceedances.csv`, `lattice.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `73_data_integration/presence_absence.csv`, `presence_only.csv`, `outline.csv` | The serotine bat in Great Britain, 2005–2015: detections at the 666 sites of the National Bat Monitoring Programme's Field Survey and 1374 verified records of the National Biodiversity Network Atlas, with the island's outline, in km in the British National Grid (Dambly et al., 2023, *Ecography*, e06391; Dryad, doi:10.5061/dryad.zgmsbcch5), written by `export_data.R` | CC0 (Dryad) |
| `60_spatially_varying_coefficients/svc.csv`, `svc_truth.csv`, `81_compact_mode_vb/sparse.csv` | simulated by `generate_data.jl` | MIT (this repository) |
| `81_compact_mode_vb/seeds.csv` | R-INLA's `Seeds` (as 12) | MIT (R-INLA) |
| `81_compact_mode_vb/epil.csv` | R-INLA's `Epil` (as 04 and 09) | MIT (R-INLA) |

Each vignette's own `README.md` describes its data in full. The data that
02, 03, 06, 13, 14, 15, 16, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 34, 35,
36, 37, 38, 39, 43, 54, 60, 63, 64, 65, 66, 67, 68, 69, 70, 72 and 74 take from R
packages under the GPL (astsa, betareg, brinla, faraway, frailtypack, geoR,
glmm, HRW, inlabru, JMbayes2, lme4, longmemo, mice, ordinal, smcure,
spatstat.data and unmarked; brinla's data
are read from its repository at commit `80c4ea33`, and JMbayes2's from
CRAN's GitHub mirror at commit `87b2545e`), that 46 and 47 download from
SpatialEpiApp and the repository of Adin et al. (2023) (GPL), and that 11,
31, 32, 35, 56 and 57 download without a licence for redistribution
(MultiBUGS's "Rats", the Musa failure times and the Victorian hotel costs
of the repository of Ravishanker, Raman and Soyer (2022), NOAA's
temperature reconstruction of Moberg et al. (2005), WorldClim's climate
grids, whose terms have not been checked for redistribution, and R-INLA's
case study of Cameletti et al. (2013)) are written when their R vignettes
are rendered, listed in their `.gitignore` files and described in their
READMEs.

## Index

| Vignette | Topic | Data | Follows |
|---|---|---|---|
| `01_inla_basics` | Latent Gaussian models and a first INLA fit: summaries, marginals, a probability of risk, the priors used | Cardiac surgery deaths in 12 hospitals (Surg) | Moraga (2019) ch. 4; Gómez-Rubio (2020) ch. 2 |
| `02_linear_regression` | Default and informative priors, prediction, Student-t and AR(1) errors | US air pollution, NZ unemployment (brinla, downloaded) | Wang, Yue and Faraway (2018) ch. 3; Gómez-Rubio (2020) §2.3.1 |
| `03_glm` | Logistic regression with a factor (RContrasts), glm comparison, DIC/WAIC/CPO, odds ratios, predictions from missing responses; Poisson with E, Pearson statistic, observation-level effect | Low birth weights (brinla, written at render time); North Carolina SIDS (spData) | Wang, Yue and Faraway (2018), ch. 4; Gómez-Rubio (2020), §2.3.2, §2.4.5 |
| `04_posterior_marginals` | Marginals, transformations, posterior and hyperparameter samples, joint marginals | Epileptic seizures (Epil) | Gómez-Rubio (2020) §2.6–2.7; Krainski et al. (2019) §1.5; R-INLA vignettes on sampling and joint marginals |
| `05_predictor_matrix` | Predictor matrix, a term's own matrix (A-local), `values`, linear combinations, constraints, stacks with factors | Tokyo rainfall; simulated | Gómez-Rubio (2020) §6.2, 6.3, 6.6; Krainski et al. (2019) §1.6.4; R-INLA vignettes on A-local, values and factors in stacks |
| `06_priors` | Default, informative, PC, half-Cauchy and uniform priors on a variance; two modes under the default prior | Nitrogen in reeds (brinla, downloaded) | Wang, Yue and Faraway (2018) ch. 5; Faraway (2020); Gómez-Rubio (2020) §5.2–5.4; Bakka (2021) |
| `07_scaling_igmrf` | Generalised variances of RW1/RW2/Besag, scaled vs unscaled IGMRFs, prior sensitivity, PC priors, scaled Generic0, disconnected graphs | Simulated function (generate_data.jl); Munich rents (R-INLA) | Sørbye (2023); Sørbye and Rue (2014); Gómez-Rubio (2020) |
| `08_prior_sensitivity` | Five priors for a precision, internal-scale densities, Hellinger distance and Roos–Held ratio, `control.update`, a joint prior via `inla.jp.define` | Salmonella dose–response (Salm, R-INLA) | Gómez-Rubio (2020), §5.5; Roos and Held (2011) |
| `09_model_criteria` | Marginal likelihood, DIC, WAIC, CPO (failures and refits), PIT; Poisson, Poisson-lognormal and negative binomial | Epil; North Carolina SIDS | Gómez-Rubio (2020) §2.4; Held, Schrödle and Rue (2010); BUGS "Epil" |
| `10_cross_validation` | LOOCV and CPO; LGOCV with automatic groups (prior and posterior correlations, num.level.sets); groups shared between models; windows of one's own; logarithmic score and MSPE; DIC/WAIC | Simulated AR(1) temperature series (Adin et al. 2024, export_data.R) | Adin et al. (2024), §3.1; Liu, van Niekerk and Rue (2025); Liu (2025), R-INLA vignette |
| `11_model_criticism` | PIT values and CPO refits, node-splitting conflict p-values, Benjamini–Hochberg, iid2d growth model | Rats (MultiBUGS, written at render time) | Ferkingstad et al. (2017) |
| `12_glmm_binomial` | Binomial GLMM: default against PC prior, odds ratios, beta-binomial | Seed germination (Seeds) | BUGS "Seeds"; Breslow and Clayton (1993); Fong, Rue and Wakefield (2010) |
| `13_lmm_designs` | One random factor, randomised blocks, split plots, nested and crossed effects, scaled PC priors, lme4 comparison, the z model | faraway's pulp, penicillin, irrigation, eggs and abrasion (written at render time) | Faraway (2024), worked examples; Faraway (2016) |
| `14_longitudinal_mixed` | Correlated random intercepts and slopes (iid2d + copy) with the Wishart prior; standard deviations from precisions; prediction for new children; random slopes as weighted iid effects; DIC/WAIC; comparison with lme4 | Reading scores (brinla), sleepstudy (lme4), both written at render time | Wang, Yue and Faraway (2018), ch. 5; Gómez-Rubio (2020), §4.5; Faraway (2024), worked examples |
| `15_glmm_counts_binary` | Poisson GLMM with a random effect per unit, multiplicative effects, CPO; an observation-level effect for overdispersion; binary GLMM with random intercepts or AR(1) processes replicated per child; DIC/WAIC | Nitrofen (boot), Ohio wheeze (brinla, written at render time) | Wang, Yue and Faraway (2018), ch. 5; Faraway (2024), worked examples |
| `16_crossed_effects` | Crossed binary GLMM, iid2d vs iid priors, odds ratios from linear combinations, JAGS comparison | Salamander mating (glmm, written at render time) | Jamil (2025); Fong, Rue and Wakefield (2010) |
| `17_meta_analysis` | Bivariate binomial GLMM of sensitivity and specificity, likelihood ratios, diagnostic odds ratios, ROC regions | BivMetaAnalysis (R-INLA) | Jamil (2025); Paul et al. (2010) |
| `18_conditional_logit` | Step-selection functions as Poisson models with stratum intercepts, random slopes, relative selection strength, clogit check | Fisher steps (R-INLA demodata) | Muff et al. (2020, 2022) |
| `19_overdispersion` | Poisson, NB, gpoisson, gammacount, log-gamma mixture and observation-level effect; refit_cpo; pc.mgamma; Salm dose–response | Horseshoe crabs (brinla, written at render time); Salm (R-INLA) | Wang, Yue and Faraway (2018), ch. 4; BUGS "Salm" |
| `20_zero_inflation` | ZIP/ZINB types 0–2, hurdle with its own predictor, `0poisson` with `mdata` | Articles (brinla, written at render time) | Wang, Yue and Faraway (2018), ch. 4; Perepolkin and Lindgren (2026); Rustand et al. (2026), §3.5 |
| `21_ordinal_multinomial` | Proportional odds model with a judge effect and Dirichlet cut-point priors, clmm comparison; multinomial logit via the Poisson trick, clogit check | Wine (ordinal, written at render time); simulated choices (generate_data.jl) | Rustand et al. (2026), §3.8; Serafini (2024) |
| `22_continuous_families` | Gamma vs log-normal (Jacobian, priors), beta regression and its informative default precision prior, simplex, censored and ordered beta, Tweedie and its informative default priors, a posterior predictive check of dry days, an inverse Gaussian `Family` (Julia only) | Wafers (brinla, written at render time); GasolineYield (betareg, written at render time); simulated proportions and rainfall (generate_data.jl) | Wang, Yue and Faraway (2018), ch. 4; Ferrari and Cribari-Neto (2004); Kubinec (2023) |
| `23_quantile_regression` | Quantile link for Poisson counts (model-aware quantile regression); BYM2 models of the mean and quartiles; inla.link.invqpoisson; exceedance probabilities from the linear predictor's marginals; DIC/WAIC | Scottish lip cancer (R-INLA) | Padellini and Rue (2018), INLA-quantreg tutorial; Riebler et al. (2016) |
| `24_measurement_error` | Classical (`mec`; `MEC`) and Berkson (`meb`; `MEB`) measurement-error models; attenuation of the naive fit; identifiability and informative priors on the precisions; the classical model as a joint model with `copy`; replicate measurements and an exposure model with covariates (four-part joint model); Berkson errors per value (meb's nodes are the distinct values) and per worker (`copy`) | Simulated covariate with heteroscedastic error (generate_data.jl); Framingham heart study and bronchitis (brinla, written at render time) | Wang, Yue and Faraway (2018), ch. 10; Muff et al. (2015) |
| `25_missing_data` | Missingness mechanisms; missing responses and their predictive distributions; a missing covariate as zero (R-INLA's convention), complete cases, plug-in, imputation inside the model (a copied latent effect, `Copy`), multiple imputation merged (`inla.merge`/`MergedFits`); INLA within Metropolis–Hastings (`INLAMH`/`MetropolisFits`) | Dutch growth study and NHANES (mice, written at render time) | Gómez-Rubio (2020), ch. 12; Gómez-Rubio, Cameletti and Blangiardo (2019); Gómez-Rubio and Rue (2018) |
| `26_nmixture_occupancy` | N-mixture models for repeated counts (`nmix`, `nmixnb`; `NMixture`) with the counts and abundance covariates in `inla.mdata`/`mdata`, detection in the linear predictor and abundance coefficients as hyperparameters; abundance over the years from hyperparameter samples; detection against abundance (a regression of the counts sees only the net effect); Poisson against negative binomial abundance by DIC/WAIC; the site-occupancy family (`occupancy`; `Occupancy`) with detection covariates per visit | Counts simulated with the design of Meehan et al. (2020) (generate_data.jl); mallards in Switzerland (unmarked, written at render time) | Meehan, Michel and Rue (2020); Royle (2004); Kéry, Royle and Schmid (2005); MacKenzie et al. (2002) |
| `27_random_walk_smoothing` | RW1 and RW2 smoothing without an intercept (`constr = FALSE`), pointwise credible bands; `scale.model` and the units of the covariate (an unscaled RW2's local mode, starting values); binning (`inla.group`; `bin_covariate`), irregular locations, `crw2` (`CRW2`) and `values` on a grid with unobserved points; regression splines and Bayesian P-splines on cubic B-splines through the predictor matrix; mgcv (R) | A simulated curve (generate_data.jl); LIDAR (HRW, written at render time) | Wang, Yue and Faraway (2018), ch. 7; Gómez-Rubio (2020), §9.2–9.3 |
| `28_additive_models` | A geoadditive Gaussian model: linear effects, RW2 smooths on grids of `values`, a Besag effect on a district graph (`read_graph`), all scaled; smooths and district effects with credible intervals (districts without data); a binary GAM compared by WAIC with a quadratic GLM; the link to mgcv (R) | Munich rents and the subquarters' graph (R-INLA, export_data.R); kyphosis (brinla, written at render time) | Wang, Yue and Faraway (2018), ch. 9; Fahrmeir et al. (2013); Rue and Held (2005), ch. 4 |
| `29_gp_regression` | 1-D Matérn fields through the SPDE (IntervalMesh/fm_mesh_1d), B.tau/B.kappa and PC parameterisations, stacks and interpolation, a Matérn effect of age in a Weibull model, a non-stationary GP whose log sd and log range follow B-spline bases (raw_basis, spde2_matern_sd_basis) with credible bands | Fossil and larynx (brinla, written at render time); simulated function (generate_data.jl) | Wang, Yue and Faraway (2018), ch. 8; Faraway (2020), non-stationary smoothing; Gómez-Rubio (2020), §9.4 |
| `30_seasonal_time_series` | Cyclic RW2 for a binomial series; seasonal + RW2/AR(1) trend + irregular term with an intervention; forecasting with NA responses; DIC/WAIC | Tokyo rainfall, UK drivers (R-INLA) | Wang, Yue and Faraway (2018), ch. 7; Rue and Held (2005); Gómez-Rubio (2020), §3.3.9–3.3.11 |
| `31_dynamic_linear_models` | DLMs as latent Gaussian models: a random walk plus noise (`rw1`, `constr = FALSE`), smoothed against filtered states (fits to the data up to each time); an AR(2) state with the joint PC prior `pc.ar` on its partial autocorrelations, turned into AR coefficients (`inla.ar.pacf2phi`; `ar_pacf2phi`); five state models (RW1, RW1 with drift, RW2, AR(1), AR(2)) for the Musa software-failure times compared by DIC, WAIC, LPML and out-of-sample forecasts (`NA` responses, `link = 1`); an Ornstein–Uhlenbeck state at irregular times (`ou`; `OU`) | Three series simulated by generate_data.jl; Musa's system 40 failure times (RRS repository, written at render time) | Ravishanker, Raman and Soyer (2022), chs 3–4; Gómez-Rubio (2020), §8.2 and §8.4; West and Harrison (1997) |
| `32_dynamic_regression` | Structural time series (level, random-walk trend, seasonal) with forecasts of held-out months; exogenous predictors with an AR(1) error (harmonics; hour and day effects; daily profiles as replicated and grouped cyclic RW2s), compared by forecasts of a held-out week; a time-varying coefficient (`f(t, x, model = "rw1")`); AR(1) with covariates (ar1c) | Hotel stays in Victoria (RRS, written at render time); I-94 hourly traffic (Hogue 2019, UCI, CC BY 4.0, export_data.R); simulated (generate_data.jl) | Ravishanker, Raman and Soyer (2022), ch. 5; West and Harrison (1997); Ruiz-Cárdenas et al. (2012) |
| `33_count_time_series` | Dynamic generalized linear models for daily counts: a Poisson model with a random walk level (`rw1`), a weekly cycle (`seasonal`, `Seasonal`) and weather covariates; overdispersion taken up by the level against the negative binomial; DIC/WAIC/LPML against the marginal likelihood; weekly and annual cycles (components of the linear predictor) and an AR(1) level with growth between years; forecasts of a held-out week (`NA` responses, `link = 1`) and one day ahead by refits, predictive intervals for counts from posterior samples; casual and registered rentals jointly with replicated levels and cycles | UCI Bike Sharing, Capital Bikeshare 2011–12 (day.csv, CC BY 4.0) | Ravishanker, Raman and Soyer (2022), secs 9.2–9.3 |
| `34_stochastic_volatility` | Stochastic volatility models: the log variance an AR(1) effect with a free mean (`mean = list(fixed = FALSE)`; `AR1(; mean = (fixed = false,))`) and the likelihoods `stochvol`, `stochvol_t` and `stochvol_nig` (`StochVol`); recovery of the parameters and of the log variance's path from simulated returns, the innovation variance from joint hyperparameter samples; Student-t against normal errors by the marginal likelihood, DIC and WAIC; the volatility of the New York Stock Exchange | Returns simulated by generate_data.jl; NYSE returns 1984–91 (astsa, written at render time) | Ravishanker, Raman and Soyer (2022), secs 10.2.1, 10.2.2, 10.2.4; Martino et al. (2011) |
| `35_long_memory` | Fractional Gaussian noise as a latent model (`fgn`; `FGN`), approximated by four AR(1) processes, observed directly (likelihood precision fixed at e^12); recovery of the Hurst exponent from an exact simulation; fGn against AR(1) by the marginal likelihood and the autocorrelations (`inla.fgn`; `fgn`); the PC prior of H (`pcfgnh`; `PCHurst`) and its sensitivity; AR(1), random walk and fGn on a temperature reconstruction, where fGn does not fit | fGn simulated by generate_data.jl; the Nile's yearly minima 622–1284 (longmemo, written at render time); the Northern Hemisphere temperature reconstruction of Moberg et al. (2005) (NOAA, written at render time) | Sørbye, Myrvoll-Nilsen and Rue (2019); Sørbye and Rue (2018); Gómez-Rubio (2020), sec. 8.2 |
| `36_parametric_survival` | Censored survival responses; exponential, Weibull (PH and AFT variants, PC prior on the shape), log-normal, log-logistic and Gompertz likelihoods; survival and hazard curves from posterior samples; survreg; DIC/WAIC | Larynx cancer (brinla, written at render time) | Wang, Yue and Faraway (2018), ch. 6; Alvares et al. (2024), §3; Rustand et al. (2026), §2.2–2.3; Gómez-Rubio (2020), §10.3, §10.5 |
| `37_cox_models` | The Cox model as a Poisson model on a piecewise-constant baseline (CoxPH, coxph_expansion; family "coxph", control.hazard) with RW1/RW2 random walks and a PC prior; a reference patient's hazard from linear combinations; numbers of intervals; stratified baselines; time-varying covariates by splitting follow-up (truncation); interval-censored log-logistic and Weibull models; comparison with coxph and survreg; DIC/WAIC | ACTG 320 and tooth 24 (brinla, written at render time) | Wang, Yue and Faraway (2018), ch. 6; Rustand et al. (2026), secs 2.2.3, 2.4–2.6; Martino, Akerkar and Rue (2011) |
| `38_frailty_recurrent` | Shared log-normal frailties in Weibull and Cox models; the patients' frailties; gap times between recurrent events with log-normal and gamma frailties (loggammafrailty/LogGammaFrailty as a second likelihood); a joint frailty model of recurrent events and death sharing a scaled frailty (copy/Copy with fixed = false) | Kidney infections (R-INLA, export_data.R), readmissions after colorectal cancer surgery (frailtypack, written at render time) | Rustand et al. (2026), secs 2.10–2.11; Alvares et al. (2024); Wang, Yue and Faraway (2018), ch. 6; Gómez-Rubio (2020), sec. 10.6 |
| `39_cure_models` | Mixture cure models: logistic incidence and Weibull latency through the cure covariates of inla.surv/SurvivalTime, vague priors on the cure coefficients, cure fractions and population survival curves from posterior samples, comparison with smcure; a Weibull model without a cure fraction; the defective Gompertz model (dgompertzsurv); two kinds of bone marrow transplant; WAIC | ECOG E1684 and bone marrow transplants (smcure, written at render time) | Rustand et al. (2026), sec. 2.7; Alvares et al. (2024); Gómez-Rubio (2020), sec. 13.5 |
| `40_competing_risks_multistate` | Cause-specific Cox models with random-walk baselines as one model (`JointModel`/INLAjoint); cumulative incidence by treatment (`predict`; in R from `inla.posterior.sample`); an illness–death model with a left-truncated transition; transition probabilities | Simulated (generate_data.jl) | Rustand et al. (2026), secs 2.8–2.9; van Niekerk, Bakka and Rue (2021); Putter, Fiocco and Geskus (2007) |
| `41_spatial_survival` | A Weibull model with an SPDE field of residence (survival responses in a stack), meshes inside non-convex hulls of a region's polygon, the map of the relative risk from the field's marginals; a Cox model with the same field through coxph_expansion/inla.coxph and a stack; comparison with coxph and the number of intervals | Leukaemia survival in north-west England (R-INLA Leuk and nwEngland, export_data.R) | Krainski et al. (2019), sec. 6.1; Krainski (2024), R-INLA vignette; Henderson, Shimakura and Gorst (2002) |
| `42_longitudinal_markers` | Non-Gaussian markers: correlated random intercepts (IIDKD, `iidkd_sample`), hurdle Poisson, two-part, left-censored log-normal, ordinal (`pom`) | Simulated (generate_data.jl) | Rustand et al. (2026), ch. 3; Laird and Ware (1982); Tobin (1958) |
| `43_joint_models` | Joint models of a marker and an event: shared random effects, current value and slope; DIC/WAIC without pseudo-observations; dynamic predictions (`predict`) checked against a refit; PBC with death and transplantation as competing events, landmark predictions | Simulated (generate_data.jl); PBC (JMbayes2, written at render time) | Rustand et al. (2026), secs 4.3–4.5; Henderson, Diggle and Dobson (2000); Rizopoulos (2012); Murtaugh et al. (1994) |
| `44_disease_mapping` | BYM2 disease mapping: PC priors, relative risks, exceedance probabilities, a smooth effect (the pilot) | Oral cavity cancer in Germany | Moraga (2019) chs 5–6; Gómez-Rubio (2020) §7.2 |
| `45_areal_models` | Latent models for areas and lattices: a hedonic regression with independent, intrinsic CAR (`besag`, scaled), proper CAR (`besagproper`; `BesagProper`), Leroux (`generic1` with `C = I - R`; `Generic1`), BYM and BYM2 effects under PC priors, compared by the marginal likelihood, DIC, WAIC and LPML; maps of the BYM2 effect; spatial confounding of the pollution coefficient; predictions for censored tracts; `rw2d` and `matern2d` (`RW2D`, `Matern2D`) on a field trial's lattice (`inla.lattice2node` ordering) | Boston housing on 506 census tracts and Mercer–Hall wheat yields on 500 plots (spData, CC0) | Gómez-Rubio (2020), sec. 7.2; Moraga (2023), ch. 9 |
| `46_spacetime_disease_mapping` | Space-time disease mapping: Bernardinelli's linear trends, an additive model, Knorr-Held's interaction types I–IV with knmodels, type IV by hand (`generic0`, `extraconstr`); DIC/WAIC; risk maps over time | Lung cancer in Ohio, 1968–88 (SpatialEpiApp, downloaded) | Moraga (2019) ch. 7; Blangiardo et al. (2013); Schrödle and Held (2011); Ugarte et al. (2014); Urdangarin et al. (2022) |
| `47_spatial_confounding` | Spatial confounding; restricted regression by orthogonality constraints (`extraconstr`), by a reduced-rank Moran basis (`ZModel`) and as posterior linear combinations of the predictor; spatial and type IV spatio-temporal models; DIC/WAIC | Dowry deaths in Uttar Pradesh, 2001–14 (Adin et al. 2023, downloaded) | Adin et al. (2023); Reich, Hodges and Zadnik (2006); Hodges and Reich (2010); Hughes and Haran (2013); Khan and Calder (2022) |
| `48_multiple_likelihoods` | Several likelihoods (response matrix, one family per column); a shared effect scaled by copy; replicate; copying a whole linear predictor with fake zeros; stacks with several responses; DIC/WAIC | Simulated (generate_data.jl) | Gómez-Rubio (2020), §6.4–6.5; Krainski et al. (2019), §1.6.1–1.6.3, §3.3; Martins et al. (2013) |
| `49_multivariate_areal` | Independent, intrinsic and proper multivariate CAR models and the M-model as user-defined latent models (`UserLatent`; rgeneric); correlation between outcomes; a shared component model with a scaled copy; DIC/WAIC | North Carolina SIDS, 1974–78 and 1979–84 (spData) | Palmí-Perales, Gómez-Rubio and Martinez-Beneito (2021); Knorr-Held and Best (2001); Botella-Rocamora et al. (2015) |
| `50_coregionalisation` | Linear model of coregionalisation for three Gaussian variables at different locations: three SPDE fields on one mesh, scaled copies (`Copy(:s1; fixed = false)`), a joint stack, empirical Bayes, the correlations between variables from hyperparameter samples, the estimated fields; space-time version in outline | Simulated (generate_data.jl), after Krainski et al. (2019, §3.1) | Krainski et al. (2019), §3.1 and §8.1; Schmidt and Gelfand (2003); Gelfand et al. (2004) |
| `51_compositional` | Additive log-ratio coordinates with the logistic-normal Dirichlet model: two Gaussian likelihoods sharing a unit effect, coordinate-specific coefficients, variances and covariance from transformed marginals, fitted compositions from joint posterior samples | Simulated (generate_data.jl), after Martínez-Minaya's R-INLA vignette | Martínez-Minaya (2024); Martínez-Minaya and Rue (2024); Aitchison (1982) |
| `52_spde_intro` | The Matérn field as the solution of an SPDE: mesh, projector matrix, PC-prior Matérn model, data stack, posterior range and variance, maps on a grid, prediction by joint estimation | SPDEtoy (R-INLA) | Krainski et al. (2019), §2.1–2.5; Lindgren and Rue (2015); Moraga (2019), ch. 8 |
| `53_meshes` | Building and checking meshes: `mesh_2d`'s arguments, non-convex hulls, region and border meshes, holes, projected CRSs, six meshes compared, mesh assessment | SPDEtoy and the Paraná rain gauges (R-INLA) | Krainski et al. (2019) §2.6–2.7; Lindgren (2024), "Basic fmesher use"; Bakka (2017) |
| `54_geostat_binomial` | Binomial SPDE with trials and an elevation covariate; prediction stack on a grid; prevalence maps with credible intervals; marginal exceedance probabilities; joint excursion sets (excursions), checked by posterior sampling | Malaria in The Gambia (geoR, written at render time); SRTM elevation (geodata) | Moraga (2019), ch. 9; Diggle et al. (2002); Bolin and Lindgren (2015) |
| `55_geostat_rainfall` | Gamma likelihood with an SPDE field; covariate choice by DIC, WAIC and CPO; the units of a covariate; prediction on a grid; a hurdle model with a shared scaled field | Paraná rainfall (R-INLA) | Krainski et al. (2019) §2.8, §8.5 |
| `56_geostat_prediction` | Gaussian SPDE with climate covariates; prediction maps; random and spatial-block 5-fold cross-validation (RMSE, MAE, coverage, CRPS) against inverse distance weighting and the field alone | PM2.5 at US monitors, 2022 (Moraga 2023); WorldClim (geodata); Natural Earth (rnaturalearth); all written at render time | Moraga (2023), chs 15–16; Roberts et al. (2017); Gneiting and Raftery (2007) |
| `57_spacetime_spde` | Separable SPDE × AR(1) fields; grouped projectors; maps over time; validation; exceedance of a limit; temporal knots | A field simulated at the Paraná gauges (export_data.R); Piemonte PM10 (Cameletti et al. 2013, downloaded) | Krainski et al. (2019) ch. 7; Cameletti et al. (2013); Blangiardo and Cameletti (2015) §7.2 |
| `58_barrier` | Barrier model: a mesh that follows a wall with an opening, the barrier triangles, `barrier_pcmatern` against the stationary model, correlations across the wall (`barrier_fem`, `barrier_q`); R-INLA's barrier code without INLAspacetime | Simulated (generate_data.jl) | Bakka (2019), BTopic103; Bakka et al. (2019); Krainski et al. (2019), §5.2 |
| `59_nonstationary_spde` | Log range as a regression on a coordinate (B_tau, B_kappa); correlations from the precision matrix; estimation from the field at the nodes and at scattered points; posterior range along the coordinate; `spde2_matern_sd_basis` | Simulated (generate_data.jl) | Krainski et al. (2019), §5.1; Lindgren and Rue (2015); Ingebrigtsen et al. (2014) |
| `60_spatially_varying_coefficients` | An intercept, effort exponent and trend as three SPDE fields, through weighted components (inlabru `weights`) and weighted projector matrices (`inla.spde.make.A(weights = )`, `basis(...; weights)`); negative binomial counts with site effects; empirical Bayes; maps of the coefficients; local trends and probability of decline from posterior samples (`predict`, `tau_eval`); WAIC against constant coefficients; a simulated check that both routes give the same model and how well a slope surface is recovered | Christmas Bird Counts of American robins (inlabru `robins_subset`, written at render time); state outlines (spData); simulated (generate_data.jl) | Meehan et al., R-INLA vignette and inlabru article "Spatially varying coefficient models"; Meehan, Michel and Rue (2019); Gelfand et al. (2003) |
| `61_preferential_sampling` | A marked log-Gaussian Cox process; integration points (`fm_int`); the usual model of the marks against the joint model of locations and marks sharing the field through a scaled copy; the preferential-sampling parameter; bias of the marks' surface | Simulated (generate_data.jl) | Krainski et al. (2019), §4.1 and §4.3; Diggle et al. (2010); Pennino et al. (2019) |
| `62_change_of_support` | Areal averages of an SPDE field from integration points and a block predictor matrix; plug-in, feed-forward (`MergedFits`) and joint (`Copy`) estimates of an exposure effect | NC counties (spData, CC0); simulated (generate_data.jl) | Cameletti et al. (2019); Gómez-Rubio (2020), §6.2; Gotway and Young (2002) |
| `63_inlabru_1d` | inlabru components and mappers; Poisson counts and a 1-D LGCP with an SPDE field on a 1-D mesh; predict and generate; expected and realised numbers of points; comparison with a GAM (R) | Poisson2_1D (inlabru, written at render time) | Lindgren (2025), "Random fields in one dimension"; Borchers and Lindgren (2026), "LGCPs – an example in one dimension"; Seaton (2024) |
| `64_lgcp_2d` | Log-Gaussian Cox process in 2-D with inlabru: samplers and integration points, lgcp, posteriors of the Matérn range and variance, intensity maps on pixels, expected and predicted abundance | Gorilla nests (inlabru, written at render time) | Borchers and Lindgren (2026), "LGCPs – an example in two dimensions"; Simpson et al. (2016); Illian et al. (2012) |
| `65_lgcp_covariates` | Point processes with spatial covariates: raster maps as component inputs (`SpatialRaster`, `evaluate_spatial`; terra rasters and `eval_spatial` in R), a factor (`factor_full` without an intercept, `factor_contrast` with one) and a centred continuous covariate (`linear`), a subdivided mesh for the integration points (`subdivide_mesh`/`fm_subdivide`) and the areas they give each vegetation type, four LGCPs (vegetation; vegetation + field; field; elevation + field), the vegetation effects as log(n/A), maps of the field's and the vegetation's contributions, DIC (`delta_ic`/`deltaIC`) against the marginal likelihood, abundance | Gorilla nests, vegetation and elevation maps (inlabru `gorillas_sf`, `gorillas_sf_gcov()`; written at render time) | Borchers & Lindgren, "LGCPs – Spatial covariates" (inlabru article) |
| `66_plot_sampling` | An LGCP observed in sampled plots (samplers = plots); counts per plot with a log-sum-exp aggregated predictor; intensity surfaces and abundance against the full survey | Gorilla nests and plot sample (inlabru, written at render time) | Borchers and Lindgren (2026), "LGCPs – Plot sampling" |
| `67_distance_sampling` | Line transects as a thinned LGCP: a half-normal detection function (non-linear predictor, marginal mapper), an SPDE density field, group sizes (negative binomial), abundance of groups and of animals; a per-transect covariate of detectability (simulated) | Spotted dolphins in the Gulf of Mexico (inlabru, written at render time) | Borchers and Lindgren (2026), "LGCPs – Distance sampling"; Lindgren (2026), "LGCPs – Distance sampling and per-transect covariates"; Yuan et al. (2017); Miller et al. (2013) |
| `68_joint_point_processes` | Two LGCPs sharing an intercept, a common and a difference field, as two observation models and as one LGCP over space × group | Gorilla nests by group (inlabru, written at render time) | Bachl (2025), "LGCPs – Multiple likelihoods" |
| `69_spatiotemporal_lgcp` | A space–time log-Gaussian Cox process: a Matérn field with a group per season, exchangeable (the article's) and AR(1) (`control.group`; `GroupExchangeable`, `GroupAR1`); integration over space × season along transect segments whose weights make them strips (`fm_int`/`integration_points` over a product domain, with multi-domain samplers); the two models compared by their marginal likelihoods; maps of the log intensity per season | Sightings of the Marine Renewables Strategic Environmental Assessment survey in four seasons (inlabru `mrsea`, from MRSea; written at render time) | Bachl and Lindgren (2026), inlabru's "LGCPs – An example in space and time" |
| `70_point_process_checking` | Checking log-Gaussian Cox processes: Bayesian residuals (raw, inverse, Pearson) of the whole region and of grid cells from joint posterior samples (sparse sum matrices); leave-block-out cross-validation (GCPO) with `cv_partition` blocks, `control_gcpo`/`control.gcpo` joint, `block_gcpo`/`gcpo_table` (`bru_block_gcpo`/`bru_gcpo_table`) and a map of score differences; R-INLA's DIC (`delta_ic`/`deltaIC`) and the point-process criteria of `lgcp_ic`/`lgcp_IC` (Limit, Blockwise, INLA); proper scores (squared error, Dawid–Sebastiani, log) of held-out counts on a chessboard (`cv_partition(chess = true)`) | Gorilla nests and vegetation map (inlabru `gorillas_sf`, `gorillas_sf_gcov()`; written at render time) | Peddinenikalva & Lindgren; Borchers, Lindgren & Montcho; Lindgren, "Prediction scores" (inlabru articles); Baddeley et al. (2005) |
| `71_nonlinear_predictors` | Non-linear predictors by iterated, linearised INLA (inlabru's method): a predictor that is an R or Julia expression of the components (`exp(beta) * x`); the linearisation points and their stopping rule (`bru_max_iter`; `max_iter`, `fit.iterations.states`); a single run against the iterated fit; a non-Gaussian marginal for a latent component through a transformation (`bm_marginal`; `marginal = Exponential(...)`, `transform_marginal`); both approximations against exact posteriors (a gamma, and a grid) | Five Poisson counts and a 50-point Poisson dose–response, simulated by generate_data.jl | Lindgren and Suen (2025), inlabru's article "Iterative linearised INLA method"; inlabru's article "Nonlinear model approximation"; Lindgren et al. (2024) |
| `72_lgcp_dual_mesh` | Log-Gaussian Cox processes with plain INLA: Poisson pseudo-observations, 0 at the mesh nodes with the integrals of their basis functions as expected values (from fmesher's integration points, `fm_int`/`integration_points`) and 1 at the points (`XPoisson` in Julia), through the projector matrix and a stack; a covariate on the intensity; the check against `lgcp`; a marked pattern, its land use and terrain from pixel maps as treatment-contrast indicators, empirical Bayes integration; maps of the log intensity | Simulated pattern with a covariate (generate_data.jl); forest fires of Castilla-La Mancha, 1998–2007, with maps of land use and terrain (spatstat.data `clmfires`, written at render time) | Krainski et al. (2019), §4.1–4.2; Gómez-Rubio (2020), §7.4; Simpson et al. (2016); Moraga (2023), ch. 23 |
| `73_data_integration` | An integrated species distribution model: survey detections (Bernoulli with the complementary log-log link; `Likelihood(Binomial; link = CloglogLink())`) and presence-only records (a log-Gaussian Cox process) as two observation models sharing a Matérn field, with their own intercepts; a bias field for the records; the model on three meshes and the surveys alone; the variational correction of the means switched off where it diverges (`control.vb`; `vb = false`); maps of the fields | The serotine bat in Great Britain, 2005–2015: National Bat Monitoring Programme surveys and National Biodiversity Network Atlas records (Dambly et al., 2023; Dryad, CC0) | Dambly et al. (2023); Bachl (2025), inlabru's "LGCPs – Multiple likelihoods"; Isaac et al. (2020); Fletcher et al. (2019) |
| `74_extremes` | Block maxima and threshold exceedances: the GEV in quantiles (location and spread) and R-INLA's blended GEV, whose lower tail is a Gumbel's (`bgev` with `inla.mdata(y, spread.x, tail.x)`; `BlendedGEV` with `aux = (spread_x1 = ...)`); a covariate in the spread; a trend in a river's annual maxima under the PC prior on the tail (`pc.gevtail`; `PCGevTail`, `UserScale`); return levels and return periods from joint posterior samples; the generalised Pareto with the quantile link (`gp`; `GeneralizedPareto`, `QuantileLink`) | Simulated block maxima and exceedances (generate_data.jl); annual maximum flows of the River Calder, 41 water years (NRFA station 74006, via brinla, written at render time) | Castro-Camilo (2024), the blended GEV tutorial; Faraway (2020), "Extreme values using INLA"; Krainski et al. (2019), sec. 6.2 |
| `75_spatial_extremes` | Spatial threshold exceedances: the generalised Pareto with the quantile link (`gp` with `control.link = list(quantile = 0.5)`; `GeneralizedPareto`, `QuantileLink(0.5)`) and a Matérn field on a mesh through a stack; high quantiles as multiples of the median that depend on the tail; the PC prior on the tail (`pc.gevtail`'s rate; `PCGevTail(λ, 0, 0.5)`) with all the exceedances and with a tenth of them; posterior means of tail functionals (`inla.emarginal`; `expectation`); maps of the log 0.99 quantile | Simulated exceedances at 200 sites (generate_data.jl) | Krainski et al. (2019), §6.2; Opitz et al. (2018) |
| `76_user_latent_models` | User-defined latent models: a proper CAR as an R function (`rgeneric`) and in C (`cgeneric`, compiled at render time), and as `UserLatent` (Julia); hyperparameter marginals transformed from the internal scale; a user-defined Leroux model checked against `besagproper2`/`BesagProper2`; timing of user and built-in models | North Carolina SIDS 1974–78 (spData, export_data.R) | Gómez-Rubio (2020), secs 11.2–11.3; Rue (2024), "Defining a latent model in R or C"; Leroux, Lei and Breslow (2000) |
| `77_custom_likelihood` | A likelihood R-INLA lacks, the Conway–Maxwell–Poisson: a `Family` from its log-density and distribution function (Julia) and R-INLA's `cloglike` in C (compiled at render time); its dispersion; DIC, WAIC and LPML against the Poisson; R-INLA's negative binomial re-expressed (a `Family` with a Distributions.jl distribution; `cloglike` in C) and checked against the built-in one; R-INLA's `cloglike` interface in Julia (`UserLikelihood`) | Simulated underdispersed and overdispersed counts (generate_data.jl) | Shmueli et al. (2005); the package's guide "Adding a likelihood" |
| `78_bma_inla_mcmc` | Proper CAR as `Generic0` given ρ, with its log determinant; model averaging over a grid of ρ (INLABMA/`AveragedFits`, `GridMarginal`) against `inla.merge`'s mixtures; INLA within Metropolis–Hastings (`INLAMH`/`MetropolisFits`); the two compared | North Carolina SIDS 1974–78 (spData, export_data.R) | Gómez-Rubio (2020), secs 11.4–11.6; Bivand, Gómez-Rubio and Rue (2014, 2015); Gómez-Rubio and Rue (2018) |
| `79_spatial_econometrics` | The spatial lag, error and Durbin models as R-INLA's `slm` latent model with different design matrices (`f(idx, model = "slm", args.slm = ...)`; `SLM(X, W; Qbeta, rho_min, rho_max)`), observed with a negligible noise; the range of rho from the weights' eigenvalues and a uniform prior on it (`logitbeta`; `Beta(1, 1)`); comparison with a linear regression by the marginal likelihood; direct, indirect and total impacts from joint posterior samples | Crime, income and housing values in 49 neighbourhoods of Columbus, Ohio, in 1980 (spData, CC0) | Gómez-Rubio, Bivand and Rue (2021); Bivand, Gómez-Rubio and Rue (2014; 2015) |
| `80_integration_strategies` | Integration designs (grid, CCD, empirical Bayes), interpolators of the hyperparameters' marginals, user and user.expert designs, merged fits (`MergedFits`, `inla.merge`) | Simulated AR(1) and regression (Rue's vignette); Epil | Rue (2023) "User defined integration points"; Gómez-Rubio (2020) §2.5.1; Rue, Martino and Chopin (2009) §6.5 |
| `81_compact_mode_vb` | Compact mode and the low-rank VB correction of the means: Seeds and sparse binary data with and without it (`control.vb`, `vb`), the variance correction, `f.enable.limit` and per-term `vb.correct`; classic mode (fitted in R, read by Julia); comparison with long JAGS runs; restarting from a mode, rerunning and fixing hyperparameters (`control.mode`/`inla.rerun`, `control_mode`/`refit`) on Epil | Seeds, Epil (R-INLA); simulated sparse binary data (generate_data.jl) | van Niekerk et al. (2023); van Niekerk and Rue (2024); Rustand et al. (2026), §1.3; Fong, Rue and Wakefield (2010) |
| `82_gmrf_toolbox` | GMRF tools: SPDE precision, METIS reordering and fill-in, solves, partial inversion (marginal variances), sampling with and without constraints, log densities, scaling an intrinsic model | Mesh from SPDEtoy's locations; Germany's graph | Rue and Held (2005) chs 2–3; Rue (2001); Rue and Martino (2007); R-INLA manual pages |
