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

The vignettes are being rewritten in this form. `44_disease_mapping` is
the first; the others (below) are the previous vignettes, kept until
their rewrites replace them.

## Rendering

From this directory (requires [Quarto](https://quarto.org), a LaTeX
installation for PDF with the JuliaMono font (TeX Live's `juliamono`), an
instantiated Julia environment, and R with R-INLA, Matrix, ggplot2, sf,
ragg, callr, jsonlite, knitr and rmarkdown):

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

Each vignette's own `README.md` describes its data in full. The data that
02, 06, 36, 63 and 64 use (from brinla and inlabru, both GPL) are written
when their R vignettes are rendered, listed in their `.gitignore` files and
described in their READMEs.

## Index

| Vignette | Topic | Data | Follows |
|---|---|---|---|
| `01_inla_basics` | Latent Gaussian models and a first INLA fit: summaries, marginals, a probability of risk, the priors used | Cardiac surgery deaths in 12 hospitals (Surg) | Moraga (2019) ch. 4; Gómez-Rubio (2020) ch. 2 |
| `02_linear_regression` | Default and informative priors, prediction, Student-t and AR(1) errors | US air pollution, NZ unemployment (brinla, downloaded) | Wang, Yue and Faraway (2018) ch. 3; Gómez-Rubio (2020) §2.3.1 |
| `04_posterior_marginals` | Marginals, transformations, posterior and hyperparameter samples, joint marginals | Epileptic seizures (Epil) | Gómez-Rubio (2020) §2.6–2.7; Krainski et al. (2019) §1.5; R-INLA vignettes on sampling and joint marginals |
| `05_predictor_matrix` | Predictor matrix, a term's own matrix (A-local), `values`, linear combinations, constraints, stacks with factors | Tokyo rainfall; simulated | Gómez-Rubio (2020) §6.2, 6.3, 6.6; Krainski et al. (2019) §1.6.4; R-INLA vignettes on A-local, values and factors in stacks |
| `06_priors` | Default, informative, PC, half-Cauchy and uniform priors on a variance; two modes under the default prior | Nitrogen in reeds (brinla, downloaded) | Wang, Yue and Faraway (2018) ch. 5; Faraway (2020); Gómez-Rubio (2020) §5.2–5.4; Bakka (2021) |
| `09_model_criteria` | Marginal likelihood, DIC, WAIC, CPO (failures and refits), PIT; Poisson, Poisson-lognormal and negative binomial | Epil; North Carolina SIDS | Gómez-Rubio (2020) §2.4; Held, Schrödle and Rue (2010); BUGS "Epil" |
| `12_glmm_binomial` | Binomial GLMM: default against PC prior, odds ratios, beta-binomial | Seed germination (Seeds) | BUGS "Seeds"; Breslow and Clayton (1993); Fong, Rue and Wakefield (2010) |
| `30_seasonal_time_series` | Cyclic RW2 for a binomial series; seasonal + RW2/AR(1) trend + irregular term with an intervention; forecasting with NA responses; DIC/WAIC | Tokyo rainfall, UK drivers (R-INLA) | Wang, Yue and Faraway (2018), ch. 7; Rue and Held (2005); Gómez-Rubio (2020), §3.3.9–3.3.11 |
| `36_parametric_survival` | Censored survival responses; exponential, Weibull (PH and AFT variants, PC prior on the shape), log-normal, log-logistic and Gompertz likelihoods; survival and hazard curves from posterior samples; survreg; DIC/WAIC | Larynx cancer (brinla, written at render time) | Wang, Yue and Faraway (2018), ch. 6; Alvares et al. (2024), §3; Rustand et al. (2026), §2.2–2.3; Gómez-Rubio (2020), §10.3, §10.5 |
| `44_disease_mapping` | BYM2 disease mapping: PC priors, relative risks, exceedance probabilities, a smooth effect (the pilot) | Oral cavity cancer in Germany | Moraga (2019) chs 5–6; Gómez-Rubio (2020) §7.2 |
| `48_multiple_likelihoods` | Several likelihoods (response matrix, one family per column); a shared effect scaled by copy; replicate; copying a whole linear predictor with fake zeros; stacks with several responses; DIC/WAIC | Simulated (generate_data.jl) | Gómez-Rubio (2020), §6.4–6.5; Krainski et al. (2019), §1.6.1–1.6.3, §3.3; Martins et al. (2013) |
| `52_spde_intro` | The Matérn field as the solution of an SPDE: mesh, projector matrix, PC-prior Matérn model, data stack, posterior range and variance, maps on a grid, prediction by joint estimation | SPDEtoy (R-INLA) | Krainski et al. (2019), §2.1–2.5; Lindgren and Rue (2015); Moraga (2019), ch. 8 |
| `63_inlabru_1d` | inlabru components and mappers; Poisson counts and a 1-D LGCP with an SPDE field on a 1-D mesh; predict and generate; expected and realised numbers of points; comparison with a GAM (R) | Poisson2_1D (inlabru, written at render time) | Lindgren (2025), "Random fields in one dimension"; Borchers and Lindgren (2026), "LGCPs – an example in one dimension"; Seaton (2024) |
| `64_lgcp_2d` | Log-Gaussian Cox process in 2-D with inlabru: samplers and integration points, lgcp, posteriors of the Matérn range and variance, intensity maps on pixels, expected and predicted abundance | Gorilla nests (inlabru, written at render time) | Borchers and Lindgren (2026), "LGCPs – an example in two dimensions"; Simpson et al. (2016); Illian et al. (2012) |

### Previous vignettes, to be rewritten

These are the earlier vignettes and their R companions, which compare
the Julia fits with R-INLA in detail, through `common.R` and `parity.jl`.
Rendering them needs the previous version of this directory's
`Project.toml` (with CairoMakie). Their data's provenance is in
`README.md` files in their directories (05, 09–20) or below.

| Vignette | Models | Data |
|---|---|---|
| `04_survival` | Weibull and Cox models with a frailty | Kidney |
| `06_distance_sampling` | inlabru: distance sampling along transects, a non-linear detection function and an SPDE field | Mexican dolphins |
| `10_brinla_glmm` | iid with a PC prior, correlated intercepts and slopes (iid2d + copy), Poisson and replicated-AR(1) binomial GLMMs | Reeds, reading, Ohio wheeze (brinla, downloaded); nitrofen |
| `11_brinla_gp` | 1-D SPDE Gaussian processes with `INLAStack`: spde2.matern, pcmatern, interpolation, a field in a Weibull model | Fossil strontium, larynx (brinla, downloaded) |
| `12_spacetime_interactions` | Besag + RW1 with type I–IV space-time interactions (`generic0`, `extraconstr`), uniform priors on sds | Spanish breast cancer (downloaded) |
| `13_quantile_regression` | BYM2 Poisson mean and quantile-link regression, exceedance probabilities | Scotland |
| `14_group_cv` | Leave-one-out and leave-group-out cross-validation (`control.gcpo`) of a regression and an AR(1) model | Simulated temperature |
| `15_multivariate_areal` | Multivariate CAR models as user-defined (`rgeneric`) latent effects | North Carolina SIDS |
| `16_spatial_confounding` | Spatio-temporal model and restricted regression by orthogonality constraints | Uttar Pradesh dowry deaths (downloaded) |
| `17_spde_book` | SPDE book: Gamma rainfall model, Weibull survival with a field, space-time AR(1) groups | Paraná rainfall, leukaemia (NW England), simulated |
| `18_piemonte_pm10` | Space-time SPDE with AR(1) groups, covariates, validation and prediction | Piemonte PM10 (downloaded) |
| `19_inlabru_multilikelihood` | inlabru: two Cox processes sharing fields, the same over space × group, and log-sum-exp plot counts | Gorillas (written at render time) |
| `21_custom_likelihood` | A likelihood R-INLA lacks, the Conway–Maxwell–Poisson, as a `Family` and as R-INLA's `cloglike` in C (compiled at render time); a built-in family re-expressed | Simulated (written by the R companion) |

The classic R-INLA datasets of 01, 02, 04, 05 and 08 are exported by
`export_data.R` under R-INLA's MIT licence: `Seeds` (Crowder, 1978;
WinBUGS/OpenBUGS Examples, Vol. I), `Tokyo` and `Drivers` (Rue and Held,
2005), `Kidney` (McGilchrist and Aisbett, 1991, *Biometrics* 47,
461–466), `SPDEtoy` (R-INLA's SPDE tutorial) and `Epil` (Thall and Vail,
1990; WinBUGS/OpenBUGS Examples, Vol. I). inlabru's datasets (GPL ≥ 2) of
06, 07 and 19 are written to CSV by their R companions when rendered.
