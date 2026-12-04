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

## Index

| Vignette | Topic | Data | Follows |
|---|---|---|---|
| `03_disease_mapping` | BYM2 disease mapping with PC priors; relative risks, exceedance probabilities, a smooth covariate effect | Oral cavity cancer in Germany | Moraga (2019), *Geospatial Health Data*, chs 5–6 |

### Previous vignettes, to be rewritten

These are the earlier vignettes and their R companions, which compare
the Julia fits with R-INLA in detail, through `common.R` and `parity.jl`.
Rendering them needs the previous version of this directory's
`Project.toml` (with CairoMakie). Their data's provenance is in
`README.md` files in their directories (05, 09–20) or below.

| Vignette | Models | Data |
|---|---|---|
| `01_glmm` | Binomial GLMM with an iid random effect; default and PC priors | Seeds |
| `02_time_series` | Cyclic RW1 and RW2; RW2 or AR(1) trend with a seasonal effect | Tokyo, Drivers |
| `04_survival` | Weibull and Cox models with a frailty | Kidney |
| `05_spde` | SPDE model through `INLAStack`: estimation, and point and grid prediction | SPDEtoy |
| `06_distance_sampling` | inlabru: distance sampling along transects, a non-linear detection function and an SPDE field | Mexican dolphins |
| `07_lgcp` | inlabru: log-Gaussian Cox process with an SPDE field, over a survey area or plots | Gorillas |
| `08_criteria_sampling` | DIC, WAIC, CPO and PIT; joint posterior sampling | Epil |
| `09_brinla_regression` | Gaussian and Student-t regression, informative priors, prediction, DIC/WAIC/CPO/PIT, AR(1) errors | US air pollution, NZ unemployment (brinla, downloaded) |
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
| `20_survival` | Weibull and log-normal AFT, stratified Cox, Weibull mixture cure | Larynx (brinla), bone marrow transplants (smcure), downloaded |
| `21_custom_likelihood` | A likelihood R-INLA lacks, the Conway–Maxwell–Poisson, as a `Family` and as R-INLA's `cloglike` in C (compiled at render time); a built-in family re-expressed | Simulated (written by the R companion) |

The classic R-INLA datasets of 01, 02, 04, 05 and 08 are exported by
`export_data.R` under R-INLA's MIT licence: `Seeds` (Crowder, 1978;
WinBUGS/OpenBUGS Examples, Vol. I), `Tokyo` and `Drivers` (Rue and Held,
2005), `Kidney` (McGilchrist and Aisbett, 1991, *Biometrics* 47,
461–466), `SPDEtoy` (R-INLA's SPDE tutorial) and `Epil` (Thall and Vail,
1990; WinBUGS/OpenBUGS Examples, Vol. I). inlabru's datasets (GPL ≥ 2) of
06, 07 and 19 are written to CSV by their R companions when rendered.
