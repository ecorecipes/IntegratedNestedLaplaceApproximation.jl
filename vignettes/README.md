# Vignettes

Each numbered directory contains a Quarto vignette (`.qmd`) for
IntegratedNestedLaplaceApproximation.jl, its dataset(s) as CSV files, and an
`R/` subdirectory with a companion vignette that runs the same analysis with
R-INLA or inlabru on the **same** data. The companion saves its results to
`R/results_official.json` or `R/results_fixes.json`, depending on the builds
of R-INLA, fmesher and inlabru it runs (below), and the Julia vignette ends
with tables of the largest differences from them.

| Vignette | Models | Data |
|---|---|---|
| `01_glmm` | Binomial GLMM with an iid random effect; default and PC priors | Seeds |
| `02_time_series` | Cyclic RW1 and RW2; RW2 or AR(1) trend with a seasonal effect | Tokyo, Drivers |
| `03_disease_mapping` | BYM2 with PC priors, and a smooth covariate effect | Germany |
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

Vignettes 05 and 09–20 port published examples (see each directory's
`README.md` for the source, the data's provenance and licence).

GFM renders (`.md` plus `*_files/` figures) and the companions' results
(`R/results_*.json`) are checked in so the vignettes can be browsed on GitHub;
re-render them after changing a `.qmd` or the package. HTML/PDF renders are
local-only build artifacts.

## How the results are compared

The package has two numerical modes: exact numerics (the default), which
evaluate every formula exactly, and `numerics = INLACompat()`, which
reproduces R-INLA's algorithm, its approximations and its arithmetic, and
needs the companion package INLACompatGPL (R-INLA's GPL-licensed numerics),
which every vignette and `parity.jl` load. R-INLA's bugs that the package
knows of are fixed in both modes. Each Julia vignette fits its models in
both modes and reports the largest difference from R-INLA in each part of
the results: posterior summaries (means, standard deviations and
quantiles) in units of R-INLA's posterior standard deviation, and the log
marginal likelihood, DIC and WAIC as absolute differences; 0 is bit for
bit. The tables have three columns:

* **INLACompat**: `INLACompat()` against R-INLA, fmesher and inlabru with
  the fixes of those bugs (the `fixes` builds, below), which it follows.
  These fits are expected to be bit for bit, and are, except where a
  vignette gives the reason, each one of these: more than 32 linear
  constraints, beyond which R-INLA's build solves its constrained systems
  with ArmPL kernels that the package does not reproduce (12's types II and
  IV, 16's ST2 and ST4); user-written functions in Julia's arithmetic (15's
  `rgeneric` models, 21's `cloglike` likelihood); and computations outside
  the inference algorithm that are not ported step by step (14's
  cross-validation scores, to 5e-15; 18's `inla.spde2.result`, to 1e-12).
  Monte Carlo summaries (08) are compared within their Monte Carlo error,
  and the vignettes' own statistics, computed in Julia here and in R in
  the companion, can differ in the last bits. The guide
  [Numerics and parity](../docs/src/guide/numerics.md) describes what
  `INLACompat()` reproduces. 16's ST4 amplifies the last bits of its
  103 constraints into its hyperparameters' modes, and so differs by up
  to 4.5e-2 sd in their summaries, but only by 1.3e-2 in DIC: with R-INLA
  124, its VB correction of the means no longer amplifies them too.
* **INLACompat vs official**: the same fits against the official builds,
  which users have. Where they differ, the vignette names the bug behind
  the difference by its number in the package's list of
  [upstream bugs and fixes](../docs/src/upstream_fixes.md): R-INLA 123
  (the skewness correction of the hyperparameters' standard deviations
  starts one of its two evaluations from the latent field that the other
  left; nearly every fit, mostly in its last digits, but up to 5.5e-3 sd
  in 19's product model), R-INLA 122 (the VB correction of the mean damps
  its steps along nodes of small variance; most fits with non-Gaussian
  data, in their last digits, but 0.09 sd in 17's rain model, whose
  covariate is a distance in km), R-INLA 124 (filed with 122: in units of
  the nodes' sds, the correction's steps must leave alone the combinations
  of its nodes that the constraints fix, or they follow the rounding
  there, as in 16's ST4 with 122's fix alone; in 12, 16 and 20), R-INLA
  036 (BYM2's normalising constant, in 03 and 13), R-INLA 029 (the constant of the
  `pc.alphaw` prior, in 04, 11, 17 and 20), R-INLA 120 (the line search's
  robust minimum, in 20's cure model), R-INLA 019 (PIT values of 0 for
  likelihoods without a distribution function, in 20), R-INLA 065 (the
  default prior of 1-D `spde2.matern` models, in 11) and fmesher 007 (a
  point on a mesh edge that the locator misses, in 05). A constant offset
  of the log posterior does not change the posterior, but the official
  R-INLA's optimiser compares values that differ by it, rounded
  differently, and can stop at another point within its tolerance. The
  modes of transformed marginals (the `mode` column of the summaries)
  differ between the builds in every vignette (hrue/r-inla#130, item 15),
  and the tables leave modes out.
* **Exact**: exact numerics against the `fixes` builds. They differ where
  R-INLA approximates: its optimiser's tolerance, its finite differences,
  its tabulated priors and marginals, its stopping rules, and its
  integration design, whose `integration` estimate of the log marginal
  likelihood carries an offset that depends on the design.

By default R-INLA is not exactly reproducible from run to run, so the
companions run it on one thread with the TAUCS solver and no internal
re-optimisation (in `common.R`,
`inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)`).
Even so, its start-up tuning by timing (BLAS-1 and sort cut-offs) can
change the last bits. Timed reruns usually agree to 1e-8 or better, but for
Gaussian data, quantile links, flat posteriors and badly conditioned
constraints they can differ by up to several hundredths of a posterior
sd. `common.R` therefore runs R-INLA with the constant clock of
`test/reference/deterministic` once it is built (see
`test/reference/README.md`), which makes its runs bit-identical, and the
checked-in results were rendered with it. The clock makes the tuning take
R-INLA's default cut-offs, so its run is one of R-INLA's possible results,
not necessarily a typical one. Both sides set `cmin = 0`, because R-INLA's
default, `-Inf`, behaves differently on macOS and Linux.

Each companion is run with two builds of R-INLA, fmesher and inlabru,
chosen by the environment variable `VIGNETTE_REFERENCE` (in `common.R`):

* `official` (the default): the builds that users have, R-INLA 26.11.21,
  fmesher 0.8.0.9005 and inlabru 2.15.0.9007 as their authors distribute
  them, which write `R/results_official.json`;
* `fixes`: the same with the fixes of the bugs that the package fixes
  under both numerics, which `INLACompat()` follows: R-INLA's
  program and R package from the `fixes` branch of
  [ecorecipes/r-inla](https://github.com/ecorecipes/r-inla) (build tag
  `26.11.21+fixes-d03d4cd`), fmesher from the `reference` branch of
  [ecorecipes/fmesher](https://github.com/ecorecipes/fmesher) and inlabru
  from the `fixes` branch of
  [ecorecipes/inlabru](https://github.com/ecorecipes/inlabru), as the
  package's goldens use them (`test/reference/README.md`), which write
  `R/results_fixes.json`. `common.R` finds them beside the official
  program of the setup script (below), or in `INLA_FIXES_RLIB` and
  `FMESHER_FIXES_RLIB`.

The checked-in companion renders (`R/*.md`) are those of the official
builds.

## Rendering

From this directory (requires [Quarto](https://quarto.org), a LaTeX
installation for PDF, an instantiated Julia environment, and R with R-INLA
for the companions):

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using IntegratedNestedLaplaceApproximation, INLACompatGPL, CairoMakie, CSV, DataFrames, JSON'   # warm the cache
cc -O2 -dynamiclib -o ../test/reference/deterministic/libfakeclock.dylib \
    ../test/reference/deterministic/fakeclock.c   # the constant clock (macOS), for reproducible R-INLA runs
# the companion first, with the fixed builds (R/results_fixes.json), then the
# official ones (R/results_official.json and the checked-in render)
VIGNETTE_REFERENCE=fixes quarto render 01_glmm/R/01_glmm.qmd --to gfm
quarto render 01_glmm/R/01_glmm.qmd
quarto render 01_glmm/01_glmm.qmd
```

`quarto render` with no arguments renders every vignette, companions
first. Each render produces Markdown (GFM), HTML and PDF.

Warm the precompilation cache before rendering: Quarto captures whatever
the first cell prints, so a `using` that triggers a rebuild writes Julia's
`Precompiling packages...` progress into the checked-in `.md`.

The companions load R-INLA from R's library. To use another installation,
set `INLA_REFERENCE_SETUP` to an R script that loads it, for example in
`_environment.local` (not checked in):

```
INLA_REFERENCE_SETUP=/path/to/setup.R
```

## Data

The datasets of 01–05 and 08 are classic examples shipped with R-INLA,
exported to CSV by `export_data.R`:

```bash
Rscript export_data.R
```

R-INLA is distributed under the MIT licence (copyright Håvard Rue and the
R-INLA authors). The CSV files are included for the vignettes only; they
are not part of the Julia package. Original sources, as documented in
R-INLA:

| File | R-INLA dataset | Source |
|---|---|---|
| `01_glmm/seeds.csv` | `Seeds` | Germination of seeds on 21 plates (Crowder, 1978); WinBUGS/OpenBUGS Examples, Vol. I |
| `02_time_series/tokyo.csv` | `Tokyo` | Daily rainfall occurrence in Tokyo, 1983–1984; Rue and Held (2005), *Gaussian Markov Random Fields* |
| `02_time_series/drivers.csv` | `Drivers` | Monthly UK drivers killed or seriously injured, 1969–1984; Rue and Held (2005) |
| `03_disease_mapping/germany.csv`, `germany_graph.csv` | `Germany`, `demodata/germany.graph` | Oral cavity cancer deaths in 544 German districts; Rue and Held (2005). The graph is stored as its edges `i < j`. |
| `04_survival/kidney.csv` | `Kidney` | Recurrence times of kidney infections (McGilchrist and Aisbett, 1991, *Biometrics* 47, 461–466) |
| `05_spde/spdetoy.csv` | `SPDEtoy` | Simulated data of the R-INLA SPDE tutorial |
| `08_criteria_sampling/epil.csv` | `Epil` | Seizure counts in an epilepsy trial (Thall and Vail, 1990); WinBUGS/OpenBUGS Examples, Vol. I |

inlabru is distributed under the GNU General Public License, version 2 or
later, and its datasets are not redistributed here. The R companions of
06 and 07 write them to CSV when they are rendered (17 significant digits,
so that both sides use the same doubles). Render each companion before its
Julia vignette; `quarto render` does so. The CSV files are git-ignored.

| File | inlabru dataset | Source |
|---|---|---|
| `06_distance_sampling/*.csv` (written by `R/06_distance_sampling.qmd`) | `mexdolphin_sf` (mesh, detections, transects) | Pan-tropical spotted dolphins, NOAA Southeast Fisheries Science Center (1996) Gulf of Mexico cetacean survey, via the dsm package |
| `07_lgcp/*.csv` (written by `R/07_lgcp.qmd`) | `gorillas_sf` (mesh, nests, boundary, plots) | Gorilla nesting sites in the Kagwene Gorilla Sanctuary, Cameroon (Funwi-Gabga and Mateu, 2012), via spatstat.data |

Datasets without a clear licence for redistribution, such as those of
vignettes 12, 16, 18 and 19, are likewise downloaded or written at render
time; each of those directories has a `README.md` with their provenance.
