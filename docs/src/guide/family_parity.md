```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Family parity with R-INLA

This page records, for each of R-INLA's likelihoods, links and family priors
that the package provides, how [`INLACompat`](@ref) evaluates it and how its
parity with R-INLA 26.11.21 is tested. It is an audit of the family area as
of this release; [Numerics and parity](@ref) explains the approach.

In the tables:

* **R**: the quantity in R-INLA's arithmetic. The package computes it with
  the operations of R-INLA's build (libamath's `exp`, `log`, `log1p`,
  `expm1`, `pow` and `erf`, its fused multiply-adds, its tables, and GSL or
  Rmath where R-INLA calls them), checked bit for bit against the reference
  program's own `loglikelihood_*` and `priorfunc_*` functions.
* **exact**: the exact quantity in Julia's arithmetic (with R-INLA's
  approximation where R-INLA approximates), which agrees with R-INLA's to
  rounding, or to that approximation's accuracy.
* **none**: R-INLA computes none (it reports PIT values of NA; the official
  program, 0), nor does `INLACompat`; under `ExactNumerics` the package
  gives exact ones.
* **derivatives**: under `INLACompat` the derivatives in `η` are R-INLA's
  five-point finite differences (step 10⁻³) of the log-likelihood, so they
  are R-INLA's wherever the log-likelihood is. "R" here means the
  derivatives R-INLA stores at its configurations are reproduced bit for
  bit.
* **fitted values**: R-INLA's inverse link and its derivative (for the
  densities of fitted values), in R-INLA's arithmetic for every link.
* **tests**: "exact" means the `INLACompat` fit of the golden equals
  R-INLA's bit for bit: summaries, marginal likelihoods, θ mode and, where
  the golden has them, CPO and PIT values and the other criteria. Goldens
  come from deterministic runs of R-INLA 26.11.21 with the fixes of the bugs
  that the package fixes (the program and R package of the `fixes` branch
  of the fork ecorecipes/r-inla, built as the official program is, with its
  Rmath; `test/reference`), which for the models those bugs do not touch
  gives the official program's results. "Exact" holds with INLACompatGPL
  loaded, whose Rmath is that one (see [GSL and Rmath](@ref)). Tolerances
  are fractions of R-INLA's posterior sd, with their reason.

R-INLA's bugs are fixed under both numerics, as in that reference program,
so that the tests compare the package with it as it is; the table notes
them where they concern a family. The survival families' censored and
truncated observations take their terms from each family's log survival
function (R-INLA's
[`fix/126-survival-truncation-precision-loss`](https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss)),
which keeps its digits where S is small; R-INLA subtracts CDFs clamped to
`[ε, 1 - ε]`.

## Likelihoods

| R-INLA likelihood | log-likelihood | CDF (PIT) | derivatives | goldens (`family_…` unless stated) | tests |
|:--- |:--- |:--- |:--- |:--- |:--- |
| poisson | R | R (GSL) | R | `poisson_iid_rw1`, `taucs_poisson_iid_rw1` and its criteria, … | exact |
| npoisson | R | R | R | `npoisson` | exact |
| nzpoisson | R | R (R-INLA's PIT bug fixed) | R | `nzpoisson`, `pit_nzpoisson` | exact |
| xpoisson | R (the Poisson's) | R (the Poisson's at ⌊y⌋) | R | `xpoisson_quantile`, `_quantile_large`, PIT; with the log link, inlabru's `lgcp_*` (`cp`) | exact |
| cenpoisson, cenpoisson2 | R (the upper tail fixed) | R | R | `cenpoisson`, `cenpoisson2`, PIT | exact |
| gpoisson | R | R | R | `gpoisson`, `gpoisson_p` | exact |
| poisson.special1 | R | R | R | `poisson_special1`, PIT | exact |
| bell | R (R-INLA's Lambert W and log Bell tables) | R | R | `bell` | exact |
| gammacount, gammacountmean | R (GSL's gamma distribution function) | exact (R-INLA's is P(Y > y), a bug) | R | `gammacount`, `gammacountmean` | exact |
| tpoisson | R | R | R | `tpoisson`, PIT | exact |
| rcpoisson | R | none | R | `rcpoisson` | exact |
| nbinomial (variants 0, 1, 2) | R | R (GSL) | R | `nbinomial`, `nbinomial_variant1`, `nbinomial_variant2`, PIT | exact |
| cennbinomial2 | R (the upper tail fixed) | none | R | `cennbinomial2` | exact |
| binomial (variants 0 and 1) | R | R (GSL) | R | `compat_parity_binomial`, `compat_binomial_probit`, `binomial_variant1`, PIT, criteria | exact (links below) |
| xbinomial | R | R | R | `xbinomial`, `xbinomial_quantile`, `_pquantile`, PIT | exact |
| cbinomial | R | R | R | `cbinomial`, PIT | exact |
| nbinomial2 | R | R | R | `nbinomial2`, PIT | exact |
| betabinomial | R (its extrapolation above p = 0.999 included) | R | R | `betabinomial` | exact |
| betabinomialna | R | R | R | `betabinomialna` | exact |
| binomialmix | R | R | R | `binomialmix`, PIT | exact |
| zeroinflatedpoisson0, 1, 2 | R | R | R | `zeroinflatedpoisson0`, `1`, `2`, PIT | exact |
| zeroinflatedcenpoisson0, 1 | R (the interval's upper tail fixed) | R | R | `zeroinflatedcenpoisson0`, `1`, PIT | exact |
| zeroinflatedbinomial0, 1, 2 | R | R | R | `zeroinflatedbinomial0`, `1`, `2`, PIT | exact |
| zeroinflatedbetabinomial0, 1, 2 | R | R | R | `zeroinflatedbetabinomial0`, `1`, `2` | exact |
| zeroinflatednbinomial0, 1, 2, 1strata2, 1strata3 | R | R | R | the five, PIT | exact |
| zeroninflatedbinomial2, 3 | R (2's probabilities normalised) | none | R | `zeroninflatedbinomial2`, `3` | exact |
| 0poisson, 0poissonS, 1poisson, 1poissonS | R | R (1poisson's PIT bug fixed) | R | the four, with criteria | exact |
| 0binomial, 0binomialS, 0nbinomial, 0nbinomialS | R | R | R | the four, with criteria | exact |
| nmix, nmixnb | R (its truncated sums) | none | R | `nmix`, `nmixnb`, with criteria | exact |
| occupancy | R (its tail correction, by batch) | none | R | `occupancy`, `occupancy_cloglog`, with criteria | exact |
| fl | R (R-INLA's infinite last term at η = 0 fixed) | none | R | `fl` | exact |
| gaussian, stdgaussian | R | R | R | `gaussian_regression`, `stdgaussian`, … | exact |
| agaussian | R | exact (R-INLA's PIT bug fixed) | Gaussian data | `agaussian` | exact |
| ggaussian, ggaussianS | R | R's fast Φ | Gaussian data (ggaussian), R (ggaussianS) | `ggaussian`, `ggaussianS` | exact |
| gaussianjw | R (R-INLA's missing Jacobian fixed) | none | R | `gaussianjw` | exact |
| t, tstrata | R | R (GSL) | R | `t`, `tstrata`, PIT | exact |
| logistic | R | R | R | `logistic` | exact |
| sn | R | R (R-INLA's table) | R | `sn` | exact |
| exppower | R | R (Rmath's pgamma) | R | `exppower`, `exppower_quantile`, `_quantile_low` | exact |
| logperiodogram | R | none | R | `logperiodogram` | exact |
| gamma, gammasurv | R (gammasurv's log S from Rmath's `pgamma`) | R (GSL) | R | `gamma`, `gammasurv`, `gamma_quantile`, `gamma_inverse`, `compat_survival_tails_gamma` | exact |
| mgamma, gammasv, gammajw and their survival versions | R | R (gammasv's: R-INLA's scale bug fixed) | R | the five | exact |
| beta | R | R (Rmath's pbeta) | R | `beta`, `beta_censor`, PIT | exact |
| obeta | R | R (Rmath's pbeta) | R | `obeta` | exact |
| simplex | R | none | R | `simplex` | exact |
| qkumar | R | R | R | `qkumar` | exact |
| qloglogistic, qloglogisticsurv | R | R | R | both | exact |
| lognormal, lognormalsurv | R (lognormalsurv's log S from Rmath's Φ, R-INLA's approximation fixed) | R (fast Φ) | R | both, `compat_survival_tails_lognormal` | exact |
| exponential, exponentialsurv | R | R | R | both, `exponentialsurv_cure`, `exponentialsurv_neglog`, criteria | exact |
| weibull, weibullsurv (variants 0, 1) | R | R | R | `weibull`, `weibull_variant1`, `weibullsurv`, `weibull_quantile`, `weibullsurv_cure`, criteria, `compat_survival_late_entry_days`, `_years` | exact (with pc.alphaw's constant fixed) |
| loglogistic, loglogisticsurv (variants 0, 1) | R | R | R | `loglogistic`, `loglogistic_variant1`, `loglogisticsurv`, `compat_survival_tails_loglogistic` | exact |
| gompertz, gompertzsurv, dgompertzsurv | R | R | R | the three | exact |
| tweedie | R (R-INLA's series bug fixed) | R (`ptweedie2`, with GSL's and Rmath's gamma) | R | `tweedie`, `criteria_tweedie` | exact |
| gp, dgp | R (dgp's overlap bug fixed) | R | R | `gp`, `dgp` | exact |
| egp | R (its closed-form expansion beyond the support's end) | R (R-INLA's NaN beyond the support fixed) | R | `egp`, `egp_negative` | exact |
| bgev | R | none | R | `bgev`, `link_bgev_covariates` | exact |
| fmri, fmrisurv | R with Rmath's `bessel_i` and `pnchisq` | R (fmri) | R | `fmri`, `fmrisurv` | exact |
| pom | R (with its Dirichlet prior) | none | R | `pom` | exact |
| stochvol, stochvolln, stochvolt, stochvolsn, stochvolnig | R | R (folded) | R | the five | exact |
| iidgamma, iidlogitbeta | R | none | R | `iidgamma` and `iidlogitbeta` (also with loga) | exact |
| loggammafrailty | R | none | R | `loggammafrailty` | exact |
| coxph (the Poisson expansion) | R | R | R | `coxph`, `coxph_strata` | exact |
| control.mix | R (its quadrature rules, Rmath's qgamma for the log-gamma ranges) | R | R | `mix_gaussian`, `mix_loggamma`, `mix_mloggamma` | exact |
| cloglike | the user's function ([`UserLikelihood`](@ref), [`Family`](@ref)) | the user's | R's method | `cloglike` | 1e-5 sd: the user's log-likelihood in Julia's arithmetic (a `Family`'s `compat` functions can give R-INLA's) |

R-INLA's `gev` and `bcgaussian` are disabled in R-INLA (it cannot fit them),
and `sem` is undocumented; the package does not provide them.

## Links

| R-INLA link | inverse link (log-likelihood) | fitted values | goldens | tests |
|:--- |:--- |:--- |:--- |:--- |
| identity, log, logit | R | R | most goldens | exact |
| neglog | R | R | `exponentialsurv_neglog` | exact |
| inverse | R | R (its quantiles no longer swapped: 1/η decreases) | `gamma_inverse` (R-INLA's R interface lists the link for no family; the golden script adds it to the gamma's) | exact |
| probit | R (Φ from libamath's `erf`) | R | `compat_binomial_probit`, `0binomial` (simple link) | exact |
| cloglog | R | R | `binomial_cloglog`, `occupancy_cloglog` | exact |
| ccloglog, loglog | R (the package's `LogLogLink`; with `rinla_name = :loglog` the binomial's generic arithmetic, as R-INLA takes that name) | R | `binomial_ccloglog`, `binomial_loglog` | exact |
| cauchit | R (libamath's `atan`) | R | `binomial_cauchit` | exact |
| loga | R (its table) | R | `link_loga`, `link_beta_loga`, `family_iidlogitbeta_loga` | exact |
| quantile, pquantile | R (GSL's and Rmath's quantiles, R-INLA's tables) | R (its five-point derivatives) | the Poisson's, binomial's, gamma's, Weibull's, xpoisson's, xbinomial's and exppower's | exact |
| logoffset, logitoffset | R | R | `poisson_logoffset`, `poisson_logoffset_beta`, `binomial_logitoffset` | exact |
| robit | R (Rmath's `pt` and `dt`) | R | `binomial_robit` | exact |
| sslogit | R | R | `link_sslogit` | exact |
| sn | R (its table) | R | `link_sn` | exact |
| powerlogit | R (its table on libamath's grid, standardised with its exact moments; the official program's came from the trapezoidal rule) | R | `link_powerlogit`, `_nointercept` | exact |
| gevit, cgevit | R | R (cgevit's quantiles swapped for its decreasing map) | `link_gevit`, `link_cgevit` | exact, but for one of cgevit's fitted quantiles at 8 ulps: R-INLA swaps the quantiles it takes at p, where we take them at 1 - p |

R-INLA's `test1`, `special1` and `special2` links are undocumented and not
provided.

## Family priors

| R-INLA prior | `INLACompat` | used by |
|:--- |:--- |:--- |
| loggamma, gaussian, pc.prec | R | most families |
| pc.mgamma, pc.gamma | R (GSL's ψ and ψ′) | nbinomial's size, nmixnb's overdispersion, … |
| pc.dof | R (R-INLA's table, `data/pc-dof-table.txt`) | t, tstrata, stochvolt, robit |
| pc.alphaw | R (R-INLA's misplaced constant fixed) | weibull, weibullsurv |
| pc.gevtail | R | gp, dgp, bgev |
| pc.sn | R (R-INLA's table, `data/pc-sn-table.txt`) | sn, stochvolsn, the sn link |
| pc.egptail | R | egp, gevit, cgevit |
| logitbeta | R (GSL's Beta density) | sslogit, powerlogit |
| linksnintercept | R | the sn link |
| dirichlet | R (GSL) | pom |
| pc.gammacount | R | gammacount |

## Totals

Of the 146 family and link goldens (`gen`, M15, M17, MData, gaps, links and
M16 sets), the `INLACompat` fits of 145 are R-INLA's bit for bit. The
other, cgevit's, agrees to 10⁻¹⁴ relative: one of its fitted quantiles is 8
ulps from R-INLA's, which swaps the quantiles of the link's decreasing map,
evaluated at `p`, where the package takes them at `1 - p`.

These hold with INLACompatGPL loaded. Without it, `INLACompat` takes the
package's MIT functions where R-INLA calls GSL and its Rmath (distribution
functions, quantiles, ψ, log K₁, Γ), which agree with them to rounding: the
fits of 95 of the goldens, which reach none of them, are still R-INLA's bit
for bit, and the others agree with R-INLA's to 7·10⁻⁵ of a posterior sd,
or more where the posterior is flat (zeroinflatednbinomial0 10⁻³,
exppower's quantile link at α = 0.2 3·10⁻³, stochvolnig 4·10⁻³, pom
7·10⁻³, `mix_mloggamma` 0.05, `weibullsurv_cure` 0.1). The test suite's
standalone run checks them at these tolerances
(`test/likelihoods/family_standalone.jl`).

Under `INLACompat` every likelihood, link and family prior of the package
is in R-INLA's arithmetic, except the gamma-count PIT values and
agaussian's, which are exact (the official program's were `P(Y > y)` and
standardised by `m·τ` instead of `√(m·τ)`; R-INLA with the fixes corrects
both), and a user's log-likelihood
([`UserLikelihood`](@ref), [`Family`](@ref)) is in Julia's arithmetic
unless its `compat` functions give R-INLA's.
