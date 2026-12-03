# The seven goldens the refresh kept: diagnosis (2026-11-28)

The golden refresh (golden_refresh.md) kept seven goldens at their old, timed
versions because their tests fail against the deterministic reruns. For each,
this note finds where the port's computation first departs from the
deterministic R-INLA run, and why. It then compares the port's distance with
the distance between R-INLA's own timed and deterministic runs, and suggests
a fix.

None of the seven is an R-INLA bug. Two show numerical weaknesses that could
be reported upstream, both of low impact:

* bgev's `pow(1 + ξz, -1/ξ)` at small ξ;
* the fast log Γ that the zero-inflated beta-binomial takes.

| golden | owner | first divergence | cause | R-INLA timed vs deterministic |
|---|---|---|---|---|
| `family_pom` | family | evaluation 1: θ₀ | θ₀ rounded to 7 digits; pom log-likelihood and Dirichlet prior not in R-INLA's arithmetic | θ* 1.3e-3 apart (flat posterior) |
| `family_zeroinflatedbetabinomial0` | family | ll_info at configuration 38, observation 42 | R-INLA's fast log Γ jitter (±40 ulp) through its 5-point stencil | same absolute noise; the new configurations meet a small \|H\| |
| `family_bgev` | family | ll_info at configuration 16, observation 20 | R-INLA's `pow(1 + ξz, ·)` jitter (±28 ulp) through its stencil | as above |
| `latent_fgn` | compat | evaluation 1: the fgn precision and log_extra | fgn precision and normalising constant not in R-INLA's arithmetic | mlik 2e-3 and 1.1e-2 apart |
| `spde_fractional_gaussian` | compat | coordinate fit, evaluation 1 | another representation: projector inside the term (the R-style fit is already bit for bit) | mlik 6.2e-5 and 1.15e-4 apart |
| `bru_weights_marginal` | compat | iteration 1, evaluation 1: x₀ | the linearised model without inlabru's stack (control.predictor A) | states 9.3e-5, mlik 9.7e-4 apart |
| `bru_nonlinear_m3` | compat | iteration 1, evaluation 1: x₀ | as above | hyperparameter summaries 0.019 sd apart |

With R-INLA's arithmetic written in a session (`diagnosis/rarith/`):

* **pom and fgn:** the port's fits are the deterministic goldens' bit for bit:
  every evaluation, θ*, both marginal likelihoods and every summary.
* **zeroinflatedbetabinomial0:** INLACompat's derivatives equal R-INLA's
  `ll_info` at every configuration of both goldens.

## Method

* **R-INLA side.** `diagnosis/build_trace.sh` builds R-INLA as `build.sh`
  does (with the official binary's Rmath), with trace hooks in GMRFLib and
  two likelihoods. With `INLA_DIAG_TRACE=<file>` it writes the following, in
  hex floats:
  * every optimiser evaluation: θ, f = -log π̃, and extra() (`EVAL`);
  * every Laplace approximation's parts (`MH`): A = Σᵢ aᵢ and the Gaussian
    approximation's log density at zero ("sub");
  * the start (`X0`, a hash and the first values) and the Newton steps
    (`NEWTON`);
  * with `INLA_DIAG_LL_IDX`, the bgev and zeroinflatedbetabinomial0
    log-likelihood values at every call for one observation (`LL`).

  The hooks only write values already computed. The traced program
  reproduces all seven deterministic goldens bit for bit.
* **Port side.** `diagnosis/porttrace.jl` writes the same lines from a
  session that redefines `evaluate!` and `compat_newton_mode`.
  `diagnosis/diagnose.jl <case>` fits each model as its test does, traced.
* **Comparison.** `diagnosis/cmptrace.py` compares the two traces evaluation
  by evaluation and reports the first quantity that differs.
* **Reproduction.** The commands are under "Reproducing" below.

## family_pom (family agent)

Test: `frontend/test_families_m15_inla.jl:44-57`. The summaries are off by up
to 6.8 times their tolerance (hyperparameters 6.8e-3 at 1e-3), and
`mlik.gaussian` by 2.4e-3 at 1e-3.

**First divergence: evaluation 1, θ itself.** R-INLA passes pom's initial
values to C as `NA` (`models.R`). `inla-parse.c` (`L_POM`) then computes
them at full precision with libamath's log, using
`_Q(x) = log(x/(1 - x))`. The result is
θ₀ = (−1.3862943611198906, −0.019356888580481988, −0.20957327515793495).
The port computes them with Julia's `log` (`default_hyperparameters`), and
`model_ini` then rounds them to 7 digits, as for values R writes to
Model.ini. Its θ₀ = (−1.386294, −0.01935689, −0.2095733) is up to 4e-7 off,
and f differs by 4.6e-6 at the first evaluation.

With R-INLA's θ₀, two more differences appear, in this order:

1. **The first Newton step** differs at 1.3e-8 (error 0.7563641225974905 in
   R-INLA, 0.7563641327338418 in the port). The cause is the log-likelihood.
   `loglikelihood_pom` computes log(F(α_k − η) − F(α_{k−1} − η)), with
   F(x) = 1/(1 + exp(−x)) and libamath's exp and log. The port computes the
   exact form. R-INLA's 5-point stencil (step 1e-4) multiplies the last-bit
   differences by about 5/h².
2. **log_extra** differs by 3.6e-15 at the first evaluation. The cause is
   the Dirichlet prior. `priorfunc_dirichlet` applies GSL's
   `gsl_ran_dirichlet_lnpdf` to v = (F(α₁), F(α₂) − F(α₁), …, 1 − F(α₃)).
   Its log-Jacobian uses f(x) = exp(−x)/(1 + exp(−x))², with libamath's exp
   and log.

**Evidence.** `diagnosis/rarith/pom.jl` puts all three in R-INLA's
arithmetic. With it, all 97 evaluations are bit-identical to the
deterministic run (cmptrace.py). The fit is then the new golden's bit for
bit: θ*, both marginal likelihoods, and every summary (difference 0).
Leaving out any one of the three leaves a divergence.

**Why the old golden was closer.** The posterior is flat to the optimiser's
tolerance. R-INLA's own timed and deterministic runs differ by 3e-9 in log π̃
at their first evaluation, because the BLAS cut-offs feed the stencil. They
take the same path for 13 evaluations, then part. They stop 1.3e-3 apart in
θ₁: nfunc 91 and 97, and the deterministic θ* has a log π̃ 2.6e-5 lower. The
port, starting 4e-7 off, happened to stop within 3e-7 of the timed run's θ*.

**Suggested fix** (`src/likelihoods/ordinal.jl`, `src/model/model_ini.jl`):

* `default_hyperparameters(::CumulativeOrdinalFamily)`: under INLACompat,
  compute θ₀ as `inla-parse.c` does, with `amath_log`, and keep these values
  out of `model_ini`'s 7-digit rounding. R passes NA, so for instance give
  `Hyperparameter` a flag that `model_ini` respects.
* `loglik(::Likelihood{CumulativeOrdinalFamily}, y, η, θ, aux, ::INLACompat)`
  for `cdf = :logit`: R-INLA's arithmetic, as in `rarith/pom.jl`.
* `logdensity(::DirichletCutpoints, θ, ::INLACompat)`:
  `priorfunc_dirichlet`'s arithmetic, with GSL's lnpdf through GSL.jl.

The test can then require 0 for pom.

## family_zeroinflatedbetabinomial0 (family agent)

Test: `likelihoods/test_families_m17.jl:60`. It compares exact derivatives
with R-INLA's `ll_info`, and the worst Hessian is off by 6.2e-3 at 3e-3.

**Where.** The worst point is configuration 38, observation 42 of the new
golden:

* R-INLA's Hessian is −7.3131e-5 and the exact one −6.6922e-5, an absolute
  error of 6.2e-6.
* The test divides by max(1e-3, |H|) = 1e-3.
* In the old golden, the worst point had |H| = 1.6e-3 and an error of
  3.7e-6, giving 2.2e-3.

The absolute noise is the same in both goldens. The new golden's
configurations meet an observation with |H| below the floor.

**First divergence: R-INLA's log-likelihood values at that stencil.** The LL
lines of the instrumented build give R-INLA's values. They are −5048, −5086,
−5021, −5065 and −5043 ulps from the correctly rounded values. That is a bias
of 2.2e-12 from R-INLA's fast log Γ (`LGAMMAfn_m`, through `inla_lbeta_m`),
plus a jitter of ±40 ulps between neighbouring abscissae. `ll_info` is
R-INLA's stencil on these five values, bit for bit. On correctly rounded
values the stencil gives −6.690e-5, within 2e-8 of exact. The 6.2e-6 is the
jitter, amplified by 1/h².

**The port.** Its INLACompat log-likelihood for this family is not R-INLA's
arithmetic: the INLACompat stencil equals `ll_info` for 284 of 3040
observations×configurations. `diagnosis/rarith/zibb0.jl` is R-INLA's
arithmetic:

* `inla_lgamma_fast_m` for `LGAMMAfn_m`, and `inla_lnfact`;
* `b = ((fma(p, ρ, −p) − ρ) + 1)/ρ`, fused as GCC fuses it;
* libamath's exp and log1p, and log1p(p − 1) at y = 0.

It reproduces R-INLA's five values bit for bit. The INLACompat stencil then
equals `ll_info` at every configuration of both goldens (3040 of 3040;
gradient and Hessian errors 0).

Not a bug: the fast log Γ is an approximation, and finite differences
amplify its jitter.

**Suggested fix.** In `src/likelihoods/compat_logliks.jl`, add
`loglik(ℓ::Likelihood{HurdleFamily{BetaBinomialFamily}}, y, η::Float64, θ, aux, ::INLACompat)`
as in `rarith/zibb0.jl`. In `likelihoods/test_families_m17.jl`, move
`zeroinflatedbetabinomial0` into `M17_COMPAT_ARITHMETIC` (INLACompat
derivatives, tolerance 0). zeroinflatedbetabinomial1 (also at 3e-3) uses the
same `inla_lbeta_m` arithmetic and likely needs the same change.

## family_bgev (family agent)

Test: `likelihoods/test_golden_families_m15.jl:88`. The worst Hessian is off
by 5.3e-3 at 3e-3.

**Where.** The worst point is configuration 16, observation 20 of the new
golden:

* R-INLA's Hessian is 1.71287e-3 and the exact one 1.72194e-3, an absolute
  error of 9.2e-6.
* The old golden's worst point had the same absolute error at |H| = 7.8e-3,
  giving 1.2e-3.

**First divergence: R-INLA's log-likelihood values at that stencil.** They
are +4, −28, +16, −17 and +28 ulps from the correctly rounded values. The
observation (y = 3.57653) is in the GEV branch, with ξ = 0.0032.
`loglikelihood_bgev` computes T1 = `pow(1 + ξz, −1/ξ)` and
`log(pow(1 + ξz, −1/ξ − 1))`, so the double rounding of 1 + ξz is raised to
the power −1/ξ − 1 ≈ −317. `ll_info` is R-INLA's stencil on these values,
bit for bit. On correctly rounded values the stencil gives 1.72210e-3,
within 2e-7 of exact.

`diagnosis/rarith/bgev_gev_branch.jl` checks this mechanism in two ways:

* R-INLA's formulas, with libamath's pow, log and log1p and no fused
  operations, reproduce R-INLA's five values bit for bit.
* With log1p(ξz) in place of 1 + ξz, the errors become a constant −5 ulps
  and the stencil's error drops to 2.7e-7.

**The port.** Its stencil equals `ll_info` for 61 of 2400
observations×configurations.

**R-INLA: a numerical weakness, not a bug.** For ξ near 0, where the
default prior puts it, `pow(1 + ξz, −1/ξ)` loses about log2(1/ξ) ≈ 8 bits.
In the finite-difference curvatures that is about 1e-5 absolute. This could
be reported upstream with the remedy exp(−log1p(ξz)/ξ); its effect on fits
is tiny.

**Suggested fix.** In `src/likelihoods/blended_gev.jl`, add an INLACompat
log-likelihood in R-INLA's arithmetic. The GEV branch is as in
`rarith/bgev_gev_branch.jl`, and the Gumbel and blended branches follow
`loglikelihood_bgev` the same way. Then move bgev into
`M15_COMPAT_ARITHMETIC` (tolerance 0). Short of that, the test's 1e-3 floor
on |H| is below R-INLA's noise: an absolute tolerance of about 2e-5 would
hold.

## latent_fgn (compat agent)

Tests:

* `latent/test_latent_m18.jl:273`: the spread of the log π̃ offsets from
  components is 4.15e-6 at 4e-6.
* `frontend/test_latent_m18_inla.jl:112`: `mlik.integration` is off by
  2.1e-3 at 2e-3.

**First divergence: evaluation 1.** θ is equal on both sides. Four
quantities differ:

* log_extra, by 1.66e-7;
* A, by 5.6e-8;
* sub, by 4.9e-8;
* the first Newton step, in its last bit (0.1987215248957954 in R-INLA,
  0.19872152489579464 in the port).

There are two causes:

1. **The fgn block's precision.** `inla_fgn_get` interpolates R-INLA's
   table with fused multiply-adds:
   weight = (H − fma(idx, 0.01, −8))/0.01 and
   p = fma(1 − weight, p_idx, weight·p_{idx+1}). It uses libamath's exp for
   φ, w and τ = exp(θ₁). The port's `fgn_coefficients` and
   `precision(::FGN, θ)` use Julia's exp and unfused products. At the first
   three stored configurations its prior precision equals R-INLA's Qprior in
   100%, 82% and 76% of the entries, the rest within a few ulps. The
   κ = 10⁸τ coupling turns these ulps into 5e-8 in the Laplace
   approximation.
2. **The normalising constant.** R-INLA's `extra()` (case `F_FGN`) factorises
   the fgn block alone with TAUCS (`GMRFLib_init_problem_store`, with
   `cc_add` = the term's `diagonal` and ridge retries ×10) and takes
   `sub_logdens`. The port's `numerical_log_normalizing_constant` factorises
   it differently, which gives the 1.66e-7 in log_extra.

**Evidence.** `diagnosis/rarith/fgn.jl` puts both in R-INLA's arithmetic. Its
precision equals R-INLA's Qprior at all 12 stored configurations (23,664
entries). With it, all 113 evaluations are bit-identical, and the fit is the
new golden's bit for bit: θ*, both marginal likelihoods and every summary.
The hyperparameters' user-scale summaries, which R computes, agree to 6e-16.

**Why the old golden was closer.** R-INLA's own timed and deterministic runs
differ by 1.4e-4 and 4.5e-4 in θ*, and by 2e-3 and 1.1e-2 in the two
marginal likelihoods. The κ = 10⁸τ coupling makes log π̃ noisy at about
1e-6. The port happened to be 1.7e-4 and 7.2e-4 from the timed run's
marginal likelihoods, against 2.1e-3 and 1.2e-2 from the deterministic
run's.

**Suggested fix.**

* `src/latent/fgn.jl`: `precision(m::FGN, θ, ::INLACompat)` in R-INLA's
  arithmetic, as in `rarith/fgn.jl`. FGN2 likely needs the same.
* `src/latent/compat_constants.jl`: `compat_symbolic(::LatentTerm{FGN})` and
  `compat_add_constant(value, ::LatentTerm{FGN}, θ, symbolic)`: TAUCS on the
  fgn block with R-INLA's ridge, as `rarith/fgn.jl` defines them.

The end-to-end test can then be exact. The components test
(`test_latent_m18.jl:273`) evaluates the port's generic components at
R-INLA's configurations. It needs a spread of about 5e-6, or INLACompat's
Laplace approximation at those configurations.

## spde_fractional_gaussian (compat agent)

Test: `frontend/test_spde_inla.jl:108`, the coordinate fit. `mlik.gaussian`
is off by 1.1e-4 at an absolute tolerance of 1e-4.

**Fitted as R fits it, INLACompat is already bit for bit.** The R-style fit
uses `control_predictor = (A = the golden's projector,)` and alpha = 1.5.
All 118 Laplace approximations are identical to R-INLA's, as are θ*, both
marginal likelihoods and every summary. The fractional operator is in
R-INLA's arithmetic, so the test's comment that it is not is out of date.

**The coordinate fit.** The test fits through coordinates, with the projector
inside the term. That is another latent representation, with no APredictor
layer. Its first divergence is at evaluation 1: the first Newton step's
error differs in the 14th digit, and A by 7.3e-8. It cannot be bit for bit.

**Why the old golden was closer.** R-INLA's own timed and deterministic runs
differ by 6.2e-5 and 1.15e-4 in the two marginal likelihoods, more than the
tolerance. The coordinate fit is 1e-5 and 4.7e-6 from the timed run, by
chance, and 5.1e-5 and 1.1e-4 from the deterministic run.

**Suggested fix (tests only, no src change).**

* Add spde_fractional_gaussian to the bit-for-bit R-style test set, with
  `spde_rfit` taking alpha from the golden's inputs.
* In the coordinates test set, use an absolute tolerance of about 3e-4 for
  it, or compare with the port's R-style fit.

## bru_weights_marginal (compat agent)

Tests: `bru/test_bru.jl:337-341`.

* The states are off by 3.1e-4 at an absolute tolerance of 2e-4.
* The summaries are off by 6.6e-4 and 6.2e-4 at 5e-4.
* `mlik.integration` is off by 2.1e-3 at 2e-3.

**First divergence: inlabru iteration 1, evaluation 1, the initial latent
values.** In the first `inla()` run, θ, the prior and sub are bit-identical.
The initial values x₀ differ: one of the 11 nodes by 3 ulps (X0 lines). So
the first Newton step (by 3 ulps) and the mode differ too. R-INLA computes
the Gaussian-data constants with a 3-point stencil (step 1e-4) at the mode,
which turns that into 4.3e-7 in log π̃.

**Cause.** inlabru passes each linearised model to `inla()` as a stack. The
observations sit on mpred = 50 APredictor rows, A_lin × the 11 Predictor rows
(the golden's configurations: mpred 50, npred 11). The port's `iinla` instead
uses A_lin as the latent model's predictor map, with `n_apredictor = 0`. So
R-INLA's initial values take another arithmetic path: `inla.c` uses
`GMRFLib_dssqr` of pA's columns and its own predictor products, and the
Newton iterations differ likewise. Replacing only the scales with the dssqr
path changes x₀, but not to R-INLA's values.

**Propagation**, the port against R-INLA's deterministic run, with R-INLA's
own timed run against its deterministic run for scale:

| | port vs deterministic | timed vs deterministic |
|---|---|---|
| states after iteration 1 | 5.7e-7 | 2.8e-7 |
| states after iteration 6 | 1.9e-4 | 9.3e-5 |
| fixed effect, field summaries (sd) | 6.6e-4, 6.2e-4 | 3.1e-4, 2.9e-4 |
| `mlik.integration` | 2.1e-3 | 9.7e-4 |

R-INLA's own spread is about the tests' tolerances.

Not an R-INLA or inlabru bug.

**Suggested fix.** In `src/bru/model.jl` (`compiled_model`) and
`src/bru/iinla.jl`, represent the linearised model as inlabru's stack does:

* control.predictor's A, with the stack's effect rows as the Predictor
  (`n_apredictor = nrow(A)`);
* the offset as `BRU.offset`.

INLACompat can then follow R-INLA's arithmetic, as the R-style SPDE fit does.
Until then, the tolerances must cover R-INLA's own spread: states 4e-4,
summaries 1e-3, mlik 3e-3.

## bru_nonlinear_m3 (compat agent)

Test: `bru/test_bru.jl:377`. The hyperparameter summaries are off by 0.021
sd at 0.02.

**The same first divergence as bru_weights_marginal.** It is iteration 1,
evaluation 1, x₀, with several nodes off in their last bits. The golden's
configurations have mpred 60 and npred 28; the port has mpred 0. A differs by
3.2e-5 at the first evaluation (Gaussian data, three hyperparameters).

**R-INLA's own spread.** Its timed and deterministic runs differ by 0.019 sd
in the hyperparameter summaries, essentially the tolerance; the field
precision has mean 41 and sd 34. Their states already differ by 3.5e-4 after
iteration 1. The port is 3.1e-4 from the deterministic run's states and
0.021 sd from its summaries.

**Suggested fix.** As for bru_weights_marginal. Meanwhile, a tolerance of at
least 3e-2.

## Reproducing

```sh
test/reference/build_inla/build.sh rnmath                 # once: the official binary's Rmath
test/reference/build_inla/diagnosis/build_trace.sh         # inla-bin/Version_26.11.21-trace
export INLA_REFERENCE_SETUP=$INLA_REFERENCE_DIR/setup.R
export INLA_REFERENCE_BINARY=$INLA_REFERENCE_DIR/inla-bin/Version_26.11.21-trace/bin/inla.run
# R-INLA's trace (scripts as in test/reference/R; diagnosis/R holds the two bru models alone)
INLA_GOLDEN_DIR=<dir> INLA_DIAG_TRACE=<dir>/trace.txt \
    Rscript test/reference/R/likelihood_families_m15.R pom
INLA_GOLDEN_DIR=<dir> INLA_DIAG_TRACE=<dir>/ll-bgev.txt INLA_DIAG_LL_IDX=19 \
    Rscript test/reference/R/likelihood_families_m15.R bgev
# the port's (FIX=1 loads rarith/), and the comparison
FIX=0 julia --project=<test environment> test/reference/build_inla/diagnosis/diagnose.jl pom <dir>
python3 test/reference/build_inla/diagnosis/cmptrace.py <dir>/trace.txt <dir>/port-pom.txt
```

* **Cases.** `diagnose.jl` takes `pom`, `fgn`, `spde`,
  `bru_weights_marginal`, `bru_nonlinear_m3` and `derivatives` (bgev and
  zeroinflatedbetabinomial0, with the LL files `ll-bgev.txt` and
  `ll-zibb0.txt` in `<dir>`).
* **Goldens.** It compares with the new goldens in `INLA_NEW_GOLDENS` (the
  refresh's `$INLA_REFERENCE_DIR/build-inla/refresh/sel/new`) and with the
  committed ones.
* **Runs.** golden_inla runs R-INLA twice, so a trace holds each evaluation
  twice. Compare the first run.
