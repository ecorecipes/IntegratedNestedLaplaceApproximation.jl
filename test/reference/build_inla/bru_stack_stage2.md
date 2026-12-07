# inlabru's own representation in the port, stage 2: LGCPs, aggregations, vignettes (2026-11-29)

> Historical: the vignettes named here were replaced in the tutorial suite (06 by 67, 07 by 64, 19 by 66 and 68); the paths and line numbers are as they were then.

Stage 1 (bru_stack_assessment.md, §6) fitted the core inlabru goldens as
inlabru's stack, in R's arithmetic, bit for bit. Stage 2 extends that to the
rest of inlabru under INLACompat:

* Poisson processes (`:cp`), compressed ones included;
* the aggregations;
* the fmesher inputs, namely projectors and integration weights;
* vignettes 06, 07 and 19.

ExactNumerics is unchanged: a before/after snapshot of 49 fits is identical
in all 1,788,561 values. The snapshot covers the bru and LGCP goldens, the
tests' linearisations, an R-style fit's predictions, and the Exact fits and
predictions of vignettes 06, 07 and 19.

## Result

Every golden in the table below is inlabru's bit for bit: every recorded
column of the summaries (the linear predictor's APredictor and Predictor
rows and the fitted values included), both marginal likelihoods, and every
linearisation state. test/bru/test_bru.jl and test_lgcp.jl check them that
way.

| golden | model | before (largest difference, posterior sds) | now |
|---|---|---|---|
| `lgcp_1d` | 1-D LGCP, log-linear | 8.8e-9 | exact |
| `lgcp_1d_compressed` (both) | compressed (`bru_compress_cp`), unweighted and weighted | 9.5e-8; 1 run against inlabru's 3 | exact, 3 runs |
| `lgcp_1d_spde` | 1-D LGCP, pcmatern field | 7e-6 (mlik); field IDs | exact |
| `lgcp_2d` | 2-D LGCP, pcmatern field, polygon sampler | 1.9e-5 (mlik); field IDs | exact |
| `lgcp_distance` | distance sampling, non-linear (6 runs) | 8e-9 | exact |
| `lgcp_multi` | space × time, multi-domain samplers | 4.6e-9 | exact |
| `bru_aggregate` | Gaussian block averages | 4.1e-8 | exact |
| `bru_logsumexp` | Poisson block log-sum-exp (4 runs) | 2.6e-6 | exact |
| `bru_logitaverage` | binomial, logit of block averages (5 runs) | 1.1e-6 | exact |
| `bru_logitsum_log` | Poisson, log of block sums of probabilities (9 runs) | 1.1e-6 | exact |
| `bru_logitsum_identity` | Gaussian, block sums of probabilities (4 runs) | 1.8e-5 | exact |

The stage-1 goldens stay exact. They are bru_linear, bru_replicate,
bru_group, bru_two_likelihoods, bru_nonlinear, bru_nonlinear_m2,
bru_nonlinear_m3, bru_marginal, bru_weights_marginal and bru_spatial.
On this branch bru_copy remains at 2.95e-9 sd, the VB node set
(assessment, §4). With main's compat merge (cd99fe3), whose VB correction
includes copies as R-INLA's does, it is exact too. The merged tree passes
test_bru.jl and test_lgcp.jl, and its vignette fits are exact.

The vignettes were compared with their R companions' `R/results.json`. Each
row is the largest difference over the vignette's `parity` table, in
posterior sds for the summaries and absolute for the log marginal
likelihood.

| vignette fit | stage 1 | now |
|---|---|---|
| 06, distance sampling (4 runs) | 2.4e-5 fixed, 8.6e-5 θ, 7.8e-6 mlik | exact, with the two code changes below |
| 07, whole survey area | 8.5e-6 fixed, 1.9e-5 θ | exact |
| 07, plots | 3.2e-4 fixed, 3.3e-4 field | exact |
| 19, two point patterns (4 runs) | 1.3e-3 fixed, 9.4e-3 θ | exact |
| 19, space × group (4 runs) | 6.0e-4 fixed, 1.4e-2 θ | exact |
| 19, plot counts, log-sum-exp (6 runs) | 6.4e-6 fixed, 8.7e-6 θ | exact |

## First divergences and fixes

All the fixes live in src/bru/ and dispatch on INLACompat. Each was found by
capturing the R side's `inla()` calls with the trace build and comparing
them with the port's, as follows:

* **The stacks:** stage2/stack_compare.jl compares them at R's own states.
  The inputs to each call are the stack (pA, offset, response, E, links),
  the controls, the states and the SPDE matrices, captured by
  stage2/capture2.R.
* **The runs:** stage2/trace_case.jl writes the port's trace of each run,
  for cmptrace.py.

The fixes, in the order they were found:

1. **xpoisson in R-INLA's arithmetic** (now in src/likelihoods/xpoisson.jl; first written as src/bru/compat_xpoisson.jl). R-INLA
   evaluates `xpoisson` with its Poisson log-likelihood
   (`loglikelihood_poisson`). The port's XPoisson had no INLACompat method,
   so Julia's `exp`, `log` and `logfactorial` were used, and the
   pseudo-observations of R-INLA's initial values differed in the 12th
   digit. With the method, `lgcp_1d` and `lgcp_multi` are exact.
   - **Note for the family agent:** the method lives in a new file under
     src/bru/, but it is a likelihood method. Move it next to
     src/likelihoods/xpoisson.jl if you prefer, together with
     `loglik(::Likelihood{XPoissonFamily, LogLink}, ..., ::INLACompat)`.
2. **SPDE fields' IDs** (`rinla_term_ids`, src/bru/model.jl). R-INLA reports
   an SPDE model's IDs as 0, …, n - 1, as the formula path does (`node_ids`).
   The bru path reported its mapper's values, 1, …, n. This change applies
   under INLACompat only. With it, `lgcp_1d_spde` and `lgcp_2d` are exact.
3. **No warm start without hyperparameters** (`bru_newton_start`,
   src/bru/iinla.jl). See the R-INLA bug below. With this fix
   `lgcp_distance` is exact.
4. **Aggregations as inlabru 2.15 computes them** (src/bru/r_aggregation.jl;
   `linearise`, `evaluate_predictor`).
   - **The chain rule.** inlabru's default is `bru_method$agg = "fullchain"`:
     the aggregation is a mapper chained after the row-wise predictor. Its
     Jacobian is `J_agg %*% (Diagonal(∂η) J)`, not differences through the
     whole aggregated predictor. That older method was "pandemic", the
     default before 2.14.1.9008, and the port had followed it under
     INLACompat.
   - **fmesher's block functions in R's arithmetic.** These are
     `fm_block_eval`, `fm_block_weights`, `fm_block_log_weights`,
     `fm_block_log_shift` and `fm_block_logsumexp_eval`, and the
     `ibm_jacobian` of `bm_aggregate`, `bm_logsumexp`, `bm_logitaverage` and
     `bm_logitsum`.
   - **The arithmetic underneath.** Block sums are accumulated in row order:
     R's `sum` is sequential on arm64, and `sparseMatrix` sums its
     duplicates left to right. `exp` and `log` come from the C library, and
     `plogis(·, log.p = TRUE)` from Rmath. Rmath_jll's plogis is R 4.6.2's
     on 27,331 points; it is added to INLARmathExt.
   - **R's sparse product.** Matrix's product of two sparse matrices
     (CHOLMOD's `ssmult`) accumulates with fused multiply-adds, in row order
     of the right factor's column. SparseArrays rounds each term instead, so
     the port uses `r_spmatmul`.
   - **Weights as given.** `Aggregation` now keeps them (`raw_weights`) for
     the log-rescaled types.

   With these, all five aggregation goldens are exact.
5. **The compressed Poisson process.** inlabru's compressed predictor is not
   row-wise. It is the block averages of `η w` over the points, then the
   integration points. So inlabru differentiates it by latent value: the
   effect is moved by `A[, k] · 1e-6` (`ibm_jacobian_bm_expr_var`), and it
   iterates (three runs).
   - Under INLACompat, `compat_latent_jacobian` does the same, and
     `is_linear(model, ::INLACompat)` iterates. `Aggregation.cp_points`
     marks the compressed process.
   - ExactNumerics still fits it in one run. The INLACompat per-latent
     Jacobian of other non-row-wise predictors is now inlabru's too.
6. **The order of inlabru's state** (`Linearisation.order`,
   `joint_mode_order`, `bru_state_order`; `scaled` from the line search).
   - **Where the order matters.** inlabru subtracts `J_c u_c` from the
     offset, adds the terms of the linearised predictor, and lays out the
     stack's Predictor rows all in the order of its state list.
   - **How the order changes.** The initial state is in the model's order.
     A state from an INLA run follows `extract_property(result,
     "joint_mode")`: R-INLA's fixed effects, then its random effects. The
     line search's `scale_state` keeps the previous state's order.
   - **Where it shows.** Vignette 19's components are Common, Difference,
     Intercept, so from the second run on its offsets were summed in
     another order. Its fits were 1e-3 to 1e-2 sd apart until this fix.

Inputs. The vignettes also needed the same input bits. fmesher's projectors
and integration points were already bitwise for every golden and vignette
here. The one exception was vignette 06's distance mesh: its Julia code
writes `IntervalMesh((0:29) .* 8 ./ 29)`. Julia's range arithmetic
(StepRangeLen, TwicePrecision) differs from R's element-by-element
`(0:29) * 8 / 29` in three of the thirty knots, and so in 12 of the 59
weights of the distance integration. No change to src/spde/ or the fmesher
code was needed.

User functions. In vignette 06, the predictor `log(hn(distance, sigma))`
calls a Julia function, whose `exp` differs from Apple's for about 1% of
arguments. With the knots fixed but a plain `hn`, the fit is 3.7e-4 sd from
inlabru's.

The macro `IntegratedNestedLaplaceApproximation.@inlafunction`
(src/frontend/expressions.jl) defines a function whose `exp`, `log`, …, `^`
are the calling predictor's. It is a parity tool, so it is not exported;
the numerics guide documents it under "R's arithmetic in inlabru
predictors". During an INLACompat bru fit the functions are R's:
`call_predictor` sets a ScopedValue, `PREDICTOR_OPS`, scoped to the task,
so concurrent fits are safe. Otherwise they are Julia's, including when the
function is called directly or in `predict`. With
`IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)`,
vignette 06 is exact.

## An R-INLA bug (for upstream)

**`control.mode$x` is ignored for a model without hyperparameters, and then
no initial values are computed either.**
- inla-parse.c sets `mb->mode_use_mode = (mb->ntheta_file > 0)`. The mode
  file's `x` is copied into the start of the Newton iterations only if
  `mb->mode_use_mode && mb->x_file`. The initial values are computed only if
  `!mb->x_file && mb->compute_initial_values`.
- So with `x` given and no θ, as in inlabru's runs k ≥ 2 of a model with
  fixed effects only, R-INLA starts from x = 0. It uses neither the given
  `x` nor its own initial values.
- inlabru's warm start is therefore lost for such models: lgcp_distance,
  bru_logsumexp, bru_logitaverage and bru_logitsum_log.
- The fits converge to the same modes, so only the rounding is affected. The
  port reproduces the behaviour under INLACompat.

## For the vignette agent

Code changes needed in the Julia vignettes for bit-for-bit parity. No
change is needed in the R companions or `results.json`.

* `06_distance_sampling.qmd`, line 47: write
  `IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)`
  (not exported; or `using IntegratedNestedLaplaceApproximation: @inlafunction`).
  The prediction `predict(fit, distance, @inlaformula(~ hn(distance, sigma)))`
  is unchanged, and computes in Julia's arithmetic.
* `06_distance_sampling.qmd`, line 50: write
  `:distance => IntervalMesh(collect(0:29) .* 8 ./ 29)`, which gives R's knots.

Prose about inlabru parity that needs refreshing (the line numbers are those
of the .qmd files at main 2886b02). Under INLACompat every fit below now
equals inlabru's bit for bit, and takes inlabru's number of INLA runs.

* **06_distance_sampling.qmd, lines 91–101:** "the results agree with
  inlabru's to 1e-4 posterior standard deviations or better and the log
  marginal likelihoods to 7e-6. What remains comes from the last bits of the
  arithmetic (the fits factorise with CHOLMOD, not R-INLA's TAUCS, and the
  optimiser's arithmetic is not yet R-INLA's), which R-INLA's finite
  differences and optimiser amplify." The ExactNumerics part of that
  paragraph is unaffected. The paragraph could also mention
  `IntegratedNestedLaplaceApproximation.@inlafunction` and the knots.
* **07_lgcp.qmd, lines 97–106:** "agree with inlabru's to 5e-6 posterior
  standard deviations or better over the whole survey area, and to 6e-4 for
  the plots; the log marginal likelihoods agree to 4e-4. What remains comes
  from the last bits of the arithmetic (... CHOLMOD ... TAUCS ...)". Lines
  122–126 still hold: INLACompat stops at R-INLA's local mode, now exactly.
* **19_inlabru_multilikelihood.qmd, lines 103–113 (joint model):**
  - "Under `INLACompat` the fit takes three INLA runs, one fewer than
    inlabru ... the port's first run stops elsewhere (its optimiser's
    arithmetic is not yet R-INLA's) ... The fits agree to 8e-4 sd ...
    2.5e-2 sd ... 4e-2 sd ... 7e-3 ... the final θ-modes differ by up to
    8e-3".
  - It now takes four runs, as inlabru does, and is exact.
  - The ExactNumerics sentences (lines 116–121) and the remark on inlabru's
    own two fits (lines 114–115) are unaffected.
* **19_inlabru_multilikelihood.qmd, lines 182–191 (space × group):**
  - "Under `INLACompat` the fit takes three INLA runs, against inlabru's
    four ... The port's first run stops on the other side of the mode
    (-1.779) ... so three runs do ... The summaries agree to 1.3e-3 sd ...
    1.8e-2 sd ... 2.7e-2 sd, about twice inlabru's own differences".
  - It now takes four runs, and is exact.
* **19_inlabru_multilikelihood.qmd, lines 238–241 (plot counts):** "Under
  `INLACompat` the summaries agree with inlabru's to 2e-5 sd for the
  intercept and the field and 4e-5 sd for the hyperparameters, and the
  marginal likelihoods to 4e-6." It is now exact.
* **vignettes/README.md, "How the results are compared":** "what remains is
  rounding: R-INLA's arithmetic differs from ours in the last bits (the fits
  use CHOLMOD rather than R-INLA's TAUCS, and the optimiser's arithmetic is
  still being ported)". This is general, not only about inlabru, and is
  outdated for the inlabru vignettes.
* **The theta-mode tables of vignette 19** (`theta_modes`) will show
  identical INLACompat and inlabru modes.

stage2/vignette_parity.jl runs the three vignettes' INLACompat fits written
this way. Its every difference is 0.

## Reproducing

```sh
# the R side of each golden script or vignette fit: every inla() call
# (trace build, constant clock; run from a checkout with libfakeclock.dylib)
export INLA_REFERENCE_SETUP=$INLA_REFERENCE_DIR/setup.R
export INLA_REFERENCE_BINARY=$INLA_REFERENCE_DIR/inla-bin/Version_26.11.21-trace/bin/inla.run
D=test/reference/build_inla/diagnosis/bru_stack/stage2
BRU_SCRIPT=test/reference/R/lgcp.R BRU_CAPTURE_DIR=<dir> INLA_GOLDEN_DIR=<dir> Rscript $D/capture2.R
BRU_SCRIPT=$D/vignettes/v19.R BRU_CAPTURE_DIR=<dir> INLA_GOLDEN_DIR=<dir> Rscript $D/capture2.R
# the port's stack at R's states, call by call (julia --project=<test environment>)
julia $D/stack_compare.jl . <dir>/capture.json lgcp_2d 3
CASES_FILE=vig_cases.jl julia $D/stack_compare.jl . <dir>/capture.json v19_joint 1   # with CSV
# the port's trace of each run, against <dir>/trace-<k>.txt with ../cmptrace.py
julia $D/trace_case.jl . lgcp_distance <out prefix>
# the vignettes (an environment with the package and CSV)
julia $D/vignette_parity.jl <out.txt> .
```
