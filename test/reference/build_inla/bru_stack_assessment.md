# inlabru's own representation in the port: an assessment (2026-11-28)

**Question.** Under INLACompat, could the package's inlabru fits
(`inla(effects, observations...)` and `bru()`, iterated INLA for non-linear
predictors) build inlabru's own stack for each linearisation? The INLA engine
would then solve inlabru's problem in inlabru's representation, with
inlabru's warm starts, and reach ULP against inlabru.

**Answer: yes, and the evidence is direct.** I captured every R-INLA run of
seven inlabru goldens with the trace build (inputs, controls, results and
per-evaluation traces). I then refitted each run in the package from R's
inputs.

* **The INLA runs.** Fitted in inlabru's representation, every run is bit
  for bit: first runs, warm-started runs and final runs (θ held, full
  integration). That covers every optimiser evaluation, θ*, R's `mode$x` and
  the predictor sds. The two iterated goldens that fail now,
  bru_weights_marginal and bru_nonlinear_m3, come out as their goldens bit
  for bit: every summary and both marginal likelihoods.
* **The R side.** Written in R's arithmetic, inlabru's linearisation and
  line search give R's values bit for bit at every iteration of both
  iterated goldens.
* **Additive models** need nothing else. bru_linear, bru_replicate,
  bru_two_likelihoods and bru_group are their goldens bit for bit in stack
  form, and for them the port's own linearisation already equals R's stack.
* **bru_copy** is not about the stack. The port leaves copies out of R-INLA's
  VB correction. R-INLA corrects them because of dead code in its `f()`, an
  R-INLA bug (§4). With copies corrected, bru_copy is bit for bit even in the
  current representation.

**Recommendation:** port it, in stages, behind INLACompat, where it leaves
ExactNumerics unchanged (§5, §6). Stage 1 makes the core inlabru goldens
exact, the two failing ones included. Stage 2 adds the cp/LGCP and SPDE parts
that vignettes 06, 07 and 19 need, and it carries the risks: fmesher's
projectors and integration weights, and user-written predictor functions.

| golden | model | port now (largest difference, in posterior sds) | inlabru's stack in the port | R-side arithmetic needed |
|---|---|---|---|---|
| `bru_linear` | Poisson; intercept, covariate, rw1, iid; NA responses | 2.4e-5 (latent), 5.5e-6 (θ), mlik differs | exact | none |
| `bru_replicate` | Poisson; rw1 with 2 replicates | 9.8e-5, 3.5e-4, mlik differs | exact | none |
| `bru_two_likelihoods` | Gaussian + Poisson sharing an rw1 | 1.8e-7, 5.5e-7, mlik differs | exact | none |
| `bru_group` | Gaussian; rw1 × ar1 groups | 3.8e-6, 1.3e-5, mlik differs | exact | none |
| `bru_copy` | Gaussian + Poisson, a copy with estimated β | 1.9e-9 (latent); θ and mlik exact | the same 1.9e-9 | none; VB node set (§4) |
| `bru_nonlinear_m3` | Gaussian; `Intercept + exp(beta) x + rw1 + iid`; 4 runs | fails (0.021 at 0.02) | every run exact from R's inputs | offset order (§2.3) |
| `bru_weights_marginal` | Gaussian; iid with an Exp(1) marginal, scaled; 6 runs | fails (3.1e-4 at 2e-4) | every run exact from R's inputs | §2.3–§2.7 |

"Port now" is `inla(effects, obs...; numerics = INLACompat(), cmin = 0)` as
`test/bru/test_bru.jl` fits these models, against the deterministic goldens.

## 1. inlabru's path and the port's

inlabru 2.15.0.9007 (`R/bru.inference.R`, `iinla()`) does the following for
each linearisation point u_k:

1. **Linearise** (`ibm_as_taylor.bru_obs`, the default
   `autodiff = "fullchain"`). Evaluate the predictor η̃(u_k). Its derivative
   in each component's effect is a forward difference with step 10⁻⁶,
   multiplied into the component's mapper Jacobian:
   `B = Diagonal(the_diff) %*% J_c`. The offset is then
   `η̃ − J_c %*% u_c`, subtracted one component at a time.
2. **Build the stack** (`bru_make_stack`, `inla.stack`). A holds the
   Jacobians on the effect rows, and the effects are each component's
   indices, with `.group` and `.repl` columns where present. The data hold
   the response, `BRU.offset`, E, Ntrials, weights, scale and `BRU.link`.
   Several likelihoods are joined with `compress = TRUE`. The stack goes to
   `inla()` as `control.predictor = list(A = inla.stack.A(stk))` with
   `offset = BRU.offset`. Each component is an `f()` term, linear ones as
   `f(Intercept, model = "linear")`.

   In R-INLA this is a model with `APredictor` (the mpred observations),
   `APredictor = pA · Predictor + offset`, and `Predictor` (npred rows, one
   per latent value), `Predictor = A₀ x`. In compact mode the likelihood
   sees `pAA = pA·A₀`, which is the Jacobian itself, since A₀ selects. The
   Predictor rows are output only, but the `mpred > 0` branch of R-INLA
   computes the start of the first Newton iteration differently.
3. **Run k** uses empirical Bayes and the Gaussian strategy, without VB,
   with `config = TRUE`. From k = 2 on:
   * `control.mode`: θ = the previous `mode$theta`;
     x = x_{k−2} + (x_{k−1} − x_{k−2}) s_{k−1}, with the predictor entries
     zeroed; `restart = TRUE`;
   * `use.directions` = the previous `misc$opt.directions`;
   * `optimise.strategy = "plain"`, `step.factor = 1`,
     `tolerance.step = 1e-10`, and shrinking `h` and `tolerance`.
4. **The next point.** The state is `mode$x`, R-INLA's joint mode. A line
   search (`bru_line_search`) runs on it, weighted by the APredictor sds to
   the power −2.
5. **Stop** when every |Δmode|/sd < `rel_tol` (0.1) and the line search is
   inactive. A final run then holds θ (`restart = FALSE`) and integrates
   fully.

The port (`src/bru/iinla.jl` `bru`, `src/bru/model.jl`,
`src/bru/line_search.jl`) follows the same loop. Its warm starts
(`bru_optimizer`, `bru_newton`, the x₀ formula) and its Brent minimiser
(`brent_minimize`) are already R's. The differences are below.

## 2. The differences that matter for bit parity

Each was measured from R's own inputs at R's own states (§3).

1. **Representation.** The port compiles each linearisation as
   `LatentGaussianModel(terms, fixed, lin.A, ...)` with `n_apredictor = 0`
   (`compiled_model`, `src/bru/model.jl`). R-INLA's `mpred > 0` start
   (`compute.initial.values`: `GMRFLib_dssqr` of pAA's columns, and its
   predictor products) then differs from the `mpred = 0` start the port
   takes. At evaluation 1, x₀ is off; the traces print its first four
   values and a hash of all of them:
   * bru_weights_marginal: the third value, by 3 ulps;
   * bru_linear: 3 of the four, by 1–2 ulps;
   * bru_group: the first, by 1 ulp.

   Through R-INLA's optimiser that becomes the differences in the table
   above. Changing only the scales (failures.md) does not reproduce R's x₀.
   With the stack, x₀ and every later quantity are R's.

   *Fix:* `compiled_model(bm, lin, ::INLACompat)` builds
   `A = [pA·A₀; A₀]`, where `pA·A₀ = lin.A` exactly, with offset
   `[lin.offset; 0]` and `n_apredictor = nrows`. The compat engine's
   `mpred > 0` path (`CompatPreopt`, `compat_initial_latent`) already exists:
   the R-style SPDE fits use it.
2. **The joint mode.** R's `mode$x` is the mode at the optimiser's best
   evaluation. That is R-INLA's store, from which every later evaluation
   starts, the Hessian's included. The port takes
   `configuration.laplace.mode`, from the last Laplace approximation at θ*,
   which is 2e-15 to 1.2e-14 away. `tp.latent_mode` (`ThetaPosterior`) is
   R's `mode$x` bit for bit in every run. `control_mode` already uses it.

   *Fix:* `bru` in iinla.jl uses `tp.latent_mode` for the state and the next
   x₀.
3. **The offset's order of operations.** inlabru computes
   `((η̃ − J_Intercept u) − J_beta u) − …`, in the state's component order.
   The port computes `η̃ − A u`, with A u summed over the latent blocks. That
   differs at 42 to 44 of 60 entries at m3's states 2–4, by up to 8.9e-16.
   Those offsets alone moved run 2's θ* and modes by 5e-5, and run 3's by
   2.4e-4.

   *Fix:* `linearise`, under INLACompat.
4. **The association of a transformed component's Jacobian.** The pipe
   mapper's Jacobian is `J_scale (J_marginal J_core)` (`ibm_eval2.bm_pipe`),
   then `Diagonal(∂η) J_c`, which gives `∂η·(w·der)`. The port computes
   `(∂η·der)·w`: 12 of 50 entries differ at state 1, by 1 ulp.

   *Fix:* `linearise` and `component_map` (components.jl).
5. **The marginal mapper's arithmetic.** R computes
   `qexp(pnorm(z, log.p = TRUE), log.p = TRUE)` and the derivative
   `exp(dnorm(z, log = TRUE) − dexp(v, log = TRUE))` with R's nmath and
   Apple's exp. Rmath_jll gives R 4.6.2's `pnorm` (log scale, both tails),
   `dnorm(log = TRUE)` and `qnorm` bit for bit at all 10,000 random
   arguments, and `pnorm` and `dnorm` at all 60 state values. R's `dnorm` is clang's fused
   `-(fma(0.5x, x, M_LN_SQRT_2PI) + log σ)`. The port uses Distributions:
   * its log-scale `pnorm` differs at 24 of 60 latent values;
   * its derivative differs at 17 of 60.

   The forward difference `((v + ε) − v)/ε` turns a last-bit difference in
   the effect v into about 1e-10. At states 2, 5 and 6 the port's A is off
   by up to 5.6e-10, and its offset by up to 8.5e-10. R's arithmetic (with
   items 3 and 4) reproduces R's stack at all 6 states: both Jacobian
   columns and the offsets.

   *Fix:* `marginal_transform` and `marginal_derivative`
   (`src/bru/components.jl`) under INLACompat, with Rmath's p, q and d
   functions, `libm_exp`, and the fused dnorm.
6. **Predictor expressions.** inlabru evaluates them in R: exp and log from
   Apple's libm, and `^` by `R_pow`. `R_pow` gives x² as x·x and x³ and x⁴ as
   products for |x| ≤ 11, and calls pow otherwise; this rule reproduces R
   4.6.2 at 160,000 checks. Julia rounds differently:
   * exp differs from Apple's for about 1% of arguments
     (`src/numerics/system_libm.jl`);
   * Julia's x⁴ differs from R's at 31% of arguments, and x⁻² at 50%.

   In m3, exp(β) happened to agree at every state.

   *Fix:* the formula predictors (`@inlaformula`) call `libm_exp`,
   `libm_log` and an `r_pow` under INLACompat. User closures cannot (§5,
   risks).
7. **The line search's arithmetic.** R computes:
   * the weights `sd^-2` as Apple's `pow(sd, −2)`, where `1/(sd·sd)` differs
     at 27% of arguments;
   * the norms `^0.5` as `pow(·, 0.5)` (sqrt differs at 0.1%);
   * the quartic's x⁴ by `R_pow`;
   * the linear predictor as `offset + J_c u_c`, one component at a time
     (`ibm_eval.bm_taylor`);
   * the non-linear predictor as in items 5 and 6.

   In R's arithmetic (`linesearch_r.jl`) the search gives R's next state
   bit for bit at every iteration (m3 3 of 3, bru_weights_marginal 5 of 5).
   The port's search differs at bru_weights_marginal's 5 iterations, by up to
   9.5e-15, and at m3's iteration 3.

   *Fix:* `bru_line_search` (line_search.jl) under INLACompat.
8. **The convergence check's sds.** R uses the summaries' sds and
   `internal.summary.hyperpar`'s. The port uses `conf.sd` and the θ mode's
   covariance. I did not compare these bitwise. The goldens' deviations stay
   at least 0.016 from the 0.1 threshold, so no decision depends on them
   here. In general, take R's quantities.

**Already R's:**
* the warm-start x₀ formula (0 differences against R's `control.mode$x` in
  every run of both iterated goldens);
* θ₀, `use.directions`, `h` and `tolerance` (7 digits), `step.factor`,
  `tolerance.step` and `stencil`;
* Brent's minimiser;
* R's `sum()`, which is sequential, since long double is double on arm64;
* the iteration counts.

## 3. Evidence

**Method.**
* `diagnosis/bru_stack/capture.R` runs a golden's inlabru model with the
  deterministic protocol and the trace build (`build_trace.sh`). It records
  each `inla()` call as hex floats: pA, offset, response, effects, links,
  `control.mode`, `control.inla`, `mode`, `opt.directions`, the marginal
  likelihoods, the APredictor sds and the summaries' sds. It also records
  inlabru's states, writes one trace per run, and writes the golden itself,
  which equals the committed or refreshed golden bit for bit in all seven
  cases.
* `stack_run.jl` refits run k in stack form, with R's θ₀, x₀, basis and
  controls. `stack_final.jl` does the same for the last run.
  `stack_linear.jl` covers one-run models.
* `cmptrace.py` compares the traces evaluation by evaluation.

**INLA runs in stack form, from R's inputs.** "=" means bit-identical.

| golden | run | evaluations | θ* | mode$x | APredictor sds | final summaries, mlik |
|---|---|---|---|---|---|---|
| bru_weights_marginal | 1 (first) | 39 = | = | 11 of 11 = | 50 of 50 = | |
| | 2, 5 (warm) | 17 =, 16 = | = | = | = | |
| | 6 (final) | 17 = | | | | all columns =, both = |
| bru_nonlinear_m3 | 1 | 127 = | 3 of 3 = | 28 of 28 = | 60 of 60 = | |
| | 2, 3 (warm) | 55 =, 48 = | = | = | = | |
| | 4 (final, CCD) | 41 = | | | | all columns =, both = |
| bru_linear, bru_replicate, bru_two_likelihoods, bru_group | 1 (only) | 124, 39, 99, 122 = | = | | | all columns =, both = |
| bru_copy | 1 (only) | 111 = | = | | | θ and mlik =, latent 1.9e-9 sd (§4) |

**The R-side steps in R's arithmetic, from R's inputs.**

| step | bru_weights_marginal | bru_nonlinear_m3 |
|---|---|---|
| linearisation (A and offset) at R's state k | 6 of 6 states = (`linearisation_marginal.jl`) | 4 of 4 = (`linearisation_offset.jl`) |
| line search: R's state k+1 | 5 of 5 = (`linesearch_r.jl`) | 3 of 3 = |
| warm start: R's `control.mode$x` | 5 of 5 = | 3 of 3 = |
| the port as it is | A: 12 of 550 entries off by 1 ulp at state 1, about 1e-10 later; line search: all 5 off | A =; offsets: 42–44 of 60 off at states 2–4; line search: 1 of 3 off |

The INLA runs reproduce R's from R's inputs, and R's next inputs follow from
their outputs in R's arithmetic. A port of both reproduces the whole
iteration bit for bit.

## 4. bru_copy (compat agent)

bru_copy's hyperparameters and marginal likelihoods are exact, and its latent
summaries are up to 1.9e-9 sd apart. The cause is not the stack.

* **The representation.** The port's linearisation equals R's stack (A and
  offset exactly). In stack form, R's pA gives the same 111 evaluations and
  the same latent differences as the current representation.
* **The modes.** At every one of R's 14 stored configurations, the port's
  mode equals R's `mean` (52 of 52 nodes; `copy_configs.jl`).
* **The VB correction.** The VB-corrected means (`improved_mean`) differ at
  every node by up to 1.6e-9, against a VB shift of about 0.05.

**Cause: the VB node set.** `vb_correct(t) = !(t.model isa AbstractCopy)`
(`src/latent/term.jl`, used by `vb_nodes` in `latent_posterior.jl`) leaves
the copy's 25 nodes out, "as in R-INLA". R-INLA 26.11.21 puts them in. In
`rinla/R/f.R`, `f()` has `vb.correct = TRUE` as its formal default. Its copy
branch, `## unless stated otherwise, do not vb.correct copies` /
`if (is.null(vb.correct)) vb.correct <- FALSE`, therefore never fires. The
program then reads `VB.CORRECT = -1`, which means all nodes
(`inla-parse.c`, `inla-classic.c`).

With `vb_correct` returning true for copies (in session, `copy_vbnodes.jl`),
bru_copy's fit is the golden bit for bit: every summary, every column and
both marginal likelihoods, in the current representation.

**R-INLA bug (for upstream):** the rule meant to keep copies (and scopies)
out of the VB correction is dead code, because the default is `TRUE`, not
`NULL`. Copies are corrected unless the user passes `vb.correct = FALSE`.

**Suggested fix:** under INLACompat, `vb_correct` returns true for copies
(R-INLA's actual behaviour). Whether ExactNumerics should follow is a
modelling choice for the owners.

## 5. Work, place, risks

**What to port, all under INLACompat:**

1. **The stack** (`src/bru/model.jl` `compiled_model`, `CompiledModel` with
   `n_apredictor`):
   * A₀ on inlabru's effect rows: components in order, each with its
     indices, groups and replicates as Kronecker indices, and rows merged
     across likelihoods as `compress = TRUE` merges them;
   * pA = lin.A on those columns;
   * the offset on APredictor;
   * `BRU.link` as the links of rows without data.

   R's inlabru results report APredictor and then Predictor rows in
   `summary.linear.predictor`. The port should do the same under
   INLACompat, or keep only the APredictor rows in its summaries.
2. **The state** (`src/bru/iinla.jl`): `tp.latent_mode`, and R's sds in the
   convergence track.
3. **The linearisation in R's arithmetic** (`src/bru/model.jl`
   `linearise`, `src/bru/components.jl`):
   * the offset's component order and the Jacobian's association;
   * the marginal mapper through Rmath (p, q and d functions), `libm_exp`
     and the fused dnorm;
   * `R_pow`, with `libm_exp` and `libm_log` in formula predictors (the
     function table the formula macro builds the predictor with).
4. **The line search in R's arithmetic** (`src/bru/line_search.jl`).
5. **Stage 2:**
   * the aggregation mappers (`bm_aggregate`, `bm_logsumexp`, the logit
     sums) in R's arithmetic;
   * the cp family's stack (points and integration points, E);
   * mesh projectors and integration weights bit for bit with fmesher's
     C++. `test_lgcp.jl` checks integration points exactly for some designs
     and at rtol 1e-14 for others, and the R-style SPDE fits take the
     golden's projector, so `fm_basis`'s bitwise agreement is untested.

**Estimate:**
* **Stage 1** (items 1–4): about 300–400 lines in `src/bru`, about a week
  including the goldens. It should make the following exact:
  * bru_linear, bru_replicate, bru_group and bru_two_likelihoods (item 1
    and the mode);
  * bru_copy (with §4's fix);
  * bru_nonlinear, bru_nonlinear_m2 and bru_nonlinear_m3 (and item 3's
    offset order);
  * bru_marginal and bru_weights_marginal (all of it).
* **Stage 2:** 1–2 weeks, uncertain because of fmesher.
* **Tests and vignettes:** 1–2 days.

**Tests that change** (`test/bru/test_bru.jl`, `test/bru/test_lgcp.jl`):
* The goldens' tolerances can become 0 where reached.
* Two tests assert that an additive bru fit equals the R-style `inla()` fit
  bit for bit ("Formulas and the programmatic API", and bru_replicate's
  `fit.mlik.integration == r.mlik.integration`). Under INLACompat they no
  longer would. In R, inlabru's stack fit and R-INLA's formula fit also
  differ. Compare each with its own golden instead.
* `size(fit.summary_linear_predictor, 1) == 45` changes if the Predictor rows
  are reported.
* The ExactNumerics comparisons stay as they are.

**Vignettes:**
* **19** (multi-likelihood cp with SPDE; Poisson counts with
  `response_data`) and **07** (LGCP with SPDE) need stage 2.
* **06** (distance sampling) needs stage 2 and R's arithmetic in the user's
  `hn(distance, sigma) = exp(-0.5 (distance/sigma)^2)`: Julia's exp, or a
  compat exp written into the vignette.

Their INLACompat parity tables and text change: "factorise with CHOLMOD, not
R-INLA's TAUCS" and "the optimiser's arithmetic is not yet R-INLA's" are out
of date already. Their Exact fits do not change. Their R results use the
deterministic protocol when the constant clock is built (`vignettes/common.R`).

**ExactNumerics: unaffected,** if every change dispatches on INLACompat:
`compiled_model(…, ::INLACompat)`, the INLACompat branches of `linearise`,
`component_map`, the marginal mapper and `bru_line_search`, and the mode
choice in `bru`. ExactNumerics keeps the direct representation, the
dual-number Jacobians and its own arithmetic, bit for bit.

**Risks:**

1. **No partial credit.** A single last bit anywhere sends R-INLA's
   optimiser elsewhere (§2.3: 8.9e-16 in offsets, 2.4e-4 in modes).
   Unported items leave today's tolerance-level agreement; they do not
   regress it.
2. **User closures.** Predictors written as Julia closures
   (`observation(:y, f)`) use Julia's exp, log and `^`. They reach ULP only if
   users opt into compat functions. Formula predictors can be mapped.
3. **R is part of the reference.** The reference includes:
   * `R_pow`'s special cases (they change between R versions);
   * R's nmath as compiled for macOS arm64 (clang's contraction);
   * Matrix's sparse products (`%*%` through CHOLMOD). They are fused where
     a row has several nonzeros, as mesh projectors' rows do; this is
     untested here;
   * inlabru's own code.

   Pin R 4.6.2, Matrix and inlabru 2.15.0.9007 in the golden protocol, and
   record them in the goldens. The metadata has `bru.inlabru` already.
4. **fmesher's C++** (`fm_basis` barycentric weights, `fm_int`) must be
   reproduced bit for bit for SPDE and cp components.
5. **Output shape:** the Predictor rows, under INLACompat (item 1).
6. **Breadth.** The work grows with inlabru's mapper family: aggregate,
   logsumexp, mesh, harmonics, repeat, collect, and so on. Each needs the
   same review as items 3–6 of §2.

## 6. Recommendation

Port stage 1 now (compat agent), behind INLACompat, together with §4's VB
fix (bru_copy). Order it so that each step is checked by these tools and by
the goldens:

1. The stack and `tp.latent_mode`. bru_linear, bru_replicate, bru_group and
   bru_two_likelihoods become exact, and bru_copy with §4's fix.
2. The offset order, the Jacobian association, `R_pow` and the libm
   functions in formula predictors. The linearisations become R's
   (`linearisation_offset.jl`).
3. The marginal mapper in R's arithmetic: bru_marginal and
   bru_weights_marginal's linearisations (`linearisation_marginal.jl`).
4. The line search in R's arithmetic: the iterated goldens become exact end
   to end, bru_weights_marginal and bru_nonlinear_m3 included.

Take stage 2 when the SPDE and LGCP vignettes need ULP. Check `fm_basis` and
the integration weights against fmesher bit for bit first; that is a cheap
test, and it decides the estimate.

**Status: stage 1 is in the package.** The work is in src/bru/r_arithmetic.jl
and in the INLACompat methods of `compiled_model`, `linearise` and
`bru_line_search`, plus the iteration's joint mode and sds. test/bru/test_bru.jl
checks its goldens bit for bit: bru_linear, bru_replicate, bru_group,
bru_two_likelihoods, bru_nonlinear, bru_nonlinear_m2, bru_nonlinear_m3,
bru_marginal, bru_weights_marginal and bru_spatial. bru_copy is the exception
and waits for §4's VB fix. Stage 2 (bru_stack_stage2.md) adds the LGCP and
aggregation goldens and vignettes 06, 07 and 19, bit for bit.

## Reproducing

```sh
# once: the trace build (diagnosis/build_trace.sh); the constant clock
# (test/reference/deterministic/libfakeclock.dylib) must be present in the
# checkout used, or the R runs are timed, not deterministic
export INLA_REFERENCE_SETUP=$INLA_REFERENCE_DIR/setup.R
export INLA_REFERENCE_BINARY=$INLA_REFERENCE_DIR/inla-bin/Version_26.11.21-trace/bin/inla.run
D=test/reference/build_inla/diagnosis/bru_stack
# R: every inla() call of one golden's model (diagnosis/R/<case>.R)
INLA_GOLDEN_DIR=<dir> BRU_CASE=bru_nonlinear_m3 BRU_CAPTURE_DIR=<dir> Rscript $D/capture.R
# the port, in stack form, from R's inputs (julia --project=<test environment>)
julia $D/stack_run.jl bru_nonlinear_m3 <dir> 2        # run 2; then cmptrace.py <dir>/trace-2.txt <dir>/port-2-r.txt
julia $D/stack_final.jl bru_nonlinear_m3 <dir>        # the last run, against the golden
julia $D/stack_linear.jl bru_linear <dir>             # one-run models: the port now, and in stack form
julia $D/linesearch_r.jl bru_weights_marginal <dir>   # the line search, R's arithmetic and the port's
julia $D/linearisation_marginal.jl <dir>              # bru_weights_marginal's stack in R's arithmetic
julia $D/linearisation_offset.jl <dir>                # bru_nonlinear_m3's offsets
julia $D/copy_vbnodes.jl                              # bru_copy with copies VB-corrected
# R's own arithmetic: marginal_r.R/marginal_cmp.jl, rmath_r.R/rmath_cmp.jl, pow_r.R/pow_cmp.jl
```

`diagnosis/R/` holds the single-model extracts: bru_weights_marginal,
bru_nonlinear_m3, bru_copy, bru_linear, bru_replicate, bru_two_likelihoods
and bru_group. Each reproduces its golden bit for bit.
