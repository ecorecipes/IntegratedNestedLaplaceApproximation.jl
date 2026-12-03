# Golden refresh, 2026-11-28

The committed goldens came from several versions of the protocol. Some were
timed runs, whose results carry R-INLA's run-to-run noise (README,
"Deterministic runs"), and `selftest` recorded an older R-INLA. All of them
were regenerated the way `R/golden_io.R` generates them now (TAUCS, one
thread, the constant clock), with the official program. The 16 goldens that
reach Rmath (NOTES.md) used R-INLA built with Rmath_jll (`rmathjl`). Every
test that uses a regenerated golden was then run against it. The changed
goldens whose tests pass are committed; those whose tests fail keep their
old version and are listed under "Failures".

## Summary

* **Before the refresh** (the 336 goldens at 5f01f4a): 190 were identical to
  their deterministic rerun and 145 changed. One, `ccd_designs`, is written
  by no script.
* **What changed.**
  * 31 changed only in `output.rerun_noise`, which is zero in a
    deterministic run.
  * `selftest` changed only in the R-INLA version it records (25.10.19 →
    26.11.21).
  * `poisson_iid_rw1` changed only by gaining `output.residuals`. The three
    scripts that read it (`lincombs`, `marginal_utilities`,
    `metis_orderings`) use its inputs, configurations and marginals, which
    are unchanged, as is `prior_pc_cor1`, which `compat_parity_priors`
    reads.
  * The other 112 changed in their results (configurations, summaries,
    marginals, θ*).
  * No golden's inputs changed.
* **Goldens added since.** Main at 590021c adds 29 goldens. The 49 goldens
  written by its four new or changed scripts (`compat_groups`,
  `compat_normal_cdf`, `compat_structured`, `compat_pit`) are all identical
  to their deterministic rerun (`pit_beta_censor` with `rmathjl`).
* **The tests against the 145 new versions** (main at 590021c, run as
  `Pkg.test` runs them, with GSL.jl and Rmath.jl loaded):
  * **exact** (every numeric check differs by 0): 4, namely
    `criteria_exponentialsurv`, `criteria_weibullsurv`, `factor_inla_stack`
    and `spde_replicate`;
  * **pass** at the current tolerances: 134, 60 of them with some exact
    checks;
  * **fail**: 7, which keep their old version (below).
* **Exact checks.** Of the 2,166 numeric checks of these goldens, 485 are now
  exact, against 304 with the old versions.
  * 15 test lines are now exact everywhere although they allow a tolerance
    ("Lines now exact"); they are candidates for tightening.
  * Five goldens lost exact checks, each now off by about one ulp:
    * `family_bell`: likelihoods/test_families_m17.jl:48, 2.3e-16;
    * `family_cennbinomial2`: frontend/test_families_m17_inla.jl:48,
      1.4e-14 in a marginal likelihood of -73.7;
    * `family_nmix`: criteria/test_criteria_mdata.jl:67, 2.4e-16;
    * `family_stochvolt`: frontend/test_families_m15_inla.jl:50–51, 5e-16;
    * `latent_group_rw2_cyclic`: latent/test_latent_m18.jl:231, 1.2e-16.
* **Committed:** the 138 changed goldens whose tests pass. The full suite
  passes with them (`Pkg.test()`, 10,766 tests).

## Failures (old version kept)

Since refreshed: `family_pom`, `family_zeroinflatedbetabinomial0` and
`family_bgev`, whose tests pass against their deterministic versions once
INLACompat computes them in R-INLA's arithmetic (failures.md); and
`bru_weights_marginal` and `bru_nonlinear_m3`, which INLACompat reproduces
bit for bit once it fits each linearisation as inlabru's stack, in R's
arithmetic (bru_stack_assessment.md).

All seven are end-to-end fits or Hessians at R-INLA's modes. No ULP-tight
test failed. Four are within 1.6 times their tolerance. The others are
`family_pom`, at up to 6.8 times, and the two Hessians, at 1.8 and 2.1
times.

* `bru_nonlinear_m3`: bru/test_bru.jl:377, 0.021 at 0.02 (bru_summary_agrees tol): `bru_summary_agrees(fit.summary_hyperpar, o.summary_hyperpar; tol = 0.02)`
* `bru_weights_marginal`: bru/test_bru.jl:337, 0.00031 at 0.0002 (≈ atol): `≈((fit.iterations.states[k])[fit.iterations.model.blocks[2]], gvec(state.field), atol = 0.0002)`
* `bru_weights_marginal`: bru/test_bru.jl:339, 0.00066 at 0.0005 (bru_summary_agrees tol): `bru_summary_agrees(fit.summary_fixed, o.summary_fixed; tol = 0.0005)`
* `bru_weights_marginal`: bru/test_bru.jl:340, 0.00062 at 0.0005 (bru_summary_agrees tol): `bru_summary_agrees(fit.summary_random["field"], o.summary_random[:field]; tol = 0.0005)`
* `bru_weights_marginal`: bru/test_bru.jl:341, 0.0021 at 0.002 (≈ atol): `≈(fit.mlik.integration, (gvec(o.mlik))[1], atol = 0.002)`
* `family_bgev`: likelihoods/test_golden_families_m15.jl:88, 0.0053 at 0.003 (<=): `worst_hessian <= m15_hessian_tolerance(name)`
* `family_pom`: frontend/test_families_m15_inla.jl:44, 0.00034 at 0.0001 (summary_agrees tol): `summary_agrees(r.summary_fixed, o.summary_fixed; tol = summary)`
* `family_pom`: frontend/test_families_m15_inla.jl:50, 0.0068 at 0.001 (summary_agrees tol): `summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = hyper)`
* `family_pom`: frontend/test_families_m15_inla.jl:51, 0.0065 at 0.001 (summary_agrees tol): `summary_agrees(r.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = hyper)`
* `family_pom`: frontend/test_families_m15_inla.jl:53, 0.00034 at 0.0001 (summary_agrees tol): `summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = summary)`
* `family_pom`: frontend/test_families_m15_inla.jl:54, 0.00034 at 0.0001 (summary_agrees tol): `summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = fitted)`
* `family_pom`: frontend/test_families_m15_inla.jl:57, 0.0024 at 0.001 (≈ atol): `≈(r.mlik.gaussian, reference[2], atol = mlik, rtol = 0)`
* `family_zeroinflatedbetabinomial0`: likelihoods/test_families_m17.jl:60, 0.0062 at 0.003 (<): `worst.hessian < m17_hessian_tolerance(name)`
* `latent_fgn`: latent/test_latent_m18.jl:273, 4.1e-06 at 4e-06 (<): `maximum(offsets) - minimum(offsets) < spread`
* `latent_fgn`: frontend/test_latent_m18_inla.jl:112, 0.0021 at 0.002 (≈ atol): `≈(r.mlik.integration, (gvec(o.mlik))[1], atol = 0.002)`
* `spde_fractional_gaussian`: frontend/test_spde_inla.jl:108, 0.00011 at 0.0001 (≈ atol): `≈(r.mlik.gaussian, (gvec(o.mlik))[2], atol = 0.0001)`

For these models the deterministic rerun is farther from the port than the
timed run that the old golden recorded. A timed run is one of R-INLA's
possible results (README, "Deterministic runs"). How far each golden moved
is in the table below. The new versions are in the refresh's scratch
directory (`$INLA_REFERENCE_DIR/build-inla/refresh/sel/new/`), and their scripts
reproduce them.

## Lines now exact

The test lines whose checks of a refreshed golden are all exact with the new
golden, though the line allows a tolerance and was not exact with the old
one:

* bru/test_bru.jl:219: 1 check, tolerance 0.003 (`bru_copy`)
* bru/test_bru.jl:220: 1 check, tolerance 0.0005 (`bru_copy`)
* criteria/test_criteria_mdata.jl:82: 2 checks, tolerance 1e-15 (`family_1poisson`, `family_1poissonS`)
* criteria/test_criteria_mdata.jl:83: 2 checks, tolerance 1e-15 (`family_1poisson`, `family_1poissonS`)
* criteria/test_criteria_mdata.jl:86: 2 checks, tolerance 1e-15 (`family_1poisson`, `family_1poissonS`)
* criteria/test_criteria_survival.jl:38: 2 checks, tolerance 1e-10 (`criteria_exponentialsurv`, `criteria_weibullsurv`)
* frontend/test_families_m15_inla.jl:118: 1 check, tolerance 0.0001 (`family_cenpoisson2`)
* frontend/test_families_mdata_inla.jl:29: 2 checks, tolerance 0.0001 (`family_0binomial`, `family_0poisson`)
* frontend/test_inla.jl:80: 2 checks, tolerance 0.0005 (`predictor_link`)
* spde/test_spde_groups.jl:50: 1 check, tolerance 0.0001 (`spde_replicate`)
* spde/test_spde_groups.jl:51: 1 check, tolerance 0.0001 (`spde_replicate`)
* spde/test_spde_groups.jl:53: 1 check, tolerance 0.0001 (`spde_replicate`)
* spde/test_spde_groups.jl:54: 1 check, tolerance 0.0001 (`spde_replicate`)
* spde/test_spde_groups.jl:58: 1 check, tolerance 0.0001 (`spde_replicate`)
* spde/test_spde_groups.jl:59: 1 check, tolerance 0.0001 (`spde_replicate`)

## How it was done

```sh
OUT=$INLA_REFERENCE_DIR/build-inla/refresh
# every script with both programs, as golden_io.R runs them
test/reference/build_inla/run_goldens.sh official $OUT/official
test/reference/build_inla/run_goldens.sh rmathjl  $OUT/rmathjl
# the committed goldens that changed (rmathjl's version where the programs differ)
python3 test/reference/build_inla/golden_refresh.py select test/reference/golden $OUT/official $OUT/rmathjl $OUT/sel
# the suite with the committed goldens, and with the changed ones in a copy of test/
julia --project=$ENV --check-bounds=yes test/reference/build_inla/probe_tests.jl $OUT/probe-old
rsync -a test $OUT/tree/ && cp $OUT/sel/new/*.json $OUT/tree/test/reference/golden/
(cd $OUT/tree && julia --project=$ENV --check-bounds=yes $PKG/test/reference/build_inla/probe_tests.jl $OUT/probe-new)
python3 test/reference/build_inla/golden_refresh.py report $OUT/sel $OUT/probe-old $OUT/probe-new $OUT/table.md
```

* **`$ENV`** is an environment with the package developed from this checkout
  and the test dependencies (`[extras]`), which is what `Pkg.test` builds.
* **`probe_tests.jl`** records each check's difference and tolerance, and
  the goldens each test set loads, numbering both in the order they happen.
* **Attribution.** A check belongs to the golden its test set (or an
  enclosing one) loaded last before it.
* **Checks** are the comparisons the harness can measure:
  * `≈`, with a relative difference when only `rtol` is given and an
    absolute one against `max(atol, rtol·scale)` otherwise;
  * `<` and `<=`, as their two sides;
  * `==`;
  * the agreement helpers `summary_agrees`, `bru_summary_agrees`, `agrees`
    and `golden_ips_agree`, as the tolerance they would have needed.

  Other tests (`all(...)`, `isfinite`, ...) pass or fail but have no size.
* **Old and new runs** are matched check by check by test set and position.

## All changed goldens

The columns:

* **rerun:** the program whose run is the new golden.
* **values changed:** how many values differ from the old version, and the
  largest relative difference (2 for a change of sign). The main fields
  follow the colon.
* **checks:** the numeric checks of the golden. "exact" counts those with
  difference 0, with the old and the new version.
* **worst check:** the check with the largest difference relative to its
  tolerance, with the new version.

| golden | rerun | values changed (max rel): where | test files | checks | exact: old → new | worst check, new golden: difference at tolerance (kind, line) | result |
|---|---|---|---|---|---|---|---|
| `bru_copy` | official | 8428 (0.0274): output.marginals_random (4300), output.configs (1525), output.summary_linear_predictor (630), … | bru/test_bru.jl | 5 | 0 → 2 | 2.9e-09 at 0.0003, bru_summary_agrees (bru/test_bru.jl:217) | passes |
| `bru_logitaverage` | official | 430 (1): output.marginals_fixed (172), output.summary_linear_predictor (97), output.summary_fitted_values (84), … | bru/test_bru.jl | 3 | 0 → 0 | 2.9e-07 at 1e-06, ≈ abs (bru/test_bru.jl:318) | passes |
| `bru_marginal` | official | 2553 (0.00327): output.marginals_random (860), output.summary_linear_predictor (427), output.configs (374), … | bru/test_bru.jl | 11 | 1 → 1 | 1.6e-05 at 0.0001, ≈ abs (bru/test_bru.jl:268) | passes |
| `bru_nonlinear` | official | 13716 (0.8): output.configs (8093), output.marginals_random (3440), output.summary_linear_predictor (574), … | bru/test_bru.jl | 16 | 3 → 3 | 1.5e-06 at 1e-05, ≈ abs (bru/test_bru.jl:97) | passes |
| `bru_nonlinear_m2` | official | 4091 (1.4): output.marginals_random (1720), output.summary_linear_predictor (574), output.summary_fitted_values (492), … | bru/test_bru.jl | 14 | 3 → 3 | 0.0011 at 0.002, bru_summary_agrees (bru/test_bru.jl:374) | passes |
| `bru_nonlinear_m3` | official | 5955 (1.2): output.marginals_random (2236), output.configs (1090), output.summary_linear_predictor (616), … | bru/test_bru.jl | 20 | 4 → 4 | 0.021 at 0.02, bru_summary_agrees (bru/test_bru.jl:377) | fails |
| `bru_replicate` | official | 6064 (0.892): output.marginals_random (3440), output.configs (849), output.summary_linear_predictor (567), … | bru/test_bru.jl | 4 | 0 → 0 | 0.00035 at 0.002, bru_summary_agrees (bru/test_bru.jl:201) | passes |
| `bru_spatial` | official | 1012 (1): output.summary_linear_predictor (350), output.summary_fitted_values (318), output.marginals_fixed (258), … | bru/test_bru.jl | 2 | 0 → 0 | 1.9e-08 at 1e-07, ≈ abs (bru/test_bru.jl:464) | passes |
| `bru_weights_marginal` | official | 1680 (0.0151): output.summary_linear_predictor (427), output.configs (370), output.summary_fitted_values (366), … | bru/test_bru.jl | 9 | 1 → 1 | 0.00031 at 0.0002, ≈ abs (bru/test_bru.jl:337) | fails |
| `criteria_exponentialsurv` | official | 1435 (2): output.configs (358), output.summary_linear_predictor (273), output.summary_fitted_values (240), … | criteria/test_criteria_survival.jl | 13 | 12 → 13 | 0 at 1e-08, agrees (criteria/test_criteria_survival.jl:32) | exact |
| `criteria_sn` | official | 11707 (2): output.configs (8982), output.marginals_random (430), output.summary_linear_predictor (420), … | criteria/test_criteria_m15.jl | 14 | 4 → 4 | 3.6e-14 at 1e-12, agrees (criteria/test_criteria_m15.jl:26) | passes |
| `criteria_weibullsurv` | official | 13169 (2): output.configs (11035), output.marginals_random (430), output.summary_linear_predictor (280), … | criteria/test_criteria_survival.jl | 13 | 12 → 13 | 0 at 1e-08, agrees (criteria/test_criteria_survival.jl:32) | exact |
| `factor_inla_stack` | official | 4 (1): output.rerun_noise (4) | frontend/test_stack.jl | 2 | 2 → 2 | 0 at 1e-14, summary_agrees (frontend/test_stack.jl:122) | exact |
| `family_0binomial` | official | 15360 (2): output.configs (11851), output.marginals_random (688), output.summary_linear_predictor (560), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 30 | 14 → 25 | 2.7e-06 at 1e-05, < (likelihoods/test_families_mdata.jl:265) | passes |
| `family_0binomialS` | official | 28684 (2): output.configs (26117), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 35 | 12 → 13 | 5.4e-16 at 1e-15, agrees (criteria/test_criteria_mdata.jl:74) | passes |
| `family_0nbinomial` | official | 13599 (2): output.configs (10812), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 28 | 12 → 14 | 7.4e-07 at 1e-05, < (likelihoods/test_families_mdata.jl:265) | passes |
| `family_0nbinomialS` | official | 13345 (2): output.configs (10549), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 28 | 14 → 14 | 2e-06 at 3e-05, < (likelihoods/test_families_mdata.jl:266) | passes |
| `family_0poisson` | official | 15376 (2): output.configs (11816), output.marginals_random (688), output.summary_linear_predictor (560), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 29 | 12 → 25 | 4.2e-06 at 3e-05, < (likelihoods/test_families_mdata.jl:266) | passes |
| `family_0poissonS` | official | 27299 (2): output.configs (24672), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 35 | 3 → 12 | 4.8e-16 at 1e-15, agrees (criteria/test_criteria_mdata.jl:67) | passes |
| `family_1poisson` | official | 29243 (2): output.configs (26710), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 29 | 2 → 24 | 5.3e-06 at 3e-05, < (likelihoods/test_families_mdata.jl:266) | passes |
| `family_1poissonS` | official | 26690 (2): output.configs (24126), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 36 | 14 → 26 | 1.2e-06 at 1e-05, < (likelihoods/test_families_mdata.jl:265) | passes |
| `family_agaussian` | official | 4805 (2): output.configs (3532), output.summary_linear_predictor (420), output.summary_fitted_values (359), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 3e-09 at 3e-08, < (likelihoods/test_families_m17.jl:48) | passes |
| `family_bell` | official | 1355 (2): output.summary_linear_predictor (408), output.summary_fitted_values (360), output.configs (333), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 1 → 0 | 6.1e-12 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_beta` | official | 13407 (2): output.configs (11637), output.marginals_random (430), output.summary_linear_predictor (280), … | frontend/test_families_inla.jl<br>frontend/test_family_parity.jl<br>likelihoods/test_golden_families.jl | 22 | 0 → 8 | 4.7e-11 at 1e-10, < (likelihoods/test_golden_families.jl:63) | passes |
| `family_betabinomialna` | official | 5189 (2): output.configs (3930), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 3.6e-07 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_bgev` | official | 16267 (2): output.configs (14645), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 0 → 0 | 0.0053 at 0.003, <= (likelihoods/test_golden_families_m15.jl:88) | fails |
| `family_binomial_logitoffset` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 0 → 0 | 3e-05 at 0.0005, <= (likelihoods/test_golden_families_m15.jl:88) | passes |
| `family_binomial_variant1` | official | 6189 (2): output.configs (4446), output.marginals_random (430), output.summary_linear_predictor (420), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 22 | 1 → 1 | 0.00067 at 0.001, ≈ abs (frontend/test_families_m17_inla.jl:47) | passes |
| `family_cbinomial` | official | 1374 (2): output.summary_linear_predictor (404), output.summary_fitted_values (360), output.configs (356), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 9 | 0 → 5 | 1.4e-07 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_cennbinomial2` | official | 4868 (2): output.configs (3612), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 20 | 1 → 0 | 0.00014 at 0.0003, summary_agrees (frontend/test_families_m17_inla.jl:44) | passes |
| `family_cenpoisson` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 16 | 10 → 10 | 1.7e-06 at 5e-05, < (likelihoods/test_golden_families_m15.jl:110) | passes |
| `family_cenpoisson2` | official | 975 (1.23): output.summary_linear_predictor (269), output.summary_fitted_values (240), output.configs (236), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 12 | 2 → 8 | 6e-09 at 3e-05, < (likelihoods/test_golden_families_m15.jl:109) | passes |
| `family_dgompertzsurv` | official | 4817 (2): output.configs (3565), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 3.2e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_dgp` | official | 5351 (2): output.configs (4089), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 7.4e-09 at 1e-08, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_exponential` | official | 958 (1.5): output.summary_linear_predictor (268), output.summary_fitted_values (240), output.configs (217), … | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 11 | 1 → 6 | 1.3e-05 at 0.0005, < (likelihoods/test_golden_families.jl:98) | passes |
| `family_exponentialsurv` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 11 | 5 → 5 | 0.00028 at 0.0005, < (likelihoods/test_golden_families.jl:98) | passes |
| `family_exponentialsurv_cure` | official | 16051 (2): output.configs (14387), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 0 → 7 | 8.2e-06 at 1e-05, < (likelihoods/test_golden_families_m15.jl:108) | passes |
| `family_exppower` | official | 14756 (2): output.configs (13144), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 4.4e-05 at 5e-05, < (likelihoods/test_families_m17.jl:74) | passes |
| `family_fl` | official | 1 (–): output.rerun_noise (1) | frontend/test_families_gaps_inla.jl<br>likelihoods/test_families_gaps.jl | 15 | 2 → 2 | 3.4e-12 at 1e-09, < (likelihoods/test_families_gaps.jl:308) | passes |
| `family_gamma` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>frontend/test_family_parity.jl<br>likelihoods/test_golden_families.jl | 20 | 7 → 7 | 2e-06 at 3e-05, < (likelihoods/test_golden_families.jl:124) | passes |
| `family_gammacount` | official | 4594 (1.93): output.configs (3334), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 1.3e-10 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_gammacountmean` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 6e-05 at 0.0001, summary_agrees (frontend/test_families_m17_inla.jl:44) | passes |
| `family_gammajw` | official | 5872 (1.19): output.configs (4142), output.marginals_random (430), output.summary_linear_predictor (420), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 14 | 0 → 0 | 3.5e-06 at 5e-05, < (likelihoods/test_families_m17.jl:74) | passes |
| `family_gammajwsurv` | official | 1380 (1.63): output.summary_linear_predictor (404), output.configs (365), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 0 → 0 | 1.5e-11 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_gammasv` | official | 4927 (1): output.configs (3671), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 6.3e-11 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_gaussianjw` | official | 7147 (1.62): output.configs (5445), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 9e-11 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_ggaussian` | official | 14483 (2): output.configs (12863), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl<br>likelihoods/test_families_mdata.jl | 14 | 0 → 0 | 1.4e-08 at 3e-08, < (likelihoods/test_families_m17.jl:48) | passes |
| `family_ggaussianS` | official | 15544 (2): output.configs (13969), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl<br>likelihoods/test_families_mdata.jl | 14 | 0 → 0 | 6.8e-05 at 0.0005, < (likelihoods/test_families_m17.jl:60) | passes |
| `family_gompertzsurv` | official | 3160 (2): output.configs (2184), output.summary_linear_predictor (280), output.summary_fitted_values (240), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 15 | 0 → 0 | 1.5e-06 at 3e-05, < (likelihoods/test_golden_families_m15.jl:109) | passes |
| `family_gp` | official | 5174 (2): output.configs (3916), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 0 → 0 | 3.2e-05 at 0.0001, summary_agrees (frontend/test_families_m15_inla.jl:53) | passes |
| `family_gpoisson` | official | 19175 (2): output.configs (17121), output.marginals_random (430), output.summary_linear_predictor (420), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 14 | 0 → 0 | 2.8e-05 at 0.0001, summary_agrees (frontend/test_families_m17_inla.jl:44) | passes |
| `family_logistic` | official | 15859 (2): output.configs (13760), output.marginals_random (430), output.summary_linear_predictor (420), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 14 | 0 → 0 | 3.3e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_loglogisticsurv` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 13 | 0 → 0 | 4.9e-07 at 3e-05, < (likelihoods/test_golden_families.jl:124) | passes |
| `family_lognormal` | official | 11327 (2): output.configs (9581), output.marginals_random (430), output.summary_linear_predictor (280), … | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 14 | 0 → 0 | 3.1e-12 at 1e-09, < (likelihoods/test_golden_families.jl:97) | passes |
| `family_logperiodogram` | official | 5656 (2): output.configs (3931), output.marginals_random (430), output.summary_linear_predictor (420), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 14 | 0 → 0 | 9.3e-05 at 0.0005, < (likelihoods/test_families_m17.jl:60) | passes |
| `family_mgamma` | official | 4963 (1.16): output.configs (3704), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 6.4e-12 at 1e-10, < (likelihoods/test_families_m17.jl:48) | passes |
| `family_mgammasurv` | official | 4945 (1.09): output.configs (3690), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 9e-07 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_nbinomial` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>frontend/test_family_parity.jl<br>likelihoods/test_golden_families.jl | 23 | 0 → 0 | 4.4e-06 at 5e-05, < (likelihoods/test_golden_families.jl:125) | passes |
| `family_nbinomial2` | official | 6221 (2): output.configs (4493), output.marginals_random (430), output.summary_linear_predictor (420), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 12 | 0 → 8 | 6.9e-08 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_nmix` | official | 22224 (2): output.configs (20127), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 31 | 4 → 3 | 0.00023 at 0.0005, < (likelihoods/test_families_mdata.jl:257) | passes |
| `family_nmixnb` | official | 10436 (2): output.configs (8155), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 31 | 3 → 3 | 16 at 44, < (criteria/test_criteria_mdata.jl:95) | passes |
| `family_npoisson` | official | 1376 (1): output.summary_linear_predictor (405), output.configs (360), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 0 → 0 | 6.1e-13 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_nzpoisson` | official | 6256 (2): output.configs (4512), output.marginals_random (430), output.summary_linear_predictor (420), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 12 | 0 → 8 | 2.1e-06 at 5e-05, < (likelihoods/test_families_m17.jl:74) | passes |
| `family_obeta` | official | 9391 (2): output.configs (7358), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 3.2e-11 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_occupancy` | official | 4 (1): output.rerun_noise (4) | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 30 | 4 → 4 | 0.00021 at 0.0005, < (likelihoods/test_families_mdata.jl:257) | passes |
| `family_occupancy_cloglog` | official | 27838 (2): output.configs (25350), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | criteria/test_criteria_mdata.jl<br>frontend/test_families_mdata_inla.jl<br>likelihoods/test_families_mdata.jl | 30 | 4 → 4 | 0.00014 at 0.0005, < (likelihoods/test_families_mdata.jl:257) | passes |
| `family_poisson_logoffset` | official | 980 (1): output.summary_linear_predictor (266), output.configs (240), output.summary_fitted_values (240), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 11 | 0 → 0 | 4.9e-12 at 1e-09, <= (likelihoods/test_golden_families_m15.jl:87) | passes |
| `family_poisson_logoffset_beta` | official | 3193 (1): output.configs (2212), output.summary_linear_predictor (280), output.summary_fitted_values (240), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 0 → 0 | 2.5e-06 at 5e-05, < (likelihoods/test_golden_families_m15.jl:110) | passes |
| `family_poisson_quantile` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 14 | 8 → 8 | 3.9e-06 at 5e-05, < (likelihoods/test_golden_families_m15.jl:110) | passes |
| `family_poisson_special1` | official | 4887 (2): output.configs (3626), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 0 → 7 | 2.9e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_pom` | official | 9009 (2): output.configs (7120), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 15 | 0 → 0 | 0.0068 at 0.001, summary_agrees (frontend/test_families_m15_inla.jl:50) | fails |
| `family_qkumar` | official | 4948 (2): output.configs (3693), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 5.9e-06 at 0.0005, < (likelihoods/test_families_m17.jl:60) | passes |
| `family_qloglogistic` | official | 4848 (2): output.configs (3596), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 6.3e-06 at 0.0005, < (likelihoods/test_families_m17.jl:60) | passes |
| `family_qloglogisticsurv` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 2.6e-05 at 0.0005, < (likelihoods/test_families_m17.jl:60) | passes |
| `family_rcpoisson` | official | 19176 (2): output.configs (17301), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl<br>likelihoods/test_families_mdata.jl | 14 | 0 → 0 | 1.8e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_simplex` | official | 4898 (1): output.configs (3642), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 1.7e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_stochvol` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 16 | 0 → 0 | 1.3e-05 at 5e-05, < (likelihoods/test_golden_families_m15.jl:110) | passes |
| `family_stochvolt` | official | 28603 (2): output.configs (19069), output.marginals_random (6880), output.summary_linear_predictor (560), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 22 | 4 → 3 | 0.0014 at 0.003, summary_agrees (frontend/test_families_m15_inla.jl:44) | passes |
| `family_t` | official | 10130 (2): output.configs (8846), output.summary_linear_predictor (280), output.summary_fitted_values (240), … | frontend/test_families_inla.jl<br>frontend/test_family_parity.jl<br>likelihoods/test_golden_families.jl | 20 | 0 → 0 | 0.00037 at 0.001, ≈ abs (frontend/test_family_parity.jl:190) | passes |
| `family_tpoisson` | official | 19236 (1.5): output.configs (17391), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl<br>likelihoods/test_families_mdata.jl | 12 | 0 → 7 | 1.1e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_tstrata` | official | 15713 (2): output.configs (13164), output.summary_linear_predictor (630), output.summary_fitted_values (540), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 0 → 0 | 6.8e-05 at 0.0001, summary_agrees (frontend/test_families_m17_inla.jl:44) | passes |
| `family_tweedie` | official | 11840 (2): output.configs (10304), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 0 → 0 | 2.1e-11 at 1e-09, <= (likelihoods/test_golden_families_m15.jl:87) | passes |
| `family_weibull` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 13 | 0 → 0 | 1.4e-06 at 3e-05, < (likelihoods/test_golden_families.jl:124) | passes |
| `family_weibull_quantile` | official | 3165 (2): output.configs (2189), output.summary_linear_predictor (280), output.summary_fitted_values (240), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 20 | 0 → 0 | 3.6e-06 at 3e-05, < (likelihoods/test_golden_families_m15.jl:109) | passes |
| `family_weibull_variant1` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 13 | 0 → 0 | 3.1e-06 at 3e-05, < (likelihoods/test_golden_families.jl:124) | passes |
| `family_weibullsurv` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>frontend/test_family_parity.jl<br>likelihoods/test_golden_families.jl | 20 | 0 → 0 | 1.4e-05 at 0.001, ≈ abs (frontend/test_family_parity.jl:191) | passes |
| `family_weibullsurv_cure` | official | 7211 (2): output.configs (5508), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 20 | 1 → 3 | 2.3e-09 at 5e-09, <= (likelihoods/test_golden_families_m15.jl:87) | passes |
| `family_xbinomial` | official | 1374 (2): output.summary_linear_predictor (403), output.configs (360), output.summary_fitted_values (360), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 9 | 1 → 5 | 2.3e-08 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_zeroinflatedbetabinomial0` | official | 18337 (2): output.configs (16452), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 0.0062 at 0.003, < (likelihoods/test_families_m17.jl:60) | fails |
| `family_zeroinflatedbetabinomial1` | official | 20861 (2): output.configs (19005), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 0.0022 at 0.003, < (likelihoods/test_families_m17.jl:60) | passes |
| `family_zeroinflatedbetabinomial2` | official | 21423 (2): output.configs (19571), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 1.3e-10 at 1e-09, < (likelihoods/test_families_m17.jl:59) | passes |
| `family_zeroinflatedbinomial0` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 13 | 7 → 7 | 5e-05 at 0.0005, < (likelihoods/test_golden_families.jl:98) | passes |
| `family_zeroinflatedbinomial1` | official | 3406 (2): output.configs (2418), output.summary_linear_predictor (280), output.summary_fitted_values (240), … | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 13 | 0 → 7 | 1.2e-06 at 5e-06, < (likelihoods/test_golden_families.jl:123) | passes |
| `family_zeroinflatedbinomial2` | official | 4924 (2): output.configs (3667), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 2 → 9 | 1.7e-06 at 3e-05, < (likelihoods/test_golden_families_m15.jl:109) | passes |
| `family_zeroinflatedcenpoisson0` | official | 5984 (1.9): output.configs (4435), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 0 → 7 | 3.4e-08 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_zeroinflatedcenpoisson1` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 7 → 7 | 3.4e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_zeroinflatednbinomial0` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 14 | 0 → 0 | 3.4e-10 at 1e-09, < (likelihoods/test_golden_families.jl:97) | passes |
| `family_zeroinflatednbinomial1` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 14 | 0 → 0 | 1.1e-06 at 5e-06, < (likelihoods/test_golden_families.jl:123) | passes |
| `family_zeroinflatednbinomial1strata2` | official | 9297 (2): output.configs (7238), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 0 → 0 | 1.8e-06 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_zeroinflatednbinomial1strata3` | official | 9317 (2): output.configs (7233), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 11 | 0 → 0 | 8.8e-07 at 3e-05, < (likelihoods/test_families_m17.jl:73) | passes |
| `family_zeroinflatedpoisson0` | official | 3238 (2): output.configs (2259), output.summary_linear_predictor (280), output.summary_fitted_values (240), … | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 13 | 0 → 7 | 8.1e-05 at 0.0005, < (likelihoods/test_golden_families.jl:98) | passes |
| `family_zeroinflatedpoisson1` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_inla.jl<br>frontend/test_family_parity.jl<br>likelihoods/test_golden_families.jl | 22 | 7 → 7 | 3.2e-07 at 5e-06, < (likelihoods/test_golden_families.jl:123) | passes |
| `family_zeroinflatedpoisson2` | official | 4 (1): output.rerun_noise (4) | frontend/test_families_m15_inla.jl<br>likelihoods/test_golden_families_m15.jl | 13 | 9 → 9 | 2.6e-07 at 5e-05, < (likelihoods/test_golden_families_m15.jl:110) | passes |
| `family_zeroninflatedbinomial3` | official | 19764 (2): output.configs (17885), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_families_m17_inla.jl<br>likelihoods/test_families_m17.jl | 13 | 0 → 0 | 0.00019 at 0.0005, < (likelihoods/test_families_m17.jl:60) | passes |
| `gaussian_regression` | official | 5 (1): output.rerun_noise (4), output.residuals (1) | criteria/test_criteria.jl<br>frontend/test_inla.jl<br>inference/test_designs.jl<br>inference/test_golden_laplace.jl<br>inference/test_inla_optimizer.jl<br>inference/test_latent_posterior.jl<br>inference/test_theta_mode.jl<br>inference/test_theta_posterior.jl<br>likelihoods/test_golden_likelihoods.jl<br>test_golden_io.jl | 54 | 24 → 25 | 5.1e-07 at 1e-06, < (likelihoods/test_golden_likelihoods.jl:90) | passes |
| `intslope` | official | 27181 (2): output.configs (19312), output.marginals_random (5504), output.summary_random (448), … | frontend/test_extended_inla.jl | 29 | 0 → 0 | 6.7e-05 at 0.0002, ≈ abs (frontend/test_extended_inla.jl:148) | passes |
| `intslope_gamma` | official | 31734 (2): output.configs (23462), output.marginals_random (5504), output.summary_random (448), … | frontend/test_extended_inla.jl | 31 | 0 → 0 | 0.00014 at 0.0002, ≈ abs (frontend/test_extended_inla.jl:148) | passes |
| `latent_ar2` | official | 24128 (0.668): output.configs (16752), output.marginals_random (5160), output.summary_linear_predictor (420), … | frontend/test_structured_inla.jl<br>inference/test_structured_posterior.jl<br>latent/test_structured_latent.jl | 12 | 0 → 0 | 0.0049 at 0.02, < (inference/test_structured_posterior.jl:45) | passes |
| `latent_besag2` | official | 20180 (1): output.configs (17358), output.marginals_random (1376), output.summary_linear_predictor (336), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 14 | 0 → 0 | 5.7e-08 at 1e-06, < (latent/test_extended_latent.jl:292) | passes |
| `latent_besag_scale_scotland` | official | 1 (8.38e-07): output.theta (1) | frontend/test_areal_inla.jl | 1 | 0 → 0 | 1.1e-16 at 2e-09, ≈ rel (frontend/test_areal_inla.jl:191) | passes |
| `latent_clinear` | official | 5213 (1): output.configs (2953), output.summary_linear_predictor (560), output.summary_fitted_values (480), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 10 | 2 → 2 | 6.9e-07 at 1e-06, < (latent/test_latent_m18.jl:273) | passes |
| `latent_copy` | official | 12479 (2): output.configs (8043), output.marginals_random (2580), output.summary_linear_predictor (315), … | frontend/test_structured_inla.jl<br>inference/test_structured_posterior.jl<br>latent/test_structured_latent.jl | 12 | 0 → 7 | 0.0052 at 0.02, < (inference/test_structured_posterior.jl:45) | passes |
| `latent_copy_sameas` | official | 28945 (0.6): output.configs (24251), output.marginals_random (3096), output.summary_linear_predictor (336), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 12 | 0 → 3 | 8.7e-08 at 1e-06, < (latent/test_extended_latent.jl:292) | passes |
| `latent_crw2` | official | 4 (1): output.rerun_noise (4) | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 0 → 0 | 3.5e-16 at 4e-15, < (latent/test_extended_latent.jl:248) | passes |
| `latent_fgn` | official | 35323 (1.2): output.configs (31449), output.summary_random (2100), output.summary_linear_predictor (420), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 10 | 0 → 0 | 0.0021 at 0.002, ≈ abs (frontend/test_latent_m18_inla.jl:112) | fails |
| `latent_fgn2` | official | 19323 (0.00929): output.configs (16702), output.summary_random (1050), output.summary_linear_predictor (350), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 10 | 0 → 0 | 3.3e-10 at 1e-09, < (latent/test_latent_m18.jl:273) | passes |
| `latent_generic3` | official | 14317 (1): output.configs (12047), output.marginals_random (1032), output.summary_linear_predictor (252), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 2 → 2 | 5.4e-06 at 0.0005, summary_agrees (frontend/test_extended_inla.jl:95) | passes |
| `latent_group_ar1` | official | 4 (1): output.rerun_noise (4) | frontend/test_structured_inla.jl<br>inference/test_structured_posterior.jl<br>latent/test_structured_latent.jl | 12 | 6 → 6 | 2e-07 at 5e-07, < (latent/test_structured_latent.jl:258) | passes |
| `latent_group_exchangeablepos` | official | 4 (1): output.rerun_noise (4) | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 2 → 2 | 2e-12 at 1e-10, < (latent/test_extended_latent.jl:292) | passes |
| `latent_group_rw1_cyclic` | official | 3248 (0.125): output.configs (1847), output.summary_linear_predictor (420), output.summary_fitted_values (360), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 10 | 2 → 2 | 1.4e-05 at 5e-05, < (latent/test_latent_m18.jl:272) | passes |
| `latent_group_rw2_cyclic` | official | 4427 (0.143): output.configs (2849), output.summary_linear_predictor (490), output.summary_fitted_values (420), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 10 | 2 → 0 | 1.9e-06 at 3e-06, < (latent/test_latent_m18.jl:273) | passes |
| `latent_iid2d` | official | 13481 (1): output.configs (8958), output.marginals_random (2580), output.summary_linear_predictor (420), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 0 → 0 | 4.8e-16 at 4e-15, < (latent/test_extended_latent.jl:248) | passes |
| `latent_iid3d` | official | 34169 (0.704): output.configs (27914), output.marginals_random (3096), output.internal_marginals_hyperpar (516), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 0 → 0 | 6.3e-08 at 2e-07, < (latent/test_extended_latent.jl:292) | passes |
| `latent_iidkd` | official | 41168 (1): output.configs (34822), output.marginals_random (3096), output.internal_marginals_hyperpar (516), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 0 → 0 | 2.5e-11 at 1e-10, < (latent/test_extended_latent.jl:292) | passes |
| `latent_logdist` | official | 4448 (1): output.configs (1943), output.summary_fitted_values (464), output.summary_linear_predictor (400), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 9 | 3 → 3 | 4.5e-07 at 1e-06, < (latent/test_latent_m18.jl:273) | passes |
| `latent_matern2d` | official | 9366 (1): output.configs (7657), output.summary_linear_predictor (336), output.summary_random (336), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 10 | 0 → 0 | 7e-16 at 4e-15, < (latent/test_latent_m18.jl:231) | passes |
| `latent_mec_default` | official | 4 (1): output.rerun_noise (4) | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 7 | 5 → 5 | 2.8e-06 at 4e-06, < (latent/test_latent_m18.jl:273) | passes |
| `latent_ou` | official | 4 (1): output.rerun_noise (4) | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 0 → 0 | 2.9e-16 at 4e-15, < (latent/test_extended_latent.jl:248) | passes |
| `latent_rw2d` | official | 4 (1): output.rerun_noise (4) | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 2 → 2 | 6.5e-06 at 0.0005, summary_agrees (frontend/test_extended_inla.jl:99) | passes |
| `latent_rw2d_cyclic` | official | 15902 (1): output.configs (12071), output.marginals_random (2580), output.summary_linear_predictor (336), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 10 | 2 → 2 | 2.4e-06 at 0.0005, summary_agrees (frontend/test_extended_inla.jl:102) | passes |
| `latent_rw2diid` | official | 4 (1): output.rerun_noise (4) | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 12 | 2 → 2 | 3.4e-05 at 0.0001, < (latent/test_extended_latent.jl:248) | passes |
| `latent_scopy` | official | 61520 (0.556): output.configs (52330), output.marginals_random (5160), output.summary_linear_predictor (840), … | frontend/test_extended_inla.jl<br>latent/test_extended_latent.jl | 14 | 0 → 0 | 1.2e-15 at 4e-15, < (latent/test_extended_latent.jl:248) | passes |
| `latent_slm` | official | 15773 (0.433): output.configs (13655), output.summary_random (462), output.summary_linear_predictor (448), … | frontend/test_latent_m18_inla.jl<br>latent/test_latent_m18.jl | 10 | 0 → 0 | 4.7e-06 at 0.002, ≈ abs (frontend/test_latent_m18_inla.jl:113) | passes |
| `latent_spacetime_typeiv` | official | 4 (1): output.rerun_noise (4) | frontend/test_areal_inla.jl | 10 | 0 → 0 | 5.5e-07 at 1e-06, < (frontend/test_areal_inla.jl:161) | passes |
| `lgcp_1d_spde` | official | 2901 (0.0064): output.configs (1091), output.summary_linear_predictor (497), output.summary_fitted_values (426), … | bru/test_lgcp.jl | 5 | 0 → 0 | 2.3e-06 at 1e-05, ≈ abs (bru/test_lgcp.jl:283) | passes |
| `multiple_likelihoods` | official | 8769 (2): output.configs (6283), output.marginals_random (516), output.summary_linear_predictor (420), … | frontend/test_families_inla.jl<br>likelihoods/test_golden_families.jl | 15 | 0 → 0 | 7.2e-06 at 5e-05, < (likelihoods/test_golden_families.jl:125) | passes |
| `poisson_iid_rw1` | official | 1 (–): output.residuals (1) | criteria/test_criteria.jl<br>frontend/test_family_parity.jl<br>frontend/test_inla.jl<br>frontend/test_marginals.jl<br>gmrf/test_golden_gmrf.jl<br>inference/test_designs.jl<br>inference/test_golden_laplace.jl<br>inference/test_inla_optimizer.jl<br>inference/test_latent_posterior.jl<br>inference/test_sampling.jl<br>inference/test_theta_mode.jl<br>inference/test_theta_posterior.jl<br>latent/test_golden_latent.jl<br>likelihoods/test_golden_likelihoods.jl | 113 | 30 → 30 | 5.4e-07 at 1e-06, < (inference/test_latent_posterior.jl:46) | passes |
| `predictor_link` | official | 9297 (0.5): output.none (9297) | frontend/test_inla.jl | 4 | 2 → 3 | 2.1e-05 at 0.0001, ≈ rel (frontend/test_inla.jl:84) | passes |
| `selftest` | official | 1 (–): reference (1) | test_golden_io.jl | 0 | 0 → 0 | – | passes |
| `spde2_matern_prec_matrix` | official | 12139 (2): output.configs (7939), output.summary_linear_predictor (1204), output.summary_fitted_values (1032), … | spde/test_spde3.jl | 7 | 1 → 1 | 0.0002 at 0.0005, summary_agrees (spde/test_spde3.jl:39) | passes |
| `spde3_gaussian` | official | 4 (1): output.rerun_noise (4) | spde/test_spde3.jl | 7 | 1 → 1 | 6.2e-05 at 0.0005, summary_agrees (spde/test_spde3.jl:38) | passes |
| `spde_degree2_gaussian` | official | 3420 (2): output.configs (1346), output.summary_linear_predictor (518), output.summary_fitted_values (444), … | spde/test_degree2.jl | 4 | 0 → 0 | 5.6e-05 at 0.0001, summary_agrees (spde/test_degree2.jl:121) | passes |
| `spde_fractional_gaussian` | official | 11785 (2): output.configs (7853), output.summary_linear_predictor (1134), output.summary_fitted_values (972), … | frontend/test_spde_inla.jl<br>spde/test_spde_models.jl | 10 | 0 → 0 | 0.00011 at 0.0001, ≈ abs (frontend/test_spde_inla.jl:108) | fails |
| `spde_replicate` | official | 18213 (2): output.configs (12649), output.summary_random (1806), output.summary_linear_predictor (1407), … | spde/test_spde_groups.jl | 6 | 0 → 6 | 0 at 0.0001, ≈ abs (spde/test_spde_groups.jl:58) | exact |
| `spde_sphere_gaussian` | official | 17286 (2): output.configs (11897), output.summary_linear_predictor (1589), output.summary_fitted_values (1362), … | spde/test_sphere.jl | 6 | 0 → 0 | 1e-15 at 1e-14, <= (spde/test_sphere.jl:104) | passes |
