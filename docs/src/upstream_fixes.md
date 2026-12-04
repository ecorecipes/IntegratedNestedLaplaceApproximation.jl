```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Upstream bugs and fixes

The package fixes the bugs it finds in R-INLA, fmesher and inlabru, under
both numerics, and `INLACompat` follows the upstream programs with those
fixes (see "Upstream bugs" in [Design notes](@ref)). Each fix is a branch of
a public fork, `fix/NNN-description`, and the code and tests cite a bug by
its number and branch, for example R-INLA's
`fix/095-inla-cpo-compact-mode`. The forks' `fixes` branches combine the
fixes (fmesher's `reference` all of them but 006 and 016, which change the
geometric predicates), and the test suite's goldens come from those builds
(`test/reference/README.md`).

## R-INLA

Fixes of [hrue/r-inla](https://github.com/hrue/r-inla), on the fork [ecorecipes/r-inla](https://github.com/ecorecipes/r-inla).

| Bug | What | Fix |
|:--|:--|:--|
| 001 | dgp pmf uses F(y) − F(y − 1.01) | fixed upstream in [`26d7269aa`](https://github.com/hrue/r-inla/commit/26d7269aa) |
| 002 | gaussianjw misses the Jacobian log(ν/V) | [`fix/002-gaussianjw-missing-jacobian`](https://github.com/ecorecipes/r-inla/tree/fix/002-gaussianjw-missing-jacobian) |
| 003 | tweedie series drops its largest terms for small y | [`fix/003-tweedie-series-drops-largest-terms`](https://github.com/ecorecipes/r-inla/tree/fix/003-tweedie-series-drops-largest-terms) |
| 004 | iidgamma constant has the wrong sign | removed upstream in [`26d7269aa`](https://github.com/hrue/r-inla/commit/26d7269aa) |
| 005 | type-2 zero-inflated binomials ignore the link (and lp.scale) | [`fix/005-zero-inflated-type2-ignores-link`](https://github.com/ecorecipes/r-inla/tree/fix/005-zero-inflated-type2-ignores-link) |
| 006 | zeroninflatedbinomial2 not normalised | [`fix/006-zeroninflatedbinomial2-not-normalised`](https://github.com/ecorecipes/r-inla/tree/fix/006-zeroninflatedbinomial2-not-normalised) |
| 007 | loggammafrailty ignores the offset | removed upstream in [`26d7269aa`](https://github.com/hrue/r-inla/commit/26d7269aa) |
| 008 | fl: c8 term is +Inf at η = 0 (also stalls the initial values at η = 0) | [`fix/008-fl-log-term-infinite-at-zero`](https://github.com/ecorecipes/r-inla/tree/fix/008-fl-log-term-infinite-at-zero) |
| 009 | fl: rows with NA dropped (docs: NA → 0) | [`fix/009-fl-na-rows-dropped`](https://github.com/ecorecipes/r-inla/tree/fix/009-fl-na-rows-dropped) |
| 010 | censored counts: 1 − CDF or a difference of CDFs underflows, observation contributes 0 (cenpoisson, cenpoisson2, cennbinomial2, zeroinflatedcenpoisson0/1) | [`fix/010-censored-tail-cancellation`](https://github.com/ecorecipes/r-inla/tree/fix/010-censored-tail-cancellation) |
| 011 | PIT of nzpoisson/1poisson/1poissonS | [`fix/011-pit-zero-truncated-poisson`](https://github.com/ecorecipes/r-inla/tree/fix/011-pit-zero-truncated-poisson) |
| 012 | PIT of gammacount(mean) is P(Y > y) | fixed upstream in [`ab169fa02`](https://github.com/hrue/r-inla/commit/ab169fa02) |
| 013 | PIT of binomial variant 1 | [`fix/013-pit-binomial-variant1`](https://github.com/ecorecipes/r-inla/tree/fix/013-pit-binomial-variant1) |
| 014 | PIT of agaussian scaled by mτ | [`fix/014-pit-agaussian-scaling`](https://github.com/ecorecipes/r-inla/tree/fix/014-pit-agaussian-scaling) |
| 015 | PIT of cennbinomial2 ignores censoring | [`fix/015-pit-cennbinomial2-censoring`](https://github.com/ecorecipes/r-inla/tree/fix/015-pit-cennbinomial2-censoring) |
| 016 | PIT of gammasv: rate passed as scale | fixed upstream in [`ab169fa02`](https://github.com/hrue/r-inla/commit/ab169fa02) |
| 017 | PIT of egp is 0 beyond the support | [`fix/017-pit-egp-nan-beyond-support`](https://github.com/ecorecipes/r-inla/tree/fix/017-pit-egp-nan-beyond-support) |
| 018 | control.mix PIT averages log-likelihoods (PIT 0) | [`fix/018-control-mix-cdf`](https://github.com/ecorecipes/r-inla/tree/fix/018-control-mix-cdf) |
| 019 | PIT 0 instead of NA without a CDF | [`fix/019-pit-zero-without-cdf`](https://github.com/ecorecipes/r-inla/tree/fix/019-pit-zero-without-cdf) |
| 020 | control.mix gaussian + default integrator segfaults | [`fix/020-control-mix-gaussian-default-segfault`](https://github.com/ecorecipes/r-inla/tree/fix/020-control-mix-gaussian-default-segfault) |
| 021 | binomial + quantile/pquantile link segfaults | fixed upstream in [`e893c645b`](https://github.com/hrue/r-inla/commit/e893c645b) |
| 022 | powerlogit with fixed/removed intercept segfaults | [`fix/022-powerlogit-fixed-intercept-segfault`](https://github.com/ecorecipes/r-inla/tree/fix/022-powerlogit-fixed-intercept-segfault) |
| 023 | 8 listed quantile-link pairs abort | [`fix/023-listed-quantile-links-abort`](https://github.com/ecorecipes/r-inla/tree/fix/023-listed-quantile-links-abort) |
| 024 | TAUCS ordering with global nodes not a permutation | [`fix/024-taucs-global-node-ordering`](https://github.com/ecorecipes/r-inla/tree/fix/024-taucs-global-node-ordering) |
| 025 | fgn/fgn2 order 3 with constr fail | [`fix/025-fgn-order3-constr`](https://github.com/ecorecipes/r-inla/tree/fix/025-fgn-order3-constr) |
| 026 | inla.mode = "twostage" aborts | [`fix/026-twostage-mode-accepted`](https://github.com/ecorecipes/r-inla/tree/fix/026-twostage-mode-accepted) |
| 027 | logflat/logiflat return exp(±θ) | fixed upstream in [`ed0b0187f`](https://github.com/hrue/r-inla/commit/ed0b0187f) |
| 028 | pc.cor0 missing ½ (C and docs) | [`fix/028-pc-cor0-missing-half`](https://github.com/ecorecipes/r-inla/tree/fix/028-pc-cor0-missing-half) |
| 029 | pc.alphaw adds λ instead of log λ | [`fix/029-pc-alphaw-lambda-not-log-lambda`](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda) |
| 030 | pc.dof KLD table too small for ν < 5 | [`fix/030-pc-dof-table-too-small`](https://github.com/ecorecipes/r-inla/tree/fix/030-pc-dof-table-too-small) |
| 031 | pc-t.R series truncated to 4 terms | [`fix/031-pc-dof-r-series-truncated`](https://github.com/ecorecipes/r-inla/tree/fix/031-pc-dof-r-series-truncated) |
| 032 | exchangeablepos default prior centred at ρ = ½ | [`fix/032-exchangeablepos-pc-cor0-scale`](https://github.com/ecorecipes/r-inla/tree/fix/032-exchangeablepos-pc-cor0-scale) |
| 033 | `priorfunc_gamma` at x = 0 returns a density | [`fix/033-gamma-prior-at-zero`](https://github.com/ecorecipes/r-inla/tree/fix/033-gamma-prior-at-zero) |
| 034 | dmatern overwrites the extra() accumulator | fixed upstream in [`21441214d`](https://github.com/hrue/r-inla/commit/21441214d) |
| 035 | bym, generic2: half the Gaussian constant | [`fix/035-bym-generic2-normalising-constant`](https://github.com/ecorecipes/r-inla/tree/fix/035-bym-generic2-normalising-constant) |
| 036 | bym2, rw2diid: constant misses (n − r) dimensions; rw2diid's rank deficiency 1 for 3 shifts a grouped rw2diid's group parameter | [`fix/036-bym2-rw2diid-normalising-constant`](https://github.com/ecorecipes/r-inla/tree/fix/036-bym2-rw2diid-normalising-constant) |
| 037 | scopy: copy-noise constant missing | [`fix/037-scopy-missing-normalising-constant`](https://github.com/ecorecipes/r-inla/tree/fix/037-scopy-missing-normalising-constant) |
| 038 | iid2d–iid5d/iidkd constr: rank deficiency per component | [`fix/038-iidkd-constr-rank-deficiency`](https://github.com/ecorecipes/r-inla/tree/fix/038-iidkd-constr-rank-deficiency) |
| 039 | group rank deficiency fixed at 1/2 (cyclic rw2, besag components) | [`fix/039-group-rank-deficiency`](https://github.com/ecorecipes/r-inla/tree/fix/039-group-rank-deficiency) |
| 040 | ar(p) with group: total rank deficiency per group | [`fix/040-ar-group-constant`](https://github.com/ecorecipes/r-inla/tree/fix/040-ar-group-constant) |
| 041 | explicit int.strategy = "ccd" unscaled and unweighted | [`fix/041-explicit-ccd-design-unscaled`](https://github.com/ecorecipes/r-inla/tree/fix/041-explicit-ccd-design-unscaled) |
| 042 | hyperparameter marginals depend on dic/po | [`fix/042-hyperpar-marginals-depend-on-dic`](https://github.com/ecorecipes/r-inla/tree/fix/042-hyperpar-marginals-depend-on-dic) |
| 043 | `log.posterior.mode` not at `mode$theta` | [`fix/043-stale-log-posterior-mode`](https://github.com/ecorecipes/r-inla/tree/fix/043-stale-log-posterior-mode) |
| 044 | integration mlik: dz scaling, max not added back | [`fix/044-integration-mlik-normalisation`](https://github.com/ecorecipes/r-inla/tree/fix/044-integration-mlik-normalisation) |
| 045 | `ensure_spd_core` overwrites `tol` | [`fix/045-ensure-spd-tol-overwritten`](https://github.com/ecorecipes/r-inla/tree/fix/045-ensure-spd-tol-overwritten) |
| 046 | indefinite Hessian: eigen scales/vectors mismatched | [`fix/046-indefinite-hessian-eigen-mismatch`](https://github.com/ecorecipes/r-inla/tree/fix/046-indefinite-hessian-eigen-mismatch) |
| 047 | GCPO groups built at the last Hessian point | [`fix/047-gcpo-groups-wrong-point`](https://github.com/ecorecipes/r-inla/tree/fix/047-gcpo-groups-wrong-point) |
| 048 | saturated log-likelihood search returns last iterate | [`fix/048-saturated-loglik-search`](https://github.com/ecorecipes/r-inla/tree/fix/048-saturated-loglik-search) |
| 049 | decreasing links: fitted quantiles reversed | [`fix/049-decreasing-link-quantiles`](https://github.com/ecorecipes/r-inla/tree/fix/049-decreasing-link-quantiles) |
| 050 | powerlogit not standardised (variance 3.1 at β = 10) | [`fix/050-powerlogit-not-standardised`](https://github.com/ecorecipes/r-inla/tree/fix/050-powerlogit-not-standardised) |
| 051 | fast log Φ at exactly x = 7 | [`fix/051-logcdf-normal-fast-at-7`](https://github.com/ecorecipes/r-inla/tree/fix/051-logcdf-normal-fast-at-7) |
| 052 | `combine_x` skewness sign of mean³ | [`fix/052-density-skewness-sign`](https://github.com/ecorecipes/r-inla/tree/fix/052-density-skewness-sign) |
| 053 | VB variance: last step stored twice; a failed correction still stored (stored Q indefinite, `inla.posterior.sample()` aborts) | [`fix/053-vb-variance-q-qinv-inconsistent`](https://github.com/ecorecipes/r-inla/tree/fix/053-vb-variance-q-qinv-inconsistent) |
| 054 | default cmin = −Inf differs between macOS and Linux | [`fix/054-cmin-inf-platform-dependent`](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent) |
| 055 | 0nbinomial(S) priors/initials shifted; size gets β1's prior | [`fix/055-0nbinomial-hyperparameters-shifted`](https://github.com/ecorecipes/r-inla/tree/fix/055-0nbinomial-hyperparameters-shifted) |
| 056 | spde3 graph of M3 built for n3 nodes only | [`fix/056-spde3-graph-m3`](https://github.com/ecorecipes/r-inla/tree/fix/056-spde3-graph-m3) |
| 057 | labels: qloglogisticsurv, gpoisson swap, double space | [`fix/057-hyperparameter-labels`](https://github.com/ecorecipes/r-inla/tree/fix/057-hyperparameter-labels) |
| 058 | inla.models() names differ from fits (24 families) | [`fix/058-inla-models-output-names`](https://github.com/ecorecipes/r-inla/tree/fix/058-inla-models-output-names) |
| 059 | robit: docs say unit variance, code uses pt(x/s) | [`fix/059-robit-not-unit-variance`](https://github.com/ecorecipes/r-inla/tree/fix/059-robit-not-unit-variance) |
| 060 | gaussian precoffset dropped above θ2 = 15.94 | [`fix/060-gaussian-precoffset-threshold`](https://github.com/ecorecipes/r-inla/tree/fix/060-gaussian-precoffset-threshold) |
| 061 | zibb2 docs give θ1/θ2 in the wrong order | [`fix/061-zibb2-doc-hyperparameter-order`](https://github.com/ecorecipes/r-inla/tree/fix/061-zibb2-doc-hyperparameter-order) |
| 062 | tstrata from.theta 5 + exp (C: 2 + exp) | fixed upstream in [`7a81f4916`](https://github.com/hrue/r-inla/commit/7a81f4916) |
| 063 | link.simple cauchit/ccloglog listed but rejected | [`fix/063-link-simple-cauchit-ccloglog`](https://github.com/ecorecipes/r-inla/tree/fix/063-link-simple-cauchit-ccloglog) |
| 064 | hyper key theta ignored with several hyperparameters | [`fix/064-hyper-theta-keyword`](https://github.com/ecorecipes/r-inla/tree/fix/064-hyper-theta-keyword) |
| 065 | spde2.matern 1-D default prior uses 4π | [`fix/065-spde2-matern-default-prior-1d`](https://github.com/ecorecipes/r-inla/tree/fix/065-spde2-matern-default-prior-1d) |
| 066 | coxph truncation within one interval | [`fix/066-coxph-truncation-exposure`](https://github.com/ecorecipes/r-inla/tree/fix/066-coxph-truncation-exposure) |
| 067 | spde3.matern fails; f() rejects 2 transforms | [`fix/067-spde3-matern-fails-and-transforms`](https://github.com/ecorecipes/r-inla/tree/fix/067-spde3-matern-fails-and-transforms) |
| 068 | inla.rerun stencil 9 written as 5 | [`fix/068-rerun-stencil-9`](https://github.com/ecorecipes/r-inla/tree/fix/068-rerun-stencil-9) |
| 069 | inla.tmarginal h.diff unused | [`fix/069-tmarginal-hdiff-ignored`](https://github.com/ecorecipes/r-inla/tree/fix/069-tmarginal-hdiff-ignored) |
| 070 | f(precision =) ignored for clinear, besag2, logdist, fgn2 | [`fix/070-f-precision-ignored`](https://github.com/ecorecipes/r-inla/tree/fix/070-f-precision-ignored) |
| 071 | neffp documented but not returned | [`fix/071-neffp-documented`](https://github.com/ecorecipes/r-inla/tree/fix/071-neffp-documented) |
| 072 | sTiles: classic mode, VB variance, GCPO prior abort | [`fix/072-stiles-unsupported-paths`](https://github.com/ecorecipes/r-inla/tree/fix/072-stiles-unsupported-paths) |
| 073 | PIT of zeroinflatedcenpoisson0 exceeds 1 | [`fix/073-pit-zeroinflatedcenpoisson0`](https://github.com/ecorecipes/r-inla/tree/fix/073-pit-zeroinflatedcenpoisson0) |
| 074 | LOO density NaN → CPO `DBL_MIN`, PIT 0, no failure flag | [`fix/074-loo-density-nan`](https://github.com/ecorecipes/r-inla/tree/fix/074-loo-density-nan) |
| 075 | CDF unset in degenerate cases: zero trials (0binomial(S), binomialmix), zero mean with y > 0 (poisson, xpoisson: inlabru cp points) | [`fix/075-zero-trial-cdf-unset`](https://github.com/ecorecipes/r-inla/tree/fix/075-zero-trial-cdf-unset) |
| 076 | bgev: pow(1 + ξz, −1/ξ) makes the curvatures noisy at small ξ | [`fix/076-bgev-pow-small-xi`](https://github.com/ecorecipes/r-inla/tree/fix/076-bgev-pow-small-xi) |
| 077 | copies VB-corrected by default: the exclusion rule in `f()` is dead code | [`fix/077-vb-correct-copies`](https://github.com/ecorecipes/r-inla/tree/fix/077-vb-correct-copies) |
| 078 | `f(cdf = )` refused since 2023, `?inla` still lists cdf for summary.random/hyperpar/lincomb | [`fix/078-f-cdf-obsolete-docs`](https://github.com/ecorecipes/r-inla/tree/fix/078-f-cdf-obsolete-docs) |
| 079 | `control.mode$x` ignored without hyperparameters, and initial values skipped: Newton starts at 0 | [`fix/079-control-mode-x-without-theta`](https://github.com/ecorecipes/r-inla/tree/fix/079-control-mode-x-without-theta) |
| 080 | bfgs3.c/bfgs4.c are modified GSL code (GPL-3-or-later); the 2025 MIT relicensing removed GSL's notice (COPYRIGHTS lists bfgs3 only) | [`fix/080-bfgs-gsl-derived-notice-removed`](https://github.com/ecorecipes/r-inla/tree/fix/080-bfgs-gsl-derived-notice-removed) |
| 081 | ghq.c's Gauss–Hermite routine matches Numerical Recipes' `gauher` (no source redistribution allowed); tested independent replacement | [`fix/081-ghq-numerical-recipes`](https://github.com/ecorecipes/r-inla/tree/fix/081-ghq-numerical-recipes) |
| 082 | `int.strategy = "user.expert"`: CPO is a plain average, PIT (and other strategies) use the leave-one-out weights | [`fix/082-user-expert-cpo`](https://github.com/ecorecipes/r-inla/tree/fix/082-user-expert-cpo) |
| 083 | inverse link implemented and listed in `inla.models()$link`, but no likelihood accepts it | [`fix/083-inverse-link-rejected`](https://github.com/ecorecipes/r-inla/tree/fix/083-inverse-link-rejected) |
| 084 | VB variance: `sub_mean_constr` not restored, so GCPO and `ll.info` expand at the VB mean | [`fix/084-vb-variance-gcpo-at-vb-mean`](https://github.com/ecorecipes/r-inla/tree/fix/084-vb-variance-gcpo-at-vb-mean) |
| 085 | integer options written with `cat()`: `1e+05` read as 1 (control.vb `f.enable.limit`, intslope counts, …) | [`fix/085-integer-options-scientific`](https://github.com/ecorecipes/r-inla/tree/fix/085-integer-options-scientific) |
| 086 | control.inla's `adapt.hessian.*` documented and written, but unread since 2012 (renamed `stupid.search*`); the program warns and suggests upgrading | [`fix/086-adapt-hessian-unread`](https://github.com/ecorecipes/r-inla/tree/fix/086-adapt-hessian-unread) |
| 087 | `control.predictor(cross = )` silently ignored in compact mode (and `precision`, `hyper` classic-only, undocumented) | [`fix/087-predictor-cross-compact`](https://github.com/ecorecipes/r-inla/tree/fix/087-predictor-cross-compact) |
| 088 | generic2 with n ≤ 9 segfaults: the verbose preview (always on, R passes `-v`) reads the n × n Cmatrix over the 2n-node graph | removed upstream in [`7a81f4916`](https://github.com/hrue/r-inla/commit/7a81f4916) |
| 089 | copy of an augmented model (bym2, bym, …): the IDs of the copy's hidden half are read past the end of its location array | [`fix/089-copy-of-augmented-model-ids`](https://github.com/ecorecipes/r-inla/tree/fix/089-copy-of-augmented-model-ids) |
| 090 | `inla.pc.[dpqr]sn` wrong for negative skewness below −0.013: `inla.pc.sn.cache()` tests `alpha < 0.4` instead of `abs(alpha) < 0.4` (fits unaffected) | [`fix/090-pc-sn-negative-skewness`](https://github.com/ecorecipes/r-inla/tree/fix/090-pc-sn-negative-skewness) |
| 091 | `inla.group(n = 1, idx.only = TRUE)` returns the median (5.5 for 1:10) instead of group 1 | [`fix/091-inla-group-n1-idx-only`](https://github.com/ecorecipes/r-inla/tree/fix/091-inla-group-n1-idx-only) |
| 092 | `inla.group(method = "quantile")` with collapsed quantiles: `cut()` reads the single break as a number of intervals (error, or group 2 of 2) | [`fix/092-inla-group-quantile-single-break`](https://github.com/ecorecipes/r-inla/tree/fix/092-inla-group-quantile-single-break) |
| 093 | the fixed-effects design depends on whether MatrixModels is installed: with it, numeric × factor interactions are wrong under `contr.sum`/`contr.helmert`, and ordered factors crash R | [`fix/093-fixed-design-depends-on-matrixmodels`](https://github.com/ecorecipes/r-inla/tree/fix/093-fixed-design-depends-on-matrixmodels) |
| 094 | `inla.qinv()`/`inla.qsample()` (and qlogdet) ignore `reordering` with TAUCS and always use METIS | [`fix/094-qinv-qsample-ignore-reordering`](https://github.com/ecorecipes/r-inla/tree/fix/094-qinv-qsample-ignore-reordering) |
| 095 | `inla.cpo()` does nothing in compact mode (the default): `cpo.manual` is implemented only in classic mode, so the "new" CPO/PIT values are the old ones | [`fix/095-inla-cpo-compact-mode`](https://github.com/ecorecipes/r-inla/tree/fix/095-inla-cpo-compact-mode) |
| 096 | `control.update`: the prior from the previous fit is normalised with +½ log(σ⁺σ⁻) instead of −log((σ⁺ + σ⁻)/2), so it integrates to Π √(σ⁺σ⁻)(σ⁺ + σ⁻)/2 and the marginal likelihood is shifted (0.028 with one hyperparameter) | [`fix/096-control-update-normalisation`](https://github.com/ecorecipes/r-inla/tree/fix/096-control-update-normalisation) |
| 097 | `inla.cut()`: degrees of freedom from eigenvalues of Σ above 1e-3 (absolute), Δ from `inla.ginv(Σ, tol = 1e-3)` (relative): p-values too small (0.31 for 0.60), and 0 for every group when no eigenvalue exceeds 1e-3 | [`fix/097-inla-cut-df`](https://github.com/ecorecipes/r-inla/tree/fix/097-inla-cut-df) |
| 098 | `inla.rjmarginal()` / `inla.posterior.sample(skew.corr = TRUE)`: the log density of skew-corrected draws adds the log-Jacobian at the mean, the same for every draw (off by −0.61 to 0.54 per draw) | [`fix/098-rjmarginal-log-density`](https://github.com/ecorecipes/r-inla/tree/fix/098-rjmarginal-log-density) |
| 099 | `inla.1djmarginal()` fails ("failed convergence") in `sn::qsn()` for absolute skewness above about 0.92, so always at the 0.99 cap (`summary()` works) | [`fix/099-jmarginal-qsn-convergence`](https://github.com/ecorecipes/r-inla/tree/fix/099-jmarginal-qsn-convergence) |
| 100 | `pc.ar` prior: the program never sets its order, so it evaluates the simplex PC prior for p = −1 (a constant of about 9.1e10) on `pacf1` only; the others keep their own priors | [`fix/100-pc-ar-order-unset`](https://github.com/ecorecipes/r-inla/tree/fix/100-pc-ar-order-unset) |
| 101 | `ref.ar` for AR(3): the third partial autocorrelation's density normalised with 1.12, not π e^(−π/2) I₀(π/2) = 1.1224716 (marginal likelihood 0.0022 too large) | [`fix/101-ref-ar3-constant`](https://github.com/ecorecipes/r-inla/tree/fix/101-ref-ar3-constant) |
| 102 | `jeffreystdf`: normalised with 0.7715233664, not its integral 0.7715480915 (marginal likelihood 3.2e-5 too large) | [`fix/102-jeffreystdf-constant`](https://github.com/ecorecipes/r-inla/tree/fix/102-jeffreystdf-constant) |
| 103 | `inla.pc.multvar.sphere.d()` fails ("non-numeric argument to binary operator") with a diagonal `H` given as a vector or a `Diagonal` | [`fix/103-pc-multvar-sphere-diagonal-h`](https://github.com/ecorecipes/r-inla/tree/fix/103-pc-multvar-sphere-diagonal-h) |
| 104 | `inla.knmodels()` never reads `control.st$diagonal`: the diagonal-add types fail ("object 'diagonal' not found") or use a variable `diagonal` of the caller's, and the value goes to `f()`'s own `diagonal` for every type | [`fix/104-knmodels-diagonal-never-read`](https://github.com/ecorecipes/r-inla/tree/fix/104-knmodels-diagonal-never-read) |
| 105 | `inla.knmodels()` passes only the first extra `control.st` option to `f()` (`hyper` dropped after `diagonal`) and never sets the documented default pc.prec(0.5, 0.5) prior | [`fix/105-knmodels-control-st-options-dropped`](https://github.com/ecorecipes/r-inla/tree/fix/105-knmodels-control-st-options-dropped) |
| 106 | `inla.knmodels()` type 2d: linear combinations `lc1…` and `lc01…` collide ("Duplicated name") when the number of areas has as many digits as the number of cells; 2d's and 3d's names differ from 4d's | [`fix/106-knmodels-2d-lincomb-names-collide`](https://github.com/ecorecipes/r-inla/tree/fix/106-knmodels-2d-lincomb-names-collide) |
| 107 | `inla.knmodels()` stops ("Too many spatial effects with rank deficiency.") whenever the number of areas equals the number of times | [`fix/107-knmodels-equal-areas-and-times`](https://github.com/ecorecipes/r-inla/tree/fix/107-knmodels-equal-areas-and-times) |
| 108 | `inla.knmodels()` writes `R.s`, `R.t`, `M2`, `M3`, `dd`, `st2`, … into the caller's environment, overwriting the user's objects (data named `dd` or `M2` makes the fit fail) | [`fix/108-knmodels-overwrites-caller-objects`](https://github.com/ecorecipes/r-inla/tree/fix/108-knmodels-overwrites-caller-objects) |
| 109 | `?inla.knmodels` example passes `E = dat$E`, which is `NULL` (the data has `e`), so its fits have no offset | [`fix/109-knmodels-example-offset-null`](https://github.com/ecorecipes/r-inla/tree/fix/109-knmodels-example-offset-null) |
| 110 | `inla.debug.graph()` rejects 0-based graph files, which `inla.read.graph()` and the program read, and ends by saying files are 0-based | [`fix/110-debug-graph-rejects-zero-based`](https://github.com/ecorecipes/r-inla/tree/fix/110-debug-graph-rejects-zero-based) |
| 111 | Stupid search counts its attempts only once (since c65b817, May 2023): the step grows once instead of at each attempt, and `stupid.search.max.iter` has no effect unless at most 1 | [`fix/111-stupid-search-counter`](https://github.com/ecorecipes/r-inla/tree/fix/111-stupid-search-counter) |
| 112 | `control.inla(adjust.weights = )` has no effect in compact mode (the default); only classic mode adjusts the grid weights | [`fix/112-adjust-weights-compact-mode`](https://github.com/ecorecipes/r-inla/tree/fix/112-adjust-weights-compact-mode) |
| 113 | `control.inla(constr.marginal.diagonal = 0)` is not written to `Model.ini`, so the program keeps √ε | [`fix/113-constr-marginal-diagonal-zero`](https://github.com/ecorecipes/r-inla/tree/fix/113-constr-marginal-diagonal-zero) |
| 114 | `inla.matern.cov(nu ≤ 0, corr = TRUE)` fills the values below ε from the start of `1 - y/epsilon` over all distances (−2e8 at distance 0) | [`fix/114-matern-cov-corr-nonpositive-nu`](https://github.com/ecorecipes/r-inla/tree/fix/114-matern-cov-corr-nonpositive-nu) |
| 115 | `control.compute(config = TRUE)`: `Q`, `Qinv` and `Qprior` returned as upper triangles (the transpose code tests `configs$i`, never set) | [`fix/115-config-matrices-upper-triangle`](https://github.com/ecorecipes/r-inla/tree/fix/115-config-matrices-upper-triangle) |
| 116 | `inla.nmix.lambda.fitted()`: `mode.lambda` is the first posterior draw, and the function stops when the model has any hyperparameter besides the family's β (e.g. a random effect's precision) | [`fix/116-nmix-lambda-fitted-mode`](https://github.com/ecorecipes/r-inla/tree/fix/116-nmix-lambda-fitted-mode) |
| 117 | `extract.groups()` relabels every segment instead of extracting the groups (its fmesher replacement `fm_segm(segm, grp = )` joins and relabels) | [`fix/117-extract-groups-relabels`](https://github.com/ecorecipes/r-inla/tree/fix/117-extract-groups-relabels) |
| 118 | `interpolator = "ccdintegrate"`: tail integrals stop at `numint.abserr` after one cubature estimate, and negative estimates floored to `DBL_MIN` turn the spline-corrected marginal into a spike (sd 0, 8 sd from the mode) | [`fix/118-ccdintegrate-tail-tolerance`](https://github.com/ecorecipes/r-inla/tree/fix/118-ccdintegrate-tail-tolerance) |
| 119 | `control.inla(diagonal = )` dropped by the Newton iterations' trust-region restart (the restarted approximation is that of `diagonal = 0`) and from `config$Q`, which is then not the precision of `config$Qinv` | [`fix/119-expert-diagonal-dropped`](https://github.com/ecorecipes/r-inla/tree/fix/119-expert-diagonal-dropped) |
| 120 | The θ optimiser's line searches take the maximum of a concave robust fit as their step (`bfgs4_robust_minimize()`: bfgs3's fallback where its sectioning stalls, every step of `parallel.linesearch`'s sectioning) | [`fix/120-robust-line-minimum-concave`](https://github.com/ecorecipes/r-inla/tree/fix/120-robust-line-minimum-concave) |
| 121 | `parallel.linesearch = TRUE`: non-finite values dropped without their steps, so the robust fit pairs every later value with the step before its own | [`fix/121-parallel-linesearch-misaligned-steps`](https://github.com/ecorecipes/r-inla/tree/fix/121-parallel-linesearch-misaligned-steps) |
| 122 | The VB correction of the mean depends on the units of the covariates: `FLT_EPSILON` is added to its matrix in the units of the corrected nodes' variances, which damps the steps of a node of small variance (a distance in km: -0.088 sd against -0.0027 sd in thousands of km) | [`fix/122-vb-mean-correction-units`](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units) |
| 123 | The skewness correction of the hyperparameters' sds evaluates mode − √2 sd from the latent field its evaluation at mode + √2 sd left in the store: in a Weibull model the log posterior there comes out 23,623 nats too low, the corrections become 0.087 and 11.5 instead of 1.16 and 0.86, and the shape's marginal is wrong (a competing-risks shape: mean 14.5 instead of 2.13) | [`fix/123-skewness-correction-stale-start`](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start) |
| 124 | With 122's fix (the VB correction's steps in units of the nodes' sds), the correction's matrix is only `FLT_EPSILON` along the combinations of the corrected nodes that the constraints fix, and its steps follow the rounding in the gradient there without converging (a restricted spatial regression: the temporal effect moves 0.32 sd with the last bits of its constraints) | [`fix/124-vb-mean-correction-constrained-combinations`](https://github.com/ecorecipes/r-inla/tree/fix/124-vb-mean-correction-constrained-combinations) |

## fmesher

Fixes of [inlabru-org/fmesher](https://github.com/inlabru-org/fmesher), on the fork [ecorecipes/fmesher](https://github.com/ecorecipes/fmesher).

| Bug | What | Fix |
|:--|:--|:--|
| 001 | degree-2 free clamped d2A uses first derivatives | [`fix/001-degree2-free-clamped-second-derivative`](https://github.com/ecorecipes/fmesher/tree/fix/001-degree2-free-clamped-second-derivative) |
| 002 | degree-2 cyclic dA uses d2 of the wrong knot | [`fix/002-degree2-cyclic-first-derivative`](https://github.com/ecorecipes/fmesher/tree/fix/002-degree2-cyclic-first-derivative) |
| 003 | cyclic degree-2 rows shifted with NA points | [`fix/003-cyclic-basis-rows-with-na`](https://github.com/ecorecipes/fmesher/tree/fix/003-cyclic-basis-rows-with-na) |
| 004 | cyclic degree-2 FEM misses the wrap interval | [`fix/004-cyclic-fem-quadrature-range`](https://github.com/ecorecipes/fmesher/tree/fix/004-cyclic-fem-quadrature-range) |
| 005 | cyclic direct integration misses the wrap interval | [`fix/005-cyclic-direct-integration-wrap`](https://github.com/ecorecipes/fmesher/tree/fix/005-cyclic-direct-integration-wrap) |
| 006 | exactinit() never called (most vexing parse) | [`fix/006-predicates-exactinit-never-called`](https://github.com/ecorecipes/fmesher/tree/fix/006-predicates-exactinit-never-called) |
| 007 | points on edges get zero projector rows | [`fix/007-locator-misses-points-on-edges`](https://github.com/ecorecipes/fmesher/tree/fix/007-locator-misses-points-on-edges) |
| 008 | sphere line integration weights halved | [`fix/008-sphere-line-integration-half-arc`](https://github.com/ecorecipes/fmesher/tree/fix/008-sphere-line-integration-half-arc) |
| 009 | `fm_lattice_2d()`/`fm_lattice_Nd()` with duplicated axis values: `dims` counts the duplicates, so wrong points (2-D, recycled by `cbind`) or `dims` inconsistent with `loc` (N-d) | [`fix/009-lattice-duplicated-axis-values`](https://github.com/ecorecipes/fmesher/tree/fix/009-lattice-duplicated-axis-values) |
| 010 | `fm_lattice_Nd()` with grid-matrix input: `rbind` instead of `cbind`, so a transposed lattice (manifold "R6" for 3 × 2) and all-zero bases | [`fix/010-lattice-nd-array-input-transposed`](https://github.com/ecorecipes/fmesher/tree/fix/010-lattice-nd-array-input-transposed) |
| 011 | `fm_bary()`/`fm_basis()` on lattices: outside points get computed (negative or wrapped) cells and recycled weights; NA rows dropped (2-D, and N-d when they come last) or a subscript error (N-d); NA indices cannot be passed back | [`fix/011-lattice-bary-outside-and-na-points`](https://github.com/ecorecipes/fmesher/tree/fix/011-lattice-bary-outside-and-na-points) |
| 012 | sphere meshes: barycentric coordinates from spherical area ratios are discontinuous across edges (5.1e-3 at `globe = 3`, O(h²)), and `fm_bary_loc()` does not invert them | [`fix/012-sphere-barycentric-not-continuous`](https://github.com/ecorecipes/fmesher/tree/fix/012-sphere-barycentric-not-continuous) |
| 013 | `MeshC::insertNode()` checks `bary[0]` three times instead of each coordinate once | [`fix/013-insertnode-checks-first-coordinate-thrice`](https://github.com/ecorecipes/fmesher/tree/fix/013-insertnode-checks-first-coordinate-thrice) |
| 014 | `quality.spec` per-point limits not remapped after cutoff merges, so they land on later vertices | [`fix/014-quality-spec-after-cutoff-merge`](https://github.com/ecorecipes/fmesher/tree/fix/014-quality-spec-after-cutoff-merge) |
| 015 | `fm_mesh_2d_inla()`: typo `max.n0 <-`, so a single `max.n.strict` never limits the outer layer (3870 vertices against 600) | [`fix/015-max-n-strict-outer-layer`](https://github.com/ecorecipes/fmesher/tree/fix/015-max-n-strict-outer-layer) |
| 016 | refinement never ends for coordinates on a 1e-4 scale: absolute 1e-15 in-circle tolerance disables swaps; a failed big triangle is erased from the skinny queue | [`fix/016-small-coordinates-hang`](https://github.com/ecorecipes/fmesher/tree/fix/016-small-coordinates-hang) |
| 017 | refinement never ends when a boundary segment is one ulp long: its midpoint is an end point, copied for ever (UTM metres, 3-sided enclosure) | [`fix/017-one-ulp-segment-hang`](https://github.com/ecorecipes/fmesher/tree/fix/017-one-ulp-segment-hang) |
| 018 | `CDTInsertSegment()`'s list helpers step past `end()` (undefined behaviour; works because the end node reads as count 0) | [`fix/018-cdtinsertsegment-list-past-end`](https://github.com/ecorecipes/fmesher/tree/fix/018-cdtinsertsegment-list-past-end) |
| 019 | `fm_nonconvex_hull(concave = 0)`: the hull comes back as interior segments (LINESTRINGs in `sf` format), and `eps_rel` is ignored on that path | [`fix/019-nonconvex-hull-concave-zero`](https://github.com/ecorecipes/fmesher/tree/fix/019-nonconvex-hull-concave-zero) |
| 020 | `fm_segm_split()` turns boundary segments into interior ones (one flag passed where one per segment is expected) | [`fix/020-segm-split-boundary-flag`](https://github.com/ecorecipes/fmesher/tree/fix/020-segm-split-boundary-flag) |
| 021 | `fm_segm_contour_helper()`: each closed contour gets one group label too few, so later labels shift | [`fix/021-contour-helper-group-labels`](https://github.com/ecorecipes/fmesher/tree/fix/021-contour-helper-group-labels) |
| 022 | `fm_crs("EPSG:27700")` (and WKT input) rebuilt from the PROJ.4 string loses the datum: 109 m off (70–190 m for other national grids) | [`fix/022-fm-crs-character-drops-datum`](https://github.com/ecorecipes/fmesher/tree/fix/022-fm-crs-character-drops-datum) |
| 023 | `fm_transform()` routes any two ellipsoids of different size through the unit sphere, dropping the datum shift (60–190 m), also with `sf::st_crs()` objects | [`fix/023-fm-transform-different-radii-drops-datum`](https://github.com/ecorecipes/fmesher/tree/fix/023-fm-transform-different-radii-drops-datum) |
| 024 | `fm_transform()` of `sf` lines, polygons and multipoints uses `st_transform()`: oblique CRSs ignored, unit sphere ↔ globe fails (points are right) | [`fix/024-fm-transform-sf-non-points`](https://github.com/ecorecipes/fmesher/tree/fix/024-fm-transform-sf-non-points) |
| 025 | `fm_evaluator_lattice(mesh, crs = )` for a planar mesh in another CRS intersects the CRS bounds with the mesh range in the mesh's units: no lattice point in the mesh | [`fix/025-fm-evaluator-lattice-crs-units`](https://github.com/ecorecipes/fmesher/tree/fix/025-fm-evaluator-lattice-crs-units) |
| 026 | `fm_rcdt_2d_inla(boundary = <number>)` fails with "Not a matrix.": the documented `fm_nonconvex_hull()` call returns `sf` since 0.5.0, used as an `fm_segm` | [`fix/026-rcdt-numeric-boundary-sf-hull`](https://github.com/ecorecipes/fmesher/tree/fix/026-rcdt-numeric-boundary-sf-hull) |
| 027 | `fm_basis()` of a degree-0 `fm_mesh_1d` with `derivatives = TRUE`: the distances are not subset to the interior points, so wrong derivative rows, or "'i' and 'j' must not contain NA" | [`fix/027-basis-1d-degree0-derivatives`](https://github.com/ecorecipes/fmesher/tree/fix/027-basis-1d-degree0-derivatives) |
| 028 | `fm_raw_basis(type = "b.spline")` on a sphere of radius other than 1 (the "globe" CRS) uses the unnormalised z: values up to 2e7 | [`fix/028-raw-basis-bsplines-sphere-radius`](https://github.com/ecorecipes/fmesher/tree/fix/028-raw-basis-bsplines-sphere-radius) |
| 029 | `fm_matern_precision(alpha = 1)` on a 2-D mesh returns a dense matrix of NaN (nu = 0) instead of an error | [`fix/029-matern-precision-nu-zero`](https://github.com/ecorecipes/fmesher/tree/fix/029-matern-precision-nu-zero) |
| 030 | `fm_fem(aniso = )` documents H = γI + vvᵀ (as Fuglstad et al. 2015) but computes H = γ²I + vvᵀ | [`fix/030-fem-aniso-gamma-squared`](https://github.com/ecorecipes/fmesher/tree/fix/030-fem-aniso-gamma-squared) |
| 031 | `fm_mesh_intersection()` drops the mesh's CRS | [`fix/031-mesh-intersection-drops-crs`](https://github.com/ecorecipes/fmesher/tree/fix/031-mesh-intersection-drops-crs) |
| 032 | `CETsphere()` compares the covering cap with π/R instead of π·R: for R ≠ 1, whole-sphere meshes for small caps (R > 1), input points left out or no end (R < 1) | [`fix/032-cetsphere-cap-limit-radius`](https://github.com/ecorecipes/fmesher/tree/fix/032-cetsphere-cap-limit-radius) |
| 033 | `bisectEdgeDelaunay()` uses the arc length as the angle: off-centre segment splits misplaced for R ≠ 1 (near the antipode for R = 6371), and refinement does not finish | [`fix/033-bisect-offcentre-arc-length-angle`](https://github.com/ecorecipes/fmesher/tree/fix/033-bisect-offcentre-arc-length-angle) |
| 034 | `edgeIntersection()` puts the crossing point on the unit sphere whatever the radius (`fm_split_lines()`, crossing interior segments) | [`fix/034-edge-intersection-unit-sphere`](https://github.com/ecorecipes/fmesher/tree/fix/034-edge-intersection-unit-sphere) |
| 035 | On the sphere, a Steiner point equal to a vertex of its triangle is not refused, so refinement inserts copies of it for ever (also on the unit sphere) | [`fix/035-sphere-steiner-point-duplicates`](https://github.com/ecorecipes/fmesher/tree/fix/035-sphere-steiner-point-duplicates) |
| 036 | `fm_segm(<fm_mesh_2d>, grp = )` ignores `grp` and returns all segments (also `inla.mesh.boundary(mesh, grp = )`) | [`fix/036-segm-mesh-grp-ignored`](https://github.com/ecorecipes/fmesher/tree/fix/036-segm-mesh-grp-ignored) |
| 037 | `fm_int()` line samplers with a CRS on sphere meshes: weights in kilometres on WGS 84 (`sp::spDists()`), whatever the mesh's units and radius (6378 times too large on a unit-sphere mesh) | [`fix/037-sphere-line-weights-wgs84-km`](https://github.com/ecorecipes/fmesher/tree/fix/037-sphere-line-weights-wgs84-km) |
| 038 | `CDTSplitSegment()` takes a vertex as on a new constraint segment only within an absolute 1e-15 of an orientation determinant that scales with the coordinates: `fm_mesh_intersection()` never finishes for coordinates in the thousands (or on a `globe` mesh, with 034 fixed), and leaves sliver triangles at the unit scale | [`fix/038-cdt-split-segment-absolute-tolerance`](https://github.com/ecorecipes/fmesher/tree/fix/038-cdt-split-segment-absolute-tolerance) |
| 039 | `fm_bary_loc()` on a cyclic 1-D mesh ends the interval that wraps round at the first knot instead of one period later: points between the last knot and the end of the period come back in the wrong place (7 and 7.5 as 3 and 1.5) | [`fix/039-cyclic-bary-loc-wrap`](https://github.com/ecorecipes/fmesher/tree/fix/039-cyclic-bary-loc-wrap) |
| 040 | `fm_bary()` on an `fm_collect()` space fails (tibble size error) when a point belongs to no space, and `fm_basis()` silently gives points other points' rows when an index is `NA` or a name not in the collection | [`fix/040-collect-points-in-no-space`](https://github.com/ecorecipes/fmesher/tree/fix/040-collect-points-in-no-space) |

## inlabru

Fixes of [inlabru-org/inlabru](https://github.com/inlabru-org/inlabru), on the fork [ecorecipes/inlabru](https://github.com/ecorecipes/inlabru).

| Bug | What | Fix |
|:--|:--|:--|
| 001 | `bm_marginal` inverse Jacobian calls `dqfun` at a quantile | [`fix/001-bm-marginal-dqfun-inverse`](https://github.com/ecorecipes/inlabru/tree/fix/001-bm-marginal-dqfun-inverse) |
| 002 | fullchain drops eval functions (`_eval` fails) | [`fix/002-fullchain-drops-eval-functions`](https://github.com/ecorecipes/inlabru/tree/fix/002-fullchain-drops-eval-functions) |
| 003 | sample.lgcp spherical strategies always fail | [`fix/003-sample-lgcp-spherical-strategies`](https://github.com/ecorecipes/inlabru/tree/fix/003-sample-lgcp-spherical-strategies) |
| 004 | linearisation by forward differences with a fixed step 1e-6; `bru_method$finite_diff` and `bru_method$taylor` documented but never read | [`fix/004-forward-difference-jacobian`](https://github.com/ecorecipes/inlabru/tree/fix/004-forward-difference-jacobian) |
| 005 | `aggregate = "logitsum_logit"` always errors: the string form cannot pass the `rescale = TRUE` that `bm_logitsum(link = "logit")` requires | [`fix/005-logitsum-logit-string`](https://github.com/ecorecipes/inlabru/tree/fix/005-logitsum-logit-string) |
| 006 | augmented models (crw2, fgn, fgn2, …): `ibm_inla_subset()` matches column positions against input values, so inputs other than 1, …, n give a different model (crw2 at irregular times) or an error | [`fix/006-augmented-model-inla-subset`](https://github.com/ecorecipes/inlabru/tree/fix/006-augmented-model-inla-subset) |
| 007 | besag2 components fail: `n` is set to the graph size, `INLA::f()` needs twice that | [`fix/007-besag2-component-size`](https://github.com/ecorecipes/inlabru/tree/fix/007-besag2-component-size) |
| 008 | `bru_options_deprecated()`: the "ignore" branch tests the names, not the replacements, so `mesh` is "converted" to an option named `""` | [`fix/008-deprecated-option-ignore-branch`](https://github.com/ecorecipes/inlabru/tree/fix/008-deprecated-option-ignore-branch) |
| 009 | `bru_summarise()`: skew and ekurtosis scaled by (N/(N−1))³ and ⁴ instead of ^{3/2} and ² (3% and 4% at N = 50; also the MC errors) | [`fix/009-bru-summarise-moment-scaling`](https://github.com/ecorecipes/inlabru/tree/fix/009-bru-summarise-moment-scaling) |
| 010 | `autodiff = "pandemic"`: latent nodes used through `<label>_latent` but not reached by the component's input get zero derivatives and are never updated | [`fix/010-pandemic-latent-unreached-nodes`](https://github.com/ecorecipes/inlabru/tree/fix/010-pandemic-latent-unreached-nodes) |
| 011 | `bru(options = list(bru_initial = <bru fit>))` fails in `c.bru_log()`: `bru_options()`'s `modifyList()` merges the fit element by element, and `[.bru_log` corrupts its log (`bru_rerun()` works) | [`fix/011-bru-initial-fit-crash`](https://github.com/ecorecipes/inlabru/tree/fix/011-bru-initial-fit-crash) |
| 012 | `materncov.bands()`: the correlation band's `lower` and `upper` exchanged (so are `spde.posterior()`'s quantile columns) | [`fix/012-materncov-bands-correlation-swapped`](https://github.com/ecorecipes/inlabru/tree/fix/012-materncov-bands-correlation-swapped) |
| 013 | `materncov.bands()`: no covariance band when the log-variance sd is 0, although the range is uncertain | [`fix/013-materncov-bands-covariance-sd0`](https://github.com/ecorecipes/inlabru/tree/fix/013-materncov-bands-covariance-sd0) |
| 014 | `spde.posterior()` draws the Matérn curves with α = 2 for every model (SPDE objects do not record α) | [`fix/014-spde-posterior-alpha`](https://github.com/ecorecipes/inlabru/tree/fix/014-spde-posterior-alpha) |
| 015 | `lgcp_IC()` with an intercept-only predictor gives NaN for its Monte Carlo criteria: the scalar `eta` is indexed as one value per point | [`fix/015-lgcp-ic-intercept-only-nan`](https://github.com/ecorecipes/inlabru/tree/fix/015-lgcp-ic-intercept-only-nan) |
| 016 | `control.fixed`'s `cdf` and `quantiles` through `bru()` have no effect (linear components are `f()` terms); the documented warning lists only `mean`/`prec` | [`fix/016-control-fixed-cdf-no-effect`](https://github.com/ecorecipes/inlabru/tree/fix/016-control-fixed-cdf-no-effect) |
| 017 | `make_hierarchical_mesh_basis()` documents `method = "laplace"` and `alpha = (1 + d)/2` as defaults, but uses `"graphdistance"` and `alpha = 1` (and lists 3 of its 5 methods) | [`fix/017-hierarchical-basis-documented-defaults`](https://github.com/ecorecipes/inlabru/tree/fix/017-hierarchical-basis-documented-defaults) |
| 018 | `cv_partition()` documents `...` as unused, but passes it to `fm_nonconvex_hull()`, whose extent sets the grid | [`fix/018-cv-partition-dots-unused`](https://github.com/ecorecipes/inlabru/tree/fix/018-cv-partition-dots-unused) |
| 019 | `cv_partition()` fails with its default (`NULL`) grid arguments: terra needs `nrows` and `ncols` together, or `resolution` alone (with both, `grid` is `graphics::grid()`) | [`fix/019-cv-partition-grid-defaults`](https://github.com/ecorecipes/inlabru/tree/fix/019-cv-partition-grid-defaults) |
