# Vignette 06: why a plain Julia detection function is 3.7e-4 sd from inlabru

Run on main `6f3d058` (2026-11-29) with `hn_sensitivity.jl`. The question
was whether the gap between vignette 06's INLACompat fit with a plain Julia
`hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)` and inlabru, 3.7e-4
posterior sd, is too large to come from the last bits of `exp` and `log`.

The definitions match R's: the formula, the predictor
`log(hn(distance, sigma))` and σ's Exponential(mean 8) marginal mapper.
R's `^2` and Julia's literal `^2` are both `x*x`. With R's arithmetic
(`IntegratedNestedLaplaceApproximation.@inlafunction`) and R's knots
(`collect(0:29) .* 8 ./ 29`), the fit equals inlabru's bit for bit.

## 1. Pointwise

Julia's `exp` and the C library's (R's) differ by 1 ulp at 1.3–1.7% of
2,048 distances, for σ from 3 to 12. `log(hn)` differs at 1–2% of them, by
at most 2.2e-16 in absolute value.

## 2. inlabru's forward difference

inlabru linearises with forward differences of step 1e-6, and INLACompat
reproduces them (`effect_derivative` in `src/bru/model.jl`). This turns
the 2.2e-16 absolute differences into relative differences of 1.3e-9 to
2.2e-9 in ∂η/∂σ, an amplification of about 1e7. In both arithmetics the
forward difference itself is 5e-7 to 1.8e-6 off the exact derivative.

## 3. Fits

Differences are in units of R's posterior sd (the mlik is absolute), against
R's arithmetic with R's knots, which equals inlabru.

| INLACompat fit | fixed + σ | hyperparameters | field | mlik |
|---|---|---|---|---|
| plain Julia `hn` (last bits of `exp`/`log` only) | 3.7e-4 | 4.7e-4 | 3.6e-4 | 8.8e-5 |
| R's `hn` with +1 ulp at 6 of 47 detections (R's own sensitivity) | 6.5e-4 | 7.2e-4 | 6.0e-4 | 1.1e-4 |
| R's `hn`, the vignette's knots (3 of 30 off by 1 ulp) | 4.3e-5 | 7.4e-5 | 6.1e-5 | 2.3e-5 |
| plain Julia `hn` with the vignette's knots (as written) | 8.5e-5 | 1.8e-4 | 8.0e-5 | 1.3e-5 |

Under ExactNumerics, which uses exact derivatives and no forward
differences, the same +1-ulp change moves the fit by 1.4e-8 (fixed + σ),
3.7e-9 (hyperparameters), 4.3e-8 (field) and 4.5e-12 (mlik).

## Conclusion

The implementation is correct. The gap comes entirely from 1-ulp differences
in `exp` and `log`, which inlabru's forward-difference linearisation
(about 1e7) and R-INLA's finite-difference θ search amplify. A 1-ulp change
in R's own arithmetic at 6 detections moves R's result further (up to 7.2e-4
sd) than Julia's `exp` and `log` do. ExactNumerics is about five orders of
magnitude less sensitive.

Later check with inlabru's central differences (ecorecipes/inlabru `fixes`, 04604dda; inlabru bug 004, [`fix/004-forward-difference-jacobian`](https://github.com/ecorecipes/inlabru/tree/fix/004-forward-difference-jacobian)): the σ Jacobian is about 75× less sensitive to the +1-ulp change (1.7e-9 against 1.3e-7 relative), but R's posterior means still move by 1e-5 to 1e-4 sd, so at the fit level most of the sensitivity comes from R-INLA itself rather than from inlabru's forward differences.
