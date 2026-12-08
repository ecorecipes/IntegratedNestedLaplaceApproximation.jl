# The goldens are those of R-INLA 26.11.21 with the fixes of the bugs that
# the package fixes under both numerics (docs/src/design.md, "Upstream bugs"): the program and R package
# of the `fixes` branch of ecorecipes/r-inla (test/reference/build_inla/NOTES.md,
# test/reference/README.md). The package is compared with them as it is. What
# R-INLA computes otherwise is emulated here only where a test still needs it:
#
# * compat_control_inla_cmin_default, on purpose the official program's golden
#   (test/frontend/test_control_inla.jl): its macOS build at the default
#   cmin = -Inf (rinla_cmin), which the fixed program no longer has
#   (fix/054-cmin-inf-platform-dependent; it aborts there, as R-INLA on Linux does, where the package
#   converges), with the official program's step of the likelihoods' finite
#   differences (rinla_control; fix/136-likelihood-derivative-step-rounding-noise),
#   compared up to the θ mode, before the fixes that change what
#   follows (fix/122-vb-mean-correction-units, fix/123-skewness-correction-stale-start);
# * R's contr.poly (rinla_contr_poly), which is R's, not R-INLA's.
#
# Until commit 435a645 the goldens were the official program's, and this file
# emulated every bug the fixes correct.

const INLA = IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: AbstractFamily, AbstractGroupModel, HyperPrior, Likelihood, Numerics, primal
using Distributions: DiscreteUnivariateDistribution, ContinuousUnivariateDistribution, Binomial
using SpecialFunctions: logbeta, logfactorial, loggamma

# cmin: R-INLA's Newton iterations take the adaptive steps of the
# likelihoods' finite differences where isinf(cmin) == 1
# (GMRFLib_init_GMRF_approximation_store), meant for cmin = Inf, with glibc's
# isinf, which gives -1 for -Inf. Apple's gives 1, so that the official macOS
# build also expands so at its default cmin = -Inf, and then computes as at
# Inf, as it reads cmin nowhere else; `cmin = rinla_cmin(-Inf)` reproduces it.
# The package, and R-INLA with the fixes (fix/054-cmin-inf-platform-dependent), follow the Linux build.
rinla_cmin(cmin::Real) = isinf(cmin) ? Inf : Float64(cmin)

# The step of the likelihoods' five-point differences: the official program's
# default is INLA_STEP_SCALE·10⁻⁴, which R-INLA with the fixes, and INLACompat,
# take as INLA_STEP_SCALE·10⁻³ (fix/136-likelihood-derivative-step-rounding-noise).
# `control = rinla_control()` reproduces it: a ControlINLA, as control_inla's
# step_len is rounded to the 7 digits that R writes.
rinla_control() = INLA.ControlINLA(; step_len = INLA.INLA_STEP_SCALE * 1.0e-4)

# contr.poly (R's stats, which builds R-INLA's designs): from 23 levels on,
# R's QR finds the monomials rank deficient (and from 24 on pivots them),
# which make.poly ignores, so that its columns of the highest degrees are not
# those polynomials (src/frontend/contrasts.jl).
rinla_contr_poly(n) = INLA.r_contr_poly(INLA.gpl_backend(), n)
