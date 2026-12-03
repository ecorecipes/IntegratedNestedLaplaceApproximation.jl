"""
    Numerics

How numerical approximations are carried out. Two strategies exist:

* [`ExactNumerics`](@ref) (default): exact or analytic quantities wherever
  R-INLA uses a numerical device. This means exact hard constraints, exact
  `scale.model` constants, and exact (analytic or automatic) derivatives.
* [`INLACompat`](@ref): reproduces R-INLA's approximations so that results
  can be compared with R-INLA to machine precision.

Model conventions, such as the `diagonal` ridge on constrained terms or the
rules for normalising constants, are the same under both strategies, and so
are the corrections of R-INLA's bugs. The bugs of fmesher, which builds the
meshes, bases and integration points of R-INLA and inlabru, are reproduced
under `INLACompat` (so that its fits use R's matrices) and corrected under
`ExactNumerics`.
"""
abstract type Numerics end

"""
    ExactNumerics(; derivatives = AnalyticDerivatives())

Exact numerics, the default (see [`Numerics`](@ref)). `derivatives` chooses
how log-likelihood derivatives are computed (see [`DerivativeMethod`](@ref)).
"""
struct ExactNumerics{D <: DerivativeMethod} <: Numerics
    derivatives::D
end
ExactNumerics(; derivatives = AnalyticDerivatives()) = ExactNumerics(derivatives)

"""
    INLACompat(; fallbacks = false)

Reproduce R-INLA's numerical approximations (and fmesher's errors) for parity
testing; R-INLA's bugs stay corrected. See [`Numerics`](@ref).

R-INLA's results bit for bit need the companion package INLACompatGPL
(GPL-3.0-or-later), which brings R-INLA's GPL-licensed numerics (GSL, its
Rmath, R's and inlabru's code): `using INLACompatGPL`. Without it,
`INLACompat` refuses whatever needs them, throwing a
[`CompanionRequiredError`](@ref IntegratedNestedLaplaceApproximation.CompanionRequiredError),
unless `fallbacks = true`: then the package's MIT implementations stand in,
results agree with R-INLA only approximately, and the first such computation
of the session warns so. With the companion loaded, `fallbacks` changes
nothing. Computations that need none of R-INLA's GPL numerics, such as
fmesher's, work without the companion either way. For functions that are
not given the numerics, opt in for the session with
[`inlacompat_fallbacks!`](@ref IntegratedNestedLaplaceApproximation.inlacompat_fallbacks!).
"""
struct INLACompat <: Numerics
    fallbacks::Bool
    # Behind an inference barrier: a constant INLACompat would be propagated
    # through every call of a fit, and inference would not end.
    INLACompat(fallbacks::Bool) = new(Base.inferencebarrier(fallbacks)::Bool)
end
INLACompat(; fallbacks::Bool = false) = INLACompat(fallbacks)
Base.show(io::IO, n::INLACompat) = print(io, n.fallbacks ? "INLACompat(fallbacks = true)" : "INLACompat()")

"""
    kriging_regularisation(numerics)

The `δ` added to `C Q⁻¹ Cᵀ` when conditioning on linear constraints. It is 0
for exact hard constraints. Under [`INLACompat`](@ref) it is R-INLA's
`constr.marginal.diagonal` as R writes it, `1.490116e-8` unless a fit's
`control_inla` sets it ([`GMRFLibSettings`](@ref)).
"""
kriging_regularisation(::ExactNumerics) = 0.0
kriging_regularisation(::INLACompat) = GMRFLIB_SETTINGS[].constr_marginal_diagonal

"""
    derivative_method(numerics)

The [`DerivativeMethod`](@ref) of a numerics strategy. [`INLACompat`](@ref)
uses R-INLA's finite differences.
"""
derivative_method(n::ExactNumerics) = n.derivatives
derivative_method(numerics::INLACompat) = FiniteDifferenceDerivatives(INLA_DEFAULT_STEP, numerics)
