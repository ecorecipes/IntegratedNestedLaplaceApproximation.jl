# Derive the η-derivatives of the core log-likelihood kernels with Symbolics.jl.
# The simplified results are transcribed into src/likelihoods/*families.jl as
# `analytic_derivatives` methods; the test suite checks them against AD.
#
#   julia --project=dev/derivatives dev/derivatives/derive_likelihood_derivatives.jl

using Symbolics

@variables η y E n τ a f ν α ly yα

D = Differential(η)
derivatives(f, order = 3) = [simplify(expand_derivatives((D^k)(f))) for k in 1:order]

# Kernels up to terms that do not depend on η.
kernels = [
    "Normal, identity link (τ = scale·exp(θ))" => -τ * (y - η)^2 / 2,
    "Poisson, log link (mean E·exp(η))" => y * η - E * exp(η),
    "Binomial, logit link (n trials)" => y * η - n * log(1 + exp(η)),
    "Negative binomial, log link (size n, mean E·exp(η))" => y * η - (n + y) * log(n + E * exp(η)),
    "Gamma, log link (shape a)" => -a * (η + y * exp(-η)),
    "Student-t, identity link (z = (y - η)·f)" => -(ν + 1) / 2 * log(1 + ((y - η) * f)^2 / ν),
    "Log-normal, identity link (ly = log y)" => -τ * (ly - η)^2 / 2,
    "Exponential, log link" => η - y * exp(η),
    "Weibull variant 0, log link (yα = y^α)" => η - yα * exp(η),
    "Weibull variant 1, log link" => α * η - (y * exp(η))^α,
]

for (name, f) in kernels
    println(name)
    for (k, d) in enumerate(derivatives(f))
        println("  d^", k, "/dη^", k, " = ", d)
    end
end
