# R's nmath as an R session computes it: the constants R-INLA's R code
# computes, the distribution functions of inlabru's mapper arithmetic and
# transformations (src/bru/r_arithmetic.jl, src/bru/r_aggregation.jl,
# src/bru/utilities.jl), and R-INLA's Matérn
# covariance functions and inlabru's bands (src/spde/matern_cov.jl,
# src/bru/spde_posterior.jl).

INLA.rmath_lgammafn(::GPLBackend, x::Float64) = RSession.lgammafn(x)
for f in (:pnorm, :dnorm, :qnorm, :qexp, :dexp, :pexp, :qgamma, :dgamma, :pgamma, :qbeta, :dbeta, :pbeta, :qlnorm,
          :dlnorm, :plnorm, :qunif, :dunif, :punif, :qweibull, :dweibull, :pweibull, :plogis, :qchisq, :gammafn,
          :bessel_k, :bessel_j)
    @eval INLA.rmath_call(::GPLBackend, ::Val{$(QuoteNode(f))}, args...) = RSession.$f(args...)
end
