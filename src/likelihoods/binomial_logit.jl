"""
    BinomialLogit(n, logitp)

The `Binomial(n, p)` distribution parameterised by `logit(p)`. Its
log-probability mass stays accurate when `p` is within rounding of 0 or 1.
Distributions.jl provides `BernoulliLogit` but no binomial counterpart.
"""
struct BinomialLogit{T <: Real} <: DiscreteUnivariateDistribution
    n::Int
    logitp::T
end

Distributions.params(d::BinomialLogit) = (d.n, d.logitp)
Base.minimum(::BinomialLogit) = 0
Base.maximum(d::BinomialLogit) = d.n
Distributions.insupport(d::BinomialLogit, k::Real) = isinteger(k) && 0 <= k <= d.n

probability(d::BinomialLogit) = logistic(d.logitp)

function Distributions.logpdf(d::BinomialLogit, k::Real)
    insupport(d, k) || return oftype(float(d.logitp), -Inf)
    n = d.n
    lognck = -log1p(n) - logbeta(n - k + 1, k + 1)            # log binomial(n, k)
    success = k == 0 ? zero(d.logitp) : k * log1pexp(-d.logitp)
    failure = k == n ? zero(d.logitp) : (n - k) * log1pexp(d.logitp)
    return lognck - success - failure
end

Distributions.pdf(d::BinomialLogit, k::Real) = exp(logpdf(d, k))
Distributions.cdf(d::BinomialLogit, k::Real) = cdf(Binomial(d.n, probability(d)), k)
Distributions.logcdf(d::BinomialLogit, k::Real) = logcdf(Binomial(d.n, probability(d)), k)
Statistics.mean(d::BinomialLogit) = d.n * probability(d)
Statistics.var(d::BinomialLogit) = d.n * probability(d) * (1 - probability(d))
Base.rand(rng::AbstractRNG, d::BinomialLogit) = rand(rng, Binomial(d.n, probability(d)))
