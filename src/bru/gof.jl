# inlabru's goodness-of-fit tools: the binned counts of a 1-D Poisson process
# against its posterior predictions (bincount), and the covariance and
# correlation of two components' predictions (devel.cvmeasure).
# Docs: docs/src/guide/bru.md.

"""
    bincount([rng,] fit, predictor, observations, breaks; name = :x, nint = 20,
             probs = (0.025, 0.5, 0.975), n = 100)

The counts of a 1-D Poisson process's points in bins against those the fit
predicts (inlabru's `bincount`). `observations` are the points (those
outside the bins are left out), `breaks` the bins' ends, and `predictor` the
process's intensity at points `name`, a one-sided formula or a function as
for [`generate`](@ref), e.g. `@inlaformula(~ exp(field + Intercept))`. For
each of `n` posterior samples of the intensity, each bin's probability is
its share of the integrated intensity (over `nint` equal integration
intervals per bin); given the number of points, a bin's count is
binomial with that probability, and its quantiles `probs` are those of the
mixture over the samples. A model under which the points are plausible has
most counts within its intervals (a multiple-testing comparison, as inlabru
notes).

Returns a `DataFrame` with the bins' `mid`points, `width`s and `counts` (as
R's `hist`, each bin closed on the right and the first also on the left),
a column per probability (`q0.025`, `q0.5`, `q0.975`), and `inside`, whether
the count lies within the outer quantiles. inlabru's plot of them is left
out.
"""
function bincount(rng::AbstractRNG, fit::INLAResult, predictor, observations::AbstractVector{<:Real},
                  breaks::AbstractVector{<:Real}; name::Symbol = :x, nint::Integer = 20, probs = (0.025, 0.5, 0.975),
                  n::Integer = 100)
    issorted(breaks) && allunique(breaks) && length(breaks) >= 2 ||
        throw(ArgumentError("the bins' ends are sorted and distinct, at least two"))
    nint >= 1 || throw(ArgumentError("a bin takes at least one integration interval"))
    probs = sort(collect(Float64, probs))
    lo, hi = first(breaks), last(breaks)
    points = filter(x -> lo <= x <= hi, observations)
    nobs, nbins = length(points), length(breaks) - 1
    u = repeat((0:(nint - 1)) ./ nint, nbins)
    left, right = breaks[repeat(1:nbins; inner = nint)], breaks[repeat(2:(nbins + 1); inner = nint)]
    knots = vcat(left .* (1 .- u) .+ right .* u, hi)
    ips = integration_points(name => IntervalMesh(knots); samplers = hcat(breaks[1:(end - 1)], breaks[2:end]),
                             method = :stable, nsub1 = 1)
    samples = predictor isa INLAFormula ? generate(fit, ips, predictor; n, rng) : generate(rng, fit, ips, predictor, n)
    samples = reshape(samples, size(ips, 1), :)
    shares = Matrix{Float64}(undef, nbins, size(samples, 2))
    for k in axes(samples, 2)
        q = block_logsumexp(log.(samples[:, k]), ips.block; weights = ips.weight, n_block = nbins)
        q .-= maximum(q)
        shares[:, k] = exp.(q .- log(sum(exp, q)))
    end
    xx = 0:(nobs + 1)
    quantiles = map(1:nbins) do b
        cdfs = mean(cdf.(Binomial(nobs, clamp(p, 0.0, 1.0)), xx) for p in shares[b, :])
        [xx[count(<(pr), cdfs) + 1] for pr in probs]
    end
    counts = zeros(Int, nbins)
    for x in points
        counts[max(searchsortedfirst(breaks, x) - 1, 1)] += 1
    end
    out = DataFrame(mid = breaks[1:(end - 1)] .+ diff(breaks) ./ 2, width = diff(breaks), counts = counts)
    for (j, pr) in enumerate(probs)
        out[!, "q$pr"] = [q[j] for q in quantiles]
    end
    out.inside = (counts .>= out[!, "q$(first(probs))"]) .& (counts .<= out[!, "q$(last(probs))"])
    return out
end

bincount(fit::INLAResult, predictor, observations::AbstractVector{<:Real}, breaks::AbstractVector{<:Real}; kwargs...) =
    bincount(Random.default_rng(), fit, predictor, observations, breaks; kwargs...)

"""
    devel_cvmeasure(joint, prediction1, prediction2; samplers = nothing, mesh = nothing)

The covariance and correlation of two components' contributions to a
prediction (inlabru's `devel.cvmeasure`, experimental), from the posterior
standard deviations `sd` of their sum (`joint`) and of each
(`prediction1`, `prediction2`), predictions at the same points such as a
list-valued [`predict`](@ref)'s: `cov = (s² - s₁² - s₂²)/2` and
`cor = cov/(s₁ s₂)` (missing where it falls outside [-1, 1]). Returns a
`DataFrame` with `cov`, `cor`, and the variances `var.joint`, `var1` and
`var2`. With `samplers` and a `mesh` at whose basis functions' nodes the
predictions are, it instead averages the three variances over the samplers'
integration points (fmesher's [`integration_points`](@ref) and
[`basis`](@ref)), and returns them with their correlation, one row.
"""
function devel_cvmeasure(joint, prediction1, prediction2; samplers = nothing, mesh = nothing)
    vj, v1, v2 = (collect(Float64, p.sd) .^ 2 for p in (joint, prediction1, prediction2))
    correlation(j, a, b) = (j - a - b) / (2 * sqrt(a * b))
    if samplers !== nothing
        mesh === nothing && throw(ArgumentError("integrating over samplers needs the mesh of the predictions"))
        ips = integration_points(mesh; samplers)
        names = domain_names(mesh)
        A = basis(mesh, length(names) == 1 ? ips[!, only(names)] : Matrix(ips[!, names]))
        w = ips.weight ./ sum(ips.weight)
        a, b, c = (sum((A * v) .* w) for v in (vj, v1, v2))
        return DataFrame("var.joint" => [a], "var1" => [b], "var2" => [c], "cor" => [correlation(a, b, c)])
    end
    cor = [abs(r) > 1 ? missing : r for r in correlation.(vj, v1, v2)]
    return DataFrame("cov" => (vj .- v1 .- v2) ./ 2, "cor" => cor, "var.joint" => vj, "var1" => v1, "var2" => v2)
end
