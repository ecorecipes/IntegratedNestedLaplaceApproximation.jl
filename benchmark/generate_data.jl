# The benchmark's simulated datasets, written to benchmark/data/:
#
#   julia --project=benchmark benchmark/generate_data.jl
#
# StableRNGs keeps the draws the same across Julia versions, and Poisson
# counts are drawn by inversion, so that the files do not depend on a
# package's sampler.
using CSV, DataFrames, StableRNGs

const DATA = joinpath(@__DIR__, "data")

# A Poisson count with mean λ, by inversion of its distribution function.
function poisson_count(rng, λ)
    u, k = rand(rng), 0
    p = exp(-λ)
    F = p
    while u > F && p > 0
        k += 1
        p *= λ / k
        F += p
    end
    return k
end

# RW2 smoothing: a smooth function at 1,000 equally spaced points, plus
# Gaussian noise of sd 0.3.
function rw2_data(rng; n = 1_000)
    t = (1:n) ./ n
    f = sin.(4π .* t) .+ 0.5 .* t
    return DataFrame(x = 1:n, y = f .+ 0.3 .* randn(rng, n))
end

# An AR(1) series of 1,000 points (ρ = 0.9, marginal sd 1) about 1, plus
# Gaussian noise of sd 0.5.
function ar1_data(rng; n = 1_000, ρ = 0.9)
    z = zeros(n)
    z[1] = randn(rng)
    for t in 2:n
        z[t] = ρ * z[t - 1] + sqrt(1 - ρ^2) * randn(rng)
    end
    return DataFrame(t = 1:n, y = 1 .+ z .+ 0.5 .* randn(rng, n))
end

# A Poisson GLM with an observation-level iid effect (sd 0.5):
# log μ = 0.5 + 0.3 x + u.
function glm_data(rng, n)
    x = randn(rng, n)
    u = 0.5 .* randn(rng, n)
    y = [poisson_count(rng, exp(0.5 + 0.3 * xi + ui)) for (xi, ui) in zip(x, u)]
    return DataFrame(id = 1:n, x = x, y = y)
end

function main()
    mkpath(DATA)
    CSV.write(joinpath(DATA, "rw2.csv"), rw2_data(StableRNG(20261207)))
    CSV.write(joinpath(DATA, "ar1.csv"), ar1_data(StableRNG(20261208)))
    CSV.write(joinpath(DATA, "glm_1e4.csv"), glm_data(StableRNG(20261209), 10_000))
    CSV.write(joinpath(DATA, "glm_1e5.csv"), glm_data(StableRNG(20261210), 100_000))
    println("wrote ", join(readdir(DATA), ", "), " to ", DATA)
end

main()
