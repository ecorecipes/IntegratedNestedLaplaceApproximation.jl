# Simulated data for the vignettes, with fixed seeds, written as CSV files into
# the directories of the vignettes that use them, so that the Julia and R
# vignettes read identical inputs. Values are rounded to a few decimals, which
# both languages read back as the same doubles. Run from this directory, for
# every vignette or for the ones named:
#   julia --project=. generate_data.jl
#   julia --project=. generate_data.jl 05_predictor_matrix
using CSV, DataFrames, Random

function out(df, dir, file)
    mkpath(dir)
    path = joinpath(dir, file)
    CSV.write(path, df)
    println("wrote ", path)
end

const generators = Dict{String, Function}(
    "05_predictor_matrix" => function ()
        dir = "05_predictor_matrix"
        rng = Xoshiro(20261204)
        # A predictor with two nodes of one iid effect, after R-INLA's
        # vignette "The A-local feature": y_i = 1 + x_i + x_{i-1} + ε_i.
        n = 100
        x = randn(rng, n)
        y = 1 .+ x .+ [0.0; x[1:(n - 1)]] .+ randn(rng, n)
        out(DataFrame(i = 1:n, y = round.(y; digits = 4)), dir, "lagged.csv")
        # A yearly AR(1) series with two missing years, after R-INLA's "A note
        # about values": φ = 0.8, innovations of sd 0.6, observation noise of
        # sd 0.2, around 10.
        years = 2000:2025
        z = zeros(length(years))
        z[1] = 0.6 / sqrt(1 - 0.8^2) * randn(rng)
        for t in 2:length(years)
            z[t] = 0.8 * z[t - 1] + 0.6 * randn(rng)
        end
        level = 10 .+ z .+ 0.2 .* randn(rng, length(years))
        keep = .!in.(years, Ref((2021, 2022)))
        out(DataFrame(year = collect(years)[keep], y = round.(level[keep]; digits = 4)), dir, "years.csv")
        # Factors in a stack, after R-INLA's "Avoiding trouble with factors in
        # inla.stack": y = 3a - b + 2(d - 1) + x + ε for binary a and b, a
        # factor d with levels 0, 1 and 2, x uniform and ε of sd 0.1.
        grid = [(a, b, d) for d in 0:2 for b in 0:1 for a in 0:1]
        a, b, d = first.(grid), getindex.(grid, 2), last.(grid)
        xs = round.(rand(rng, length(grid)); digits = 4)
        ys = 3 .* a .- b .+ 2 .* (d .- 1) .+ xs .+ 0.1 .* randn(rng, length(grid))
        out(DataFrame(a = a, b = b, d = d, x = xs, y = round.(ys; digits = 4)), dir, "factors.csv")
    end,
)

which = isempty(ARGS) ? sort(collect(keys(generators))) : ARGS
for name in which
    haskey(generators, name) || error("no generator for $name")
    generators[name]()
end
