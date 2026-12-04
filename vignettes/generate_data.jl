# Simulate the datasets of the vignettes that use simulated data, with fixed
# seeds, and write them to CSV files in the vignettes' directories, so that
# the Julia and R vignettes read identical inputs. Run from this directory,
# for every vignette or for the ones named:
#   julia --project=. generate_data.jl
#   julia --project=. generate_data.jl 48_multiple_likelihoods
# Continuous values are rounded to a few decimals, which R's reader and
# Julia's read as the same doubles.
using IntegratedNestedLaplaceApproximation: Poisson
using CSV, DataFrames, Random

function out(df, dir, file)
    mkpath(dir)
    path = joinpath(dir, file)
    CSV.write(path, df)
    println("wrote ", path)
end

const generators = Dict(
    # Two responses at each of 100 times: a Gaussian measurement whose mean
    # is a linear predictor η₁ of a covariate and a smooth effect of time,
    # and a count whose log mean is a multiple of the same linear predictor.
    "48_multiple_likelihoods" => function ()
        rng = Xoshiro(20261204)
        n = 100
        t = 1:n
        x = round.(randn(rng, n); digits = 3)
        u = round.(sin.(t ./ 12) .+ 0.5 .* cos.(t ./ 5); digits = 3)
        eta1 = 1.0 .+ 0.5 .* x .+ u
        y1 = round.(eta1 .+ 0.3 .* randn(rng, n); digits = 3)
        y2 = [rand(rng, Poisson(exp(0.5 + 0.8 * e))) for e in eta1]
        out(DataFrame(t = t, x = x, u = u, y1 = y1, y2 = y2), "48_multiple_likelihoods", "joint.csv")
    end,
)

which = isempty(ARGS) ? sort(collect(keys(generators))) : ARGS
unknown = setdiff(which, keys(generators))
isempty(unknown) || error("no generator for ", join(unknown, ", "))
foreach(name -> generators[name](), which)
