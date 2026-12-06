# Simulated data for the vignettes, with fixed seeds, written as CSV files into
# the directories of the vignettes that use them, so that the Julia and R
# vignettes read identical inputs. Values are rounded to a few decimals, which
# both languages read back as the same doubles. Each generator has its own
# seed. Run from this directory, for every vignette or for the ones named:
#   julia --project=. generate_data.jl
#   julia --project=. generate_data.jl 05_predictor_matrix 48_multiple_likelihoods
using IntegratedNestedLaplaceApproximation: Beta, Binomial, Gamma, GeneralizedExtremeValue, GeneralizedPareto,
                                             NegativeBinomial, Poisson, TDist
using CSV, DataFrames, Random
using LinearAlgebra: Symmetric, cholesky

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
    # A smooth function observed with noise, after Sørbye's R-INLA vignette
    # "Scaling IGMRF-models in R-INLA": f(x) = x/t + sin(2π x/t) - 0.5 at
    # x = 0, 1, ..., 100 (t = 101), with noise of sd 0.5.
    "07_scaling_igmrf" => function ()
        rng = Xoshiro(20261204)
        x = 0:100
        f = x ./ 101 .+ sin.(2π .* x ./ 101) .- 0.5
        y = round.(f .+ 0.5 .* randn(rng, length(x)); digits = 4)
        out(DataFrame(x = x, f = round.(f; digits = 6), y = y), "07_scaling_igmrf", "smooth.csv")
    end,
    # Discrete choices among three alternatives by a multinomial logit, after
    # Serafini's R-INLA vignette "Multinomial logit models with INLA": a
    # price for each alternative with a generic coefficient (-1), an income
    # for each individual with alternative-specific coefficients (0, 0.5, 1)
    # and alternative-specific constants (0, 0.5, 1.5), for 1000 individuals.
    "21_ordinal_multinomial" => function ()
        rng = Xoshiro(20261204)
        n = 1000
        price = round.(hcat(2 .+ 0.5 .* randn(rng, n), 3 .+ 0.5 .* randn(rng, n), 4 .+ 0.5 .* randn(rng, n)); digits = 2)
        income = round.(randn(rng, n); digits = 3)
        V = [0.0 0.5 1.5] .- price .+ income .* [0.0 0.5 1.0]
        P = exp.(V) ./ sum(exp.(V); dims = 2)
        choice = [findfirst(>=(rand(rng)), cumsum(P[i, :])) for i in 1:n]
        out(DataFrame(id = 1:n, income = income, price_A = price[:, 1], price_B = price[:, 2], price_C = price[:, 3],
                      choice = ["A", "B", "C"][choice]), "21_ordinal_multinomial", "choices.csv")
    end,
    # Two simulated responses for continuous families. Proportions recorded
    # to two decimals, so that values within 0.005 of 0 or 1 read as exactly 0
    # or 1, from a beta distribution with logit mean -0.5 + 2.5z and precision
    # 3 for 300 units. Daily rainfall in mm, recorded to 0.1 mm, from a Tweedie
    # distribution with log mean 1 + 2x, power 1.6 and dispersion 5 for 400
    # days: a Poisson number of gamma amounts, none on a dry day.
    "22_continuous_families" => function ()
        rng = Xoshiro(20261204)
        m = 300
        z = round.(2 .* rand(rng, m) .- 1; digits = 3)
        mz = 1 ./ (1 .+ exp.(0.5 .- 2.5 .* z))
        cover = [rand(rng, Beta(3u, 3(1 - u))) for u in mz]
        out(DataFrame(z = z, y = round.(cover; digits = 2)), "22_continuous_families", "cover.csv")
        n = 400
        x = round.(rand(rng, n); digits = 3)
        μ = exp.(1 .+ 2 .* x)
        p, φ = 1.6, 5.0
        λ = μ .^ (2 - p) ./ (φ * (2 - p))
        shape, scale = (2 - p) / (p - 1), φ * (p - 1) .* μ .^ (p - 1)
        events = [rand(rng, Poisson(l)) for l in λ]
        y = [k == 0 ? 0.0 : rand(rng, Gamma(k * shape, s)) for (k, s) in zip(events, scale)]
        out(DataFrame(x = x, y = round.(y; digits = 1)), "22_continuous_families", "rain.csv")
    end,
    # Repeated measurements of non-Gaussian markers, after the simulations of
    # Rustand, van Niekerk, Krainski and Rue (2026, ch. 3): 200 subjects
    # measured at times 0, 1, ..., 5, half of them treated, every marker with
    # the book's fixed effects 2 - t - 2 trt + trt t, but for the ordinal
    # marker and the semicontinuous marker's binary part.
    # A Gaussian (residual sd 1), a Poisson and a Bernoulli marker with
    # correlated random intercepts (sds 1, 0.5 and 0.5; correlations 0.8,
    # -0.5 and -0.3); a zero-inflated count, 0 with probability 0.4 and
    # otherwise zero-truncated Poisson; a semicontinuous marker, positive with
    # log odds -1 - t + 0.5 trt + trt t and then log-normal (residual sd 1),
    # the two parts' random intercepts correlated (sds 1 and 0.5, correlation
    # 0.8); a log-normal marker (residual sd 1) left-censored at its 10%
    # quantile, a limit of detection; and an ordinal marker in five classes,
    # of proportional odds with linear predictor 0.1 t + trt and cut-points
    # 0.25, 0.75, 1.25 and 1.75. The random intercepts of the zero-inflated
    # and the censored markers have sd 0.5, the ordinal marker's 1.
    "42_longitudinal_markers" => function ()
        rng = Xoshiro(20261242)
        n, times = 200, 0:5
        id = repeat(1:n; inner = length(times))
        t = repeat(float.(collect(times)), n)
        trt = rand(rng, 0:1, n)[id]
        η = 2 .- t .- 2 .* trt .+ trt .* t
        logistic(x) = 1 / (1 + exp(-x))
        correlated(Σ) = (randn(rng, n, size(Σ, 1)) * cholesky(Symmetric(Σ)).U)[id, :]
        intercepts(sd) = (sd .* randn(rng, n))[id]
        b = correlated([1 0.4 -0.25; 0.4 0.25 -0.075; -0.25 -0.075 0.25])
        y_gauss = round.(η .+ b[:, 1] .+ randn(rng, length(id)); digits = 4)
        y_count = [rand(rng, Poisson(exp(e))) for e in η .+ b[:, 2]]
        y_binary = [Int(rand(rng) < logistic(e)) for e in η .+ b[:, 3]]
        function positive_poisson(λ)
            while true
                y = rand(rng, Poisson(λ))
                y > 0 && return y
            end
        end
        y_zip = [rand(rng) < 0.4 ? 0 : positive_poisson(exp(e)) for e in η .+ intercepts(0.5)]
        a = correlated([1 0.4; 0.4 0.25])
        positive = [Int(rand(rng) < logistic(e)) for e in -1 .- t .+ 0.5 .* trt .+ trt .* t .+ a[:, 1]]
        level = [p == 1 ? round(exp(e + randn(rng)); digits = 4) : missing for (p, e) in zip(positive, η .+ a[:, 2])]
        y = exp.(η .+ intercepts(0.5) .+ randn(rng, length(id)))
        limit = round(sort(y)[length(y) ÷ 10]; digits = 4)
        censored = Int.(y .< limit)
        y_cens = ifelse.(censored .== 1, limit, round.(y; digits = 4))
        α = [0.25, 0.75, 1.25, 1.75]
        y_ord = [1 + count(rand(rng) .> logistic.(α .- e)) for e in 0.1 .* t .+ trt .+ intercepts(1.0)]
        out(DataFrame(; id, time = t, trt, y_gauss, y_count, y_binary, y_zip, positive, level, y_cens, censored, y_ord),
            "42_longitudinal_markers", "markers.csv")
    end,
    # Competing risks and an illness-death model, after the simulations of
    # Rustand, van Niekerk, Krainski and Rue (2026, secs 2.8 and 2.9), with
    # constant hazards. Competing risks: 300 subjects, half of them treated,
    # two causes of hazards 0.5 exp(0.5 trt) and 0.3 exp(-0.5 trt), followed
    # for 4 years. Illness-death: 500 subjects, half of them treated, falling
    # ill at rate 0.5 exp(1.2 trt) and dying healthy at rate 0.3 exp(-0.2 trt)
    # within 4 years, and the ill dying at rate 0.1 exp(-1.5 trt), followed for
    # 4 years after falling ill. Times in years, to 4 decimals.
    "40_competing_risks_multistate" => function ()
        dir = "40_competing_risks_multistate"
        rng = Xoshiro(20261240)
        times(rate) = round.(randexp(rng, length(rate)) ./ rate; digits = 4)
        half(n) = shuffle(rng, [ones(Int, n ÷ 2); zeros(Int, n - n ÷ 2)])
        n = 300
        trt = half(n)
        t1, t2 = times(0.5 .* exp.(0.5 .* trt)), times(0.3 .* exp.(-0.5 .* trt))
        time = min.(t1, t2, 4.0)
        out(DataFrame(id = 1:n, trt = trt, time = time, event1 = Int.(t1 .== time .< 4),
                      event2 = Int.(t2 .== time .< 4)), dir, "competing.csv")
        n = 500
        trt = half(n)
        t12, t13 = times(0.5 .* exp.(1.2 .* trt)), times(0.3 .* exp.(-0.2 .* trt))
        time1 = min.(t12, t13, 4.0)
        ill = Int.(t12 .== time1 .< 4)
        t23 = time1 .+ times(0.1 .* exp.(-1.5 .* trt))
        time2 = [i == 1 ? round(min(t, s + 4); digits = 4) : missing for (i, t, s) in zip(ill, t23, time1)]
        dead2 = [i == 1 ? Int(t < s + 4) : missing for (i, t, s) in zip(ill, t23, time1)]
        out(DataFrame(id = 1:n, trt = trt, time1 = time1, ill = ill, dead1 = Int.(t13 .== time1 .< 4),
                      time2 = time2, dead2 = dead2), dir, "illness_death.csv")
    end,
    # A marker and an event linked by the marker's current value, after the
    # simulations of Rustand, van Niekerk, Krainski and Rue (2026, sec. 4.3):
    # 300 subjects, half of them treated, measured yearly from 0 to 5 years;
    # the marker's linear predictor 1 + b0 + (0.5 + b1) t - 0.5 trt t, with
    # random intercepts and slopes of sds 1 and 0.7 and correlation 0.6, and
    # Gaussian errors of sd 0.5; the hazard 0.05 exp(0.5 eta(t)) of the
    # current value eta(t), the event times found by inverting the cumulative
    # hazard on a grid of step 0.001, censored at 5 years; the measurements at
    # or after the event dropped.
    "43_joint_models" => function ()
        rng = Xoshiro(20261243)
        n, times = 300, 0:5
        trt = shuffle(rng, [ones(Int, n ÷ 2); zeros(Int, n - n ÷ 2)])
        b = randn(rng, n, 2) * cholesky(Symmetric([1 0.42; 0.42 0.49])).U
        η(i, t) = 1 + b[i, 1] + (0.5 + b[i, 2]) * t - 0.5 * trt[i] * t
        grid = 0:0.001:5
        event_time = map(1:n) do i
            H = cumsum(0.05 .* exp.(0.5 .* η.(i, grid))) .* 0.001
            k = findfirst(>=(randexp(rng)), H)
            k === nothing ? Inf : grid[k]
        end
        surv = DataFrame(id = 1:n, time = round.(min.(event_time, 5.0); digits = 4), event = Int.(event_time .< 5),
                         trt = trt)
        long = DataFrame(id = repeat(1:n; inner = length(times)), time = repeat(float.(collect(times)), n))
        long.trt = trt[long.id]
        long.y = round.([η(i, t) for (i, t) in zip(long.id, long.time)] .+ 0.5 .* randn(rng, nrow(long)); digits = 4)
        long = long[long.time .< surv.time[long.id], :]
        out(long, "43_joint_models", "long.csv")
        out(surv, "43_joint_models", "surv.csv")
    end,
    # A function whose smoothness varies, after Faraway's example of
    # non-stationary smoothing: f(x) = sin(2π x³)³ at 100 points of [0, 1],
    # observed with noise of sd 0.2.
    "29_gp_regression" => function ()
        rng = Xoshiro(20261204)
        x = round.(range(0, 1; length = 100); digits = 6)
        f = sin.(2π .* x .^ 3) .^ 3
        y = round.(f .+ 0.2 .* randn(rng, length(x)); digits = 4)
        out(DataFrame(x = x, f = round.(f; digits = 6), y = y), "29_gp_regression", "nonstationary.csv")
    end,
    # A covariate measured with heteroscedastic classical error, after the
    # simulation of Wang, Ryan and Faraway (ch. 10): x ~ N(0, 1), observed as
    # w = x + u with u ~ N(0, 1/d) and d uniform on [0.5, 1.5], and a
    # response y = 1 + 5x + ε with ε ~ N(0, 1).
    "24_measurement_error" => function ()
        rng = Xoshiro(20261205)
        n = 100
        x = round.(randn(rng, n); digits = 4)
        d = round.(0.5 .+ rand(rng, n); digits = 4)
        w = round.(x .+ randn(rng, n) ./ sqrt.(d); digits = 4)
        y = round.(1 .+ 5 .* x .+ randn(rng, n); digits = 4)
        out(DataFrame(y = y, w = w, d = d, x = x), "24_measurement_error", "simulated.csv")
    end,
    # Repeated counts of a population with imperfect detection, after the
    # design of Meehan, Michel and Rue (2020): 72 sites counted three times
    # in each of 9 years. The abundance N is negative binomial with mean
    # λ = exp(2 + 2x1 - 3x2 + x3) and size 3, for site covariates x1 and x2
    # and a year covariate x3, and each count is Binomial(N, p) with
    # logit p = 1 - 2x1 + x4, for a covariate x4 of the site and year.
    "26_nmixture_occupancy" => function ()
        rng = Xoshiro(20261206)
        sites, years = 72, 9
        centred(v) = v .- sum(v) / length(v)
        x1 = round.(centred(rand(rng, sites) .- 0.5); digits = 4)
        x2 = round.(centred(rand(rng, sites) .- 0.5); digits = 4)
        x3 = (collect(1:years) .- 5) ./ 8
        x4 = round.(centred(rand(rng, sites * years) .- 0.5); digits = 4)
        site, year = repeat(1:sites, years), repeat(1:years; inner = sites)
        λ = exp.(2 .+ 2 .* x1[site] .- 3 .* x2[site] .+ x3[year])
        N = [rand(rng, NegativeBinomial(3, 3 / (3 + l))) for l in λ]
        p = 1 ./ (1 .+ exp.(-(1 .- 2 .* x1[site] .+ x4)))
        y = [rand(rng, Binomial(n, q)) for (n, q) in zip(N, p), _ in 1:3]
        out(DataFrame(site = site, year = year, y1 = y[:, 1], y2 = y[:, 2], y3 = y[:, 3], x1 = x1[site],
                      x2 = x2[site], x3 = x3[year], x4 = x4, N = N), "26_nmixture_occupancy", "simulated.csv")
    end,
    # A curve whose wiggliness varies, after the smoothing examples of Wang,
    # Yue and Faraway (2018, ch. 7): f(x) = sin(2π x³)³ at 100 equally spaced
    # points of [0, 1], observed with noise of sd 0.2.
    "27_random_walk_smoothing" => function ()
        rng = Xoshiro(20261207)
        x = round.(range(0, 1; length = 100); digits = 6)
        f = sin.(2π .* x .^ 3) .^ 3
        y = round.(f .+ 0.2 .* randn(rng, length(x)); digits = 4)
        out(DataFrame(x = x, f = round.(f; digits = 6), y = y), "27_random_walk_smoothing", "simulated.csv")
    end,
    # Series for dynamic linear models, after the simulations of Ravishanker,
    # Raman and Soyer (2022, ch. 3): a random walk plus noise (local level)
    # with state and observation variances 0.25 and 0.5; an AR(2) state with
    # φ = (1.5, -0.75) and innovation variance 0.05 around a level 10,
    # observed with noise of variance 1.25 (after a burn-in of 100); and an
    # Ornstein-Uhlenbeck process with mean reversion 0.1 and unit marginal
    # variance at 100 irregular times in [0, 200], around a level 5 and
    # observed with noise of sd 0.3.
    "31_dynamic_linear_models" => function ()
        rng = Xoshiro(20261208)
        n = 200
        x = cumsum(sqrt(0.25) .* randn(rng, n))
        y = x .+ sqrt(0.5) .* randn(rng, n)
        out(DataFrame(t = 1:n, y = round.(y; digits = 4), x = round.(x; digits = 4)), "31_dynamic_linear_models",
            "local_level.csv")
        m, burn = 300, 100
        z = zeros(m + burn)
        for t in 3:(m + burn)
            z[t] = 1.5 * z[t - 1] - 0.75 * z[t - 2] + sqrt(0.05) * randn(rng)
        end
        z = z[(burn + 1):end]
        out(DataFrame(t = 1:m, y = round.(10 .+ z .+ sqrt(1.25) .* randn(rng, m); digits = 4),
                      x = round.(z; digits = 4)), "31_dynamic_linear_models", "ar2.csv")
        times = sort(round.(200 .* rand(rng, 100); digits = 2))
        u = zeros(length(times))
        u[1] = randn(rng)
        for k in 2:length(times)
            ρ = exp(-0.1 * (times[k] - times[k - 1]))
            u[k] = ρ * u[k - 1] + sqrt(1 - ρ^2) * randn(rng)
        end
        out(DataFrame(time = times, y = round.(5 .+ u .+ 0.3 .* randn(rng, length(times)); digits = 4),
                      x = round.(u; digits = 4)), "31_dynamic_linear_models", "irregular.csv")
    end,
    # Returns from a stochastic volatility model with the design of Ravishanker,
    # Raman and Soyer (2022, sec. 10.2): log variance h an AR(1) with mean -2,
    # coefficient 0.9 and innovation variance 0.25, started from its
    # stationary distribution; the returns exp(h/2) times standard normal
    # errors or Student-t errors with 5 degrees of freedom scaled to variance 1.
    "34_stochastic_volatility" => function ()
        rng = Xoshiro(20261209)
        n, ϕ, μ, σ² = 1000, 0.9, -2.0, 0.25
        h = zeros(n)
        h[1] = μ + sqrt(σ² / (1 - ϕ^2)) * randn(rng)
        for t in 2:n
            h[t] = μ + ϕ * (h[t - 1] - μ) + sqrt(σ²) * randn(rng)
        end
        normal = exp.(h ./ 2) .* randn(rng, n)
        student = exp.(h ./ 2) .* sqrt(3 / 5) .* rand(rng, TDist(5), n)
        out(DataFrame(t = 1:n, h = round.(h; digits = 6), normal = round.(normal; digits = 6),
                      student = round.(student; digits = 6)), "34_stochastic_volatility", "simulated.csv")
    end,
    # Fractional Gaussian noise with Hurst exponent 0.8 and variance 1 at 1,000
    # times, exactly: the Cholesky factor of its Toeplitz covariance times
    # standard normal draws.
    "35_long_memory" => function ()
        rng = Xoshiro(20261210)
        n, H = 1000, 0.8
        γ(k) = (abs(k + 1)^(2H) - 2 * abs(k)^(2H) + abs(k - 1)^(2H)) / 2
        x = cholesky(Symmetric([γ(i - j) for i in 1:n, j in 1:n])).L * randn(rng, n)
        out(DataFrame(t = 1:n, y = round.(x; digits = 6)), "35_long_memory", "fgn.csv")
    end,
    # Five Poisson counts with mean 5, as in inlabru's article "Nonlinear model
    # approximation"; and 50 Poisson counts whose log mean is 1 + 2x, for doses
    # x uniform on [0, 1], to be fitted with the slope written as exp(beta).
    "71_nonlinear_predictors" => function ()
        rng = Xoshiro(20261211)
        out(DataFrame(y = rand(rng, Poisson(5.0), 5)), "71_nonlinear_predictors", "counts.csv")
        x = round.(rand(rng, 50); digits = 3)
        out(DataFrame(x = x, y = [rand(rng, Poisson(exp(1 + 2xi))) for xi in x]), "71_nonlinear_predictors",
            "dose.csv")
    end,
    # Block maxima from the GEV, as in Castro-Camilo's tutorial "Blended GEV:
    # a tutorial using R-INLA" (its first example, with a covariate in the
    # spread as in its second): median 1 + 0.4 x1, spread (the difference
    # between the 0.875 and 0.125 quantiles) 0.3 exp(0.2 x2) and tail 0.1. And
    # threshold exceedances from the generalised Pareto, as in Krainski et al.
    # (2019, sec. 6.2.2) without the spatial field: median exp(1 + 2x), tail 0.3.
    "74_extremes" => function ()
        rng = Xoshiro(20261212)
        n = 1000
        x1 = round.(0.5 .* randn(rng, n); digits = 4)
        x2 = round.(randn(rng, n); digits = 4)
        ξ, ℓ = 0.1, p -> -log(p)
        spread = 0.3 .* exp.(0.2 .* x2)
        σ = spread .* ξ ./ (ℓ(0.875)^-ξ - ℓ(0.125)^-ξ)
        μ = (1 .+ 0.4 .* x1) .- σ .* (ℓ(0.5)^-ξ - 1) ./ ξ
        y = [rand(rng, GeneralizedExtremeValue(μi, σi, ξ)) for (μi, σi) in zip(μ, σ)]
        out(DataFrame(x1 = x1, x2 = x2, y = round.(y; digits = 6)), "74_extremes", "maxima.csv")
        x = round.(randn(rng, n); digits = 4)
        ξ = 0.3
        σ = ξ .* exp.(1 .+ 2 .* x) ./ (0.5^-ξ - 1)
        y = [rand(rng, GeneralizedPareto(0.0, σi, ξ)) for σi in σ]
        out(DataFrame(x = x, y = round.(y; sigdigits = 7)), "74_extremes", "exceedances.csv")
    end,
    # As in Rue's R-INLA vignette "User defined integration points": an AR(1)
    # series with correlation 0.9 at 100 times, standardised, observed with
    # noise of sd 0.1; and 50 observations of 1 + x + noise of sd 0.2.
    "80_integration_strategies" => function ()
        rng = Xoshiro(20261213)
        n, ρ = 100, 0.9
        x = zeros(n)
        x[1] = randn(rng) / sqrt(1 - ρ^2)
        for t in 2:n
            x[t] = ρ * x[t - 1] + randn(rng)
        end
        x = (x .- sum(x) / n) ./ sqrt(sum(abs2, x .- sum(x) / n) / (n - 1))
        y = x .+ 0.1 .* randn(rng, n)
        out(DataFrame(time = 1:n, x = round.(x; digits = 6), y = round.(y; digits = 6)), "80_integration_strategies",
            "ar1.csv")
        x = round.(randn(rng, 50); digits = 4)
        out(DataFrame(x = x, y = round.(1 .+ x .+ 0.2 .* randn(rng, 50); digits = 4)), "80_integration_strategies",
            "regression.csv")
    end,
    # Counts less dispersed than the Poisson's, from the Conway-Maxwell-Poisson
    # P(y) ∝ (μ^y / y!)^ν with log μ = 1.2 + 0.4x - 0.5z + u_g and ν = 2.5, for
    # 300 units in 30 groups with group effects of sd 0.3 (drawn by inverting
    # the distribution function on 0, ..., 200); and counts more dispersed,
    # from the negative binomial with size 3 and mean μ, for the same units.
    "77_custom_likelihood" => function ()
        rng = Xoshiro(20261277)
        n = 300
        x = round.(randn(rng, n); digits = 4)
        z = rand(rng, 0:1, n)
        g = mod1.(1:n, 30)
        u = 0.3 .* randn(rng, 30)
        η = 1.2 .+ 0.4 .* x .- 0.5 .* z .+ u[g]
        log_factorial = cumsum([0.0; log.(1:200)])
        function compoisson(logμ, ν)
            logp = ν .* ((0:200) .* logμ .- log_factorial)
            p = cumsum(exp.(logp .- maximum(logp)))
            return findfirst(>=(rand(rng) * p[end]), p) - 1
        end
        out(DataFrame(x = x, z = z, g = g, y = [compoisson(e, 2.5) for e in η]), "77_custom_likelihood",
            "counts.csv")
        out(DataFrame(x = x, z = z, g = g, y = [rand(rng, NegativeBinomial(3, 3 / (3 + exp(e)))) for e in η]),
            "77_custom_likelihood", "overdispersed.csv")
    end,
)

which = isempty(ARGS) ? sort(collect(keys(generators))) : ARGS
unknown = setdiff(which, keys(generators))
isempty(unknown) || error("no generator for ", join(unknown, ", "))
foreach(name -> generators[name](), which)
