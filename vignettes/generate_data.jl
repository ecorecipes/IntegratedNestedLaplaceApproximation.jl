# Simulated data for the vignettes, with fixed seeds, written as CSV files into
# the directories of the vignettes that use them, so that the Julia and R
# vignettes read identical inputs. Values are rounded to a few decimals, which
# both languages read back as the same doubles. Each generator has its own
# seed. Run from this directory, for every vignette or for the ones named:
#   julia --project=. generate_data.jl
#   julia --project=. generate_data.jl 05_predictor_matrix 48_multiple_likelihoods
using IntegratedNestedLaplaceApproximation: Beta, Binomial, Gamma, GeneralizedExtremeValue, GeneralizedPareto,
                                             NegativeBinomial, Poisson, TDist, matern_cov, mesh_2d, spde2_matern,
                                             spde_sample, basis, INLACompat, Polygon, barrier_fem, barrier_q,
                                             qsample, MeshEvaluator, evaluate_field
using CSV, DataFrames, LinearAlgebra, Random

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
    # Three Gaussian responses from a linear model of coregionalisation,
    # after Krainski et al. (2019, section 3.1): 99, 100 and 101 locations
    # uniform on [0, 10] x [0, 5], three independent Matern fields (nu = 1) of
    # ranges 4, 3 and 2 and variances 0.5, 0.4 and 0.3 at all the locations,
    # and y1 = -5 + z1 + e1, y2 = 3 + 0.7 z1 + z2 + e2,
    # y3 = 10 + 0.5 z1 - 0.5 z2 + z3 + e3, with noise of sd 0.3, 0.2 and 0.15.
    # The fields' values are kept, to compare with their estimates.
    "50_coregionalisation" => function ()
        rng = Xoshiro(20261204)
        counts = (99, 100, 101)
        n = sum(counts)
        sx = round.(10 .* rand(rng, n); digits = 4)
        sy = round.(5 .* rand(rng, n); digits = 4)
        distance = [hypot(sx[i] - sx[j], sy[i] - sy[j]) for i in 1:n, j in 1:n]
        correlation(range) = reshape(matern_cov(1, sqrt(8) / range, vec(distance); d = 2, corr = true), n, n)
        field(range, variance) = cholesky(Symmetric(variance .* correlation(range))).L * randn(rng, n)
        z1, z2, z3 = field(4, 0.5), field(3, 0.4), field(2, 0.3)
        outcome = reduce(vcat, [fill(k, c) for (k, c) in enumerate(counts)])
        mean = [k == 1 ? -5 + z1[i] : k == 2 ? 3 + 0.7z1[i] + z2[i] : 10 + 0.5z1[i] - 0.5z2[i] + z3[i]
                for (i, k) in enumerate(outcome)]
        sd = (0.3, 0.2, 0.15)
        value = mean .+ [sd[k] for k in outcome] .* randn(rng, n)
        out(DataFrame(outcome = outcome, sx = sx, sy = sy, value = round.(value; digits = 4), z1 = round.(z1; digits = 4),
                      z2 = round.(z2; digits = 4), z3 = round.(z3; digits = 4)), "50_coregionalisation", "coregional.csv")
    end,
    # Compositions of three parts from the logistic-normal distribution with
    # Dirichlet covariance, after Martinez-Minaya's R-INLA vignette: for 1000
    # units with x uniform on [-0.5, 0.5], the additive log-ratios
    # log(y1/y3) and log(y2/y3) are normal with means -1 + 3x and -1 + 5x,
    # variances 0.5 + 0.1 and 0.4 + 0.1 and covariance 0.1. The parts are
    # recorded to six decimals.
    "51_compositional" => function ()
        rng = Xoshiro(20261204)
        n = 1000
        x = round.(rand(rng, n) .- 0.5; digits = 4)
        L = cholesky([0.6 0.1; 0.1 0.5]).L
        alr = reduce(vcat, [([-1 + 3xi, -1 + 5xi] .+ L * randn(rng, 2))' for xi in x])
        parts = [exp.(alr) ones(n)]
        parts ./= sum(parts; dims = 2)
        out(DataFrame(x = x, y1 = round.(parts[:, 1]; digits = 6), y2 = round.(parts[:, 2]; digits = 6),
                      y3 = round.(parts[:, 3]; digits = 6)), "51_compositional", "compositions.csv")
    end,
    # Two simulated series for dynamic regression. An AR(1) process with two
    # covariates in its state equation, as R-INLA's ar1c defines it, observed
    # with noise, after Ravishanker, Raman and Soyer (2022, section 5.4):
    # x_t = 0.6 x_{t-1} + 2 z_{t-1,1} - 0.75 z_{t-1,2} + w_t, w_t of variance
    # 0.1, y_t = x_t + v_t, v_t of variance 0.5, for 500 times after a burn-in
    # of 100, the covariates standard normal. And a regression whose
    # coefficient follows a random walk: y_t = 1 + beta_t x_t + e_t, beta_1 =
    # 1, steps of sd 0.05, e_t of sd 0.3, for 200 times, x standard normal.
    "32_dynamic_regression" => function ()
        rng = Xoshiro(20261204)
        n, burn = 500, 100
        z = round.(randn(rng, n + burn, 2); digits = 4)
        x = zeros(n + burn)
        for t in 2:(n + burn)
            x[t] = 0.6 * x[t - 1] + 2 * z[t - 1, 1] - 0.75 * z[t - 1, 2] + sqrt(0.1) * randn(rng)
        end
        y = x .+ sqrt(0.5) .* randn(rng, n + burn)
        keep = (burn + 1):(n + burn)
        out(DataFrame(t = 1:n, y = round.(y[keep]; digits = 4), z1 = z[keep, 1], z2 = z[keep, 2]),
            "32_dynamic_regression", "ar1c.csv")
        m = 200
        xs = round.(randn(rng, m); digits = 3)
        beta = 1 .+ [0.0; cumsum(0.05 .* randn(rng, m - 1))]
        ys = 1 .+ beta .* xs .+ 0.3 .* randn(rng, m)
        out(DataFrame(t = 1:m, x = xs, y = round.(ys; digits = 4), beta = round.(beta; digits = 4)),
            "32_dynamic_regression", "dynamic.csv")
    end,
    # A non-stationary field after Krainski et al. (2019, section 5.1): on the
    # mesh of the rectangle (0, 10) x (0, 5) that fmesher builds (INLACompat's
    # mesh_2d reproduces it), log sigma = theta1 and log range = theta2 +
    # theta3 (x - 5) / 10 (nu = 1, so that the nominal sigma and range are 1
    # at theta = 0), at theta = (-1, 0, 1). The field at the mesh's nodes, and
    # at 200 uniform points.
    "59_nonstationary_spde" => function ()
        rng = Xoshiro(20261204)
        domain = [0.0 0.0; 10.0 0.0; 10.0 5.0; 0.0 5.0; 0.0 0.0]
        mesh = mesh_2d(; domain, cutoff = 0.1, max_edge = [0.3, 1], offset = [0.5, 1.5], numerics = INLACompat())
        n = size(mesh.vertices, 1)
        logkappa0 = log(8) / 2
        logtau0 = -log(4π) / 2 - logkappa0
        b = (mesh.vertices[:, 1] .- 5) ./ 10
        spde = spde2_matern(mesh; B_tau = [fill(logtau0, n) fill(-1.0, n) ones(n) b],
                            B_kappa = [fill(logkappa0, n) zeros(n) fill(-1.0, n) -b])
        field = vec(spde_sample(rng, spde, [-1.0, 0.0, 1.0]))
        out(DataFrame(x = mesh.vertices[:, 1], y = mesh.vertices[:, 2], field = round.(field; digits = 8)),
            "59_nonstationary_spde", "nodes.csv")
        loc = round.([10 .* rand(rng, 200) 5 .* rand(rng, 200)]; digits = 6)
        out(DataFrame(x = loc[:, 1], y = loc[:, 2], field = round.(basis(mesh, loc) * field; digits = 8)),
            "59_nonstationary_spde", "points.csv")
    end,
    # Misaligned exposure and health data, after the design of Cameletti,
    # Gomez-Rubio and Blangiardo (2019): on a 6 km grid over the counties of
    # North Carolina (counties.csv, written by export_data.R), an exposure
    # 10 + xi(s), xi a Matern field (nu = 1) of variance 0.5 and range 150 km;
    # the true exposure of a county, the mean of its grid points; 100
    # monitoring stations at grid points drawn at random, measuring the
    # exposure with errors of variance 0.1; and counts in the counties,
    # Poisson with mean 100 exp(-2 + log(1.25) x + v), v of variance 0.05.
    "62_change_of_support" => function ()
        rng = Xoshiro(20261204)
        dir = "62_change_of_support"
        vertices = CSV.read(joinpath(dir, "counties.csv"), DataFrame)
        polygons = [Polygon([Matrix{Float64}(r[:, [:x, :y]]) for r in groupby(c, [:polygon, :ring])])
                    for c in groupby(vertices, :county; sort = true)]
        xs = (floor(minimum(vertices.x) / 6) * 6 + 3):6:maximum(vertices.x)
        ys = (floor(minimum(vertices.y) / 6) * 6 + 3):6:maximum(vertices.y)
        grid = [(x, y) for y in ys for x in xs]
        county = [something(findfirst(p -> point in p, polygons), 0) for point in grid]
        keep = county .> 0
        grid, county = grid[keep], county[keep]
        n = length(grid)
        distance = [hypot(grid[i][1] - grid[j][1], grid[i][2] - grid[j][2]) for i in 1:n, j in 1:n]
        Σ = 0.5 .* reshape(matern_cov(1, sqrt(8) / 150, vec(distance); d = 2, corr = true), n, n)
        exposure = 10 .+ cholesky(Symmetric(Σ)).L * randn(rng, n)
        true_exposure = [sum(exposure[county .== k]) / count(county .== k) for k in eachindex(polygons)]
        sites = sort(randperm(rng, n)[1:100])
        measured = exposure[sites] .+ sqrt(0.1) .* randn(rng, 100)
        out(DataFrame(station = 1:100, x = first.(grid[sites]), y = last.(grid[sites]),
                      exposure = round.(measured; digits = 4)), dir, "stations.csv")
        rate = exp.(-2 .+ log(1.25) .* true_exposure .+ sqrt(0.05) .* randn(rng, length(polygons)))
        cases = [rand(rng, Poisson(100 * r)) for r in rate]
        out(DataFrame(county = eachindex(polygons), y = cases, E = 100, true_exposure = round.(true_exposure; digits = 4),
                      grid_points = [count(county .== k) for k in eachindex(polygons)]), dir, "cases.csv")
    end,
    # A field with a physical barrier, after Bakka's "Simulation and inference
    # with the Barrier model" (BTopic103): on the square (0, 10)^2, a wall 0.5
    # wide along y = 5 with an opening 0.2 wide in the middle; on the mesh
    # that fmesher builds with the wall as interior lines (INLACompat's
    # mesh_2d reproduces it), the Barrier model with range 3 (0.3 in the wall)
    # and standard deviation 1. Observations with noise of standard deviation
    # 0.2 at uniform points of (2, 8)^2 outside the wall, and the field on a
    # 61 x 61 lattice of (2, 8)^2.
    "58_barrier" => function ()
        rng = Xoshiro(20261204)
        dir = "58_barrier"
        wall = Polygon([[-1.0 4.75; 4.9 4.75; 4.9 5.25; -1.0 5.25; -1.0 4.75],
                        [5.1 4.75; 11.0 4.75; 11.0 5.25; 5.1 5.25; 5.1 4.75]])
        mesh = mesh_2d([0.0 0.0; 10.0 0.0; 0.0 10.0; 10.0 10.0]; interior = wall, max_edge = 0.4, offset = 1,
                       numerics = INLACompat())
        centroid(t) = Tuple(sum(mesh.vertices[mesh.triangles[t, :], 1:2]; dims = 1) ./ 3)
        barrier = findall(t -> centroid(t) in wall, axes(mesh.triangles, 1))
        field = vec(qsample(1, barrier_q(barrier_fem(mesh, barrier), [3.0, 0.3]); rng))
        lattice = MeshEvaluator(mesh; xlim = (2, 8), ylim = (2, 8), dims = (61, 61))
        values = evaluate_field(lattice, field)
        out(DataFrame(x = repeat(lattice.lattice.x, outer = 61), y = repeat(lattice.lattice.y, inner = 61),
                      field = round.(vec(values); digits = 6)), dir, "truth.csv")
        loc = 2 .+ 6 .* rand(rng, 500, 2)
        loc = round.(loc[[!((x, y) in wall) for (x, y) in eachrow(loc)], :]; digits = 6)
        y = basis(mesh, loc) * field .+ 0.2 .* randn(rng, size(loc, 1))
        out(DataFrame(x = loc[:, 1], y = loc[:, 2], value = round.(y; digits = 6)), dir, "points.csv")
    end,
    # Spatially varying coefficients, after Gelfand et al. (2003): at 400
    # sites drawn uniformly on the square (0, 10)^2, a response
    # 2 + w0(s) + (1 + w1(s)) x + noise, with x standard normal, w0 and w1
    # independent Matern fields (nu = 1) of standard deviations 1 and 0.5 and
    # ranges 4 and 6, and noise of standard deviation 0.3. The fields, drawn
    # jointly at the sites and on a 41 x 41 lattice of the square, are written
    # on the lattice for the maps.
    "60_spatially_varying_coefficients" => function ()
        rng = Xoshiro(20261204)
        dir = "60_spatially_varying_coefficients"
        n = 400
        sites = 10 .* rand(rng, n, 2)
        lattice = [(x, y) for y in 0:0.25:10 for x in 0:0.25:10]
        locations = vcat([(sites[i, 1], sites[i, 2]) for i in 1:n], lattice)
        m = length(locations)
        distance = vec([hypot(a[1] - b[1], a[2] - b[2]) for a in locations, b in locations])
        field(sd, range) = sd .* (cholesky(Symmetric(reshape(matern_cov(1, sqrt(8) / range, distance; d = 2, corr = true),
                                                             m, m))).L * randn(rng, m))
        w0, w1 = field(1.0, 4.0), field(0.5, 6.0)
        x = randn(rng, n)
        y = 2 .+ w0[1:n] .+ (1 .+ w1[1:n]) .* x .+ 0.3 .* randn(rng, n)
        out(DataFrame(sx = round.(sites[:, 1]; digits = 6), sy = round.(sites[:, 2]; digits = 6), x = round.(x; digits = 6),
                      y = round.(y; digits = 6)), dir, "svc.csv")
        out(DataFrame(sx = first.(lattice), sy = last.(lattice), w0 = round.(w0[(n + 1):end]; digits = 6),
                      w1 = round.(w1[(n + 1):end]; digits = 6)), dir, "svc_truth.csv")
    end,
    # Preferential sampling, after Krainski et al. (2019, sections 4.1 and
    # 4.3): on the square (0, 3)^2, a log-Gaussian Cox process with log
    # intensity 3 + S(s), S a Matern field (nu = 1) of variance 0.2 and range
    # 1.2, simulated by thinning a Poisson process of rate exp(3 + 4 sd(S));
    # at its points, marks 10 + S(s) / (-2) with noise of precision 16. The
    # field, drawn jointly at the candidate points and on a 31 x 31 lattice
    # of the square, is written on the lattice for the maps.
    "61_preferential_sampling" => function ()
        rng = Xoshiro(20261204)
        dir = "61_preferential_sampling"
        beta0, variance, range = 3.0, 0.2, 1.2
        rate = exp(beta0 + 4 * sqrt(variance))
        n = rand(rng, Poisson(9 * rate))
        candidates = 3 .* rand(rng, n, 2)
        lattice = [(x, y) for y in 0:0.1:3 for x in 0:0.1:3]
        locations = vcat([(candidates[i, 1], candidates[i, 2]) for i in 1:n], lattice)
        m = length(locations)
        distance = [hypot(a[1] - b[1], a[2] - b[2]) for a in locations, b in locations]
        Σ = variance .* reshape(matern_cov(1, sqrt(8) / range, vec(distance); d = 2, corr = true), m, m)
        S = cholesky(Symmetric(Σ)).L * randn(rng, m)
        keep = rand(rng, n) .< exp.(beta0 .+ S[1:n]) ./ rate
        marks = 10 .+ S[1:n][keep] ./ -2 .+ randn(rng, count(keep)) ./ 4
        out(DataFrame(x = round.(candidates[keep, 1]; digits = 6), y = round.(candidates[keep, 2]; digits = 6),
                      value = round.(marks; digits = 6)), dir, "points.csv")
        out(DataFrame(x = first.(lattice), y = last.(lattice), field = round.(S[(n + 1):end]; digits = 6)), dir,
            "field.csv")
    end,
    # Sparse binary data for the variational Bayes correction, after Fong,
    # Rue and Wakefield (2010): 60 groups of 3 binary outcomes with
    # logit P(y = 1) = -1 + x + u_j, x standard normal and the groups'
    # effects u_j normal with standard deviation 1.5.
    "81_compact_mode_vb" => function ()
        rng = Xoshiro(20261204)
        groups, per_group = 60, 3
        group = repeat(1:groups; inner = per_group)
        u = 1.5 .* randn(rng, groups)
        x = round.(randn(rng, groups * per_group); digits = 4)
        p = 1 ./ (1 .+ exp.(-(-1 .+ x .+ u[group])))
        y = Int.(rand(rng, groups * per_group) .< p)
        out(DataFrame(group = group, x = x, y = y), "81_compact_mode_vb", "sparse.csv")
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
    # A log-Gaussian Cox process with a covariate, after Krainski et al. (2019,
    # sections 4.1.2 and 4.2.1): on the square (0, 3)^2, log intensity
    # 3 - 0.5 f(s) + S(s), with the covariate f(s) = cos(s1) - sin(s2 - 2) and S
    # a Matern field (nu = 1) of variance 0.2 and range 1.2, simulated by
    # thinning a Poisson process of rate exp(3 + 0.5 * 1.85 + 4 sd(S)) (f > -1.85
    # on the square). The field and the log intensity, drawn jointly at the
    # candidate points and on a 31 x 31 lattice of the square, are written on
    # the lattice for the maps.
    "72_lgcp_dual_mesh" => function ()
        rng = Xoshiro(20261272)
        dir = "72_lgcp_dual_mesh"
        beta0, beta1, variance, range = 3.0, -0.5, 0.2, 1.2
        covariate(x, y) = cos(x) - sin(y - 2)
        rate = exp(beta0 - beta1 * 1.85 + 4 * sqrt(variance))
        n = rand(rng, Poisson(9 * rate))
        candidates = 3 .* rand(rng, n, 2)
        lattice = [(x, y) for y in 0:0.1:3 for x in 0:0.1:3]
        locations = vcat([(candidates[i, 1], candidates[i, 2]) for i in 1:n], lattice)
        m = length(locations)
        distance = [hypot(a[1] - b[1], a[2] - b[2]) for a in locations, b in locations]
        Σ = variance .* reshape(matern_cov(1, sqrt(8) / range, vec(distance); d = 2, corr = true), m, m)
        S = cholesky(Symmetric(Σ)).L * randn(rng, m)
        eta = [beta0 + beta1 * covariate(x, y) for (x, y) in locations] .+ S
        keep = rand(rng, n) .< exp.(eta[1:n]) ./ rate
        out(DataFrame(x = round.(candidates[keep, 1]; digits = 6), y = round.(candidates[keep, 2]; digits = 6)),
            dir, "points.csv")
        out(DataFrame(x = first.(lattice), y = last.(lattice), field = round.(S[(n + 1):end]; digits = 6),
                      log_intensity = round.(eta[(n + 1):end]; digits = 6)), dir, "lattice.csv")
    end,
    # Threshold exceedances at 200 sites of the unit square, after Krainski
    # et al. (2019, sec. 6.2.2): generalised Pareto with tail ξ = 0.3 and
    # median exp(η), η = 1 + 2x + u(s), for a standard normal covariate x
    # and a Matérn field u (ν = 1) of range 0.7 and standard deviation 2.
    # Unlike the book's, the field is the same for the 10 exceedances of a
    # site. It is also written on a lattice of the square, for the maps.
    "75_spatial_extremes" => function ()
        rng = Xoshiro(20261275)
        dir = "75_spatial_extremes"
        n, m = 200, 10
        beta0, beta1, sigma, range, xi, alpha = 1.0, 2.0, 2.0, 0.7, 0.3, 0.5
        sites = round.(rand(rng, n, 2); digits = 6)
        lattice = [(x, y) for y in 0:0.025:1 for x in 0:0.025:1]
        locations = vcat([(sites[i, 1], sites[i, 2]) for i in 1:n], lattice)
        k = length(locations)
        distance = [hypot(a[1] - b[1], a[2] - b[2]) for a in locations, b in locations]
        Σ = sigma^2 .* reshape(matern_cov(1, sqrt(8) / range, vec(distance); d = 2, corr = true), k, k)
        u = round.(cholesky(Symmetric(Σ)).L * randn(rng, k); digits = 6)
        site = repeat(1:n; outer = m)
        x = round.(randn(rng, n * m); digits = 6)
        q = exp.(beta0 .+ beta1 .* x .+ u[site])
        scale = xi .* q ./ ((1 - alpha)^(-xi) - 1)
        y = [rand(rng, GeneralizedPareto(0.0, s, xi)) for s in scale]
        out(DataFrame(site = site, s1 = sites[site, 1], s2 = sites[site, 2], x = x, y = round.(y; sigdigits = 8)),
            dir, "exceedances.csv")
        out(DataFrame(s1 = first.(lattice), s2 = last.(lattice), field = u[(n + 1):end]), dir, "lattice.csv")
    end,
)

which = isempty(ARGS) ? sort(collect(keys(generators))) : ARGS
unknown = setdiff(which, keys(generators))
isempty(unknown) || error("no generator for ", join(unknown, ", "))
foreach(name -> generators[name](), which)
