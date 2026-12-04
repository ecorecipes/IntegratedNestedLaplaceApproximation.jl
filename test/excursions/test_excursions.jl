using IntegratedNestedLaplaceApproximation: precision_sequence, covariance_sequence, nested_probabilities,
    excursion_function, fit_vector, method_configurations, configuration_gaussian, laplace_gaussian
using DataFrames: DataFrame
using Distributions: ccdf
using QuadGK: gauss, quadgk

# Excursion sets, contour maps and Gaussian integrals (src/excursions): exact
# checks where the probabilities are products of marginal probabilities,
# one-dimensional integrals or a Gaussian Markov chain's recursion, and the
# excursions package's results on its published examples
# (test/reference/R/excursions.R), within Monte Carlo error.

# P(a ≤ x ≤ b) for x ~ N(μ, Q⁻¹) with a tridiagonal Q, by the Markov chain's
# recursion on Gauss–Legendre grids (infinite limits cut at 12 sds).
function chain_probability(μ, Q, a, b; points = 160)
    n = length(μ)
    σ = sqrt.(diag(inv(Matrix(Q))))
    lo, hi = max.(a, μ .- 12σ), min.(b, μ .+ 12σ)
    any(lo .>= hi) && return 0.0
    t, w = gauss(points)
    grid(k) = ((hi[k] - lo[k]) / 2 .* t .+ (hi[k] + lo[k]) / 2 .- μ[k], (hi[k] - lo[k]) / 2 .* w)
    z, wz = grid(1)
    v = wz .* exp.(-Q[1, 1] / 2 .* z .^ 2)
    logscale = 0.0
    for k in 1:(n - 1)
        zn, wn = grid(k + 1)
        v = (exp.(-Q[k, k + 1] .* (z * zn'))' * v) .* wn .* exp.(-Q[k + 1, k + 1] / 2 .* zn .^ 2)
        logscale += log(sum(v))
        v ./= sum(v)
        z = zn
    end
    return exp(logscale + log(sum(v)) + logdet(Matrix(Q)) / 2 - n / 2 * log(2π))
end

# The nested probabilities of a family, exactly: the first k nodes of
# `order` within their limits, the others free.
function chain_nested(μ, Q, a, b, order)
    n = length(μ)
    return map(1:length(order)) do k
        lo, hi = fill(-Inf, n), fill(Inf, n)
        lo[order[1:k]], hi[order[1:k]] = a[order[1:k]], b[order[1:k]]
        chain_probability(μ, Q, lo, hi)
    end
end

# A Gaussian Markov chain whose marginal probabilities of exceeding 0.5 are
# distinct and not monotone along the chain.
chain_mean() = [-0.8, 0.3, 1.1, 0.9, 1.6, 0.2, -0.4, 0.7, 1.3, 2.0, -1.2, 0.5]
chain_precision() = SymTridiagonal(fill(2.2, 12), fill(-0.9, 11))

# Within five Monte Carlo standard errors.
within_se(ours, exact, se) = all(abs.(ours .- exact) .<= 5 .* se .+ 1e-7)

@testset "sequential Gaussian integration" begin
    # Independent nodes: every importance weight is the product of the
    # marginal probabilities, so the integrals are exact.
    μ = [0.0, 1.0, 2.0, -0.5]
    r = gaussian_probability(Xoshiro(1), μ, sparse(1.0I, 4, 4), [0.0, -1.0, 1.0, -Inf], [Inf, 1.5, Inf, 0.0];
                             n_iter = 100)
    p = [ccdf(Normal(), 0.0), cdf(Normal(1, 1), 1.5) - cdf(Normal(1, 1), -1.0), ccdf(Normal(2, 1), 1.0),
         cdf(Normal(-0.5, 1), 0.0)]
    @test r.probabilities ≈ cumprod(p) rtol = 1e-13
    @test isapprox(r.probability, prod(p); rtol = 1e-13) && r.order == 1:4 && all(<(1e-6), r.errors)
    # nodes without limits are integrated out; the others in a given order
    r = gaussian_probability(Xoshiro(1), μ, sparse(1.0I, 4, 4), [0.0, -Inf, 1.0, -Inf], [Inf, Inf, Inf, 0.0];
                             order = [4, 1])
    @test r.order == [4, 1] && isapprox(r.probabilities, [p[4], p[4] * p[1]]; rtol = 1e-13)
    @test gaussian_probability(μ, sparse(1.0I, 4, 4), -Inf, Inf).probability == 1

    # A Gaussian Markov chain against its recursion, in an order that is not
    # the chain's.
    μ, Q = chain_mean(), chain_precision()
    order = [10, 5, 3, 9, 4, 2, 8, 12, 6, 1, 7, 11]
    a, b = fill(0.0, 12), fill(Inf, 12)
    g = precision_sequence(μ, sparse(Q), order)
    P, E = nested_probabilities(Xoshiro(2), g, a[order], b[order]; n_iter = 20_000)
    exact = chain_nested(μ, Q, a, b, order)
    @test within_se(P, exact, E) && maximum(E) < 0.005
    # the dense covariance's factor, in the same order
    Σ = inv(Matrix(Q))
    P2, E2 = nested_probabilities(Xoshiro(2), covariance_sequence(μ[order], Σ[order, order]), a[order], b[order];
                                  n_iter = 20_000)
    @test within_se(P2, exact, E2)
    # two-sided limits, integrated in a fill-reducing order
    lo, hi = μ .- 0.8, μ .+ 1.0
    r = gaussian_probability(Xoshiro(3), μ, sparse(Q), lo, hi; order = :sparsity, n_iter = 20_000)
    @test abs(r.probability - chain_probability(μ, Q, lo, hi)) <= 5r.error && sort(r.order) == 1:12
    # lim: the integration stops once the probability is surely below it
    r = gaussian_probability(Xoshiro(3), μ, sparse(Q), 0.0, Inf; order, lim = 0.5, n_iter = 2_000)
    stop = findlast(isfinite, r.probabilities)
    @test r.probability == 0 && r.probabilities[1] > 0.5 && r.probabilities[stop] < 0.5 && stop < 12

    # Equicorrelated nodes (a dense precision): a one-dimensional integral.
    ρ, σ = 0.6, 1.3
    μ = [0.4, 1.1, -0.2, 0.8, 1.5, 0.1]
    n = length(μ)
    Σ = σ^2 .* ((1 - ρ) .* I(n) .+ ρ)
    exact = [quadgk(z -> pdf(Normal(), z) *
                         prod(cdf(Normal(), (μ[i] + σ * sqrt(ρ) * z) / (σ * sqrt(1 - ρ))) for i in 1:k),
                    -Inf, Inf; rtol = 1e-12)[1] for k in 1:n]
    P, E = nested_probabilities(Xoshiro(4), precision_sequence(μ, sparse(inv(Σ)), 1:n), zeros(n), fill(Inf, n);
                                n_iter = 20_000)
    @test within_se(P, exact, E)
    P, E = nested_probabilities(Xoshiro(4), covariance_sequence(μ, Σ), zeros(n), fill(Inf, n); n_iter = 20_000)
    @test within_se(P, exact, E)
    # A semidefinite covariance: the second node is the first, a point mass
    # given it.
    P, E = nested_probabilities(Xoshiro(5), covariance_sequence([0.0, 0.0], ones(2, 2)), [0.0, 0.5], [Inf, Inf];
                                n_iter = 20_000)
    @test P[1] ≈ 0.5 && within_se(P[2], ccdf(Normal(), 0.5), E[2])
    # Each batch of samples draws from its own generator, seeded from the
    # one given, so a seed gives the same result whatever the threads.
    @test nested_probabilities(Xoshiro(6), g, zeros(12), fill(Inf, 12); n_iter = 500) ==
          nested_probabilities(Xoshiro(6), g, zeros(12), fill(Inf, 12); n_iter = 500)
end

@testset "excursion sets of Gaussian models" begin
    # Independent nodes: the excursion functions are products of the
    # marginal probabilities, in decreasing order.
    μ = [2.0, 1.0, 0.5, -0.5, 1.5]
    Q = sparse(1.0I, 5, 5)
    up = ccdf.(Normal.(μ, 1), 0.0)
    family(p) = (F = zeros(length(p)); o = sortperm(p; rev = true); F[o] = cumprod(p[o]); F)
    ex = excursions(Xoshiro(1), μ, Q; u = 0, alpha = 0.5, F_limit = 1, n_iter = 100)
    @test isapprox(ex.F, family(up); rtol = 1e-12) && ex.rho ≈ up && ex.variance ≈ ones(5)
    @test ex.E == (ex.F .>= 0.5) && ex.M == [1, 1, 1, -1, 1] && ex.G == [1, 1, 1, 0, 1] && ex.nodes == 1:5
    ex = excursions(Xoshiro(1), μ, Q; u = 0, type = :below, alpha = 0.5, F_limit = 1, n_iter = 100)
    @test isapprox(ex.F, family(1 .- up); rtol = 1e-12) && ex.M == [-1, -1, -1, 0, -1] && ex.E == [0, 0, 0, 1, 0]
    # contour avoiding sets, each node on the side of its mean (R's types:
    # ">", "<", "!=" and "=")
    side = max.(up, 1 .- up)
    avoid = excursions(Xoshiro(1), μ, Q; u = 0, type = "!=", alpha = 0.5, F_limit = 1, n_iter = 100)
    @test avoid.type == :avoiding && avoid.rho ≈ side && avoid.E == (avoid.F .>= 0.5) && avoid.M == [1, 1, -1, -1, 1]
    # nodes 3 and 4 have the same probability, so they join the family together
    F = family(side)
    F[[3, 4]] .= side[1] * side[5] * side[2] * side[3]^2
    @test avoid.F ≈ F rtol = 1e-12
    # the contour credible region: the complement of the avoiding set
    contour = excursions(Xoshiro(1), μ, Q; u = 0, type = "=", alpha = 0.5, F_limit = 1, n_iter = 100)
    @test contour.type == :contour && contour.F ≈ 1 .- avoid.F && contour.E == .!avoid.E && contour.M == avoid.M
    # F where it is at least 1 - F_limit (alpha by default); nodes not analysed
    ex = excursions(Xoshiro(1), μ, Q; u = 0, alpha = 0.3, n_iter = 100)
    @test isnan.(ex.F) == [false, false, true, true, false] && ex.F[[1, 2, 5]] ≈ family(up)[[1, 2, 5]]
    ex = excursions(Xoshiro(1), μ, Q; u = 0, alpha = 0.5, F_limit = 1, nodes = [5, 3, 1], n_iter = 100)
    @test ex.nodes == [1, 3, 5] && isnan(ex.F[2]) && isnan(ex.F[4]) && ex.M[[2, 4]] == [-1, -1]
    @test ex.F[[1, 3, 5]] ≈ family(up[[1, 3, 5]]) rtol = 1e-12
    @test count(isfinite, excursions(Xoshiro(1), μ, Q; u = 0, F_limit = 1, max_size = 2, n_iter = 100).F) == 2
    # QC: the levels moved so that the Gaussian has the given probabilities
    ρ = [0.9, 0.8, 0.7, 0.2, 0.95]
    ex = excursions(Xoshiro(1), μ, Q; u = 0, method = :QC, rho = ρ, F_limit = 1, n_iter = 100)
    @test isapprox(ex.F, family(ρ); rtol = 1e-12) && ex.rho == ρ && ex.method == :QC
    @test excursions(Xoshiro(1), μ, Q; u = 0, type = :below, method = :QC, rho = ρ, F_limit = 1, n_iter = 100).F ≈
          family(ρ) rtol = 1e-12
    @test_throws ArgumentError excursions(μ, Q; u = 0, method = :QC)
    @test_throws ArgumentError excursions(μ, Q; u = 0, type = :sideways)
    @test_throws ArgumentError excursions(μ, Q; u = 0, alpha = 0.2, F_limit = 0.1)

    # A Gaussian Markov chain: the excursion functions against the
    # recursion, in the family's order.
    μ, Q = chain_mean(), chain_precision()
    for type in (:above, :below, :avoiding)
        ex = excursions(Xoshiro(7), μ, sparse(Q); u = 0.5, type, F_limit = 1, n_iter = 20_000)
        side = type === :above ? trues(12) : type === :below ? falses(12) : ex.M .== 1
        a, b = ifelse.(side, 0.5, -Inf), ifelse.(side, Inf, 0.5)
        order = sortperm(ex.rho; rev = true)
        @test within_se(ex.F[order], chain_nested(μ, Q, a, b, order), ex.F_error[order])
    end
end

@testset "contour maps of Gaussian models" begin
    # The excursions package's levels and level-set values (the mean of its
    # example, R's seq(-5, 5, length = 10)).
    μ = -5 .+ (0:9) .* (10 / 9)
    Q = sparse(SymTridiagonal(ones(10), fill(-0.5, 9)))
    standard = Dict(1 => ([0.0], [-5.0, 5.0], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
                    3 => ([-2.5, 0.0, 2.5], [-3.75, -1.25, 1.25, 3.75], [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]))
    for (K, (u, ue, G)) in standard
        m = contour_map(μ, Q; n_levels = K, compute_F = false)
        @test isapprox(m.levels, u; atol = 1e-14) && isapprox(m.level_values, ue; atol = 1e-14)
        @test m.G == G && m.map == m.level_values[G .+ 1]
        @test m.F === nothing && isempty(m.measures)
    end
    m = contour_map(μ, Q; n_levels = 2, type = :equalarea, compute_F = false)
    @test m.levels ≈ [-2.4074074074074074, 1.2962962962962963] && m.G == [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
    @test m.level_values ≈ [-4.2592592592592595, -0.5555555555555556, 3.148148148148148]
    @test contour_map(μ, Q; levels = [2, 1], compute_F = false).G == [0, 0, 0, 0, 0, 0, 1, 2, 2, 2]
    @test_throws ArgumentError contour_map(μ, Q; n_levels = 2, type = :pretty)
    @test_throws ArgumentError contour_map(μ, Q)

    # Independent nodes: the contour map function and the measures are
    # products of marginal probabilities.
    n = 8
    μ = [-2.1, -1.2, -0.3, 0.4, 1.0, 1.9, 2.6, 3.3]
    σ = [0.4, 0.5, 0.3, 0.6, 0.5, 0.4, 0.7, 0.5]
    Q = sparse(Diagonal(1 ./ σ .^ 2))
    m = contour_map(Xoshiro(1), μ, Q; levels = [-1.0, 1.5], alpha = 0.1, F_limit = 1, n_iter = 100,
                    measures = (:P0, :P1, :P2, :P0_bound, :P1_bound, :P2_bound))
    @test m.G == [0, 0, 1, 1, 1, 2, 2, 2] && m.level_values ≈ [-2.25, 0.25, 2.75]
    P(a, b) = [cdf(Normal(μ[i], σ[i]), b[i]) - cdf(Normal(μ[i], σ[i]), a[i]) for i in 1:n]
    ρ = P([-Inf, -Inf, -1, -1, -1, 1.5, 1.5, 1.5], [-1, -1, 1.5, 1.5, 1.5, Inf, Inf, Inf])
    F = zeros(n)
    order = sortperm(ρ; rev = true)
    F[order] = cumprod(ρ[order])
    @test isapprox(m.F, F; rtol = 1e-12) && m.rho ≈ ρ && m.M == [F[i] >= 0.9 ? m.G[i] : -1 for i in 1:n]
    # P1: each level's crossings within the sets on either side; P2: each
    # set's value's crossings within the set
    p1 = P([-Inf, -Inf, -Inf, -Inf, -Inf, -1, -1, -1], [1.5, 1.5, Inf, Inf, Inf, Inf, Inf, Inf])
    p2 = P([-Inf, -Inf, -2.25, -2.25, -2.25, 0.25, 0.25, 0.25], [0.25, 0.25, 2.75, 2.75, 2.75, Inf, Inf, Inf])
    @test m.measures.P0 ≈ sum(F) / n && m.measures.P0_bound ≈ sum(ρ) / n
    @test isapprox(m.measures.P1, prod(p1); rtol = 1e-12) && m.measures.P1_bound ≈ minimum(p1)
    @test isapprox(m.measures.P2, prod(p2); rtol = 1e-12) && m.measures.P2_bound ≈ minimum(p2)
    @test keys(m.measures) == (:P0, :P1, :P1_error, :P2, :P2_error, :P0_bound, :P1_bound, :P2_bound)
    # nodes not analysed are outside the map
    m = contour_map(μ, Q; n_levels = 1, nodes = 3:6, compute_F = false)
    @test m.G[[1, 2, 7, 8]] == fill(-1, 4) && all(isnan, m.map[[1, 2, 7, 8]]) && m.levels ≈ [0.8]
end

# Results with given functions at the nodes: an excursion (or contour
# avoidance, or contour) function, and a contour map function with each
# node's level set.
function excursions_of(F; type = :above, G = fill(type === :below ? 0 : 1, length(F)), alpha = 0.1, F_limit = 1.0,
                       nodes = eachindex(F))
    n = length(F)
    return Excursions(type, 0.0, alpha, F_limit, :EB, 0, collect(nodes), falses(n), Float64.(F), zeros(n), fill(-1, n),
                      G, zeros(n), zeros(n), ones(n))
end
contour_map_of(F, G) = ContourMap([0.5], [0.0, 1.0], G, zeros(length(F)), collect(eachindex(F)), zeros(length(F)),
                                  :given, :EB, 0.1, 1.0, 0, Float64.(F), zeros(length(F)), fill(-1, length(F)),
                                  zeros(length(F)), (;))
set_area(c, label) = haskey(c.M, label) ? IntegratedNestedLaplaceApproximation.polygon_area(c.M[label]) : 0.0
vertex_at(c, p) = findfirst(i -> (c.geometry.vertices[i, 1], c.geometry.vertices[i, 2]) == p,
                            axes(c.geometry.vertices, 1))

@testset "continuous-domain sets" begin
    # The unit square, its function 1 at the bottom and 0.8 at the top:
    # linearly interpolated 1 - 0.2y, log-linearly 0.8^y.
    square = TriangleMesh([0.0 0; 1 0; 1 1; 0 1], [1 2 3; 1 3 4])
    ex = excursions_of([1.0, 1.0, 0.8, 0.8])
    for (interpolation, a) in ((:linear, 0.5), (:log, log(0.9) / log(0.8)), (:step, 0.0))
        c = continuous_sets(ex, square; interpolation)
        @test isapprox(set_area(c, 1), a; atol = 1e-14) && set_area(c, -1) ≈ 1 - a
        @test c.P0 === nothing && c.G[1:4] == [1, 1, 1, 1] && c.F[1:4] == ex.F
    end
    c = continuous_sets(ex, square)
    @test (0.5, 0.2) in c.M[1] && !((0.5, 0.8) in c.M[1]) && (0.5, 0.8) in c.M[-1]
    @test c.F[vertex_at(c, (0.5, 1.0))] ≈ 0.8 && c.F[vertex_at(c, (0.5, 0.5))] ≈ sqrt(0.8)
    @test occursin("ContinuousSets: sets 1 (area 0.4722), -1", sprint(show, MIME"text/plain"(), c))
    # P0 of a contour map: the mean of the interpolated function
    m = contour_map_of([1.0, 1.0, 0.8, 0.8], [0, 0, 0, 0])
    @test continuous_sets(m, square; interpolation = :linear).P0 ≈ 0.9
    @test continuous_sets(m, square).P0 ≈ -0.2 / log(0.8)
    @test continuous_sets(m, square; interpolation = :step).P0 ≈ 0.8
    # Corners in different level sets: a contour passes, the function
    # vanishes, and the triangles are in the credible region.
    m = contour_map_of([1.0, 1.0, 0.8, 0.8], [0, 0, 1, 1])
    c = continuous_sets(m, square)
    @test collect(keys(c.M)) == [-1] && set_area(c, -1) ≈ 1 && c.P0 == 0
    @test c.F[vertex_at(c, (0.5, 0.0))] == 1 && c.G[vertex_at(c, (0.5, 0.0))] == 0
    @test c.F[vertex_at(c, (0.5, 1.0))] ≈ 0.8 && c.G[vertex_at(c, (0.5, 1.0))] == 1
    @test c.F[vertex_at(c, (1.0, 0.5))] == 0 && c.G[vertex_at(c, (1.0, 0.5))] == -1

    # A lattice whose centre is unlikely: the set has a hole there, cut from
    # the six triangles at the centre.
    lattice = Lattice2D([0.0, 1, 2], [0.0, 1, 2])
    F = fill(0.95, 9)
    F[5] = 0.5
    ex = excursions_of(F)
    w = (log(0.9) - log(0.95)) / (log(0.5) - log(0.95))
    for (interpolation, hole) in ((:linear, 3 * (8 / 9)^2), (:log, 3 * (1 - w)^2))
        for subdivisions in 0:2
            c = continuous_sets(ex, lattice; interpolation, subdivisions)
            @test set_area(c, 1) ≈ 4 - hole && set_area(c, -1) ≈ hole && length(c.M[1].rings) == 2
            @test (0.1, 0.1) in c.M[1] && !((1.0, 1.0) in c.M[1]) && (1.0, 1.0) in c.M[-1]
            @test size(c.geometry.triangles, 1) == 8 * 4^subdivisions && c.F[1:9] == F
        end
    end
    linear = continuous_sets(ex, lattice; interpolation = :linear)
    # The vertices as the analysed entries of a longer result (a stack's
    # prediction rows), or given; a vertex without one leaves the domain.
    long = excursions_of(vcat(fill(NaN, 3), F); nodes = 4:12)
    @test set_area(continuous_sets(long, lattice; interpolation = :linear), 1) ≈ set_area(linear, 1)
    c = continuous_sets(ex, lattice; interpolation = :linear, nodes = [0; 2:9])
    @test set_area(c, 1) + set_area(c, -1) ≈ 3.5 && isnan(c.F[1]) && c.G[1] == -1
    # The contour credible region is the rest of the domain, its function
    # one minus the avoidance function.
    G = [0, 0, 0, 0, 1, 1, 1, 1, 1]
    F = [0.99, 0.95, 0.5, 0.97, 0.6, 0.93, 0.98, 0.96, 0.99]
    avoiding = continuous_sets(excursions_of(F; type = :avoiding, G), lattice)
    contour = continuous_sets(excursions_of(1 .- F; type = :contour, G), lattice)
    @test sort(collect(keys(contour.M))) == [-1, 0, 1]
    @test all(isapprox(set_area(contour, k), set_area(avoiding, k); rtol = 1e-12) for k in (-1, 0, 1))
    @test filter(!isnan, contour.F) ≈ filter(!isnan, 1 .- avoiding.F)
    @test set_area(avoiding, -1) + set_area(avoiding, 0) + set_area(avoiding, 1) ≈ 4

    # The mean of exp over a triangle, against quadrature.
    for g in ((0.0, 0.0, 0.0), (-0.3, -0.3002, -0.30005), (-1.0, -2.5, -0.2), (-2.0, -2.0, -5.0), (-40.0, -1.0, 0.0))
        integrand(a, b) = exp(a * g[1] + b * g[2] + (1 - a - b) * g[3])
        exact = 2 * quadgk(a -> quadgk(b -> integrand(a, b), 0, 1 - a; rtol = 1e-13)[1], 0, 1; rtol = 1e-13)[1]
        @test isapprox(IntegratedNestedLaplaceApproximation.mean_exp(g...), exact; rtol = 1e-11)
    end

    @test_throws ArgumentError continuous_sets(ex, lattice; interpolation = :cubic)
    @test_throws DimensionMismatch continuous_sets(excursions_of(fill(0.5, 5)), lattice)
    @test_throws ArgumentError continuous_sets(contour_map(zeros(4), sparse(1.0I, 4, 4); n_levels = 1,
                                                           compute_F = false), square)
    # Values not computed count as 0: the log interpolation then leaves out
    # the triangles where they touch the sets, as the step does.
    ex = excursions_of([NaN; fill(0.97, 8)]; F_limit = 0.05, alpha = 0.05)
    @test_logs (:warn, r"F_limit") continuous_sets(ex, lattice; alpha = 0.1)
    ex = excursions_of([NaN; fill(0.97, 8)])
    c = @test_logs (:warn, r"F_limit") continuous_sets(ex, lattice)
    @test set_area(c, 1) == set_area(@test_logs(continuous_sets(ex, lattice; interpolation = :step)), 1) == 3.5

    # Values at the threshold: their vertices are in the sets, where holes
    # and parts touch.
    F = vcat(fill(1.0, 28), [0, 0, 0.9, 0.9, 0, 1, 0, 1, 1, 1, 0.9, 0.5, 0.9, 1, 1, 1, 1, 1, 1, 0.9, 0.9], fill(1.0, 7),
             0.5, fill(1.0, 8), 0.5, fill(1.0, 7), 0.0, fill(1.0, 7))
    grid = Lattice2D(0.0:8, 0.0:8)
    for interpolation in (:log, :linear)
        c = continuous_sets(excursions_of(F), grid; interpolation)
        nudged = continuous_sets(excursions_of(ifelse.(F .== 0.9, 0.9 + 1e-12, F)), grid; interpolation)
        @test set_area(c, 1) + set_area(c, -1) ≈ 64 && isapprox(set_area(c, 1), set_area(nudged, 1); atol = 1e-9)
        @test all(i -> F[i] < 0.9 || !((grid.loc[i, 1], grid.loc[i, 2]) in c.M[-1]), 1:81)
    end
end

# The excursions package on its published examples (test/reference/R/excursions.R).
excursions_golden() = load_golden("excursions")
jss_mesh(g) = TriangleMesh(gmatrix(g.inputs.jss.mesh_loc), Int.(gmatrix(g.inputs.jss.mesh_tv)))
golden_areas(r) = Dict(parse(Int, String(k)) => gscalar(v) for (k, v) in pairs(r.areas))

# The sets on a mesh of a result whose function is moved down and up by k
# standard errors `se`, their areas (sets grow with the function, and the
# rest of the domain, -1, shrinks), against R's: within the bounds.
function areas_within(result, mesh, theirs, se; k = 5)
    F = copy(result.F)
    low, high = map((-k, k)) do s
        result.F .= clamp.(F .+ s .* se, 0, 1)
        c = continuous_sets(result, mesh)
        Dict(l => set_area(c, l) for l in keys(theirs))
    end
    result.F .= F
    return all(l -> l == -1 ? high[l] - 1e-9 <= theirs[l] <= low[l] + 1e-9 :
                    low[l] - 1e-9 <= theirs[l] <= high[l] + 1e-9, keys(theirs))
end

@testset "excursions on the JSS paper's Gaussian example: the R package's" begin
    g = excursions_golden()
    μ, Q = gvec(g.inputs.jss.mu_post), gsparse(g.inputs.jss.Q_post; symmetric = false)
    o = g.output.jss
    mesh = jss_mesh(g)
    n_iter = 10_000
    agree(ours, se, theirs, theirs_se) = all(abs.(ours .- theirs) .<= 5 .* sqrt.(se .^ 2 .+ theirs_se .^ 2) .+ 1e-9)
    for type in (:above, :below, :avoiding, :contour)
        r = o.excursions[type]
        ex = excursions(Xoshiro(1), μ, Q; u = 0, type, alpha = 0.1, F_limit = 1, n_iter)
        @test agree(ex.F, ex.F_error, gvec(r.F), gvec(r.F_error))
        @test ex.rho ≈ gvec(r.rho) && ex.variance ≈ gvec(r.vars) && ex.G == gvec(r.G) && ex.M == gvec(r.M)
        # R's E for "=" is the avoiding set; here it is the credible region
        @test ex.E == (type === :contour ? gvec(r.E) .== 0 : gvec(r.E) .== 1)
        # the sets on the mesh (the paper's continuous(res.exc, mesh, alpha = 0.1)); the contour
        # function's sets shrink as it grows
        se = sqrt.(ex.F_error .^ 2 .+ gvec(r.F_error) .^ 2)
        @test areas_within(ex, mesh, golden_areas(o.continuous[type].log), type === :contour ? -se : se)
    end
    r = o.excursions.qc
    ex = excursions(Xoshiro(1), μ, Q; u = 0, method = :QC, rho = gvec(g.inputs.jss.rho_qc), alpha = 0.1, F_limit = 1,
                    n_iter)
    @test agree(ex.F, ex.F_error, gvec(r.F), gvec(r.F_error)) && ex.E == (gvec(r.E) .== 1)

    r = o.contourmap
    m = contour_map(Xoshiro(1), μ, Q; n_levels = 4, alpha = 0.1, F_limit = 1, n_iter,
                    measures = (:P0, :P1, :P2, :P0_bound, :P1_bound, :P2_bound))
    @test m.levels ≈ gvec(r.u) && m.level_values ≈ gvec(r.u_e) && m.G == gvec(r.G) && m.map ≈ gvec(r.map)
    @test m.rho ≈ gvec(r.rho) && m.M == gvec(r.M) && agree(m.F, m.F_error, gvec(r.F), m.F_error ./ sqrt(10))
    @test abs(m.measures.P0 - gscalar(r.P0)) < 1e-3
    @test agree(m.measures.P1, m.measures.P1_error, gscalar(r.P1), gscalar(r.P1_error))
    @test agree(m.measures.P2, m.measures.P2_error, gscalar(r.P2), gscalar(r.P2_error))
    @test m.measures.P0_bound ≈ gscalar(r.P0_bound) && m.measures.P1_bound ≈ gscalar(r.P1_bound) &&
          m.measures.P2_bound ≈ gscalar(r.P2_bound)
    # its sets on the mesh, and P0 of the linear interpolation (R's F has a
    # tenth of the variance of ours)
    se = m.F_error .* sqrt(1.1)
    @test areas_within(m, mesh, golden_areas(o.continuous.contourmap.log), se)
    F = copy(m.F)
    low, high = map((-5, 5)) do s
        m.F .= clamp.(F .+ s .* se, 0, 1)
        continuous_sets(m, mesh; interpolation = :linear).P0
    end
    m.F .= F
    @test low <= gvec(o.continuous.contourmap.linear.P0)[1] <= high
    # P2 of the maps with 1 to 4 levels, how the papers choose a map
    for (K, p) in enumerate(o.P2_levels)
        c = contour_map(Xoshiro(K), μ, Q; n_levels = K, compute_F = false, measures = (:P2,), n_iter)
        @test agree(c.measures.P2, c.measures.P2_error, gscalar(p.P2), gscalar(p.P2_error))
    end
    gi = gaussian_probability(Xoshiro(1), μ, Q, μ .- 1, μ .+ 1; order = :sparsity, n_iter)
    @test agree(gi.probability, gi.error, gscalar(o.gaussint.P), gscalar(o.gaussint.E))
end

@testset "continuous-domain sets on the JSS paper's example: the R package's" begin
    # R's own excursion and contour map functions on the mesh give the same
    # sets (their areas), interpolated functions and P0, but for P0 of the
    # log interpolation, which R integrates approximately: its error falls
    # with the subdivisions (0 to 3).
    g = excursions_golden()
    μ, Q = gvec(g.inputs.jss.mu_post), gsparse(g.inputs.jss.Q_post; symmetric = false)
    o = g.output.jss
    mesh = jss_mesh(g)
    same_areas(c, r) = (theirs = golden_areas(r);
                        keys(c.M) == keys(theirs) && all(isapprox(set_area(c, k), theirs[k]; rtol = 1e-10) for k in keys(theirs)))
    results = Dict{Symbol, Any}()
    for type in (:above, :below, :avoiding, :contour)
        ex = excursions(Xoshiro(1), μ, Q; u = 0, type, alpha = 0.1, F_limit = 1, n_iter = 100)
        ex.F .= gvec(o.excursions[type].F)
        results[type] = ex
        for interpolation in (:log, :linear, :step)
            @test same_areas(continuous_sets(ex, mesh; interpolation), o.continuous[type][interpolation])
        end
    end
    m = contour_map(Xoshiro(1), μ, Q; n_levels = 4, alpha = 0.1, F_limit = 1, n_iter = 100)
    m.F .= gvec(o.contourmap.F)
    for interpolation in (:log, :linear, :step)
        c = continuous_sets(m, mesh; interpolation)
        r = o.continuous.contourmap[interpolation]
        @test same_areas(c, r)
        error = abs.(gvec(r.P0) .- c.P0)
        @test interpolation === :log ? issorted(error; rev = true) && error[4] < 0.01 * c.P0 : all(error .< 1e-12)
    end
    # The interpolated functions with one subdivision, at R's vertices.
    f = o.continuous_function
    L = gmatrix(f.loc)
    c = continuous_sets(m, mesh)
    at = [vertex_at(c, (L[i, 1], L[i, 2])) for i in axes(L, 1)]
    @test size(c.geometry.vertices, 1) == size(L, 1) && !any(isnothing, at)
    @test isapprox(c.F[at], gvec(f.contourmap); atol = 1e-14) && c.G[at] == gvec(f.contourmap_G)
    @test isapprox(continuous_sets(results[:contour], mesh).F[at], gvec(f.contour); atol = 1e-14)
end

@testset "excursions of fits: the methods for latent Gaussian models" begin
    # A Poisson model with a random walk (a sum-to-zero constraint): the
    # covariance of the nodes integrated takes the constraint.
    rng = Xoshiro(11)
    df = DataFrame(t = 1:30, y = [rand(rng, Poisson(exp(1.5 + 1.2 * sin(i / 4)))) for i in 1:30])
    fit = inla(@inlaformula(y ~ 1 + f(t, RW1(; scale_model = true))), df; family = Poisson())
    eb = excursions(Xoshiro(1), fit, "t"; u = 0.5, method = :EB, F_limit = 1, n_iter = 4_000)
    # the family's first node has its marginal probability (an exact integral)
    top = argmax(eb.rho)
    @test isapprox(eb.F[top], eb.rho[top]; rtol = 1e-12) && eb.method == :EB && length(eb.F) == 30
    @test contour_map(fit, "t"; method = :EB, n_levels = 2, compute_F = false).mean == eb.mean
    # NI against posterior samples of the same mixture of Gaussians
    ni = excursions(Xoshiro(2), fit, "t"; u = 0.5, method = :NI, F_limit = 1, n_iter = 4_000)
    s = posterior_sample(Xoshiro(3), fit, 20_000; improved_mean = false)["t"]
    order = sortperm(ni.rho; rev = true)
    empirical = [count(j -> all(>(0.5), view(s, order[1:k], j)), axes(s, 2)) / size(s, 2) for k in 1:30]
    se = sqrt.(empirical .* (1 .- empirical) ./ size(s, 2))
    @test all(abs.(ni.F[order] .- empirical) .<= 5 .* sqrt.(se .^ 2 .+ ni.F_error[order] .^ 2) .+ 1e-3)
    @test ni.rho ≈ [1 - cdf(fit.marginals_random["t"][i], 0.5) for i in 1:30]
    for method in (:QC, :NIQC, :iNIQC)
        ex = excursions(Xoshiro(4), fit, "t"; u = 0.5, method, alpha = 0.1, n_iter = 4_000)
        @test ex.rho == ni.rho && all(i -> isnan(ex.F[i]) || ex.F[i] <= ex.rho[i] + 5ex.F_error[i] + 1e-9, 1:30)
        @test ex.E == (ex.F .>= 0.9)
    end
    # the predictor, also with the level on the scale of the data (log link)
    p1 = excursions(Xoshiro(5), fit, "Predictor"; u = 1.5, method = :QC, nodes = 5:20, n_iter = 2_000)
    p2 = excursions(Xoshiro(5), fit, "Predictor"; u = exp(1.5), u_link = true, method = :QC, nodes = 5:20,
                    n_iter = 2_000)
    @test isnan.(p1.F) == isnan.(p2.F) && all(i -> isnan(p1.F[i]) || p1.F[i] ≈ p2.F[i], 1:30)
    @test all(isnan, p1.rho[1:4]) && p1.nodes == 5:20
    @test_throws ArgumentError excursions(fit, "u"; u = 0, method = :QC)
    @test_throws ArgumentError excursions(fit, "t"; u = 0, method = :ABC)
    @test_throws ArgumentError excursions(fit, "t"; u = 0, u_link = true, method = :QC)
    m = contour_map(Xoshiro(6), fit, "t"; n_levels = 2, measures = (:P1, :P2, :P1_bound, :P2_bound), n_iter = 4_000)
    @test m.method == :QC && m.mean ≈ [mean(fit.marginals_random["t"][i]) for i in 1:30]
    @test m.measures.P2 <= m.measures.P1 <= m.measures.P1_bound + 1e-9 && m.measures.P2 <= m.measures.P2_bound + 1e-9
end

@testset "excursions of fits: the R package's on its AR(1) example" begin
    # Fitted under ExactNumerics, which gives R-INLA's fit to about 1e-3.
    g = excursions_golden()
    d = g.inputs.ar1
    n, obs = gint(d.n), Int.(gvec(d.obs_loc))
    effects = (ar = 1:n, cov = gvec(d.mu))
    stack = vcat(INLAStack(; data = (y = gvec(d.y_obs),), A = sparse(1:length(obs), obs, 1.0, length(obs), n),
                           effects, tag = "obs"),
                 INLAStack(; data = (y = missing,), A = 1, effects, tag = "pred"))
    rows = stack_index(stack, "pred").data
    @test rows == gvec(g.output.ar1.pred_rows)
    fit = inla(@inlaformula(y ~ -1 + cov + f(ar, AR1())), stack; family = Normal(), cmin = 0)
    R = g.output.ar1.methods
    n_iter = 10_000
    # NI: the mixture over the configurations
    ni = excursions(Xoshiro(1), fit, stack, "pred"; u = 0, method = :NI, alpha = 0.1, F_limit = 1, n_iter)
    @test all(abs.(ni.F[rows] .- gvec(R.NI.F)) .<= 5 .* sqrt(2) .* ni.F_error[rows] .+ 2e-4)
    @test ni.rho[rows] ≈ gvec(R.NI.rho) rtol = 0.01
    # R's EB orders the nodes by the posterior marginals, this one by the
    # Gaussian's; in R's order the integrals agree.
    v = fit_vector(fit, "Predictor")
    gk = configuration_gaussian(fit, only(first(method_configurations(fit, v, :EB))), v, rows)
    m = length(rows)
    F, E = excursion_function(Xoshiro(2), gvec(R.EB.rho), [(1.0, gk.sequence, zeros(m), fill(Inf, m))]; F_limit = 1,
                              n_iter)
    @test all(abs.(F .- gvec(R.EB.F)) .<= 5 .* sqrt(2) .* E .+ 2e-4)
    @test gk.mean ≈ gvec(R.EB.mean) rtol = 1e-2
    # R's QC moves the levels by its `vars`, which for these rows exceed the
    # Gaussian's variances (by up to half); with them, the integrals agree.
    @test maximum(gvec(R.QC.vars) ./ gk.sd .^ 2) > 1.3
    levels = gk.mean .+ sqrt.(gvec(R.QC.vars)) .* quantile.(Normal(), 1 .- gvec(R.QC.rho))
    F, E = excursion_function(Xoshiro(3), gvec(R.QC.rho), [(1.0, gk.sequence, levels, fill(Inf, m))]; F_limit = 1,
                              n_iter)
    @test all(abs.(F .- gvec(R.QC.F)) .<= 5 .* sqrt(2) .* E .+ 2e-4)
    # The excursions package's iNIQC is far below its NI with R-INLA's
    # compact mode (about zero where NI is near one); here, for a Gaussian
    # likelihood, it is NI.
    @test maximum(gvec(R.NI.F) .- gvec(R.iNIQC.F)) > 0.5
    ini = excursions(Xoshiro(1), fit, stack, "pred"; u = 0, method = :iNIQC, alpha = 0.1, F_limit = 1, n_iter)
    @test ini.F[rows] ≈ ni.F[rows] rtol = 1e-10
end

@testset "excursions of fits: a constrained term, which the R package leaves unconstrained" begin
    # A Poisson model with an intrinsic random walk: R's excursions.inla
    # integrates the Gaussian approximation without its sum-to-zero
    # constraint, so that every node is above 0 with probability about one
    # half, jointly as marginally (the intercept's prior is vague).
    g = excursions_golden()
    R = g.output.rw1
    df = DataFrame(y = Int.(gvec(g.inputs.rw1.y)), t = 1:30)
    fit = inla(@inlaformula(y ~ 1 + f(t, RW1(; scale_model = true))), df; family = Poisson(), cmin = 0)
    n_iter = 20_000
    v = fit_vector(fit, "t")
    r = fit.theta.configurations[only(first(method_configurations(fit, v, :EB)))].laplace
    unconstrained(order) = precision_sequence(r.mode, laplace_gaussian(r).Q, v.latent[order])
    F, E = excursion_function(Xoshiro(1), gvec(R.rho), [(1.0, unconstrained, zeros(30), fill(Inf, 30))]; F_limit = 1,
                              n_iter)
    @test all(abs.(F .- gvec(R.F)) .<= 5 .* sqrt(2) .* E .+ 0.002) && all(x -> 0.45 < x < 0.55, gvec(R.F))
    # With the constraint, the nodes most likely above 0 are jointly so.
    ex = excursions(Xoshiro(2), fit, "t"; u = 0, method = :EB, F_limit = 1, n_iter)
    @test maximum(filter(!isnan, ex.F)) > 0.99
end
