# Compare the bisquare regression of R-INLA's line-search fallback
# (`bisquare_regression`) with GSL's `gsl_multifit_robust`, called directly.
# Needs a GSL shared library (e.g. Homebrew's); not part of the test suite.
#
#   julia --project=. dev/inla_optimizer/check_robust_fit_against_gsl.jl [/path/to/libgsl]

using IntegratedNestedLaplaceApproximation, LinearAlgebra, Printf, Random
const P = IntegratedNestedLaplaceApproximation

const libgsl = get(ARGS, 1, "/opt/homebrew/opt/gsl/lib/libgsl.dylib")

function gsl_bisquare(X::Matrix{Float64}, y::Vector{Float64})
    n, p = size(X)
    ccall((:gsl_set_error_handler_off, libgsl), Ptr{Cvoid}, ())
    Xg = ccall((:gsl_matrix_alloc, libgsl), Ptr{Cvoid}, (Csize_t, Csize_t), n, p)
    yg = ccall((:gsl_vector_alloc, libgsl), Ptr{Cvoid}, (Csize_t,), n)
    cg = ccall((:gsl_vector_alloc, libgsl), Ptr{Cvoid}, (Csize_t,), p)
    cov = ccall((:gsl_matrix_alloc, libgsl), Ptr{Cvoid}, (Csize_t, Csize_t), p, p)
    for i in 1:n
        ccall((:gsl_vector_set, libgsl), Cvoid, (Ptr{Cvoid}, Csize_t, Cdouble), yg, i - 1, y[i])
        for j in 1:p
            ccall((:gsl_matrix_set, libgsl), Cvoid, (Ptr{Cvoid}, Csize_t, Csize_t, Cdouble), Xg, i - 1, j - 1, X[i, j])
        end
    end
    T = unsafe_load(cglobal((:gsl_multifit_robust_bisquare, libgsl), Ptr{Cvoid}))
    work = ccall((:gsl_multifit_robust_alloc, libgsl), Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Csize_t), T, n, p)
    status = ccall((:gsl_multifit_robust, libgsl), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
                   Xg, yg, cg, cov, work)
    c = [ccall((:gsl_vector_get, libgsl), Cdouble, (Ptr{Cvoid}, Csize_t), cg, j - 1) for j in 1:p]
    ccall((:gsl_multifit_robust_free, libgsl), Cvoid, (Ptr{Cvoid},), work)
    foreach(m -> ccall((:gsl_matrix_free, libgsl), Cvoid, (Ptr{Cvoid},), m), (Xg, cov))
    foreach(v -> ccall((:gsl_vector_free, libgsl), Cvoid, (Ptr{Cvoid},), v), (yg, cg))
    return c, status == 0   # GSL_EMAXITER = 11
end

# Line-search-like data: values and slopes of a quadratic with noise and an outlier.
function synthetic_case(rng)
    c = [randn(rng), -abs(randn(rng)), abs(randn(rng)) + 0.1]
    α = sort(rand(rng, 2 + rand(rng, 1:5)) .* 2)
    αd = α[1:rand(rng, 1:length(α))]
    φ = c[1] .+ c[2] .* α .+ c[3] .* α .^ 2 .+ 1e-3 .* randn(rng, length(α))
    φd = c[2] .+ 2c[3] .* αd .+ 1e-3 .* randn(rng, length(αd))
    rand(rng) < 0.5 && (φ[rand(rng, 1:length(φ))] += 1.0)
    return α, φ, αd, φd
end

design(α, αd) = [ones(length(α)) α α .* α; zeros(length(αd)) ones(length(αd)) 2 .* αd]

rng = Xoshiro(20261127)
cases = [synthetic_case(rng) for _ in 1:200]
worst = 0.0
for (α, φ, αd, φd) in cases
    X, y = design(α, αd), [φ; φd]
    c, ok = P.bisquare_regression(X, y)
    cg, okg = gsl_bisquare(X, y)
    ok == okg || println("convergence differs: ours $ok, GSL $okg")
    ok && (global worst = max(worst, maximum(abs.(c .- cg)) / max(1.0, maximum(abs, cg))))
end
@printf("%d synthetic cases: max relative difference in coefficients %.2e\n", length(cases), worst)
