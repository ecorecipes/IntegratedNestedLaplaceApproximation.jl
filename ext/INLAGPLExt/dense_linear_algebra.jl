# GSL's dense linear algebra for INLACompat (the hooks of
# src/numerics/dense_linear_algebra.jl): the companion's ports of GSL 2.8's
# SVD, symmetric eigensolver, Cholesky and LU in R-INLA's arithmetic
# (INLACompatGPL.jl/src/ports/dense_linear_algebra.jl).

INLA.golub_reinsch_svd(::GPLBackend, A::AbstractMatrix{<:Real}) = INLACompatGPL.GSLLinalg.SV_decomp(A)
INLA.symmetric_eigen(::GPLBackend, A::AbstractMatrix{<:Real}) = INLACompatGPL.GSLLinalg.eigen_symmv(A)
INLA.gsl_cholesky!(::GPLBackend, A::AbstractMatrix{Float64}) = INLACompatGPL.GSLLinalg.cholesky_decomp1!(A)
INLA.gsl_cholesky_solve!(::GPLBackend, x::AbstractVector{Float64}, L::AbstractMatrix{Float64}) =
    INLACompatGPL.GSLLinalg.cholesky_solve!(x, L)
INLA.gsl_lu_decomp!(::GPLBackend, A::AbstractMatrix{Float64}) = INLACompatGPL.GSLLinalg.LU_decomp!(A)
INLA.gsl_lu_solve(::GPLBackend, LU::AbstractMatrix{Float64}, p::AbstractVector{Int}, b::AbstractVector{Float64}) =
    INLACompatGPL.GSLLinalg.LU_solve(LU, p, b)
INLA.gsl_lu_invert(::GPLBackend, LU::AbstractMatrix{Float64}, p::AbstractVector{Int}) =
    INLACompatGPL.GSLLinalg.LU_invert(LU, p)
