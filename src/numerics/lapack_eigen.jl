# The symmetric eigendecomposition for ExactNumerics: LAPACK's, through
# LinearAlgebra's `eigen` of a `Symmetric` matrix, with a fixed order and
# orientation of the eigenvectors. It is to replace, for ExactNumerics, the
# port of GSL's eigensolver (`symmetric_eigen`, which stays INLACompat's and
# moves to INLACompatGPL; INLACompatGPL.jl/notes/PLAN.md, decision 1) in `ThetaMode` and
# `spd_matrix`. Not called yet: phase 1e switches the call sites
# (INLACompatGPL.jl/notes/EXACT_NUMERICS.md measures the change).

"""
    lapack_symmetric_eigen(A) -> (λ, V)

The eigenvalues `λ`, in increasing order, and orthonormal eigenvectors (the
columns of `V`) of the symmetric matrix `A` (its upper triangle is read), by
LAPACK (`LinearAlgebra.eigen(Symmetric(A))`, on one BLAS thread). Each
eigenvector is oriented so that its entry of largest magnitude (the first
such) is positive, which makes the θ design's directions deterministic for
a given LAPACK. For the negative Hessian of `log π̃(θ | y)` the first
direction is that of the largest posterior variance.
"""
function lapack_symmetric_eigen(A::AbstractMatrix{<:Real})
    LinearAlgebra.checksquare(A)
    F = with_serial_blas(() -> eigen(Symmetric(Matrix{Float64}(A))))
    λ, V = Vector{Float64}(F.values), Matrix{Float64}(F.vectors)
    for j in axes(V, 2)
        k = argmax(abs.(view(V, :, j)))
        V[k, j] < 0 && (V[:, j] .= .-view(V, :, j))
    end
    return λ, V
end
