"""
    LinearConstraints(C, e)

Hard linear constraints `C x = e` on an `n`-dimensional latent field, where `C`
is an `nc × n` matrix (stored sparse) and `e` has length `nc`.

    LinearConstraints(n)

No constraints on an `n`-dimensional field.
"""
struct LinearConstraints
    C::SparseMatrixCSC{Float64, Int}
    e::Vector{Float64}
    function LinearConstraints(C::AbstractMatrix, e::AbstractVector)
        size(C, 1) == length(e) ||
            throw(DimensionMismatch("C has $(size(C, 1)) rows but e has length $(length(e))"))
        return new(SparseMatrixCSC{Float64, Int}(C), Vector{Float64}(e))
    end
end

LinearConstraints(n::Integer) = LinearConstraints(spzeros(0, n), Float64[])

"""
    sum_to_zero(n)

The constraint `sum(x) = 0` on an `n`-dimensional field.
"""
sum_to_zero(n::Integer) = LinearConstraints(ones(1, n), [0.0])

nconstraints(c::LinearConstraints) = size(c.C, 1)
Base.isempty(c::LinearConstraints) = nconstraints(c) == 0

"""
    constraint_residual(c, x)

`C x - e`.
"""
constraint_residual(c::LinearConstraints, x::AbstractVector) = c.C * x .- c.e
