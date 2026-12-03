# control.fixed's correlation.matrix: R-INLA adds a linear combination for
# each fixed effect, after the user's, and reports the covariance and
# correlation matrices of all the linear combinations (inla.R; the matrices
# of GMRFLib_ai_INLA's misc output).

# Linear combinations as a matrix of the latent nodes, with their names.
struct NamedLincombs
    L::SparseMatrixCSC{Float64, Int}
    names::Vector{String}
end

lincomb_matrix(lc::NamedLincombs, compiled) = lc.L, lc.names

# The linear combinations of a fit with `control_fixed`'s
# `correlation_matrix`: `lincombs` followed by one combination for each fixed
# effect, named after it (`inla.make.lincomb("x" = 1)`).
function fixed_effect_lincombs(lincombs, compiled::CompiledModel, control::NamedTuple)
    get(control, :correlation_matrix, false) === true || return lincombs
    names = compiled.fixed_names
    isempty(names) && return lincombs
    L, lcnames = lincomb_matrix(lincombs, compiled)
    nodes = compiled.model.ranges[end]
    F = sparse(collect(nodes), 1:length(names), ones(length(names)), size(L, 1), length(names))
    return NamedLincombs(hcat(SparseMatrixCSC{Float64, Int}(L), F), [lcnames; names])
end

"""
    lincomb_correlation(Σ)

The correlation matrix of the linear combinations with covariance `Σ`, as
R-INLA computes it: each covariance above the diagonal times the reciprocals
of the two standard deviations, in turn, and ones on the diagonal.
"""
function lincomb_correlation(Σ::AbstractMatrix{Float64})
    s = [1.0 / sqrt(Σ[i, i]) for i in axes(Σ, 1)]
    R = Matrix{Float64}(I, size(Σ)...)
    for j in axes(Σ, 2), i in 1:(j - 1)
        R[i, j] = R[j, i] = Σ[i, j] * s[i] * s[j]
    end
    return R
end

# R-INLA's misc$lincomb.derived.covariance.matrix and
# misc$lincomb.derived.correlation.matrix, as properties of a fit.
const LINCOMB_PROPERTIES = (:lincomb_derived_covariance_matrix, :lincomb_derived_correlation_matrix)

function lincomb_property(r, s::Symbol)
    Σ = getfield(r, :latent).lincomb_covariance
    return s === :lincomb_derived_covariance_matrix ? Σ : lincomb_correlation(Σ)
end
