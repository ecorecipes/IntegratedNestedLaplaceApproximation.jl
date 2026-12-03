"""
    PrecisionStructure(terms, fixed, ranges, A, observations, term_theta; supports)

Fixed sparsity pattern of the posterior precision `Q̃ = Q_p + Aᵀ diag(c) A`,
with the positions that scatter each contribution into its values:

* the terms' prior precisions, using their pattern at `term_theta`. Term `k`
  contributes its precision on the latent indices `supports[k]` (its own
  range, or for a copy the copied term's range followed by its own);
* the fixed-effect precisions and the full diagonal;
* the likelihood curvature. Each predictor row `r` contributes
  `c_r A[r, j] A[r, k]` to entry `(j, k)`. The pattern includes every row of
  `A`, so unobserved (prediction) rows are covered by the selected inverse
  as well.

`compat` holds what [`INLACompat`](@ref) builds once for the model's
computations in R-INLA's order (a `CompatPreopt`).
"""
struct PrecisionStructure
    pattern::SparseMatrixCSC{Float64, Int}
    supports::Vector{Vector{Int}}
    term_positions::Vector{Vector{Int}}
    fixed_positions::Vector{Int}
    diagonal_positions::Vector{Int}
    row_pointer::Vector{Int}
    pair_positions::Vector{Int}
    pair_weights::Vector{Float64}
    compat::Base.RefValue{Any}
end

function PrecisionStructure(terms, fixed, ranges, A::SparseMatrixCSC, observations, term_theta;
                            supports = [collect(r) for r in ranges[1:length(terms)]])
    N = size(A, 2)
    I, J = Int[], Int[]
    term_matrices = [precision(t, θ) for (t, θ) in zip(terms, term_theta)]
    for (Qk, support) in zip(term_matrices, supports)
        rows, cols, _ = findnz(Qk)
        append!(I, support[rows])
        append!(J, support[cols])
    end
    append!(I, 1:N)
    append!(J, 1:N)
    At = sparse(A')                                   # columns of At are the rows of A
    for r in 1:size(A, 1)
        cols = rowvals(At)[nzrange(At, r)]
        for j in cols, k in cols
            push!(I, j); push!(J, k)
        end
    end
    pattern = sparse(I, J, ones(length(I)), N, N)
    position(i, j) = pattern_position(pattern, i, j)
    term_positions = map(zip(term_matrices, supports)) do (Qk, support)
        rows, cols, _ = findnz(Qk)
        [position(support[i], support[j]) for (i, j) in zip(rows, cols)]
    end
    diagonal_positions = [position(i, i) for i in 1:N]
    row_pointer = [1]
    pair_positions, pair_weights = Int[], Float64[]
    for r in 1:size(A, 1)
        idx = nzrange(At, r)
        cols, vals = rowvals(At)[idx], nonzeros(At)[idx]
        for (j, aj) in zip(cols, vals), (k, ak) in zip(cols, vals)
            push!(pair_positions, position(j, k))
            push!(pair_weights, aj * ak)
        end
        push!(row_pointer, length(pair_positions) + 1)
    end
    return PrecisionStructure(pattern, collect(Vector{Int}, supports), term_positions,
                              diagonal_positions[ranges[end]], diagonal_positions,
                              row_pointer, pair_positions, pair_weights, Ref{Any}(nothing))
end

"""
    pattern_position(pattern, i, j)

Index into `nonzeros(pattern)` of the stored entry `(i, j)`.
"""
function pattern_position(pattern::SparseMatrixCSC, i::Integer, j::Integer)
    rng = nzrange(pattern, j)
    k = searchsortedfirst(view(rowvals(pattern), rng), i)
    (k <= length(rng) && rowvals(pattern)[rng[k]] == i) || throw(ArgumentError("($i, $j) is not in the pattern"))
    return rng[k]
end

with_values(s::PrecisionStructure, values::Vector{Float64}) =
    SparseMatrixCSC(size(s.pattern)..., s.pattern.colptr, s.pattern.rowval, values)

"""
    prior_precision_values(structure, terms, ranges, fixed, term_theta, numerics = ExactNumerics())

Values of the prior precision `Q_p(θ)` (terms with their `diagonal` ridges,
then fixed effects) on the pattern of the posterior precision.
"""
function prior_precision_values(structure::PrecisionStructure, terms, ranges, fixed, term_theta,
                                numerics::Numerics = ExactNumerics())
    T = mapreduce(eltype, promote_type, term_theta; init = Float64)
    values = zeros(T, nnz(structure.pattern))
    for (k, (t, θ)) in enumerate(zip(terms, term_theta))
        Qk = precision(t, θ, numerics)
        positions = structure.term_positions[k]
        if nnz(Qk) == length(positions)
            values[positions] .+= nonzeros(Qk)
        else
            # The pattern changed with θ (explicit zeros dropped): slow but correct.
            support = structure.supports[k]
            for (i, j, v) in zip(findnz(Qk)...)
                values[pattern_position(structure.pattern, support[i], support[j])] += v
            end
        end
    end
    values[structure.fixed_positions] .+= fixed.precision
    return values
end

# R-INLA's copy and scopy (Qfunc_copy_part00, Qfunc_scopy_part00,
# inla-Qfunc.c) add κβ² to the copied term's own diagonal, fused, Q + κβ²,
# and -κβ off it (scopy's β node by node, scopy_beta); the terms' diagonal
# ridges (R-INLA's c) come after every term's precision.
function prior_precision_values(structure::PrecisionStructure, terms, ranges, fixed, term_theta,
                                numerics::INLACompat)
    any(t -> t.model isa Union{Copy, SCopy}, terms) ||
        return invoke(prior_precision_values, Tuple{PrecisionStructure, Any, Any, Any, Any, Numerics},
                      structure, terms, ranges, fixed, term_theta, numerics)
    values = zeros(nnz(structure.pattern))
    position(k, i, j) = pattern_position(structure.pattern, structure.supports[k][i], structure.supports[k][j])
    for (k, (t, θ)) in enumerate(zip(terms, term_theta))
        Qk = precision(t, θ, numerics; ridge = false)
        if t.model isa Copy
            n, κ = nlatent(t.model), t.model.kappa
            β = rinla_map(t.model.beta.transform, θ[1])
            for (i, j, v) in zip(findnz(Qk)...)
                p = position(k, i, j)
                values[p] = i == j <= n ? fma(κ, β * β, values[p]) : values[p] + v
            end
        elseif t.model isa SCopy
            n, κ = nlatent(t.model), t.model.kappa
            β = scopy_beta(t.model, θ, numerics)
            for (i, j, v) in zip(findnz(Qk)...)
                p = position(k, i, j)
                values[p] = i == j ? (i <= n ? fma(κ, β[i] * β[i], values[p]) : values[p] + v) :
                    values[p] + -κ * β[min(i, j)]
            end
        else
            for (i, j, v) in zip(findnz(Qk)...)
                values[position(k, i, j)] += v
            end
        end
    end
    for (k, t) in enumerate(terms)
        t.diagonal == 0 && continue
        support = structure.supports[k]
        for i in (length(support) - nlatent(t) + 1):length(support)
            values[position(k, i, i)] += t.diagonal
        end
    end
    values[structure.fixed_positions] .+= fixed.precision
    return values
end

"""
    pattern_values(structure, M)

The entries of `M` at the nonzeros of the structure's pattern, in storage
order. `M`'s pattern must contain the structure's (e.g. a selected inverse).
"""
function pattern_values(s::PrecisionStructure, M::SparseMatrixCSC)
    pattern = s.pattern
    values = zeros(nnz(pattern))
    rows, mrows, mvals = rowvals(pattern), rowvals(M), nonzeros(M)
    for j in axes(pattern, 2)
        q = first(nzrange(M, j))
        for p in nzrange(pattern, j)
            while mrows[q] != rows[p]
                q += 1
            end
            values[p] = mvals[q]
        end
    end
    return values
end

"""
    predictor_variances(structure, Σvalues)

`aᵣᵀ Σ aᵣ` for every row `aᵣ` of `A`, from the values of a symmetric `Σ` on
the structure's pattern (which contains every pair of a row's nonzeros).
"""
function predictor_variances(s::PrecisionStructure, Σvalues::AbstractVector)
    nrow = length(s.row_pointer) - 1
    v = zeros(nrow)
    for r in 1:nrow, p in s.row_pointer[r]:(s.row_pointer[r + 1] - 1)
        v[r] += s.pair_weights[p] * Σvalues[s.pair_positions[p]]
    end
    return v
end

"""
    add_likelihood_curvature!(values, structure, c)

Add `Aᵀ diag(c) A` to the values of a precision on the structure's pattern,
for curvatures `c` indexed by predictor row.
"""
function add_likelihood_curvature!(values::Vector{Float64}, s::PrecisionStructure, c::AbstractVector)
    for r in eachindex(c)
        cr = c[r]
        iszero(cr) && continue
        for p in s.row_pointer[r]:(s.row_pointer[r + 1] - 1)
            values[s.pair_positions[p]] += cr * s.pair_weights[p]
        end
    end
    return values
end
