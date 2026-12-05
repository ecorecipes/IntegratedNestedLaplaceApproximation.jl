# The continuous-time second-order random walk (integrated Wiener process)
# at irregular positions, with velocities as augmented nodes (R-INLA's
# `crw2`). Docs: docs/src/guide/inla.md.

"""
    CRW2(positions = Float64[]; precision = nothing)

The exact continuous-time second-order random walk (R-INLA's `crw2`): the
integrated Wiener process `x″ = σ dW/ds`, `τ = 1/σ²`, at strictly increasing
`positions` `s₁ < … < sₙ`. The latent vector is `(x₁, …, xₙ, v₁, …, vₙ)`,
positions then velocities `v = x′`, of length `2n`; a term's values index the
positions, and its IDs are `s` followed by `-s`, as in R-INLA. Over an
interval of length `δ`, `(xᵢ₊₁ - xᵢ - δvᵢ, vᵢ₊₁ - vᵢ)` is Gaussian with
precision

    τ [12/δ³  -6/δ²; -6/δ²  4/δ],

and `Q` is the sum of these terms; its null space is the linear functions
(`x = a + bs`, `v = b`), so the rank deficiency is 2. `constr = true` (the
default) is one sum-to-zero constraint over all `2n` nodes, as in R-INLA.

Hyperparameter: `log τ` (`LogGamma(1, 5e-5)`, initial 4).
"""
struct CRW2 <: AbstractLatentModel
    positions::Vector{Float64}
    precision::Hyperparameter
end

function CRW2(positions::AbstractVector = Float64[]; precision = nothing)
    s = Vector{Float64}(positions)
    isempty(s) || (length(s) >= 3 && all(diff(s) .> 0)) ||
        throw(ArgumentError("crw2 positions must increase strictly (at least three)"))
    return CRW2(s, override(default_log_precision(), precision))
end

bind_values(m::CRW2, values; numerics = ExactNumerics()) = CRW2(Float64.(values); precision = m.precision)
bound_locations(m::CRW2) = isempty(m.positions) ? nothing : m.positions

nlatent(m::CRW2) = 2 * length(m.positions)
hyperparameters(m::CRW2) = [m.precision]
intrinsic_rank_deficiency(::CRW2) = 2
default_constr(::CRW2) = true
log_normalizing_constant(m::CRW2, θ, r) = precision_constant(nlatent(m), r, θ[1])
node_ids(m::CRW2, locations) = vcat(m.positions, -m.positions)

function null_space(m::CRW2)
    n = length(m.positions)
    return [ones(n) m.positions .- m.positions[1]; zeros(n) ones(n)]
end

# τ times the structure, its stored entries kept: equal spacings on both sides
# of a position cancel its position-velocity entry to zero, which stays in the
# graph as in R-INLA's (GMRFLib_make_crw_graph), so that the pattern does not
# depend on the positions' values.
function precision(m::CRW2, θ)
    S = crw2_structure(m.positions)
    return SparseMatrixCSC(size(S)..., S.colptr, S.rowval, exp(θ[1]) .* nonzeros(S))
end

# GMRFLib_crw's exact layout in blocks, as R-INLA's binary computes it: τ by
# libamath's exp, the inverse spacings 1/δ, 1/δ², 1/δ³ and each entry
# (τc)·(sum of them), called with the lower node first.
function precision(m::CRW2, θ::AbstractVector{Float64}, ::INLACompat)
    τ = amath_exp(θ[1])
    s = m.positions
    n = length(s)
    id = [1.0 / (s[k + 1] - s[k]) for k in 1:(n - 1)]
    id2 = id .* id
    id3 = id .* id2
    I, J, V = Int[], Int[], Float64[]
    entry!(i, j, v) = (push!(I, i, j); push!(J, j, i); push!(V, v, v))
    for k in 1:n
        xx = (τ * 12.0) * (k == 1 ? id3[1] : k == n ? id3[n - 1] : id3[k] + id3[k - 1])
        xv = k == 1 ? (τ * 6.0) * id2[1] : k == n ? τ * (-6.0 * id2[n - 1]) : (τ * 6.0) * (id2[k] - id2[k - 1])
        vv = (τ * 4.0) * (k == 1 ? id[1] : k == n ? id[n - 1] : id[k] + id[k - 1])
        push!(I, k, n + k); push!(J, k, n + k); push!(V, xx, vv)
        entry!(k, n + k, xv)
        k < n || continue
        entry!(k, k + 1, (τ * -12.0) * id3[k])
        entry!(k, n + k + 1, (τ * 6.0) * id2[k])
        entry!(n + k, k + 1, (τ * -6.0) * id2[k])
        entry!(n + k, n + k + 1, (τ * 2.0) * id[k])
    end
    return sparse(I, J, V, 2n, 2n)
end

# Σ over intervals of BᵀPB, B mapping (xᵢ, vᵢ, xᵢ₊₁, vᵢ₊₁) to the residual
# (xᵢ₊₁ - xᵢ - δvᵢ, vᵢ₊₁ - vᵢ) and P its unit-τ precision.
function crw2_structure(s)
    n = length(s)
    I, J, V = Int[], Int[], Float64[]
    for k in 1:(n - 1)
        δ = s[k + 1] - s[k]
        nodes = (k, n + k, k + 1, n + k + 1)
        # entries for (x_k, v_k, x_{k+1}, v_{k+1}), as GMRFLib_crw writes them
        block = [12 / δ^3 6 / δ^2 -12 / δ^3 6 / δ^2;
                 6 / δ^2 4 / δ -6 / δ^2 2 / δ;
                 -12 / δ^3 -6 / δ^2 12 / δ^3 -6 / δ^2;
                 6 / δ^2 2 / δ -6 / δ^2 4 / δ]
        for a in 1:4, b in 1:4
            push!(I, nodes[a]); push!(J, nodes[b]); push!(V, block[a, b])
        end
    end
    return sparse(I, J, V, 2n, 2n)
end
