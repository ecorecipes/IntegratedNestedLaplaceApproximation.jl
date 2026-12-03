# R-INLA's helpers for SPDE models: inla.spde2.theta2phi0/1/2, the generic
# inla.spde.precision (spde2 and spde3 models), inla.spde.sample,
# inla.spde.make.block.A and inla.spde2.matern.sd.basis. Each computes as
# R-INLA's R code does: under INLACompat in R's arithmetic (its %*% of a
# matrix and a vector by reference BLAS's dgemv, fused; the C library's exp,
# log and cos; Matrix's products with diagonal matrices entry by entry, its
# sums of triplet matrices by concatenation, summed only when converted, in
# order, and its sparse products by CHOLMOD's ssmult).
# Docs: docs/src/guide/spatial.md.

"""
    spde2_theta2phi0(spde, θ; numerics = ExactNumerics())

R-INLA's `inla.spde2.theta2phi0`, and with [`spde2_theta2phi1`](@ref) and
[`spde2_theta2phi2`](@ref) its `…phi1` and `…phi2`: the node values
`φ₀ = exp(B₀θ̃)`, `φ₁ = exp(B₁θ̃)` and `φ₂ = g(B₂θ̃)` (`θ̃ = (1, θ)`, `g`
the model's transform) of an [`SPDE2`](@ref) model, whose precision
[`spde_precision`](@ref) builds from them.
"""
spde2_theta2phi0(spde::SPDE2, θ; numerics::Numerics = ExactNumerics()) =
    with_numerics(() -> spde_phi(spde.B[1], θ, Val(:exp), numerics), numerics)

"""
    spde2_theta2phi1(spde, θ; numerics = ExactNumerics())

R-INLA's `inla.spde2.theta2phi1`: `φ₁ = exp(B₁θ̃)`; see [`spde2_theta2phi0`](@ref).
"""
spde2_theta2phi1(spde::SPDE2, θ; numerics::Numerics = ExactNumerics()) =
    with_numerics(() -> spde_phi(spde.B[2], θ, Val(:exp), numerics), numerics)

"""
    spde2_theta2phi2(spde, θ; numerics = ExactNumerics())

R-INLA's `inla.spde2.theta2phi2`: `φ₂ = g(B₂θ̃)`; see [`spde2_theta2phi0`](@ref).
"""
spde2_theta2phi2(spde::SPDE2, θ; numerics::Numerics = ExactNumerics()) =
    with_numerics(() -> spde_phi(spde.B[3], θ, Val(Symbol(:spde2_, spde.transform)), numerics), numerics)

# φ = g(B θ̃), in R's arithmetic under INLACompat: B[, 1] + B[, -1] %*% θ, the
# product by dgemv, its terms fused in order into a sum from zero.
function spde_phi(B::Matrix{Float64}, θ, g::Val, numerics::Numerics)
    length(θ) == size(B, 2) - 1 || throw(DimensionMismatch("θ must have length $(size(B, 2) - 1)"))
    dgemv(i) = foldl((s, k) -> fma(Float64(θ[k]), B[i, k + 1], s), eachindex(θ); init = 0.0)
    linear = numerics isa INLACompat ? [B[i, 1] + dgemv(i) for i in axes(B, 1)] : B * [1; θ]
    return spde_phi_transform.(g, linear, Ref(numerics))
end

# R's exp and cos: the C library's.
rcode_exp(x, numerics) = numerics isa INLACompat ? libm_exp(x) : exp(x)
rcode_cos(x, numerics) = numerics isa INLACompat ? libm_cos(x) : cos(x)
spde_phi_transform(::Val{:exp}, x, n) = rcode_exp(x, n)
spde_phi_transform(::Union{Val{:spde2_identity}, Val{:spde3_identity}}, x, n) = x
spde_phi_transform(::Val{:spde2_log}, x, n) = 2 * rcode_exp(x, n) - 1
spde_phi_transform(::Union{Val{:spde2_logit}, Val{:spde3_oldlogit}}, x, n) = rcode_cos(π / (1 + rcode_exp(-x, n)), n)
spde_phi_transform(::Val{:spde3_log}, x, n) = rcode_exp(x, n)
spde_phi_transform(::Val{:spde3_shiftedlog}, x, n) = 2 * rcode_exp(x, n) - 1
spde_phi_transform(::Val{:spde3_logit}, x, n) = (1 - rcode_exp(x, n)) / (1 + rcode_exp(x, n))

"""
    spde_precision(spde, θ; numerics = ExactNumerics())

R-INLA's `inla.spde.precision`: the precision matrix of an [`SPDE2`](@ref)
model at `θ`,

    Q = D₀ (D₁ M₀ D₁ + D₁₂ M₁ + M₁ᵀ D₁₂ + M₂) D₀,   D₁₂ = D₁ D₂,

with `Dₖ = diag(φₖ)` ([`spde2_theta2phi0`](@ref)), and that of an
[`SPDE3`](@ref) model, with `M₃ᵀ D₃ M₃` added. Under
[`ExactNumerics`](@ref) it is the model's own precision, exactly
symmetric. Under [`INLACompat`](@ref) it is R-INLA's bit for bit, from the
model's `matrices`: R-INLA holds an spde2 model's matrices as triplets, so
that it scales each of the four terms' entries by `D₀` on both sides before
it adds them (and its `Q` is not exactly symmetric); an spde3 model's sum is
added first, as the product `M₃ᵀ D₃ M₃` is column-compressed. For a draw
from the model, [`qsample`](@ref) of it, or [`spde_sample`](@ref).
"""
spde_precision(spde::Union{SPDE2, SPDE3}, θ; numerics::Numerics = ExactNumerics()) =
    numerics isa INLACompat ? rinla_spde_precision(spde, θ, numerics) : precision(spde, collect(float.(θ)))

function rinla_spde_precision(spde::SPDE2, θ, numerics::INLACompat)
    return with_numerics(numerics) do
        g = (Val(:exp), Val(:exp), Val(Symbol(:spde2_, spde.transform)))
        d0, d1, d2 = map(k -> spde_phi(spde.B[k], θ, g[k], numerics), 1:3)
        d12 = d1 .* d2
        M0, M1, M2 = spde.matrices
        I, J, X = Int[], Int[], Float64[]
        term!(i, j, v) = (push!(I, i); push!(J, j); push!(X, (d0[i] * v) * d0[j]))
        foreach(((i, j, m),) -> term!(i, j, (d1[i] * m) * d1[j]), zip(findnz(M0)...))
        foreach(((i, j, m),) -> term!(i, j, d12[i] * m), zip(findnz(M1)...))
        foreach(((i, j, m),) -> term!(j, i, m * d12[i]), zip(findnz(M1)...))
        foreach(((i, j, m),) -> term!(i, j, m), zip(findnz(M2)...))
        triplet_sum(I, J, X, size(M0, 1))
    end
end

function rinla_spde_precision(spde::SPDE3, θ, numerics::INLACompat)
    return with_numerics(numerics) do
        g = (Val(:exp), Val(:exp), Val(Symbol(:spde3_, spde.transform)), Val(:exp))
        d0, d1, d2, d3 = map(k -> spde_phi(spde.B[k], θ, g[k], numerics), 1:4)
        M0, M1, M2, M3 = spde.matrices
        D0, D1, D12 = Diagonal(d0), Diagonal(d1), Diagonal(d1 .* d2)
        # t(M₃) %*% D₃ %*% M₃: the columns of M₃ᵀ scaled, then CHOLMOD's product
        S = ((((D1 * M0) * D1 + D12 * M1) + sparse(M1') * D12) + M2) + fused_product(sparse(M3') * Diagonal(d3), M3)
        (D0 * S) * D0
    end
end

"""
    spde_sample([rng], spde, θ; n = 1, numerics = ExactNumerics())

R-INLA's (deprecated) `inla.spde.sample`: `n` draws from the SPDE model at
`θ`, [`qsample`](@ref) of [`spde_precision`](@ref) (as R-INLA now
recommends), one per column. R-INLA's own draws come from its random
number generator, which this is not.
"""
spde_sample(spde::Union{SPDE2, SPDE3}, θ; kwargs...) = spde_sample(Random.default_rng(), spde, θ; kwargs...)
function spde_sample(rng::AbstractRNG, spde::Union{SPDE2, SPDE3}, θ; n::Integer = 1,
                     numerics::Numerics = ExactNumerics())
    return qsample(n, spde_precision(spde, θ; numerics); rng = rng)
end

# `basis(A; block, n_block, weights, block_rescale)` (spde_basis.jl), R-INLA's
# inla.spde.make.block.A.
function spde_block_A(A::AbstractMatrix, block; n_block::Integer = maximum(block), weights = nothing,
                      rescale::Symbol = :none)
    rescale in (:none, :count, :weights, :sum) ||
        throw(ArgumentError("`rescale` is :none, :count, :weights or :sum"))
    S = SparseMatrixCSC{Float64, Int}(sparse(A))
    N = size(S, 1)
    blocks = block isa Integer ? fill(Int(block), N) : collect(Int, block)
    length(blocks) == N || throw(DimensionMismatch("`block` needs one block per row of A"))
    all(in(1:n_block), blocks) || throw(ArgumentError("the blocks must be 1, …, n_block"))
    w = weights === nothing ? ones(N) : collect(Float64, weights)
    rows, cols, vals = findnz(S)                     # by columns, as R's triplets
    if rescale !== :none
        row_sum(f) = (s = zeros(N); for (i, v) in zip(rows, vals) s[i] += f(v) end; s)
        x = rescale === :count ? (row_sum(abs) .> 0) .* 1.0 : rescale === :weights ? (row_sum(abs) .> 0) .* w :
            row_sum(identity) .* w
        totals = zeros(n_block)
        for (b, v) in zip(blocks, x)
            totals[b] += v
        end
        sums = totals[blocks]
        ok = abs.(sums) .> 0
        w[ok] = w[ok] ./ sums[ok]
    end
    return triplet_sum(blocks[rows], cols, vals .* w[rows], n_block, size(S, 2))
end

"""
    spde2_matern_sd_basis(mesh, B_sd, B_range; method = 1, local_offset_compensation = false, alpha = 2,
                          numerics = ExactNumerics(), kwargs...)

R-INLA's `inla.spde2.matern.sd.basis`: the `B_tau` and `B_kappa` matrices of
a non-stationary [`spde2_matern`](@ref) model whose log standard deviation
and log range are `B_sd θ̃` and `B_range θ̃` (each with one row per mesh node,
or one for all, and a first column of offsets), as a `NamedTuple`. With
`method = 1` the variance's dependence on κ comes from the marginal
variances ([`qinv`](@ref)) of the model with `B_tau = 0`, by finite
differences (step `1e-3`) at `θ = 0`; with `method = 0` from the nominal
Matérn variance, `-ν log κ`, with the offsets of the model with the
stationary part of `B_kappa`. Without `local_offset_compensation` the
offsets are their mean. The other keywords go to `spde2_matern`.
"""
function spde2_matern_sd_basis(mesh::AbstractMesh, B_sd::AbstractMatrix, B_range::AbstractMatrix; method::Integer = 1,
                               local_offset_compensation::Bool = false, alpha::Real = 2,
                               numerics::Numerics = ExactNumerics(), kwargs...)
    method in (0, 1) || throw(ArgumentError("`method` is 0 or 1"))
    n = nbasis(mesh)
    p_sd, p_kappa = size(B_sd, 2) - 1, size(B_range, 2) - 1
    Bs, Br = homogenise_B(B_sd, n, p_sd), homogenise_B(B_range, n, p_kappa)
    d = manifold_dim(mesh)
    ν = alpha - d / 2
    ν_nominal = max(0.5, ν)
    compat = numerics isa INLACompat
    rlog(x) = compat ? libm_log(x) : log(x)
    B_kappa = [(rlog(8 * ν_nominal) / 2 .- Br[:, 1]) (-Br[:, 2:end])]
    mean_of(x) = compat ? r_mean(x) : sum(x) / length(x)
    logvar(spde, θ) = rlog.(diag(qinv(spde_precision(spde, θ; numerics); numerics)))
    if method == 1
        spde = spde2_matern(mesh; B_tau = zeros(n, p_kappa + 1), B_kappa = B_kappa, alpha, numerics, kwargs...)
        # inla.internal.spde2.matern.B.tau: finite differences of the log variances
        v0 = logvar(spde, zeros(p_kappa))
        B_tau = zeros(n, p_kappa + 1)
        for k in 1:p_kappa
            θ = zeros(p_kappa)
            θ[k] += 1e-3
            B_tau[:, k + 1] = ((logvar(spde, θ) .- v0) ./ 1e-3) ./ 2
        end
        B_tau[:, 1] = v0 ./ 2
        local_offset_compensation || (B_tau[:, 1] .= mean_of(B_tau[:, 1]))
    else
        spde = spde2_matern(mesh; B_tau = zeros(n, 1), B_kappa = B_kappa[:, 1:1], alpha, numerics, kwargs...)
        v0 = logvar(spde, Float64[])
        local_offset_compensation || (v0 = fill(mean_of(v0), n))
        B_tau = -B_kappa .* ν
        B_tau[:, 1] = v0 ./ 2
    end
    return (B_tau = [(B_tau[:, 1] .- Bs[:, 1]) (-Bs[:, 2:end]) B_tau[:, 2:end]],
            B_kappa = [B_kappa[:, 1] zeros(n, p_sd) B_kappa[:, 2:end]])
end
