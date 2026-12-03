# Normalising constants that R-INLA's extra() computes by factorising a
# term's precision (besagproper, besagproper2, z, spde2), under INLACompat.
# Docs: docs/src/guide/numerics.md.

"""
    compat_term_symbolic(t, pattern)

The symbolic TAUCS factorisation, in R-INLA's ordering, of the graph of one
group and replicate of `t` with the precision `pattern`, if R-INLA's
constant of the term's group model is ported ([`compat_group_constant`](@ref));
`nothing` otherwise.
"""
function compat_term_symbolic(t::LatentTerm, pattern::SparseMatrixCSC)
    (t.group === nothing || compat_group_constant(t.group, Float64[]) !== nothing) || return nothing
    U = triu(pattern)
    return TaucsSymbolic(U, invperm(compat_reordering(U)))
end

"""
    compat_block_log_density(t, Q, symbolic, d; ridge! = nothing)

GMRFLib's log density at zero of one group and replicate of `t`,
`N(0, (Q + diag(d))⁻¹)` under the term's constraints, as extra() computes
it: `Q` is the upper triangle of the precision as GMRFLib tabulates it,
factorised by TAUCS on `symbolic`. While `Q + diag(d)` is not positive
definite, `ridge!(d)` raises `d` (R-INLA's retries, which differ by model);
without it that is an error.
"""
function compat_block_log_density(t::LatentTerm, Q::SparseMatrixCSC{Float64, Int}, symbolic::TaucsSymbolic,
                                  d::Vector{Float64}; ridge! = nothing)
    n = size(Q, 1)
    constraints = block_constraints(t)
    constraint = isempty(constraints) ? nothing : GMRFLibConstraint(constraints.C, constraints.e)
    for _ in 1:100
        Qd = copy(Q)
        for i in 1:n
            Qd[i, i] += d[i]
        end
        problem = try
            gmrflib_problem(symbolic, Qd, zeros(n), constraint; diagonal = kriging_regularisation(INLACompat()))
        catch e
            (e isa PosDefException && ridge! !== nothing) || rethrow()
            ridge!(d)
            continue
        end
        return gmrflib_logdensity_at_zero(problem, sparse(Qd'))
    end
    error("the precision of term `$(t.name)` is not positive definite even with a ridge of $(maximum(d))")
end

"""
    compat_add_block_constant(value, t, θg, logdens)

extra()'s value after a term whose constant is the block log density
`logdens`: `value + nrep (logdens (ngroup - r_g) + normc_g (N - r))`, with
both products fused as R-INLA's compiled code does.
"""
function compat_add_block_constant(value, t::LatentTerm, θg, logdens::Float64)
    t.group === nothing && return fma(Float64(t.nrep), logdens, value)
    normc = compat_group_constant(t.group, θg) * Float64(nlatent(t.model) - t.rankdef)
    return fma(Float64(t.nrep), fma(logdens, Float64(ngroup(t.group) - group_rank_deficiency(t.group)), normc), value)
end

# besagproper and besagproper2: the graph's precision, no retries.
compat_symbolic(t::LatentTerm{<:Union{BesagProper, BesagProper2}}) =
    compat_term_symbolic(t, t.model.structure + sparse(1.0I, size(t.model.structure)...))

function compat_add_constant(value, t::LatentTerm{<:Union{BesagProper, BesagProper2}}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(precision(t.model, θm, INLACompat()))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)))
    return compat_add_block_constant(value, t, θg, logdens)
end

# z: A + τB; while not positive definite the ridge of the z part (the last
# m nodes) becomes √ε, then ten times larger.
compat_symbolic(t::LatentTerm{ZModel}) = compat_term_symbolic(t, stored_sum(t.model.A, t.model.B))

function compat_add_constant(value, t::LatentTerm{ZModel}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(precision(t.model, θm, INLACompat()))
    n = size(t.model.Z, 1)
    function ridge!(d)
        for i in (n + 1):length(d)
            d[i] = d[i] == 0 ? GSL_SQRT_DBL_EPSILON : 10.0 * d[i]
        end
    end
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
    return compat_add_block_constant(value, t, θg, logdens)
end

# copy: extra() evaluates β's prior first, then adds n (log(1/√(2π)) + ½ log κ)
# for the copy's n nodes, both products fused.
compat_priors_first(::Copy) = true
compat_add_constant(value, t::LatentTerm{Copy}, θ, symbolic) =
    fma(Float64(nlatent(t)), fma(0.5, amath_log(t.model.kappa), LOG_NORMC_GAUSSIAN), value)

# ar: extra() adds log N(0; 0, κQₚ) by priorfunc_mvnorm (GMRFLib's Cholesky
# factor), then (n - p - r)(-½ log 2π + ½ log(κ/σ²)), fused, per group and
# replicate (inla_ar_marginal); -½ log 2π is folded from log 2π, an ulp from
# LOG_NORMC_GAUSSIAN. Its priors follow.
function compat_add_constant(value, t::LatentTerm{AR}, θ, symbolic)
    θm, θg = split_theta(t, θ)
    normc = t.group === nothing ? 0.0 : compat_group_constant(t.group, θg)
    normc === nothing && return value + compat_log_normalizing_constant(t, θ)
    m, p = t.model, t.model.order
    Qp, σ² = inla_ar_marginal([inla_ar_pacf(θm[1 + k]) for k in 1:p])
    κ = amath_exp(θm[1])
    _, logdet = gmrflib_chol(Qp .* κ)
    mvnorm = fma(-p * 0.5, LOG_2PI_GMRFLIB, 0.5 * logdet)
    ldens = fma(Float64(nlatent(m) - p) - t.rankdef, fma(amath_log(κ / σ²), 0.5, -0.5 * LOG_2PI_GMRFLIB), mvnorm)
    groups = t.group === nothing ? 1.0 : Float64(ngroup(t.group) - group_rank_deficiency(t.group))
    return fma(Float64(t.nrep), fma(groups, ldens, normc * Float64(nlatent(m) - t.rankdef)), value)
end
