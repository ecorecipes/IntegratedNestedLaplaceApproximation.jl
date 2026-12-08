# R-INLA's latent computations at one configuration of the θ design, for
# INLACompat, on the Gaussian approximation the TAUCS engine keeps
# (compat_engine.jl): Q⁻¹ and the marginal sds, the variational-Bayes
# correction of the mean (GMRFLib_ai_vb_correct_mean_preopt,
# approx-inference.c) and the predictor's moments
# (GMRFLib_preopt_predictor_moments, pre-opt.c), with the operations of
# GMRFLib, GSL and ArmPL in their order. Docs: docs/src/guide/numerics.md.

# GMRFLib_preopt_predictor_moments without the variances: the rows' dot
# products, or, with more predictors than latent nodes (in APredictor or
# Predictor, with a control.predictor matrix), the columns' terms
# accumulated node by node.
function compat_predictor_mean(pre::CompatPreopt, x::AbstractVector{Float64})
    npred, n, m = length(pre.rows), length(pre.cols), pre.mpred
    if max(m, npred - m) <= n
        return [r <= m ? idxval_dot(pre.rows[r], x) : 0.0 + idxval_dot(pre.rows[r], x) for r in 1:npred]
    end
    mean = zeros(npred)
    for columns in (m > 0 ? (pre.cols, pre.predictor_cols) : (pre.cols,)), i in 1:n
        for (r, v) in zip(columns[i].idx, columns[i].val)
            mean[r] = fma(x[i], v, mean[r])
        end
    end
    return mean
end

# GMRFLib_preopt_predictor_moments with the variances: for each row a of A,
# aᵀx and aᵀΣa, with Σ's entries from Q⁻¹ (on Q's pattern).
function compat_predictor_moments(pre::CompatPreopt, Σ::SparseMatrixCSC{Float64, Int}, x::AbstractVector{Float64})
    npred = length(pre.rows)
    mean, variance = zeros(npred), zeros(npred)
    for (r, e) in enumerate(pre.rows)
        m = v = 0.0
        for k in eachindex(e.idx)
            j, a = e.idx[k], e.val[k]
            m = fma(a, x[j], m)
            v = fma(a * a, Σ[j, j], v)
            t = 0.0
            for l in (k + 1):length(e.idx)
                t = fma(e.val[l], Σ[j, e.idx[l]], t)
            end
            v = fma(2.0 * a, t, v)
        end
        mean[r], variance[r] = m, v
    end
    return mean, variance
end

# GMRFLib_QM, serially: Q M from the rows of Q's upper triangle (diagonal
# first), adding each entry's row and its mirror's (GMRFLib_daxpy, fused).
function gmrflib_QM(rows::SparseMatrixCSC{Float64, Int}, M::AbstractMatrix{Float64})
    R = zeros(size(M))
    rv, nz = rowvals(rows), nonzeros(rows)
    for i in axes(M, 1)
        k = nzrange(rows, i)
        q = nz[first(k)]
        for c in axes(M, 2)
            R[i, c] = fma(q, M[i, c], R[i, c])
        end
        for p in (first(k) + 1):last(k)
            j, q = rv[p], nz[p]
            for c in axes(M, 2)
                R[i, c] = fma(q, M[j, c], R[i, c])
            end
            for c in axes(M, 2)
                R[j, c] = fma(q, M[i, c], R[j, c])
            end
        end
    end
    return R
end

# GMRFLib_gsl_dgemm_sym: the symmetric A B, by GSL's dgemm on the blocks
# (of at most 128 rows and columns) on and above the diagonal, the others
# mirrored.
function gmrflib_dgemm_sym(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    n = size(A, 1)
    b = n >= 256 ? 128 : (n > 128 ? (n + 1) ÷ 2 : n)
    C = zeros(n, n)
    for i0 in 1:b:n, j0 in i0:b:n
        I, J = i0:min(i0 + b - 1, n), j0:min(j0 + b - 1, n)
        for i in I, k in axes(A, 2)
            t = A[i, k]
            t == 0 && continue
            for j in J
                C[i, j] = fma(t, B[k, j], C[i, j])
            end
        end
        i0 == j0 && continue
        for i in I, j in J
            C[j, i] = C[i, j]
        end
    end
    return C
end

# The rows of the prior precision's upper triangle on the latent graph
# (diagonal first), for GMRFLib_Qx.
function compat_prior_rows(pre::CompatPreopt, prior_values::AbstractVector{Float64})
    n = size(pre.pattern, 1)
    I, J, V = Int[], Int[], Float64[]
    for j in 1:n, q in nzrange(pre.pattern, j)
        i, p = rowvals(pre.pattern)[q], pre.latent[q]
        (p > 0 || i == j) || continue
        push!(I, j); push!(J, i); push!(V, p > 0 ? prior_values[p] : 0.0)
    end
    return sparse(I, J, V, n, n)
end

# The latent prior's mean (GMRFLib_prior_mean_get), repeated over a term's
# groups and replicates (MAPIDX).
function compat_prior_mean(model::LatentGaussianModel, full)
    μ = zeros(nlatent(model))
    nobs = length(model.observations)
    for (k, t) in enumerate(model.terms)
        has_prior_mean(t.model) || continue
        θm, _ = split_theta(t, full[nobs + k])
        μ[model.ranges[k]] .= repeat(prior_mean(t.model, θm, INLACompat()), ngroup(t) * t.nrep)
    end
    μ[model.ranges[end]] .= model.fixed.mean
    return μ
end

# The log-likelihood at the Gauss–Hermite points `xs` of the offset-free
# predictor, scaled by R-INLA's lp.scale (`scale`, or `nothing`).
vb_loglik_batch(ℓ, y, offset, xs, θ, aux, numerics, ::Nothing) = loglik_batch(ℓ, y, offset, xs, θ, aux, numerics)
vb_loglik_batch(ℓ, y, offset, xs, θ, aux, numerics, scale::Real) =
    scaled_loglik_batch(ℓ, y, offset, scale, xs, θ, aux, numerics)

# GMRFLib_ai_vb_prepare_mean for one observation: the Gauss–Hermite
# expectations of the log-likelihood's first two derivatives in the predictor
# N(m, s²), as the coefficients B d E[ℓ'] and C d E[ℓ''] (times -1).
function compat_vb_coefficients(ℓ, y, offset, θ, aux, d, m, s, numerics; scale = nothing)
    xp, wp = GHQ15_COMPILED
    ls = vb_loglik_batch(ℓ, y, offset, [fma(s, x, m) for x in xp], θ, aux, numerics, scale)
    a0 = a1 = b0 = b1 = 0.0                  # GMRFLib_ddot2: two lanes each
    for k in eachindex(xp)
        l = ls[k]
        wx = wp[k] * xp[k]
        wx2 = wp[k] * fma(xp[k], xp[k], -1.0)
        if isodd(k)
            a0, b0 = fma(l, wx, a0), fma(l, wx2, b0)
        else
            a1, b1 = fma(l, wx, a1), fma(l, wx2, b1)
        end
    end
    # the sixteenth (zero) terms complete the second lanes
    B = (a0 + 0.0) + fma(0.0, 0.0, a1)
    C = (b0 + 0.0) + fma(0.0, 0.0, b1)
    s_inv = 1.0 / s
    return B * (-d * s_inv), C * (-d * (s_inv * s_inv))
end

# The combinations of the corrected `nodes` that the constraints fix, as R-INLA
# with the fixes finds them (fix/124-vb-mean-correction-constrained-combinations):
# the constraint rows whose coefficients vanish off the nodes, in the units of
# the VB correction's steps (the coefficients times the nodes' sds), each
# orthogonalised against the previous ones (modified Gram–Schmidt, R-INLA's
# fma's) and normalised, or dropped when it is numerically in their span. The
# columns of the result are an orthonormal basis of the combinations.
function vb_fixed_combinations(constraint::Union{Nothing, GMRFLibConstraint}, nodes::AbstractVector{<:Integer},
                               sd::AbstractVector{Float64}, n::Integer)
    nv = length(nodes)
    constraint === nothing && return zeros(nv, 0)
    A = constraint.A
    nc = size(A, 1)
    in_vb = falses(n)
    in_vb[nodes] .= true
    outside = falses(nc)
    for i in 1:n, k in 1:nc
        !in_vb[i] && A[k, i] != 0.0 && (outside[k] = true)
    end
    W = zeros(nv, nc)
    nw = 0
    w = zeros(nv)
    for k in 1:nc
        outside[k] && continue
        norm0 = 0.0
        for (jj, j) in enumerate(nodes)
            w[jj] = (sd[j] > 0.0 ? sd[j] : 1.0) * A[k, j]
            norm0 = fma(w[jj], w[jj], norm0)
        end
        for l in 1:nw
            dot = 0.0
            for jj in 1:nv
                dot = fma(W[jj, l], w[jj], dot)
            end
            for jj in 1:nv
                w[jj] = fma(-dot, W[jj, l], w[jj])
            end
        end
        norm = 0.0
        for jj in 1:nv
            norm = fma(w[jj], w[jj], norm)
        end
        norm > eps(Float64) * norm0 || continue
        norm = sqrt(norm)
        nw += 1
        for jj in 1:nv
            W[jj, nw] = w[jj] / norm
        end
    end
    return W[:, 1:nw]
end

# vb_mean_correction as GMRFLib_ai_vb_correct_mean_preopt computes it on the
# TAUCS engine's approximation r.compat: the covariance columns
# M = Σ[:, nodes] (TAUCS's solves corrected for the constraints) divided by
# the nodes' sds, MᵀQ̃M + εI inverted by GSL's Cholesky factor (or its
# eigenvalues), the Gauss–Hermite coefficients of each observation in its
# predictor's marginal, and the gradient Q_p(μ - μ_p) + Aᵀb with GMRFLib's
# products, iterated as R-INLA iterates. R-INLA with the fixes takes the
# steps in units of the nodes' sds (fix/122-vb-mean-correction-units):
# R-INLA's own M is unscaled, so its ε is in the units of the nodes'
# variances, and its correction depends on the units of the covariates. In
# those units the combinations of the nodes that the constraints fix
# (`vb_fixed_combinations`) would get only ε, so R-INLA with the fixes adds
# c·WWᵀ along them, c the largest diagonal element
# (fix/124-vb-mean-correction-constrained-combinations). R-INLA with the fixes
# forms the matrix from the expected curvatures of the iteration that updates
# it, where R-INLA's stays the Gaussian approximation's precision at the mode
# (fix/137-vb-mean-correction-hessian-never-updated), and drops a correction
# that has not converged in its iterations, where R-INLA keeps the last iterate
# (fix/139-vb-mean-correction-unconverged-kept).
function compat_vb_mean(model::LatentGaussianModel, r::LaplaceResult, nodes::AbstractVector{<:Integer};
                        iter_max::Integer = 25, emergency::Real = 25, hessian_update::Integer = 2,
                        Σ::SparseMatrixCSC{Float64, Int} = gmrflib_qinv(r.compat.problem))
    pre = compat_preopt(model)
    p = r.compat.problem
    n = nlatent(model)
    sd = [sqrt(Σ[i, i]) for i in 1:n]
    x = copy(p.mean_constr)
    x0 = copy(x)
    nodes = sort(collect(nodes))
    nv = length(nodes)
    E = zeros(n, nv)
    for (c, j) in enumerate(nodes)
        E[j, c] = 1.0
    end
    M = gmrflib_qsolves(p, E)
    for (c, j) in enumerate(nodes)
        scale = sd[j] > 0 ? 1.0 / sd[j] : 1.0
        M[:, c] .*= scale
    end
    Mt = Matrix(M')
    W = vb_fixed_combinations(p.constraint, nodes, sd, n)
    full = component_theta(model, r.θ)
    prior_values = nonzeros(r.prior_precision)
    prior_rows = compat_prior_rows(pre, prior_values)
    μp = compat_prior_mean(model, full)
    _, pvar = compat_predictor_moments(pre, Σ, x)
    npred = npredictor(model)
    # R-INLA with the fixes (fix/137-vb-mean-correction-hessian-never-updated)
    # recomputes MᵀQM + εI, and inverts it, in its first `hessian_update`
    # iterations and when the steps grow, from the precision at that
    # iteration's expected curvatures (GMRFLib_preopt_Qfunc, untabulated): the
    # Hessian of the correction's objective. It inverts by Cholesky until a
    # factorisation fails, and then by eigenvalues (`try_first`).
    try_first = Ref(true)
    MMinv = Matrix{Float64}(undef, 0, 0)
    errors = Float64[]
    δ_previous = zeros(nv)
    block_scales = [observation_scales(model, full, b) for b in eachindex(model.observations)]
    for iter in 0:iter_max
        update = iter + 1 <= hessian_update || (iter >= 2 && errors[iter] > errors[iter - 1])
        pmean = compat_predictor_mean(pre, x)
        bb, cc = zeros(npred), zeros(npred)
        for (b, block) in enumerate(model.observations), (i, row) in enumerate(block.rows)
            d = block.weights[i]
            iszero(d) && continue
            scales = block_scales[b]
            B, C = compat_vb_coefficients(block.likelihood, block.y[i], model.offset[row], full[b],
                                          observation_aux(block.aux, i), d, pmean[row], sqrt(pvar[row]), INLACompat();
                                          scale = scales === nothing ? nothing : scales[i])
            isnan(B) || isnan(C) || (bb[row] = B; cc[row] = C)
        end
        gradient = gmrflib_Qx(prior_rows, x .- μp)
        for i in 1:n
            gradient[i] += idxval_dot(pre.cols[i], bb)
        end
        if update
            MM = vb_mean_matrix(Mt, M, compat_precision(pre, prior_values, cc), W)
            MMinv = gmrflib_spd_inverse(MM, GSL_ROOT3_DBL_EPSILON, INLACompat(); try_first)
        end
        δ = fused_gemv(1.0, MMinv, fused_gemv(-1.0, Mt, gradient))
        any(isnan, δ) && return vb_mean_abandoned(x0, r.θ, :nan)
        cyclic = false
        if iter > 0
            s0 = s1 = 0.0
            for i in 1:2:(nv - 1)
                s0 = fma(δ[i] + δ_previous[i], δ[i] + δ_previous[i], s0)
                s1 = fma(δ[i + 1] + δ_previous[i + 1], δ[i + 1] + δ_previous[i + 1], s1)
            end
            isodd(nv) && (s0 = fma(δ[nv] + δ_previous[nv], δ[nv] + δ_previous[nv], s0))
            cyclic = sqrt(((s0 + 0.0) + s1) / nv) < eps(Float32)
            cyclic && (δ .*= 0.5)
        end
        δ_previous = δ
        Δ = fused_gemv(1.0, M, δ)
        err = 0.0
        for i in 1:n
            a = abs(Δ[i] / sd[i])
            err = max(err, a)
            a > 5.001 && (Δ[i] = 5.001 * sd[i] * sign(Δ[i]))
        end
        push!(errors, err)
        k = length(errors)
        k >= 4 && errors[k] > errors[k - 1] > errors[k - 2] > errors[k - 3] &&
            return vb_mean_abandoned(x0, r.θ, :growing)
        x .+= Δ
        maximum(abs.(x .- x0) ./ sd) >= emergency && return vb_mean_abandoned(x0, r.θ, :emergency; emergency)
        (err < 0.01 || cyclic) && break
        # R-INLA with the fixes drops a correction that has not converged in
        # its iterations (fix/139-vb-mean-correction-unconverged-kept), with
        # a warning; R-INLA's check was never reached, and it kept the last
        # iterate.
        iter == iter_max - 1 && return vb_mean_abandoned(x0, r.θ, :unconverged; steps = iter_max, last = err)
    end
    return x
end

# The matrix of R-INLA's VB correction of the means: MᵀQM + εI (ε =
# FLT_EPSILON), its products as GMRFLib's, with c·WWᵀ along the combinations
# of the nodes that the constraints fix, c its largest diagonal element
# (fix/124-vb-mean-correction-constrained-combinations).
function vb_mean_matrix(Mt::Matrix{Float64}, M::Matrix{Float64}, Q::SparseMatrixCSC{Float64, Int}, W::Matrix{Float64})
    nv = size(M, 2)
    MM = force_symmetric!(gmrflib_dgemm_sym(Mt, gmrflib_QM(sparse(Q'), M)))
    for i in 1:nv
        MM[i, i] += Float64(eps(Float32))
    end
    if size(W, 2) > 0
        c = MM[1, 1]
        for i in 2:nv
            MM[i, i] > c && (c = MM[i, i])
        end
        for i in 1:nv, j in i:nv
            s = 0.0
            for l in axes(W, 2)
                s = fma(W[i, l], W[j, l], s)
            end
            MM[i, j] = MM[j, i] = fma(c, s, MM[i, j])
        end
    end
    return MM
end

# GMRFLib_ai_vb_prepare_variance for one observation: the Gauss–Hermite
# coefficients B and C of -dᵢ E[log π(yᵢ | η)] for η ~ N(m, s²) (its first
# and second derivatives in s², in R-INLA's terms), with R-INLA's weight
# tables w(z² - 1) and w(3 - 6z² + z⁴) and GMRFLib's dot products.
function compat_vb_variance_coefficients(ℓ, y, offset, θ, aux, d, m, s, numerics; scale = nothing)
    iszero(d) && return (0.0, 0.0)
    xp, wp = GHQ15_COMPILED
    w2, w3 = zeros(length(xp)), zeros(length(xp))
    for k in eachindex(xp)
        z2 = xp[k] * xp[k]
        w2[k] = wp[k] * (z2 - 1.0)
        w3[k] = wp[k] * fma(z2, z2, fma(-6.0, z2, 3.0))
    end
    ls = vb_loglik_batch(ℓ, y, offset, [fma(s, x, m) for x in xp], θ, aux, numerics, scale)
    s2_inv = 1.0 / (s * s)
    return ((-d * gmrflib_ddot(w2, ls)) * 0.5) * s2_inv, ((-d * gmrflib_ddot(w3, ls)) * 0.25) * (s2_inv * s2_inv)
end

"""
    compat_vb_variance(model, r, μ, nodes; Σ, iter_max = 25, hessian_update = 2, hessian = :full)

R-INLA's variational-Bayes correction of the latent variances
(`GMRFLib_ai_vb_correct_variance_preopt`, `control.vb`'s strategy
`"variance"`) at one configuration, on the TAUCS engine's approximation `r`
and the VB-corrected mean `μ`, in R-INLA's arithmetic. It adds `cⱼτⱼ` to the
diagonal of the precision at the `nodes`, with `cⱼ ∝ 1/sdⱼ` scaled to unit
geometric mean, and takes Newton steps in `τ` on the negative ELBO
`Σᵢ dᵢ E[-log π(yᵢ | ηᵢ)] + ½(tr(Q_p Σ) - log|Σ|)`, the Hessian from the
first `hessian_update` iterations (`:full`, `:partial` with the likelihood
only on its diagonal, or `:diagonal`), until the largest change of a latent
sd (`√KL`) is below 0.005 or after `iter_max` iterations.

Returns the corrected GMRF problem (with the mode's constrained mean, as
R-INLA restores it), its `Q⁻¹`, the latent sds, and the state
`(nodes, scale = c, tau = τ, step = the last Newton step)`. When a
factorisation fails, R-INLA leaves the variances uncorrected: `problem`,
`Σ` and `sd` are then `nothing`, and `state` is where the iteration stopped
(R-INLA nevertheless stores and samples from that state's precision, its
last step subtracted once more).
"""
function compat_vb_variance(model::LatentGaussianModel, r::LaplaceResult, μ::AbstractVector{Float64},
                            nodes::AbstractVector{<:Integer}; Σ::SparseMatrixCSC{Float64, Int} = gmrflib_qinv(r.compat.problem),
                            iter_max::Integer = 25, hessian_update::Integer = 2, hessian::Symbol = :full)
    pre = compat_preopt(model)
    p0 = r.compat.problem
    n = nlatent(model)
    nodes = sort(collect(nodes))
    nv = length(nodes)
    full = component_theta(model, r.θ)
    prior_rows = compat_prior_rows(pre, nonzeros(r.prior_precision))
    prior_row(j) = (rowvals(prior_rows)[nzrange(prior_rows, j)], nonzeros(prior_rows)[nzrange(prior_rows, j)])
    data = sort!([(row, b, i) for (b, block) in enumerate(model.observations) for (i, row) in enumerate(block.rows)
                  if !iszero(block.weights[i])])
    sd = [sqrt(Σ[i, i]) for i in 1:n]
    c = zeros(n)
    csum = 0.0
    for j in nodes
        c[j] = 1.0 / sd[j]
        csum += amath_log(c[j])
    end
    csum = 1.0 / amath_exp(csum / nv)
    for j in nodes
        c[j] *= csum
    end
    τ, δ, H = zeros(nv), zeros(nv), zeros(nv, nv)
    problem, Σk = p0, Σ
    for iter in 0:iter_max
        if iter > 0
            # Qfunc's diagonal gains control.inla's diagonal d, and at the
            # nodes the correction (c_add = d + cⱼτⱼ, fused).
            Q = copy(r.compat.Q)
            d = r.compat.diagonal
            if !iszero(d)
                isnode = falses(n)
                isnode[nodes] .= true
                for i in 1:n
                    isnode[i] || (Q[i, i] += d)
                end
            end
            for (jj, j) in enumerate(nodes)
                Q[j, j] += iszero(d) ? c[j] * τ[jj] : fma(c[j], τ[jj], d)
            end
            problem = try
                gmrflib_problem(pre.symbolic, Q, zeros(n), pre.constraint; diagonal = kriging_regularisation(INLACompat()))
            catch e
                e isa PosDefException || rethrow()
                return (problem = nothing, Σ = nothing, sd = nothing,
                        state = (nodes = nodes, scale = c[nodes], tau = τ, step = δ))
            end
            Σk = gmrflib_qinv(problem)
            change = 0.0
            for i in 1:n
                sd_new = sqrt(Σk[i, i])
                ratio = sd_new / sd[i]
                change = max(change, 0.5 * fma(2.0, amath_log(sd[i] / sd_new), fma(ratio, ratio, -1.0)))
                sd[i] = sd_new
            end
            (sqrt(change) < 0.005 || iter == iter_max) && break
        end
        pmean, pvar = compat_predictor_moments(pre, Σk, μ)
        BB, CC = zeros(length(data)), zeros(length(data))
        block_scales = [observation_scales(model, full, b) for b in eachindex(model.observations)]
        for (k, (row, b, i)) in enumerate(data)
            block = model.observations[b]
            scales = block_scales[b]
            BB[k], Ck = compat_vb_variance_coefficients(block.likelihood, block.y[i], model.offset[row], full[b],
                                                        observation_aux(block.aux, i), block.weights[i], pmean[row],
                                                        sqrt(pvar[row]), INLACompat();
                                                        scale = scales === nothing ? nothing : scales[i])
            CC[k] = max(0.0, Ck)
        end
        # Σ's columns at the nodes (GMRFLib_Qsolve) and the predictors' covariances with them
        cols = [vec(gmrflib_qsolves(problem, (e = zeros(n, 1); e[j, 1] = 1.0; e))) for j in nodes]
        S = [idxval_dot(pre.rows[row], cols[ii]) for (row, _, _) in data, ii in 1:nv]
        gradient = zeros(nv)
        iter < hessian_update && fill!(H, 0.0)
        for ii in 1:nv
            i, ci = nodes[ii], cols[ii]
            mell = 0.0
            for k in eachindex(data)
                mell = fma(-BB[k], S[k, ii] * S[k, ii], mell)
            end
            trace0 = trace1 = 0.0
            for j in 1:n
                idx, values = prior_row(j)
                trace0 = fma(values[1], -(ci[j] * ci[j]), trace0)
                t = 0.0
                for q in 2:length(idx)
                    t = fma(-values[q], ci[idx[q]], t)
                end
                trace1 = fma(2.0 * ci[j], t, trace1)
            end
            gradient[ii] = fma(0.5, (trace0 + trace1) + ci[i], mell) * c[i]
            iter < hessian_update || continue
            for jj in ii:(hessian === :diagonal ? ii : nv)
                j, cj = nodes[jj], cols[jj]
                twoC1 = 2.0 * ci[j]
                mell = 0.0
                if hessian === :full || (hessian === :partial && ii == jj)
                    for k in eachindex(data)
                        s = S[k, ii] * S[k, jj]
                        mell = fma(s, fma(CC[k], s, BB[k] * twoC1), mell)
                    end
                end
                trace0 = trace1 = 0.0
                for k in 1:n
                    idx, values = prior_row(k)
                    trace0 = fma(values[1] * ci[k], cj[k], trace0)
                    t = 0.0
                    for q in 2:length(idx)
                        t = fma(values[q], fma(ci[k], cj[idx[q]], cj[k] * ci[idx[q]]), t)
                    end
                    trace1 += t
                end
                # (mell + ½(trace0 2C₁ + trace1 2C₁ - C₁²)) cᵢcⱼ; C₁², squared before the loops, is not fused
                value = (fma(0.5, fma(trace0, twoC1, trace1 * twoC1) - ci[j] * ci[j], mell) * c[i]) * c[j]
                H[ii, jj] = H[jj, ii] = ii == jj ? max(0.0, value) : value
            end
        end
        # R-INLA inverts the Hessian from its eigenvalues without trying the Cholesky factor first
        iter < hessian_update && (H = gmrflib_spd_inverse(H, GSL_ROOT3_DBL_EPSILON, INLACompat(); cholesky_first = false))
        δ = fused_gemv(1.0, H, gradient)
        τ .-= δ
    end
    copyto!(problem.mean_constr, p0.mean_constr)
    return (problem = problem, Σ = Σk, sd = sd, state = (nodes = nodes, scale = c[nodes], tau = τ, step = δ))
end

# latent_configuration on the TAUCS engine's approximation: Q⁻¹ by GMRFLib,
# the VB-corrected mean (and variances, at `variance_nodes`), the
# predictor's moments and the linear combinations as R-INLA computes them.
# The corrected variances rescale each node's density, as
# GMRFLib_density_new_user_stdev does: its sd becomes the original sd times
# the ratio of the new to the original.
function compat_latent_configuration(model::LatentGaussianModel, c::ThetaConfiguration, nodes, lincombs::AbstractMatrix,
                                     lincomb_ends = nothing; variance_nodes = Int[], vb::VBOptions = VBOptions())
    r = c.laplace
    pre = compat_preopt(model)
    problem = r.compat.problem
    Σ = gmrflib_qinv(problem)
    # R writes emergency to its program with 7 significant digits (Model.ini)
    μ = isempty(nodes) || c.early_stopped ? r.mode :
        compat_vb_mean(model, r, nodes; Σ = Σ, iter_max = vb.iter_max, emergency = ini_digits(vb.emergency, 7),
                       hessian_update = vb.hessian_update)
    std_sd = [c_sqrt(Σ[i, i]) for i in axes(Σ, 1)]
    scale, state = ones(length(std_sd)), nothing
    if !(isempty(variance_nodes) || c.early_stopped)
        v = compat_vb_variance(model, r, μ, variance_nodes; Σ = Σ, iter_max = vb.iter_max, hessian_update = vb.hessian_update,
                               hessian = vb.hessian_strategy)
        if v.problem !== nothing
            problem, Σ, state = v.problem, v.Σ, v.state
            scale = v.sd ./ std_sd
        end
    end
    predictor_mean, predictor_variance = compat_predictor_moments(pre, Σ, μ)
    lc = compat_lincombs(problem, lincombs, μ, lincomb_ends)
    return LatentConfiguration(μ, std_sd .* scale, predictor_mean, c_sqrt.(predictor_variance),
                               compat_predictor_mean(pre, r.mode), lc.mean, lc.mode, lc.covariance, predictor_variance,
                               std_sd, scale, state)
end

# C's sqrt, as R-INLA takes it: NaN below zero, where a variance of an
# improper posterior cancels to a negative number.
c_sqrt(x::Float64) = x < 0 ? NaN : sqrt(x)

# GMRFLib_ai_compute_lincomb: the linear combinations aᵀx (the columns of
# `lincombs`, their weights in node order) at one configuration, on TAUCS's
# factor L in R-INLA's ordering. v = L⁻¹a by the forward solve from a's first
# node in that ordering, to the last node at the first configuration and
# afterwards to the last nonzero of v it found (`ends`, which changes the
# length of ArmPL's ddot); Cov(aᵢᵀx, aⱼᵀx) = vᵢᵀvⱼ over their common range
# less the constraints' correction; the means at the constrained mode and at
# the VB-corrected mean `μ`, summed in node order.
function compat_lincombs(problem::GMRFLibProblem, lincombs::AbstractMatrix, μ::AbstractVector, ends = nothing)
    L = sparse(lincombs)
    n, nlc = size(L)
    remap = problem.factor.symbolic.remap
    constr_m, qi_at_m = problem.constr_m, problem.qi_at_m
    nc = problem.constraint === nothing ? 0 : size(constr_m, 2)
    entries(j) = zip(view(rowvals(L), nzrange(L, j)), view(nonzeros(L), nzrange(L, j)))
    from = [minimum(remap[k] for (k, _) in entries(j)) for j in 1:nlc]
    to = ends === nothing ? fill(n, nlc) : ends
    v = map(1:nlc) do j
        x = zeros(n)
        for (k, a) in entries(j)
            x[remap[k]] = a
        end
        return taucs_solve_l_range!(x, problem.factor, from[j], to[j])[from[j]:to[j]]
    end
    function correction(i, j)
        c = 0.0
        for l in 1:nc
            w = ww = 0.0
            for (k, a) in entries(i)
                w = fma(a, constr_m[k, l], w)
            end
            for (k, a) in entries(j)
                ww = fma(a, qi_at_m[k, l], ww)
            end
            c = fma(w, ww, c)
        end
        return c
    end
    covariance = zeros(nlc, nlc)
    for i in 1:nlc, j in i:nlc
        lo, hi = max(from[i], from[j]), min(to[i], to[j])
        c = lo <= hi ? armpl_ddot(view(v[i], (lo - from[i] + 1):(hi - from[i] + 1)),
                                  view(v[j], (lo - from[j] + 1):(hi - from[j] + 1))) : 0.0
        covariance[i, j] = covariance[j, i] = nc > 0 ? c - correction(i, j) : c
    end
    mode, mean = zeros(nlc), zeros(nlc)
    for j in 1:nlc, (k, a) in entries(j)
        mode[j] = fma(a, problem.mean_constr[k], mode[j])
        mean[j] = fma(a, μ[k], mean[j])
    end
    return (; mode, mean, covariance)
end

# Where the forward solves of compat_lincombs end after the first
# configuration: at the last nonzero of L⁻¹a found there.
function compat_lincomb_ends(c::ThetaConfiguration, lincombs::AbstractMatrix)
    problem = c.laplace.compat.problem
    L = sparse(lincombs)
    remap = problem.factor.symbolic.remap
    n = size(L, 1)
    return map(1:size(L, 2)) do j
        x = zeros(n)
        for (k, a) in zip(view(rowvals(L), nzrange(L, j)), view(nonzeros(L), nzrange(L, j)))
            x[remap[k]] = a
        end
        from = minimum(remap[k] for k in view(rowvals(L), nzrange(L, j)))
        last = findlast(!iszero, view(taucs_solve_l_range!(x, problem.factor, from, n), from:n))
        # weights that are all zero: R-INLA's end is just before the start, or the last node
        # when that is the first (its -1 for "not yet found")
        return last === nothing ? (from == 1 ? n : from - 1) : last + from - 1
    end
end
