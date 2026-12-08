# Marginals of the latent field and the linear predictors: per-θ Gaussian
# approximations with R-INLA's VB mean correction, mixed over the θ design.
# Docs: docs/src/guide/numerics.md.

"""
    vb_nodes(model; limit = 30, limit_max = 1024, numerics = ExactNumerics())

R-INLA's VB nodes for the mean correction, and all fixed effects. For a term
of `n` nodes per group and replicate, `limit` is first capped at
`limit_max/(number of terms × groups × replicates)`; then every node is
used if `n ≤ limit`, otherwise `limit` nodes spread evenly over each group
and replicate. A term whose `vb_correct` lists nodes takes those in each
group and replicate (if the cap is positive). Copies are not corrected,
except under `INLACompat` (see `vb_correct`).
"""
function vb_nodes(model::LatentGaussianModel; limit::Integer = 30, limit_max::Integer = 1024,
                  numerics::Numerics = ExactNumerics())
    nf = length(model.terms)
    nodes = Int[]
    for (k, term) in enumerate(model.terms)
        vb_correct(term, numerics) || continue
        ng, nr = ngroup(term), term.nrep
        n = length(model.ranges[k]) ÷ (ng * nr)
        lim = max(0, min(limit, limit_max ÷ (nf * ng * nr)))
        lim > 0 || continue
        offset = first(model.ranges[k]) - 1
        if term.vb_correct isa Vector{Int}
            append!(nodes, sort!(unique!([offset + i + g * n + r * n * ng for r in 0:(nr - 1) for g in 0:(ng - 1)
                                          for i in term.vb_correct if i <= n])))
        elseif n <= lim
            append!(nodes, offset .+ (1:(n * ng * nr)))
        else
            len = max(1, n ÷ lim)
            first_index = max(1, len ÷ 2)
            selected = [offset + (j * len + first_index) % n + g * n + r * n * ng + 1
                        for r in 0:(nr - 1) for g in 0:(ng - 1) for j in 0:(lim - 1)]
            append!(nodes, sort!(unique!(selected)))
        end
    end
    append!(nodes, model.ranges[end])
    return nodes
end

"""
    gaussian_data(model)

Whether every observation is Gaussian (including R-INLA's agaussian and
ggaussian) with the identity link, in which case R-INLA takes one exact
Newton step and switches the VB correction off; never with the model's
`gaussian_check = false` (R-INLA's `disable.gaussian.check`).
"""
gaussian_data(model::LatentGaussianModel) = model.gaussian_check && all(is_gaussian_identity, model.observations)

"""
    VBOptions(; enable = :auto, strategy = :mean, iter_max = 25, emergency = 25,
              f_enable_limit = (30, 25, 1024, 768), hessian_update = 2, hessian_strategy = :full)

The options of the variational-Bayes corrections, R-INLA's `control.vb`,
which `inla`'s `vb` takes as a `NamedTuple` (`vb = (strategy = :variance,
iter_max = 10)`):

* `enable`: `:auto`, R-INLA's rule, makes them unless all data are Gaussian
  with the identity link; `true` or `false`. R-INLA does not make them for
  Gaussian data whatever `enable` says, nor does [`INLACompat`](@ref);
  [`ExactNumerics`](@ref) does if asked.
* `strategy`: `:mean` corrects the means, `:variance` the variances too.
* `iter_max`: the largest number of iterations of each correction (at least
  one).
* `emergency`: the mean correction is abandoned if it moves a node by this
  many sd or more.
* `f_enable_limit`: `(mean, variance, mean_max, variance_max)`: the nodes of
  an `f()` term that the correction of the means (variances) takes are all of
  them if there are at most `mean` (`variance`) per group and replicate,
  otherwise that many spread evenly, the limit first capped at `mean_max`
  (`variance_max`) divided by the number of terms, groups and replicates; a
  limit of zero leaves the term out. Fixed effects are always taken (see
  [`vb_nodes`](@ref)).
* `hessian_update`, `hessian_strategy`: the correction of the variances
  evaluates its Hessian in its first `hessian_update` iterations (at least
  one), `:full`, `:partial` (the likelihood's part on its diagonal only) or
  `:diagonal` (`:default` is `:full`). `ExactNumerics` evaluates the exact
  Hessian in every iteration of both corrections, and so ignores them.

Under `INLACompat`, `emergency` is rounded to 7 significant digits, as R
writes it to R-INLA's program.
"""
struct VBOptions
    enable::Union{Bool, Symbol}
    strategy::Symbol
    iter_max::Int
    emergency::Float64
    f_enable_limit::NTuple{4, Int}
    hessian_update::Int
    hessian_strategy::Symbol
end

function VBOptions(; enable = :auto, strategy = :mean, iter_max::Integer = 25, emergency::Real = 25,
                   f_enable_limit = (30, 25, 1024, 768), hessian_update::Integer = 2, hessian_strategy = :full)
    enable in (:auto, true, false) || throw(ArgumentError("vb's enable must be :auto, true or false"))
    strategy = Symbol(lowercase(string(strategy)))
    strategy in (:mean, :variance) || throw(ArgumentError("vb's strategy must be :mean or :variance"))
    hessian_strategy = Symbol(lowercase(string(hessian_strategy)))
    hessian_strategy === :default && (hessian_strategy = :full)
    hessian_strategy in (:full, :partial, :diagonal) ||
        throw(ArgumentError("vb's hessian_strategy must be :full, :partial or :diagonal"))
    length(f_enable_limit) == 4 || throw(ArgumentError("vb's f_enable_limit needs 4 values"))
    emergency != 0 || throw(ArgumentError("vb's emergency must not be zero"))
    return VBOptions(enable, strategy, max(1, iter_max), abs(Float64(emergency)), Tuple(Int.(f_enable_limit)),
                     max(1, hessian_update), hessian_strategy)
end

# `vb` as inla takes it: nothing (R-INLA's defaults), true or false (the
# correction of the means), :mean or :variance, a NamedTuple of options.
vb_options(::Nothing) = VBOptions()
vb_options(vb::Bool) = VBOptions(; enable = vb)
function vb_options(vb::Symbol)
    vb in (:mean, :variance) || throw(ArgumentError("vb must be true, false, :mean, :variance or a NamedTuple of options"))
    return VBOptions(; enable = true, strategy = vb)
end
vb_options(vb::NamedTuple) = VBOptions(; vb...)
vb_options(vb::VBOptions) = vb

# Whether the corrections are made: R-INLA turns them off for Gaussian data.
function vb_enabled(o::VBOptions, model::LatentGaussianModel, numerics::Numerics)
    o.enable === false && return false
    gaussian_data(model) || return true
    return o.enable === true && !(numerics isa INLACompat)
end

# GMRFLib_gsl_spd_inv: Cholesky inverse, or the eigen pseudo-inverse dropping
# eigenvalues ≤ tol × the largest.
function spd_inverse(A::AbstractMatrix, tol::Real)
    F = cholesky(Symmetric(A); check = false)
    issuccess(F) && return inv(F)
    λ, V = eigen(Symmetric(A))
    keep = λ .> tol * maximum(λ)
    return V[:, keep] * Diagonal(1 ./ λ[keep]) * V[:, keep]'
end

"""
    vb_mean_correction(model, θ, result, nodes; iter_max = 25, emergency = 25, tolerance = 1e-8, numerics = nothing,
                       combinations = nothing)

The variational-Bayes correction of the latent mean at one `θ` (R-INLA's
`GMRFLib_ai_vb_correct_mean_preopt`). Starting at the Laplace mode with the
Gaussian approximation's covariance Σ fixed, it minimises the negative ELBO
`Σᵢ dᵢ E[-log π(yᵢ | ηᵢ)] + ½ (μ - μ_p)ᵀ Q_p (μ - μ_p)` over shifts in the span
of the covariance columns `Σ[:, nodes]`, until no node moves by more than
`tolerance` sd: the correction's fixed point.

Its steps are Newton steps in the span with the objective's Hessian there,
`H = Mᵀ(Q_p + Aᵀ diag(dᵢ E[-∂²log π(yᵢ | ηᵢ)]) A)M`, `M`'s columns the nodes'
covariance columns divided by their sds (so that `H` does not depend on the
nodes' units), regularised as in Levenberg–Marquardt: `H + λI` with `λ = ε`
(`FLT_EPSILON`, which R-INLA adds too) or, where that is not positive definite,
the first of 10ε, 100ε, … that is. A step that would move a node by more than
5 sd is scaled down to 5 sd as a whole. A step that moves a node by 0.01 sd
or more (R-INLA's convergence threshold) is then halved, up to 30 times,
until it decreases the objective by at least 10⁻⁴ of what its slope along
the step promises (Armijo's condition), so that such steps cannot overshoot.
Smaller steps are taken in full: the expectations' derivatives are those of
Stein's identity, from the log-likelihoods alone (`E[ℓ'] = E[ℓ Z]/s`), whose
quadrature agrees with the derivatives of the quadrature of `E[ℓ]` only to
its accuracy, so that near the fixed point a step need not decrease the
objective as the quadrature evaluates it (in a refit whose predictor's sd is
600 times the likelihood's width, the objective rises along a step of
0.0046 sd along which Stein's slope says it falls).

Combinations of the nodes that the constraints fix (a sum to zero over a term
whose nodes are all corrected) are left out of the span: `M`'s columns cancel
along them, but only up to rounding, which the steps would otherwise follow
without settling. `combinations` is their basis,
`constrained_combinations(constraints, nodes)`, which does not depend on `θ`:
callers correcting many configurations compute it once; it is computed here if
`nothing`.

The expectations use 15-point Gauss–Hermite quadrature. The iteration also stops
at the floor of rounding, when a step of less than `√tolerance` sd is not half
the previous one. The correction is abandoned (the mode is returned) if the
expected log-likelihood of an observation is not finite at the mode (the
predictor's Gaussian approximation reaches where the likelihood vanishes or
overflows; the warning names the observation and the point), if a node moves
by `emergency` sd or more, if the steps grow three times in a row (above that
floor), or if a step is NaN or no `λ` up to 10⁸ makes `H + λI` positive
definite. After `iter_max` steps, or if no halving of a step decreases the
objective, the last iterate is kept, with a warning. Under
[`INLACompat`](@ref) (`numerics`) the log-likelihoods are R-INLA's (see
[`loglik`](@ref)).

R-INLA (`compat_vb_mean` under `INLACompat`) takes Newton steps with the
Gaussian approximation's precision Q̃ instead, `MᵀQ̃M + εI`, and stops when
no node moved by more than 0.01 sd, short of the fixed point (by up to
10⁻⁴ sd in the package's tests, whose corrections reach 0.5 sd). It means
to recompute its matrix in its first two iterations and when the steps
grow, but recomputes it from Q̃ each time: where the expected curvatures
differ from the mode's, its steps converge slowly, or oscillate without
converging. R-INLA with the fixes
(`fix/137-vb-mean-correction-hessian-never-updated`), and so `INLACompat`,
recompute it there from that iteration's expected curvatures, the objective's
Hessian as here, but take its steps in full. After `iter_max` iterations
R-INLA keeps the last iterate; R-INLA with the fixes drops it, with a warning
(`fix/139-vb-mean-correction-unconverged-kept`), since its undamped steps
can leave it worse than the mode. Here, whose steps of 0.01 sd or more
decrease the objective, the last iterate is kept, with a warning. Its `M`
is the unscaled covariance columns, so that its ε is in the units of the
nodes' variances: along a node whose variance is about ε or less (the
coefficient of a covariate in large units, such as a distance in km) it
damps the steps, and R-INLA stops further from the fixed point, which steps
regularised so take hundreds of iterations to reach. R-INLA with the fixes
(`fix/122-vb-mean-correction-units`), and so `INLACompat`, divide `M`'s
columns by the nodes' sds, as here. In those units its matrix is only ε
along the combinations that the constraints fix, where its steps would
follow the rounding without converging, so R-INLA with the fixes, and
`INLACompat`, add `c·WWᵀ` to it, `W` an orthonormal basis of the
constraint rows that lie on the nodes and `c` the matrix's largest diagonal
element (`fix/124-vb-mean-correction-constrained-combinations`): only the
combinations that single rows fix, not those of rows that also reach other
nodes.
"""
function vb_mean_correction(model::LatentGaussianModel, θ::AbstractVector, r::LaplaceResult,
                            nodes::AbstractVector{<:Integer}; iter_max::Integer = 25, emergency::Real = 25,
                            tolerance::Real = 1e-8, numerics::Union{Nothing, Numerics} = nothing,
                            combinations::Union{Nothing, AbstractMatrix} = nothing)
    g, x̂ = laplace_gaussian(r), r.mode
    isempty(nodes) && return x̂
    s = model.structure
    full = component_theta(model, θ)
    Σvalues = pattern_values(s, covariance_on_pattern(g))
    sd = sqrt.(Σvalues[s.diagonal_positions])
    pvar = predictor_variances(s, Σvalues)
    n = length(x̂)
    unit(j) = sd[j] > 0 ? sd[j] : 1.0
    M = reduce(hcat, [conditioned_solve(g, (e = zeros(n); e[j] = 1.0; e)) ./ unit(j) for j in nodes])
    # The combinations of the nodes that the constraints fix leave M singular:
    # its columns cancel along them only up to rounding, which the steps would
    # follow without end. The steps are taken in the complement, in the units
    # of M's columns.
    Z = combinations === nothing ? constrained_combinations(g.constraints, nodes) : combinations
    size(Z, 2) > 0 && (M = M * nullspace((Z .* unit.(nodes))'))
    Qp = r.prior_precision
    bp = prior_linear_term(model, full)
    expectations = vb_mean_objective(model, full, Qp, bp, pvar, numerics)
    x = copy(x̂)
    current = expectations(x)
    current.bad === nothing || return vb_mean_abandoned(x̂, θ, :nonfinite; why = vb_nonfinite_cause(current.bad))
    errors = Float64[]
    for iter in 1:iter_max
        gx = Qp * x .- bp .+ model.A' * current.score
        gradient = M' * gx
        H = M' * ((Qp + model.A' * Diagonal(current.curvature) * model.A) * M)
        δ = levenberg_marquardt_step(Symmetric((H .+ H') ./ 2), gradient)
        δ === nothing && return vb_mean_abandoned(x̂, θ, :indefinite)
        any(isnan, δ) && return vb_mean_abandoned(x̂, θ, :nan)
        Δ = M * δ
        err = maximum(abs.(Δ) ./ sd)
        push!(errors, err)
        k = length(errors)
        k >= 4 && errors[k] > errors[k - 1] > errors[k - 2] > errors[k - 3] &&
            return vb_mean_abandoned(x̂, θ, :growing)
        # The limit of 5 sd scales the whole step: clamping nodes one by one
        # could turn it away from descent.
        err > VB_STEP_LIMIT && (Δ .*= VB_STEP_LIMIT / err)
        # Armijo's sufficient decrease, halving the step, for steps of
        # VB_LINE_SEARCH sd or more; smaller ones are taken in full (see the
        # docstring).
        slope = dot(gx, Δ)
        small = err < VB_LINE_SEARCH
        t, next = 1.0, nothing
        for _ in 0:VB_HALVINGS
            trial = expectations(x .+ t .* Δ)
            if trial.bad === nothing && (small || trial.F <= current.F + VB_ARMIJO * t * slope)
                next = trial
                break
            end
            small && break
            t /= 2
        end
        if next === nothing
            warn_vb_mean(θ, :descent, "stopped short of its fixed point: no step along its Newton direction " *
                                      "(moving a node by up to $err posterior sds) decreased its objective; the " *
                                      "last iterate is kept")
            return x
        end
        x .+= t .* Δ
        current = next
        maximum(abs.(x .- x̂) ./ sd) >= emergency && return vb_mean_abandoned(x̂, θ, :emergency; emergency)
        err < tolerance && return x
        # the floor of rounding: steps that no longer shrink
        k >= 2 && err >= errors[k - 1] / 2 && err < sqrt(tolerance) && return x
    end
    warn_vb_mean(θ, :unconverged, "did not converge in $iter_max steps; its last step is kept")
    return x
end

const VB_STEP_LIMIT = 5.001
const VB_ARMIJO = 1e-4
const VB_HALVINGS = 30
const VB_LINE_SEARCH = 0.01

# The objective of the VB correction of the means at x, the negative ELBO
# F(x) = ½xᵀQₚx - bₚᵀx + Σᵢ dᵢ E[-log π(yᵢ | ηᵢ)], ηᵢ ~ N((Ax)ᵢ, vᵢ), with
# 15-point Gauss–Hermite quadrature: F, the expectations' derivatives in (Ax)ᵢ
# (`score` and `curvature`, in Stein's form, from the log-likelihoods alone),
# and `bad`, the first row whose expectations are not finite (with its
# predictor and the quadrature point that makes them so, offsets included), or
# `nothing`.
function vb_mean_objective(model::LatentGaussianModel, full, Qp, bp, pvar, numerics)
    xghq, wghq = GHQ15
    wx, wx2 = wghq .* xghq, wghq .* (xghq .^ 2 .- 1.0)
    npred = npredictor(model)
    block_scales = [observation_scales(model, full, b) for b in eachindex(model.observations)]
    ℓ = zeros(length(xghq))
    return function (x)
        pmean = model.A * x
        # dᵢ E[-∂log π(yᵢ | ηᵢ)] and dᵢ E[-∂²log π(yᵢ | ηᵢ)] at ηᵢ ~ N((Ax)ᵢ, vᵢ)
        score, curvature = zeros(npred), zeros(npred)
        terms = zeros(npred)
        bad = nothing
        for (b, block) in enumerate(model.observations)
            scales = block_scales[b]
            for (i, row) in enumerate(block.rows)
                d, sdi = block.weights[i], sqrt(pvar[row])
                aux = observation_aux(block.aux, i)
                for j in eachindex(xghq)
                    xj = sdi * xghq[j] + pmean[row]
                    ℓ[j] = scales === nothing ? loglik(block.likelihood, block.y[i], xj + model.offset[row], full[b], aux, numerics) :
                           lp_scaled_loglik(block.likelihood, block.y[i], model.offset[row], scales[i], xj, full[b], aux, numerics)
                end
                E, B, C = dot(ℓ, wghq), dot(ℓ, wx), dot(ℓ, wx2)
                if !(isfinite(E) && isfinite(B) && isfinite(C))
                    j = something(findfirst(!isfinite, ℓ), argmax(abs.(ℓ)))
                    o = model.offset[row]
                    bad === nothing &&
                        (bad = (row = row, η = sdi * xghq[j] + pmean[row] + o, loglik = ℓ[j], mean = pmean[row] + o, sd = sdi))
                    continue
                end
                terms[row] -= d * E
                score[row] += B * (-d / sdi)
                curvature[row] += C * (-d / sdi^2)
            end
        end
        F = 0.5 * dot(x, Qp * x) - dot(bp, x) + sum(terms)
        return (F = F, score = score, curvature = curvature, bad = bad)
    end
end

function vb_nonfinite_cause(bad)
    r(v) = round(v; sigdigits = 4)
    return "the expected log-likelihood of predictor row $(bad.row) is not finite: the log-likelihood is " *
           "$(bad.loglik) at η = $(r(bad.η)), a quadrature point of the predictor's Gaussian approximation " *
           "N($(r(bad.mean)), $(r(bad.sd))²)"
end

# The VB correction of the mean gives up, or stops short of its fixed point,
# without a sign in its result; it warns, once per fit for each reason.
const VB_MEAN_ABANDONED = (indefinite = "no λ up to 10⁸ makes its Newton matrix H + λI positive definite",
                           nan = "a step was NaN", growing = "its steps grew three times in a row")

function vb_mean_abandoned(mode, θ, reason::Symbol; emergency = nothing, steps = nothing, last = nothing,
                           why::Union{Nothing, AbstractString} = nothing)
    why = why !== nothing ? why :
        reason === :emergency ? "it moved a node by $emergency posterior sds or more" :
        reason === :unconverged ? "it did not converge in $steps steps, its last moving a node by $last posterior " *
                                  "sds (R-INLA stops below 0.01; with its fixes it drops such a correction)" :
        VB_MEAN_ABANDONED[reason]
    warn_vb_mean(θ, reason, "was abandoned, and the Laplace mode kept: $why")
    return mode
end

function warn_vb_mean(θ, reason::Symbol, what::AbstractString)
    first_warning(Symbol(:vb_mean_, reason)) || return nothing
    @warn "The VB correction of the latent mean at θ = $θ $what (said once per fit for this reason)"
    return nothing
end

"""
    constrained_combinations(constraints, nodes)

An orthonormal basis of the combinations of the latent `nodes` that the
linear constraints `Cx = e` fix: `(Cᵀy)[nodes]` for each `y` with `Cᵀy` zero
off the nodes, such as all the nodes of a term that sums to zero. The
covariance conditioned on the constraints vanishes on `Cᵀy`, so the nodes'
covariance columns cancel along these combinations.

Only the constraints that reach the nodes, directly or through nodes off
them that they share, can take part. Their `y` span the null space of their
coefficients off the nodes, `B`: the eigenvectors of the Gram matrix `BBᵀ`
whose eigenvalues, `B`'s singular values squared, vanish up to the
rounding of `BBᵀ`, which is relative to the largest eigenvalue (so that
singular values below about √ε of the largest count as zero).
"""
function constrained_combinations(constraints::LinearConstraints, nodes::AbstractVector{<:Integer})
    isempty(constraints) && return zeros(length(nodes), 0)
    C = dropzeros(constraints.C)
    Ct = sparse(C')
    rows_of, nodes_of = rowvals(C), rowvals(Ct)
    on = falses(size(C, 2))
    on[nodes] .= true
    reached, off = falses(size(C, 1)), falses(size(C, 2))
    queue = [r for j in nodes for r in rows_of[nzrange(C, j)]]
    while !isempty(queue)
        r = pop!(queue)
        reached[r] && continue
        reached[r] = true
        for j in nodes_of[nzrange(Ct, r)]
            on[j] || off[j] || (off[j] = true; append!(queue, rows_of[nzrange(C, j)]))
        end
    end
    rows = findall(reached)
    isempty(rows) && return zeros(length(nodes), 0)
    Y = if any(off)
        B = C[rows, off]
        λ, V = eigen(Symmetric(Matrix(B * B')))
        V[:, λ .<= maximum(size(B)) * eps() * maximum(λ)]
    else
        Matrix(1.0I, length(rows), length(rows))
    end
    size(Y, 2) == 0 && return zeros(length(nodes), 0)
    # a basis of their span: combinations of redundant constraints vanish
    Cv = Matrix(C[rows, nodes])'
    F = svd(Cv * Y)
    return F.U[:, F.S .> maximum(size(Cv)) * eps() * norm(Cv)]
end

# The step -(H + λI)⁻¹ g for the first λ of ε, 10ε, 100ε, … (ε = FLT_EPSILON)
# that makes H + λI positive definite; `nothing` if none up to 10⁸ does.
function levenberg_marquardt_step(H::Symmetric, gradient::AbstractVector)
    λ = Float64(eps(Float32))
    while λ <= 1e8
        F = cholesky(H + λ * I; check = false)
        issuccess(F) && return -(F \ gradient)
        λ *= 10
    end
    return nothing
end

"""
    vb_variance_gaussian(g, state)

The Gaussian approximation `g` with the VB-corrected variances of `state`
(see [`LatentConfiguration`](@ref)): its precision's diagonal gains
`scale .* tau` at the `nodes`. `g` itself if `state` is `nothing`. The
corrected Gaussian's mean is not the Laplace mode's (only its covariance is
used).
"""
function vb_variance_gaussian(g::ConditionedGaussian, state)
    state === nothing && return g
    Q = copy(g.Q)
    for (j, c, τ) in zip(state.nodes, state.scale, state.tau)
        Q[j, j] += c * τ
    end
    return ConditionedGaussian(Q, SparseCholesky(Q, true), zeros(size(Q, 1)), g.constraints; δ = g.δ)
end

"""
    vb_variance_correction(model, θ, result, μ, nodes; iter_max = 25, tolerance = 1e-6, numerics = nothing)

The variational-Bayes correction of the latent variances at one `θ` (R-INLA's
`control.vb` strategy `"variance"`), given the VB-corrected mean `μ`. The
precision gains `cⱼτⱼ` on its diagonal at the `nodes`, `cⱼ ∝ 1/sdⱼ` scaled to
unit geometric mean, and `τ` minimises the negative ELBO

    Σᵢ dᵢ E[-log π(yᵢ | ηᵢ)] + ½ tr(Q_p Σ) - ½ log|Σ|,   ηᵢ ~ N((Aμ)ᵢ, (AΣAᵀ)ᵢᵢ),

the expectations by 15-point Gauss–Hermite quadrature, by Newton steps with
the exact Hessian, until no latent sd changes by more than `tolerance`
(relative), or for `iter_max` steps. R-INLA (`compat_vb_variance` under
[`INLACompat`](@ref)) evaluates the Hessian in its first two iterations only,
clamps the likelihood's fourth-derivative term and the Hessian's diagonal at
zero, and stops when the largest change of a latent sd (`√KL`) is below
0.005: choices of the path and of the stopping point, not of the optimum.

Returns the corrected Gaussian, its covariance on the factor's pattern (see
[`covariance_on_pattern`](@ref)), the latent sds and the state `(nodes,
scale = c, tau = τ, step = the last Newton step)`; `nothing` if a
factorisation fails, as R-INLA then leaves the variances uncorrected.
"""
function vb_variance_correction(model::LatentGaussianModel, θ::AbstractVector, r::LaplaceResult, μ::AbstractVector,
                                nodes::AbstractVector{<:Integer}; iter_max::Integer = 25, tolerance::Real = 1e-6,
                                numerics::Union{Nothing, Numerics} = nothing)
    isempty(nodes) && return nothing
    g0 = laplace_gaussian(r)
    s = model.structure
    full = component_theta(model, θ)
    nodes = sort(collect(nodes))
    n, nv = length(μ), length(nodes)
    data = [(row, b, i) for (b, block) in enumerate(model.observations) for (i, row) in enumerate(block.rows)
            if !iszero(block.weights[i])]
    Ad = model.A[first.(data), :]
    pmean = Ad * μ
    xghq, wghq = GHQ15
    w2 = wghq .* (xghq .^ 2 .- 1)                     # E[f(Z)(Z² - 1)] = E[f''(Z)]
    w3 = wghq .* (xghq .^ 4 .- 6 .* xghq .^ 2 .+ 3)   # E[f(Z) He₄(Z)] = E[f''''(Z)]
    Qp = r.prior_precision
    g = g0
    Σvalues = pattern_values(s, covariance_on_pattern(g))
    sd = sqrt.(Σvalues[s.diagonal_positions])
    c = 1 ./ sd[nodes]
    c ./= exp(sum(log, c) / nv)
    τ, step = zeros(nv), zeros(nv)
    for iter in 0:iter_max
        if iter > 0
            g = try
                vb_variance_gaussian(g0, (nodes = nodes, scale = c, tau = τ))
            catch e
                e isa PosDefException || e isa ZeroPivotException || rethrow()
                return nothing
            end
            Σvalues = pattern_values(s, covariance_on_pattern(g))
            sd_new = sqrt.(Σvalues[s.diagonal_positions])
            change = maximum(abs.(sd_new ./ sd .- 1))
            sd = sd_new
            (change < tolerance || iter == iter_max) && break
        end
        # The derivatives of dₖ E[-log π(yₖ | ηₖ)] in the predictor's variance vₖ,
        # and Sₖᵢ = Cov(ηₖ, xᵢ), with ∂vₖ/∂τᵢ = -cᵢ Sₖᵢ² and ∂Σ/∂τᵢ = -cᵢ Σ eᵢ eᵢᵀ Σ.
        pvar = predictor_variances(s, Σvalues)
        B, C = zeros(length(data)), zeros(length(data))
        block_scales = [observation_scales(model, full, b) for b in eachindex(model.observations)]
        for (k, (row, b, i)) in enumerate(data)
            block = model.observations[b]
            d, sk = block.weights[i], sqrt(pvar[row])
            aux = observation_aux(block.aux, i)
            scales = block_scales[b]
            ℓx(x) = scales === nothing ? loglik(block.likelihood, block.y[i], x + model.offset[row], full[b], aux, numerics) :
                    lp_scaled_loglik(block.likelihood, block.y[i], model.offset[row], scales[i], x, full[b], aux, numerics)
            ℓ = [ℓx(sk * z + pmean[k]) for z in xghq]
            B[k] = -d * dot(w2, ℓ) / (2 * sk^2)
            C[k] = -d * dot(w3, ℓ) / (4 * sk^4)
        end
        Σc = reduce(hcat, [conditioned_solve(g, (e = zeros(n); e[j] = 1.0; e)) for j in nodes])
        S = Ad * Σc
        S2 = S .^ 2
        Σn = Σc[nodes, :]
        P = Σc' * (Qp * Σc)
        gradient = c .* (0.5 .* (diag(Σn) .- diag(P)) .- S2' * B)
        H = (c * c') .* (S2' * (C .* S2) .+ 2 .* Σn .* (S' * (B .* S)) .+ Σn .* P .- 0.5 .* Σn .^ 2)
        step = spd_inverse((H .+ H') ./ 2, GSL_ROOT3_DBL_EPSILON) * gradient
        τ .-= step
    end
    return (gaussian = g, covariance = Σvalues, sd = sd, state = (nodes = nodes, scale = c, tau = τ, step = step))
end

"""
    LatentConfiguration

Per-θ Gaussian marginals of the latent field, the (offset-free) predictors
and the linear combinations: the (VB-corrected) means and the marginal sds of
the Gaussian approximation, the predictors and linear combinations at the
Laplace mode (without the VB correction), the covariance of the linear
combinations, and the predictors' variances (whose square roots are the sds).

With the VB correction of the variances, `sd` holds the corrected sds,
`std_sd` the Gaussian approximation's and `sd_scale` their ratio (R-INLA's
densities keep the original sd as their scale), and `vb_variance` the
correction's state: the precision's diagonal gains `scale .* tau` at `nodes`
(`step` is its last Newton step); otherwise `sd_scale` is one and
`vb_variance` is `nothing`.
"""
struct LatentConfiguration
    mean::Vector{Float64}
    sd::Vector{Float64}
    predictor_mean::Vector{Float64}
    predictor_sd::Vector{Float64}
    predictor_mode::Vector{Float64}
    lincomb_mean::Vector{Float64}
    lincomb_mode::Vector{Float64}
    lincomb_covariance::Matrix{Float64}
    predictor_variance::Vector{Float64}
    std_sd::Vector{Float64}
    sd_scale::Vector{Float64}
    vb_variance::Union{Nothing, NamedTuple}
end

# `lincomb_ends`: under INLACompat, where the forward solves of the linear
# combinations end (compat_lincombs), `nothing` at the first configuration.
# `combinations`: constrained_combinations(constraints, nodes), or `nothing`
# to compute it.
function latent_configuration(model::LatentGaussianModel, c::ThetaConfiguration, nodes, lincombs::AbstractMatrix;
                              numerics::Union{Nothing, Numerics} = nothing, lincomb_ends = nothing, variance_nodes = Int[],
                              vb::VBOptions = VBOptions(), combinations::Union{Nothing, AbstractMatrix} = nothing)
    r = c.laplace
    r.compat === nothing ||
        return compat_latent_configuration(model, c, nodes, lincombs, lincomb_ends; variance_nodes = variance_nodes, vb = vb)
    s = model.structure
    g = laplace_gaussian(r)
    Σvalues = pattern_values(s, covariance_on_pattern(g))
    μ = isempty(nodes) || c.early_stopped ? r.mode :
        vb_mean_correction(model, c.θ, r, nodes; iter_max = vb.iter_max, emergency = vb.emergency, numerics = numerics,
                           combinations = combinations)
    std_sd = sqrt.(Σvalues[s.diagonal_positions])
    sd, state = std_sd, nothing
    if !(isempty(variance_nodes) || c.early_stopped)
        v = vb_variance_correction(model, c.θ, r, μ, variance_nodes; iter_max = vb.iter_max, numerics = numerics)
        v === nothing || ((g, Σvalues, sd, state) = (v.gaussian, v.covariance, v.sd, v.state))
    end
    variance = predictor_variances(s, Σvalues)
    return LatentConfiguration(μ, sd, model.A * μ, sqrt.(variance), model.A * r.mode, Vector(lincombs' * μ),
                               Vector(lincombs' * r.mode), lincomb_covariance(g, lincombs), variance, std_sd, sd ./ std_sd,
                               state)
end

# Linear combinations aᵀx: N(aᵀμ, aᵀΣa) with the constrained covariance.
function lincomb_covariance(g::ConditionedGaussian, lincombs::AbstractMatrix)
    size(lincombs, 2) == 0 && return zeros(0, 0)
    L = Matrix(lincombs)
    S = L' * reduce(hcat, [conditioned_solve(g, L[:, j]) for j in axes(L, 2)])
    return (S .+ S') ./ 2
end

"""
    GaussianMixtureMarginal(means, sds, weights)

A marginal that is a mixture of Gaussians (normalised weights), summarised
exactly under [`ExactNumerics`](@ref).
"""
struct GaussianMixtureMarginal
    means::Vector{Float64}
    sds::Vector{Float64}
    weights::Vector{Float64}
end

Statistics.mean(d::GaussianMixtureMarginal) = dot(d.weights, d.means)
Statistics.std(d::GaussianMixtureMarginal) =
    (m = mean(d); sqrt(sum(w * (σ^2 + (μ - m)^2) for (μ, σ, w) in zip(d.means, d.sds, d.weights))))
mixture_logpdf(d::GaussianMixtureMarginal, x) =
    logsumexp([log(w) - log(σ) + LOG_INV_SQRT_2PI - 0.5 * ((x - μ) / σ)^2 for (μ, σ, w) in zip(d.means, d.sds, d.weights) if w > 0])
mixture_cdf(d::GaussianMixtureMarginal, x) = sum(w * cdf(Normal(μ, σ), x) for (μ, σ, w) in zip(d.means, d.sds, d.weights))

# The mode of the mixture `d` of log density logf, mean m and sd s. Its
# density rises to the left of all its components' means and falls to the
# right of them, so its maxima lie between them: maximise's grid, of the
# same spacing (s/25), need only cover them, and then a cell on either side.
function mixture_mode(d::GaussianMixtureMarginal, logf, m, s)
    lo, hi = extrema(μ for (μ, w) in zip(d.means, d.weights) if w > 0)
    h = s / 25
    n = ceil(Int, (hi - lo) / h) + 3
    n > 401 && return maximise(logf, m, s)
    xs = range(lo - h, hi + h; length = n)
    return golden_section(logf, xs, argmax([logf(x) for x in xs]), s)
end

# mixture_logpdf(d, ·), to the last bit, for a summary's many evaluations: the
# components' log(w) - log(σ) + log(1/√(2π)) once, and their terms in one
# buffer (so a function for one task at a time).
function mixture_logpdf_function(d::GaussianMixtureMarginal)
    keep = findall(>(0), d.weights)
    μs, σs = d.means[keep], d.sds[keep]
    c = [log(w) - log(σ) + LOG_INV_SQRT_2PI for (σ, w) in zip(σs, d.weights[keep])]
    terms = similar(c)
    return function (x)
        for k in eachindex(terms)
            terms[k] = c[k] - 0.5 * ((x - μs[k]) / σs[k])^2
        end
        return logsumexp(terms)
    end
end
shift(d::GaussianMixtureMarginal, offset) = GaussianMixtureMarginal(d.means .+ offset, d.sds, d.weights)

# Mean and sd of a marginal on the user scale.
marginal_moments(d::GaussianMixtureMarginal) = (mean(d), std(d))
marginal_moments(d::INLADensity) = (user_mean(d), user_sd(d))

function exact_summary(d::GaussianMixtureMarginal, F = nothing; quantiles = (0.025, 0.5, 0.975), kld::Bool = true)
    if all(iszero, d.sds) && allequal(d.means)
        # A point mass, e.g. a predictor row that is identically zero.
        x = F === nothing ? d.means[1] : map_value(F, d.means[1])
        return (mean = x, sd = 0.0, quantiles = fill(x, length(quantiles)), mode = x, kld = 0.0)
    end
    m, s = mean(d), std(d)
    logf = mixture_logpdf_function(d)
    q(p) = length(d.means) == 1 ? d.means[1] + d.sds[1] * quantile(Normal(), p) :
           solve_cdf(x -> mixture_cdf(d, x), x -> exp(logf(x)), p, m, s)
    lo, hi = extrema(d.means)
    breaks = (-Inf, lo - 5maximum(d.sds), m, hi + 5maximum(d.sds), Inf)
    divergence = length(d.means) == 1 ? 0.0 : kld ? symmetric_kld(logf, 1.0, m, s, breaks) : NaN
    if F === nothing
        mode = length(d.means) == 1 ? d.means[1] : mixture_mode(d, logf, m, s)
        return (mean = m, sd = s, quantiles = [q(p) for p in quantiles], mode = mode, kld = divergence)
    end
    xg, wg = gmrflib_ghq(64)
    E(h) = sum(w * sum(wg[j] * h(μ + σ * xg[j]) for j in eachindex(xg)) for (μ, σ, w) in zip(d.means, d.sds, d.weights))
    mF = E(x -> map_value(F, x))
    vF = E(x -> (map_value(F, x) - mF)^2)
    increasing = map_increasing(F)
    qs = [map_value(F, q(increasing ? p : 1 - p)) for p in quantiles]
    xmode = maximise(x -> logf(x) - map_log_derivative(F, x), m, s)
    return (mean = mF, sd = sqrt(vF), quantiles = qs, mode = map_value(F, xmode), kld = divergence)
end

"""
    shift(d::INLADensity, offset)

The marginal of `X + offset`: a Gaussian is shifted exactly; a spline
density is refitted on 68 quantile knots (R-INLA's `new_std_mean`).
"""
shift(d::GaussianINLADensity, offset) =
    GaussianINLADensity(d.mean, d.sd, d.std_mean + (user_mean(d) + offset - user_mean(d)), d.std_sd)

function shift(d::SplineINLADensity, offset)
    iszero(offset) && return d
    eps4 = [1e-6, 1e-5, 1e-4, 1e-3]
    N = 60
    Δ = eps4[end] * 2.0
    p = [eps4; [fma((1.0 - 2.0 * Δ) * i, 1.0 / (N - 1.0), Δ) for i in 0:(N - 1)]; 1.0 .- reverse(eps4)]
    z = [std_quantile(d, pk) for pk in p]
    return spline_density(z, std_logpdf(d, z), d.std_mean + offset, d.std_sd, d.numerics)
end

"""
    InverseLink(link)

The inverse of a GLM.jl link as a map for fitted values (see [`inla_moments`](@ref)).
"""
struct InverseLink{L <: Link}
    link::L
end

map_value(m::InverseLink, η) = linkinv(m.link, η)
map_log_derivative(m::InverseLink, η) = log(abs(mueta(m.link, η)))
map_increasing(m::InverseLink) = increasing_link(m.link)
rinla_map(::InverseLink{LogLink}, η) = amath_exp(η)
rinla_map_derivative(::InverseLink{LogLink}, η) = amath_exp(η)
# map_invlogit: 1/(1 + e^{-η}) and e^η/(1 + e^η)²
rinla_map(::InverseLink{LogitLink}, η) = 1.0 / (amath_exp(-η) + 1.0)
rinla_map_derivative(::InverseLink{LogitLink}, η) = (e = amath_exp(η); e / ((e + 1.0) * (e + 1.0)))
# map_invprobit: R-INLA's Φ and GSL's normal density
rinla_map(::InverseLink{ProbitLink}, η) = gmrflib_cdfnorm(η)
rinla_map_derivative(::InverseLink{ProbitLink}, η) = gsl_ugaussian_pdf(η)
# map_invcloglog, map_invloglog (and map_invccloglog), map_negexp and map_inverse
rinla_map(::InverseLink{CloglogLink}, η) = -amath_expm1(-amath_exp(η))
rinla_map_derivative(::InverseLink{CloglogLink}, η) = amath_exp(η - amath_exp(η))
rinla_map(::InverseLink{LogLogLink}, η) = amath_exp(-amath_exp(-η))
rinla_map_derivative(::InverseLink{LogLogLink}, η) = amath_exp(-η - amath_exp(-η))
rinla_map(::InverseLink{NegLogLink}, η) = amath_exp(-η)
rinla_map_derivative(::InverseLink{NegLogLink}, η) = -amath_exp(-η)
rinla_map(::InverseLink{GLM.InverseLink}, η) = 1.0 / η
# map_invcauchit: atan(η)/π + 1/2 and 1/(π(η² + 1)), fused
rinla_map(::InverseLink{CauchitLink}, η) = fma(amath_atan(η), 0.3183098861837907, 0.5)
rinla_map_derivative(::InverseLink{CauchitLink}, η) = 0.3183098861837907 / fma(η, η, 1.0)
rinla_map_derivative(::InverseLink{GLM.InverseLink}, η) = -1.0 / (η * η)

"""
    LatentPosterior

Posterior marginals of the latent field (mixed with the 0.999-pruned
weights) and of the linear predictors, offsets included (mixed with the
0.975-pruned weights), as R-INLA density objects under
[`INLACompat`](@ref) or exact Gaussian mixtures otherwise; the mean and sd of
each mixed predictor before its offset is added; and the per-θ
configurations they mix.
"""
struct LatentPosterior
    configurations::Vector{LatentConfiguration}
    latent::Vector{Any}
    predictor::Vector{Any}
    predictor_moments::Vector{NTuple{2, Float64}}
    fitted_maps::Vector{Any}
    lincombs::Vector{Any}
    lincomb_covariance::Matrix{Float64}
    numerics::Numerics
end

"""
    latent_posterior(model, θposterior; vb = nothing, lincombs = zeros(n, 0), links = nothing)

Marginals of the latent nodes, linear predictors and linear combinations
(the columns of the sparse `nlatent × k` matrix `lincombs`), mixing the per-θ
Gaussian approximations (with the VB correction of the means, and of the
variances too with `vb = :variance`; see [`VBOptions`](@ref) for `vb`) over
the design. Linear
combinations are mixed like predictors (0.975 pruning); their covariance
matrix is `E_θ[Cov(aᵢᵀx, aⱼᵀx | θ, y)]` over the 0.999-pruned weights, as in
R-INLA (the spread of the means over θ is not included). The fitted values
of rows without data use the identity, or the family that `links` gives the
row (see [`CompiledModel`](@ref)).
"""
function latent_posterior(model::LatentGaussianModel, tp::ThetaPosterior; vb = nothing,
                          lincombs::AbstractMatrix = spzeros(nlatent(model), 0), links = nothing)
    options = vb_options(vb)
    on = vb_enabled(options, model, tp.numerics)
    mean_limit, variance_limit, mean_max, variance_max = options.f_enable_limit
    return with_serial_numerics(tp.numerics) do
        nodes = on ? vb_nodes(model; limit = mean_limit, limit_max = mean_max, numerics = tp.numerics) : Int[]
        variance_nodes = on && options.strategy === :variance ?
                         vb_nodes(model; limit = variance_limit, limit_max = variance_max, numerics = tp.numerics) : Int[]
        # Every configuration that was not early-stopped, as R-INLA stores them all
        # (posterior sampling draws from any of them).
        keep = findall(c -> !c.early_stopped, tp.configurations)
        configurations = Vector{LatentConfiguration}(undef, length(tp.configurations))
        compat = tp.numerics isa INLACompat
        c1 = first(tp.configurations)
        # the same at every configuration (R-INLA's engine corrects without them)
        combinations = isempty(nodes) || c1.laplace.compat !== nothing ? nothing :
                       constrained_combinations(laplace_gaussian(c1.laplace).constraints, nodes)
        ends = size(lincombs, 2) > 0 && c1.laplace.compat !== nothing ? compat_lincomb_ends(c1, lincombs) : nothing
        # Independent per configuration (each has its own factor), so threads
        # do not change the result.
        Threads.@threads for k in keep
            configurations[k] = latent_configuration(model, tp.configurations[k], nodes, lincombs; numerics = tp.numerics,
                                                     lincomb_ends = k == 1 ? nothing : ends, variance_nodes = variance_nodes,
                                                     vb = options, combinations = combinations)
        end
        latent_mix = findall(>(0), tp.weights)
        predictor_mix = findall(>(0), tp.predictor_weights)
        function marginal(means, sds, std_means, weights; std_sds = sds, scales = ones(length(sds)))
            tp.numerics isa INLACompat && return mixture_density(means, sds, std_means, weights; std_sds, scales)
            return GaussianMixtureMarginal(means, sds, weights ./ sum(weights))
        end
        # R-INLA's VB correction shifts each component's standardised mean by
        # the correction, x̂ + (μ - x̂), and scales its sd (sd_scale).
        std_mean(k, j) = (x̂ = tp.configurations[k].laplace.mode[j]; x̂ + (configurations[k].mean[j] - x̂))
        latent = Any[marginal([configurations[k].mean[j] for k in latent_mix], [configurations[k].sd[j] for k in latent_mix],
                              [std_mean(k, j) for k in latent_mix], tp.weights[latent_mix];
                              std_sds = [configurations[k].std_sd[j] for k in latent_mix],
                              scales = [configurations[k].sd_scale[j] for k in latent_mix]) for j in 1:nlatent(model)]
        # R-INLA's components are N(0, 1) about the predictor's mean and sd, so
        # that their user-scale mean is sd·0 + mean: NaN where the variance at
        # a configuration came out negative (an improper posterior's rounding).
        component_mean(k, i) = compat ? fma(configurations[k].predictor_sd[i], 0.0, configurations[k].predictor_mean[i]) :
                               configurations[k].predictor_mean[i]
        offset_free = [marginal([component_mean(k, i) for k in predictor_mix],
                                [configurations[k].predictor_sd[i] for k in predictor_mix],
                                [configurations[k].predictor_mean[i] for k in predictor_mix],
                                tp.predictor_weights[predictor_mix]) for i in 1:npredictor(model)]
        predictor = Any[shift(d, model.offset[i]) for (i, d) in enumerate(offset_free)]
        predictor_moments = [marginal_moments(d) for d in offset_free]
        # Fitted values: the inverse link of the row's observation model; rows
        # without data (predictions) use the identity, as R-INLA does by default,
        # or the family `links` gives them (control.predictor$link). Its
        # hyperparameters are at R-INLA's mode, the best θ evaluated.
        fitted_maps = Any[InverseLink(IdentityLink()) for _ in 1:npredictor(model)]
        full = component_theta(model, tp.best_θ)
        if links !== nothing
            for (row, link) in enumerate(links)
                link === nothing && continue
                ℓ = model.observations[link.family].likelihood
                fitted_maps[row] = fitted_map(ℓ, full[link.family], link.aux, tp.numerics)
            end
        end
        for (b, block) in enumerate(model.observations), (i, row) in enumerate(block.rows)
            fitted_maps[row] = fitted_map(block.likelihood, full[b], observation_aux(block.aux, i), tp.numerics)
        end
        nlc = size(lincombs, 2)
        function lincomb_marginal(j)
            means = [configurations[k].lincomb_mean[j] for k in predictor_mix]
            sds = [sqrt(max(eps(), configurations[k].lincomb_covariance[j, j])) for k in predictor_mix]
            compat || return marginal(means, sds, means, tp.predictor_weights[predictor_mix])
            # R-INLA's components: (aᵀx - aᵀx̂)/sd ~ N((aᵀμ - aᵀx̂)/sd, 1).
            modes = [configurations[k].lincomb_mode[j] for k in predictor_mix]
            offsets = (means .- modes) ./ sds
            return mixture_density(fma.(sds, offsets, modes), sds, modes, tp.predictor_weights[predictor_mix], offsets)
        end
        lincomb_marginals = Any[lincomb_marginal(j) for j in 1:nlc]
        lincomb_covariance = zeros(nlc, nlc)
        for k in latent_mix
            if compat
                lincomb_covariance .= fma.(tp.weights[k], configurations[k].lincomb_covariance, lincomb_covariance)
            else
                lincomb_covariance .+= tp.weights[k] .* configurations[k].lincomb_covariance
            end
        end
        return LatentPosterior(configurations, latent, predictor, predictor_moments, fitted_maps, lincomb_marginals,
                               lincomb_covariance, tp.numerics)
    end
end
