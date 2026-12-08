# R-INLA's computations at one θ in its compact mode, for INLACompat:
# GMRFLib's "pre-opt" representation of the latent model (pre-opt.c) and the
# Newton iterations of GMRFLib_init_GMRF_approximation_store
# (approx-inference.c), on the TAUCS factorisation in R-INLA's ordering
# (taucs.jl, gmrflib_problem.jl). The products with A, Aᵀ and AᵀDA are
# GMRFLib's index-value dot products as it chooses them with
# internal.opt = FALSE (idxval.c).

const IDXVAL_SUM = 0x00
const IDXVAL_DOT = 0x01
const IDXVAL_SPARSE = 0x02

"""
    IdxVal(idx, val)

GMRFLib's index-value list (`GMRFLib_idxval_tp`) for `Σₖ val[k] x[idx[k]]`,
sorted by index, with the dot product GMRFLib takes for it when
`internal.opt = FALSE`: a sum of consecutive entries when the values are all
one, a dense dot product when the indices are consecutive, and ArmPL's
sparse dot product otherwise.
"""
struct IdxVal
    idx::Vector{Int}
    val::Vector{Float64}
    kind::UInt8
end

function IdxVal(idx::AbstractVector{<:Integer}, val::AbstractVector{<:Real})
    p = sortperm(idx)
    idx = Vector{Int}(idx[p])
    val = Vector{Float64}(val[p])
    allunique(idx) || throw(ArgumentError("repeated indices"))
    consecutive = all(k -> idx[k] == idx[k - 1] + 1, 2:length(idx))
    kind = consecutive ? (all(==(1.0), val) ? IDXVAL_SUM : IDXVAL_DOT) : IDXVAL_SPARSE
    return IdxVal(idx, val, kind)
end

function idxval_dot(e::IdxVal, x::AbstractVector{Float64})
    isempty(e.idx) && return 0.0
    e.kind == IDXVAL_SUM && return gmrflib_sequential_sum(view(x, first(e.idx):last(e.idx)))
    e.kind == IDXVAL_DOT && return gmrflib_ddot(e.val, view(x, first(e.idx):last(e.idx)))
    return armpl_spdot(e.val, view(x, e.idx))
end

"""
    CompatPreopt

What `GMRFLib_preopt_init` builds for a model, for [`INLACompat`](@ref): the
rows of `A` (the linear predictor), the columns of the rows the likelihood
sees (`Aᵀb`), for each pair of latent nodes the terms `A[r, i] A[r, j]` of
`AᵀDA`, the pattern of the posterior precision (the latent and likelihood
graphs) as its upper triangle, the symbolic TAUCS factorisation in
R-INLA's ordering and the constraints.

With a `control.predictor` matrix the likelihood sees the `mpred` rows of
`APredictor` (R-INLA's `pAA`, its columns `pAAt`), and `predictor_cols` are
the columns of the `Predictor` rows (`At`); otherwise `mpred = 0` and the
likelihood sees every row. `term_symbolic` holds, for the terms whose
normalising constant extra() computes by factorising their precision, the
symbolic factorisation of their graph in R-INLA's ordering
([`compat_symbolic`](@ref)).
"""
struct CompatPreopt
    rows::Vector{IdxVal}
    cols::Vector{IdxVal}
    predictor_cols::Vector{IdxVal}
    mpred::Int
    pattern::SparseMatrixCSC{Float64, Int}
    like::Vector{Union{Nothing, IdxVal}}
    latent::Vector{Int}
    to_full::Vector{Tuple{Int, Int}}
    symbolic::TaucsSymbolic
    constraint::Union{Nothing, GMRFLibConstraint}
    term_symbolic::Vector{Union{Nothing, TaucsSymbolic}}
end

"""
    compat_symbolic(term)

The symbolic TAUCS factorisation, in R-INLA's ordering, of the graph of one
group and replicate of `term`, for the models whose normalising constant
R-INLA's extra() computes by factorising their precision; `nothing` for the
others.
"""
compat_symbolic(::LatentTerm) = nothing

"""
    CompatPreopt(model[, remap])

The pre-opt representation of `model`, whose latent nodes must be in
R-INLA's order (the model's), with the reordering `remap` of its graph
(`remap[i]` the position of node `i`), by default R-INLA's
([`compat_reordering`](@ref)).
"""
function CompatPreopt(model::LatentGaussianModel, remap::Union{Nothing, AbstractVector{<:Integer}} = nothing)
    A = model.A
    npred, n = size(A)
    mpred = model.n_apredictor
    At = sparse(A')
    rows = [IdxVal(rowvals(At)[nzrange(At, r)], nonzeros(At)[nzrange(At, r)]) for r in 1:npred]
    column(M, i, offset = 0) = IdxVal(rowvals(M)[nzrange(M, i)] .+ offset, nonzeros(M)[nzrange(M, i)])
    likelihood_rows = mpred > 0 ? A[1:mpred, :] : A
    cols = [column(likelihood_rows, i) for i in 1:n]
    predictor_cols = mpred > 0 ? (P = A[(mpred + 1):end, :]; [column(P, i, mpred) for i in 1:n]) : cols
    # AᵀDA of the likelihood's rows: for node i, its rows r, and each node j ≥ i of row r
    terms = Dict{Tuple{Int, Int}, Tuple{Vector{Int}, Vector{Float64}}}()
    for i in 1:n, (r, ari) in zip(cols[i].idx, cols[i].val), (j, arj) in zip(rows[r].idx, rows[r].val)
        j >= i || continue
        k, v = get!(() -> (Int[], Float64[]), terms, (i, j))
        push!(k, r)
        push!(v, ari * arj)
    end
    # the prior's pairs, from the structure's pattern
    s = model.structure
    full = s.pattern
    prior = Dict{Tuple{Int, Int}, Int}()
    for positions in s.term_positions, p in positions
        i, j = pattern_entry(full, p)
        i <= j && (prior[(i, j)] = p)
    end
    for (i, p) in enumerate(s.diagonal_positions)
        prior[(i, i)] = p
    end
    keys_upper = sort!(collect(union(keys(terms), keys(prior), ((i, i) for i in 1:n))); by = reverse)
    I, J = first.(keys_upper), last.(keys_upper)
    pattern = sparse(I, J, zeros(length(I)), n, n)
    like = Vector{Union{Nothing, IdxVal}}(nothing, nnz(pattern))
    latent = zeros(Int, nnz(pattern))
    to_full = Vector{Tuple{Int, Int}}(undef, nnz(pattern))
    for j in 1:n, q in nzrange(pattern, j)
        i = rowvals(pattern)[q]
        t = get(terms, (i, j), nothing)
        like[q] = i == j ? IdxVal(t === nothing ? Int[] : t[1], t === nothing ? Float64[] : t[2]) :
                  t === nothing ? nothing : IdxVal(t...)
        latent[q] = get(prior, (i, j), 0)
        to_full[q] = (pattern_position(full, i, j), pattern_position(full, j, i))
    end
    constraint = if isempty(model.constraints)
        nothing
    else
        order = rinla_constraint_order(model)
        GMRFLibConstraint(model.constraints.C[order, :], model.constraints.e[order])
    end
    remap === nothing && (remap = invperm(compat_reordering(pattern)))
    return CompatPreopt(rows, cols, predictor_cols, mpred, pattern, like, latent, to_full,
                        TaucsSymbolic(pattern, remap), constraint,
                        Union{Nothing, TaucsSymbolic}[compat_symbolic(t) for t in model.terms])
end

# The (row, column) of the p-th stored entry of a sparse matrix.
function pattern_entry(M::SparseMatrixCSC, p::Integer)
    j = searchsortedlast(M.colptr, p)
    return rowvals(M)[p], j
end

const COMPAT_PREOPT_LOCK = ReentrantLock()

"""
    compat_preopt(model)

The model's [`CompatPreopt`](@ref), on which INLACompat computes as R-INLA
does, built on first use with R-INLA's ordering of the graph, or `nothing`
for the models whose computations at one θ use CHOLMOD, those for which
[`use_cholmod!`](@ref) was called.
"""
function compat_preopt(model::LatentGaussianModel)
    ref = model.structure.compat
    if ref[] === nothing
        lock(COMPAT_PREOPT_LOCK) do
            ref[] === nothing && (ref[] = CompatPreopt(model))
        end
    end
    pre = ref[]
    return pre === false ? nothing : pre
end

"""
    set_compat_reordering!(model, remap)

Use the TAUCS engine with the reordering `remap` (GMRFLib's, `remap[i]` the
position of node `i`) for `model`'s computations under INLACompat.
"""
function set_compat_reordering!(model::LatentGaussianModel, remap::AbstractVector{<:Integer})
    model.structure.compat[] = CompatPreopt(model, remap)
    return model
end

"""
    use_cholmod!(model)

Compute `model`'s Laplace approximations under INLACompat with CHOLMOD, as
for ExactNumerics, instead of R-INLA's TAUCS factorisation (to compare the
two, or for speed).
"""
function use_cholmod!(model::LatentGaussianModel)
    model.structure.compat[] = false
    return model
end

# GMRFLib_preopt_Qfunc: on each entry of the pattern, the likelihood's term of
# AᵀDA (a dot product of its terms with the curvatures c) plus the prior's.
function compat_precision(pre::CompatPreopt, prior_values::AbstractVector{Float64}, c::AbstractVector{Float64})
    values = zeros(nnz(pre.pattern))
    for q in eachindex(values)
        e = pre.like[q]
        v = e === nothing ? 0.0 : idxval_dot(e, c)
        p = pre.latent[q]
        p > 0 && (v += prior_values[p])
        values[q] = v
    end
    return SparseMatrixCSC(size(pre.pattern)..., pre.pattern.colptr, pre.pattern.rowval, values)
end

# The values of a compat precision on the structure's (full) pattern.
function compat_full_values(pre::CompatPreopt, Q::SparseMatrixCSC{Float64, Int}, npattern::Integer)
    values = zeros(npattern)
    for (q, (a, b)) in enumerate(pre.to_full)
        values[a] = values[b] = nonzeros(Q)[q]
    end
    return values
end

compat_predictor(pre::CompatPreopt, x::AbstractVector{Float64}) = [idxval_dot(e, x) for e in pre.rows]

# The rows of the predictor that the likelihood sees (GMRFLib_preopt_predictor):
# APredictor with a control.predictor matrix, else all.
likelihood_rows(pre::CompatPreopt) = pre.mpred > 0 ? pre.mpred : length(pre.rows)
compat_likelihood_predictor(pre::CompatPreopt, x::AbstractVector{Float64}) =
    [idxval_dot(pre.rows[r], x) for r in 1:likelihood_rows(pre)]

# GMRFLib_preopt_bnew, then b added (GMRFLib_daddto).
function compat_linear_term(pre::CompatPreopt, bb::AbstractVector{Float64}, b::AbstractVector)
    total = [idxval_dot(e, bb) for e in pre.cols]
    for i in eachindex(total)
        total[i] += b[i]
    end
    return total
end

# The root mean square of the Newton step, its squares summed as R-INLA's
# compiled loop does (four fused partial sums, as in gmrflib_sparse_ddot).
function gmrflib_step_rms(xnew::AbstractVector{Float64}, x::AbstractVector{Float64})
    n = length(x)
    d = xnew .- x
    return sqrt(gmrflib_sparse_ddot(d, 1, n, d, collect(1:n)) / n)
end

"""
    compat_newton_mode(setting, pre, x0, step_factor, max_iterations, damping)

[`newton_mode`](@ref) as `GMRFLib_init_GMRF_approximation_store` computes it,
on the model's [`CompatPreopt`](@ref): the linear predictor, the
likelihood's expansion, the precision and linear term, the factorisation
and the constrained mean of each iteration in R-INLA's order, and
`log π̃(θ | y)` from the last iteration's Gaussian approximation: from the
expansion at 0, or for all-Gaussian data from the log densities at the mode
([`CompatNewtonLogDensity`](@ref) and `gmrflib_logdensity_at`), as
R-INLA with the fixes does (fix/131-gaussian-data-large-precision-loses-digits).
The iterations stop below the tolerance or at the rounding floor
([`rounding_floor`](@ref), on the iterate before the step, ahead of the
divergence test), as R-INLA with the fixes does
(fix/134-newton-tolerance-below-rounding-floor).

Where an iteration's precision is not positive definite (its first diagonal
element negative, which R-INLA's tabulation tests, or its factorisation
failing), `cmin < 0` and the data are not all Gaussian, the iteration is
taken again with the curvature bounded at 0, as `cmin = 0` expands, and its
step is halved until the log density of the latent field and the data
([`CompatNewtonLogDensity`](@ref)) rises, as R-INLA with the fixes does
(fix/125-unbounded-curvature-newton-abort; R-INLA aborts, or restarts in its
trust region). Such a bounded iteration neither converges nor diverges, and
the next one is not compared with it.
"""
function compat_newton_mode(setting::NewtonSetting, pre::CompatPreopt, x0::AbstractVector, step_factor::Real,
                            max_iterations::Integer, damping)
    model = setting.model
    s = model.structure
    N = nlatent(model)
    npred = likelihood_rows(pre)
    x = Vector{Float64}(x0)
    err_previous = Inf
    diagonal = zeros(N)
    # GMRFLib_Qfunc_wrapper adds control.inla's diagonal (or the trust
    # region's damping, which replaces it) to Qfunc's diagonal.
    adds = added_diagonal(setting, damping, N)
    log_density = nothing
    for iteration in 1:max_iterations
        η = compat_likelihood_predictor(pre, x)
        local a, b, Q, Qexpansion, problem
        floored = false
        for bounded in (false, true)
            cmin = bounded ? 0.0 : setting.cmin
            a, b, c = zeros(npred), zeros(npred), zeros(npred)
            for (k, block) in enumerate(model.observations)
                r = block.rows
                ak, bk, ck = newton_expansion(block, η[r], model.offset[r], setting.full[k], setting;
                                              scale = observation_scales(model, setting.full, k), cmin)
                a[r] .= ak
                b[r] .= bk
                c[r] .= ck
            end
            Q = compat_precision(pre, setting.prior_values, c)
            diagonal = [Q[i, i] for i in 1:N]
            Qexpansion = Q
            if adds !== nothing
                Q = copy(Q)
                for i in 1:N
                    Q[i, i] += adds[i]
                end
            end
            problem = compat_problem(pre, Q, b, setting)
            if problem !== nothing
                floored = bounded
                break
            end
            (bounded || !(setting.cmin < 0) || setting.gaussian_data) && return nothing, diagonal
        end
        x̂ = problem.mean_constr
        err = gmrflib_step_rms(x̂, x)
        isfinite(err) || return nothing, diagonal
        converged = !floored && (setting.gaussian_data || err < setting.tolerance ||
                                 rounding_floor(setting.numerics, err, err_previous, norm(x, Inf)))
        !converged && !floored && iteration > 1 && err > 4 * err_previous && return nothing, diagonal
        step = setting.gaussian_data ? 1.0 : min(1.0, iteration * step_factor)
        if floored
            log_density === nothing && (log_density = CompatNewtonLogDensity(setting, pre, adds))
            step = compat_uphill_step(log_density, x, x̂, step)
        end
        newton_update!(x, step, x̂, setting.numerics)
        if converged
            lp = if setting.gaussian_data
                # R-INLA with the fixes takes all-Gaussian data's log density at the mode, with the diagonal
                # of the caller (not the trust region's damping): the same as the expansion's at 0 in exact
                # arithmetic, without its cancellation (fix/131-gaussian-data-large-precision-loses-digits)
                F = CompatNewtonLogDensity(setting, pre, added_diagonal(setting, nothing, N))
                F(x̂) - gmrflib_logdensity_at(problem, sparse(Q'), x̂)
            else
                gmrflib_dsum(a) - gmrflib_logdensity_at_zero(problem, sparse(Q'))
            end
            lp = (lp + compat_mean_constant(model, setting.full)) + log_extra(model, setting.θ, setting.numerics)
            Qfull = with_values(s, compat_full_values(pre, Q, nnz(s.pattern)))
            g = try
                ConditionedGaussian(Qfull, SparseCholesky(Qfull, true), compat_linear_term(pre, b, setting.bp),
                                    model.constraints; δ = setting.δ)
            catch e
                e isa PosDefException || rethrow()
                nothing                          # TAUCS's factor only (laplace_gaussian)
            end
            return LaplaceResult(setting.θ, copy(x̂), g, setting.Qp, lp, iteration,
                                 GMRFLibApproximation(problem, Qexpansion, setting.diagonal)), diagonal
        end
        # A bounded iteration's error is not comparable with the next one's.
        err_previous = floored ? Inf : err
    end
    return nothing, diagonal
end

# GMRFLib_init_problem_store's problem for the precision Q, or `nothing` where
# R-INLA's returns GMRFLib_EPOSDEF: its tabulation of Q finds a first diagonal
# element that is negative (or NaN), or TAUCS's factorisation fails.
function compat_problem(pre::CompatPreopt, Q::SparseMatrixCSC{Float64, Int}, b::AbstractVector{Float64},
                        setting::NewtonSetting)
    Q[1, 1] >= 0 || return nothing
    return try
        gmrflib_problem(pre.symbolic, Q, compat_linear_term(pre, b, setting.bp), pre.constraint;
                        diagonal = setting.δ)
    catch e
        e isa PosDefException || rethrow()
        nothing
    end
end

"""
    CompatNewtonLogDensity(setting, pre, adds)

The log density of the latent field and the data whose Newton steps R-INLA
with the fixes halves where it bounds the curvature
(`GMRFLib_newton_log_density`, fix/125-unbounded-curvature-newton-abort):

    F(x) = Σᵢ dᵢ log π(yᵢ | ηᵢ(x)) - ½ xᵀ(Q_prior + diag(c))x + bᵀx,

called on `x`, with `c` the diagonal added to the precision (control.inla's,
or the trust region's damping) and `b` the prior's linear term. As the
program computes it: the log-likelihood of each observation at its
predictor, in the order of the predictor, accumulated as `fma(dᵢ, vᵢ, L)`;
for each node `i`, `v = (Qᵢᵢ + cᵢ)xᵢ` and `v = fma(Qᵢⱼ, xⱼ, v)` over its
neighbours `j` in R-INLA's graph (ascending), `q = fma(xᵢ, v, q)` and
`l = fma(bᵢ, xᵢ, l)`; then `fma(-0.5, q, L + l)`. `Qᵢⱼ` is the model's
value at the ordered pair, which below the diagonal is not the value above
to the bit where its Qfunc's arithmetic depends on the order of its
arguments ([`compat_transposed_precision`](@ref)).
"""
struct CompatNewtonLogDensity{S <: NewtonSetting}
    setting::S
    pre::CompatPreopt
    rows::Vector{Tuple{Int, Int, Int}}
    prior_diagonal::Vector{Float64}
    neighbours::Vector{Vector{Int}}
    prior_values::Vector{Vector{Float64}}
    c::Vector{Float64}
end

"""
    compat_transposed_precision(model, θ, numerics)

R-INLA's Qfunc of `model` at every ordered pair (row, column) of its
precision's pattern, where its arithmetic depends on the order of its
arguments, so that below the diagonal its value is not the value above to
the bit (`spde3`); `nothing` for the models whose Qfunc is symmetric, the
default. A term's ([`LatentTerm`](@ref)) wraps its model's as its precision
does. The prior's quadratic form of [`CompatNewtonLogDensity`](@ref)
evaluates the Qfunc at both orders.
"""
compat_transposed_precision(::AbstractLatentModel, θ, numerics::Numerics) = nothing
function compat_transposed_precision(t::LatentTerm, θ, numerics::Numerics)
    θm, θg = split_theta(t, θ)
    Q = compat_transposed_precision(t.model, θm, numerics)
    Q === nothing && return nothing
    t.group === nothing || (Q = kron(group_precision(t.group, θg, numerics), Q))
    t.nrep > 1 && (Q = kron(sparse(1.0I, t.nrep, t.nrep), Q))
    return Q
end

# The prior's values on the model's pattern with, below the diagonal, the
# terms' Qfunc at those ordered pairs (compat_transposed_precision); `nothing`
# where every term's Qfunc is symmetric.
function compat_transposed_prior_values(setting::NewtonSetting)
    model = setting.model
    s = model.structure
    nobs = length(model.observations)
    values = nothing
    for (k, (t, θ)) in enumerate(zip(model.terms, setting.full[(nobs + 1):end]))
        QT = compat_transposed_precision(t, θ, setting.numerics)
        QT === nothing && continue
        values === nothing && (values = copy(setting.prior_values))
        support = s.supports[k]
        for (i, j, v) in zip(findnz(QT)...)
            i > j && (values[pattern_position(s.pattern, support[i], support[j])] = v)
        end
    end
    return values
end

function CompatNewtonLogDensity(setting::NewtonSetting, pre::CompatPreopt, adds)
    model = setting.model
    # the observations (block k, its i-th) by their row of the predictor, without those of weight 0 (d_idx)
    rows = sort!([(row, k, i) for (k, block) in enumerate(model.observations)
                  for (i, row) in enumerate(block.rows) if block.weights[i] != 0])
    # GMRFLib_preopt_Qfunc_prior on R-INLA's graph: the prior's value of each pair, 0 where only the likelihood links it
    P = pre.pattern
    n = size(P, 1)
    prior_diagonal = zeros(n)
    neighbours = [Int[] for _ in 1:n]
    prior_values = [Float64[] for _ in 1:n]
    lower = compat_transposed_prior_values(setting)
    for j in 1:n, q in nzrange(P, j)
        i = rowvals(P)[q]
        p = pre.latent[q]
        v = p > 0 ? setting.prior_values[p] : 0.0
        if i == j
            prior_diagonal[i] = v
        else
            push!(neighbours[j], i)
            push!(prior_values[j], p > 0 && lower !== nothing ? lower[pattern_position(model.structure.pattern, j, i)] : v)
            push!(neighbours[i], j)
            push!(prior_values[i], v)
        end
    end
    c = adds === nothing ? zeros(n) : Vector{Float64}(adds)
    return CompatNewtonLogDensity(setting, pre, rows, prior_diagonal, neighbours, prior_values, c)
end

function (F::CompatNewtonLogDensity)(x::AbstractVector{Float64})
    setting, model = F.setting, F.setting.model
    η = compat_likelihood_predictor(F.pre, x)
    L = 0.0
    block_scales = [observation_scales(model, setting.full, k) for k in eachindex(model.observations)]
    for (row, k, i) in F.rows
        block = model.observations[k]
        aux = observation_aux(block.aux, i)
        o = model.offset[row]
        scales = block_scales[k]
        θ = setting.full[k]
        v = try
            scales === nothing ? loglik(block.likelihood, block.y[i], o + η[row], θ, aux, setting.numerics) :
            lp_scaled_loglik(block.likelihood, block.y[i], o, scales[i], η[row], θ, aux, setting.numerics)
        catch e
            e isa DomainError || rethrow()
            NaN                                  # a trial point far out
        end
        L = fma(block.weights[i], v, L)
    end
    q = l = 0.0
    b = setting.bp
    for i in eachindex(x)
        v = (F.prior_diagonal[i] + F.c[i]) * x[i]
        for (j, Qij) in zip(F.neighbours[i], F.prior_values[i])
            v = fma(Qij, x[j], v)
        end
        q = fma(x[i], v, q)
        l = fma(b[i], x[i], l)
    end
    return fma(-0.5, q, L + l)
end

# The step of a bounded iteration: halved, at most 60 times, until the log
# density rises (the last halving is taken untested), the trial points
# computed as the update is.
function compat_uphill_step(F::CompatNewtonLogDensity, x, x̂, step)
    F0 = F(x)
    for _ in 1:60
        F(fma.(step, x̂ .- x, x)) > F0 && break
        step *= 0.5
    end
    return step
end

# The diagonal entry of node i in the pre-opt pattern.
compat_diagonal_terms(pre::CompatPreopt, i::Integer) =
    pre.like[pattern_position(pre.pattern, i, i)]

"""
    compat_initial_latent(model, pre, θ, numerics)

[`initial_latent`](@ref) as inla.c computes it on the pre-opt
representation: the pseudo-observations, the scales `1/(1 + Σᵣ A[r, i]²)`
(the terms `A[r, i] A[r, i]` of `AᵀA` by `GMRFLib_dsum`, or with a
`control.predictor` matrix the squares of `pAA`'s column by `GMRFLib_dssqr`),
and the gradient steps with the likelihood's rows of the predictor, `Aᵀe`
and the dot products of GMRFLib and ArmPL.
"""
function compat_initial_latent(model::LatentGaussianModel, pre::CompatPreopt, θ::AbstractVector, numerics::Numerics)
    full = component_theta(model, θ)
    npred = likelihood_rows(pre)
    target = zeros(npred)
    block_scales = [observation_scales(model, full, k) for k in eachindex(model.observations)]
    for (k, block) in enumerate(model.observations), (i, row) in enumerate(block.rows)
        iszero(block.weights[i]) && continue
        aux = observation_aux(block.aux, i)
        o = model.offset[row]
        scales = block_scales[k]
        ℓx(x) = scales === nothing ? loglik(block.likelihood, block.y[i], o + x, full[k], aux, numerics) :
                lp_scaled_loglik(block.likelihood, block.y[i], o, scales[i], x, full[k], aux, numerics)
        target[row] = pseudo_observation(ℓx, o)
    end
    n = nlatent(model)
    squares(i) = pre.mpred > 0 ? gmrflib_dssqr(pre.cols[i].val) : gmrflib_dsum(compat_diagonal_terms(pre, i).val)
    scale = [1.0 / (1.0 + max(0.0, squares(i))) for i in 1:n]
    x = zeros(n)
    bb = zeros(n)
    norm_initial = 0.0
    for iteration in 0:5
        η = compat_likelihood_predictor(pre, x)
        e = target .- η
        norm = sqrt(gmrflib_dssqr(e) / npred)
        for i in 1:n
            isempty(pre.cols[i].idx) || (bb[i] = idxval_dot(pre.cols[i], e))
        end
        d = bb .* scale
        Ad = compat_likelihood_predictor(pre, d)
        sum1 = gmrflib_ddot(Ad, e)
        sum2 = gmrflib_dssqr(Ad)
        γ = max(0.0, min(2.0, sum1 / (Float64(eps(Float32)) + sum2)))
        iteration == 0 && (norm_initial = norm)
        x .= fma.(γ, d, x)
        iteration > 0 && (norm_initial - norm) / norm_initial < 0.05 && break
        norm_initial = norm
    end
    return x
end
