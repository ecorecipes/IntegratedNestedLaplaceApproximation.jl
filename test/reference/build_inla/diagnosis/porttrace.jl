# Traces of the port under INLACompat in the format of the instrumented
# R-INLA's INLA_DIAG_TRACE (diag-trace.h, build_trace.sh): every optimiser
# evaluation (EVAL), every Laplace approximation's start (X0), Newton steps
# (NEWTON) and parts (MH: A = Σ aᵢ, sub = the Gaussian approximation's log
# density at zero, con, extra; for all-Gaussian data, A = the log density of
# (x, y) at the mode and sub the approximation's there, fix/131). Set PT[] to an open file before fitting.
# Redefines two internal functions (evaluate!, compat_newton_mode) in this
# session only; models without R-INLA's pre-opt representation (no
# CompatPreopt) give EVAL lines only.
using Printf
const PT = Ref{IO}(devnull)
function fnv(v::AbstractVector{Float64})
    h = 0xcbf29ce484222325
    for x in v, b in 0:7
        h ⊻= (reinterpret(UInt64, x) >> (8b)) & 0xff
        h *= 0x00000100000001b3
    end
    return h
end
hx(x) = @sprintf("%a", x)

@eval IntegratedNestedLaplaceApproximation function evaluate!(o::INLAObjective, θ::AbstractVector; x0 = o.lp.best_mode)
    o.evaluations += 1
    o.last_θ = Vector{Float64}(θ)
    result = nothing
    if all(isfinite, θ)
        try
            result = o.lp(θ; x0 = x0)
        catch err
            err isa Union{PosDefException, ErrorException, DomainError} || rethrow()
        end
    end
    f = result === nothing ? Inf : -result.log_posterior
    println(Main.PT[], "EVAL f ", Main.hx(f), " theta ", join(Main.hx.(θ), " "))
    flush(Main.PT[])
    return result
end

@eval IntegratedNestedLaplaceApproximation function compat_newton_mode(setting::NewtonSetting, pre::CompatPreopt, x0::AbstractVector, step_factor::Real,
                            max_iterations::Integer, damping)
    model = setting.model
    s = model.structure
    N = nlatent(model)
    npred = likelihood_rows(pre)
    x = Vector{Float64}(x0)
    println(Main.PT[], "X0 ", string(Main.fnv(x); base = 16, pad = 16), " n ", length(x), " ", join(Main.hx.(x[1:min(4, end)]), " "))
    flush(Main.PT[])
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
        println(Main.PT[], "NEWTON ", iteration - 1, " ", Main.hx(err)); flush(Main.PT[])
        isfinite(err) || return nothing, diagonal
        converged = !floored && (setting.gaussian_data || err < setting.tolerance)
        !converged && !floored && iteration > 1 && err > 4 * err_previous && return nothing, diagonal
        step = setting.gaussian_data ? 1.0 : min(1.0, iteration * step_factor)
        if floored
            log_density === nothing && (log_density = CompatNewtonLogDensity(setting, pre, adds))
            step = compat_uphill_step(log_density, x, x̂, step)
        end
        newton_update!(x, step, x̂, setting.numerics)
        if converged
            A, sub = if setting.gaussian_data           # at the mode (fix/131)
                CompatNewtonLogDensity(setting, pre, added_diagonal(setting, nothing, N))(x̂),
                gmrflib_logdensity_at(problem, sparse(Q'), x̂)
            else
                gmrflib_dsum(a), gmrflib_logdensity_at_zero(problem, sparse(Q'))
            end
            mc = compat_mean_constant(model, setting.full)
            le = log_extra(model, setting.θ, setting.numerics)
            lp = ((A - sub) + mc) + le
            println(Main.PT[], "MH A ", Main.hx(A), " sub ", Main.hx(sub), " logdens ", Main.hx(A - sub), " mode ",
                    string(Main.fnv(x̂); base = 16, pad = 16), " n ", length(x̂), " con ", Main.hx(mc), " extra ", Main.hx(le))
            flush(Main.PT[])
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
