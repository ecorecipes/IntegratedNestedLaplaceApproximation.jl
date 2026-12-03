# R-INLA's arithmetic for the fgn model, redefining package internals in this
# session only: the precision (inla_fgn_get with fgn-code.h's interpolation,
# Qfunc_fgn; FGN_VARIANT selects the fused multiply-adds, and the default is
# the one that gives R-INLA's Qprior bit for bit at all 12 configurations),
# and the normalising constant as extra() computes it (TAUCS on the fgn
# block, R-INLA's ridge retries). With both, INLACompat's fit of latent_fgn
# is the deterministic golden's bit for bit. FGN_FIX_Q, FGN_FIX_CONST = "0"
# leave one out.
using IntegratedNestedLaplaceApproximation: amath_exp, FGN, FGN_TABLES, FGN_TABLE_START, FGN_TABLE_STEP, FGN_TABLE_END,
    fgn_precision, fgn_pattern
const FGN_VARIANT = Ref((weight = :fma, fit = :first, diag = :fma))
function rinla_fgn_get(H_intern::Float64, K::Int)
    table = FGN_TABLES[K]
    start, by, stop = FGN_TABLE_START, FGN_TABLE_STEP, FGN_TABLE_END
    H = max(H_intern, start + by)
    H = min(H, stop - by)
    idx = floor(Int, (H - start) / by)
    v = FGN_VARIANT[]
    weight = v.weight === :fma ? (H - fma(Float64(idx), by, start)) / by : (H - (start + idx * by)) / by
    len = 2K - 1
    fit = [v.fit === :first ? fma(1.0 - weight, table[idx + 1, i], weight * table[idx + 2, i]) :
           v.fit === :second ? fma(weight, table[idx + 2, i], (1.0 - weight) * table[idx + 1, i]) :
           (1.0 - weight) * table[idx + 1, i] + weight * table[idx + 2, i] for i in 1:len]
    φ = zeros(K)
    tmp = 0.0
    for i in 1:K
        tmp += amath_exp(-fit[i])
        φ[i] = 1.0 / (1.0 + tmp)
    end
    par = zeros(K)
    par[1] = 1.0
    psum = 1.0
    for i in 2:K
        par[i] = amath_exp(fit[K + i - 1])
        psum += par[i]
    end
    return φ, par ./ psum
end
function rinla_fgn_precision(m::FGN, θ)
    n, K = m.n, m.order
    prec = amath_exp(Float64(θ[1]))
    φ, w = rinla_fgn_get(Float64(θ[2]), K)
    κ = m.kappa * prec
    v = FGN_VARIANT[]
    function entry(i, j)
        (qi, ri), (qj, rj) = divrem(min(i, j), n), divrem(max(i, j), n)
        qi == 0 && return qj == 0 ? κ : -κ
        qi == qj || return κ
        p = φ[qi]
        prec_cond = 1.0 / (v.diag === :fma ? fma(-p, p, 1.0) : 1.0 - p * p)
        scale = prec / w[qi]
        ri == rj || return ((-scale) * prec_cond) * p
        s = scale * prec_cond
        (ri == 0 || ri == n - 1) && return s + κ
        return v.diag === :fma ? fma(s, fma(p, p, 1.0), κ) : s * (1.0 + p * p) + κ
    end
    structure(a, b) = a == b && a > 0 ? :tridiagonal : :diagonal
    return fgn_precision(fgn_pattern(n, K + 1, structure), (K + 1) * n, entry)
end
FGN_VARIANT[] = (weight = :fma, fit = :first, diag = :plain)   # R-INLA's Qprior bit for bit at all 12 configurations
if get(ENV, "FGN_FIX_Q", "1") == "1"
    @eval IntegratedNestedLaplaceApproximation precision(m::FGN, θ, ::INLACompat) = Main.rinla_fgn_precision(m, θ)
end
if get(ENV, "FGN_FIX_CONST", "1") == "1"
    using IntegratedNestedLaplaceApproximation: LatentTerm, TaucsSymbolic, compat_term_symbolic, split_theta,
        compat_block_log_density, compat_add_block_constant, GSL_SQRT_DBL_EPSILON
    @eval IntegratedNestedLaplaceApproximation compat_symbolic(t::LatentTerm{FGN}) =
        compat_term_symbolic(t, Main.rinla_fgn_precision(t.model, [0.0, 0.0]))
    @eval IntegratedNestedLaplaceApproximation function compat_add_constant(value, t::LatentTerm{FGN}, θ, symbolic::TaucsSymbolic)
        θm, θg = split_theta(t, θ)
        Q = triu(precision(t.model, θm, INLACompat()))
        ridge!(d) = (for i in eachindex(d); d[i] = d[i] == 0 ? GSL_SQRT_DBL_EPSILON : 10.0 * d[i]; end)
        logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
        return compat_add_block_constant(value, t, θg, logdens)
    end
end
