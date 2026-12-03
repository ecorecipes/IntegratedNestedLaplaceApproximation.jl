# inlabru's line search (bru_line_search) from R's inputs at each
# iteration (R's state k, run k's mode$x, R's stack at state k, R's
# APredictor sds), in R's arithmetic and as the port computes it, against
# R's state k+1.
#   julia --project=<test env> linesearch_r.jl <case> <capture dir>
include(joinpath(@__DIR__, "..", "prelude.jl"))
using IntegratedNestedLaplaceApproximation: BruModel, effect_components, for_numerics, nlatent, brent_minimize,
    bru_line_search, LineSearch, Linearisation, libm_exp, libm_pow, r_sum
const CASE, DIR = ARGS[1], ARGS[2]
hx(x) = @sprintf("%a", x)
unhex(s::AbstractString) = s == "NA" ? NaN : parse(Float64, s)
unhex(v::AbstractVector) = Float64[unhex(s) for s in v]
cap = JSON.parse(read(joinpath(DIR, "$CASE-capture.json"), String))
numerics = INLACompat()
g = withgolden(() -> load_golden(CASE), DIR)
d = g.inputs.data
if CASE == "bru_weights_marginal"
    df = DataFrame(g = Int.(gvec(d.g)), w = gvec(d.w), y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + field(g, IID(; precision = (initial = 0.0, fixed = true)); weights = w,
                                              marginal = Exponential(1.0)))
    obs = observation(@inlaformula(y ~ _), df)
else
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()) + grp(g, IID()))
    obs = observation(@inlaformula(y ~ Intercept + exp(beta) * x + field + grp), df)
end
bm = BruModel(effect_components(effects), [for_numerics(obs, numerics)]; numerics)
N = nlatent(bm)
labels = [c.label for c in bm.components]
order = [findfirst(==(l), labels) for l in (CASE == "bru_weights_marginal" ? ("Intercept", "field") :
                                                ("Intercept", "beta", "field", "grp"))]    # inlabru's component order
blk(lab) = bm.blocks[findfirst(==(lab), labels)]
function latent_of(x::Vector{Float64}, contents)
    u = zeros(N)
    for (c, lab) in enumerate(labels)
        t = findfirst(==(lab), contents["tag"])
        u[bm.blocks[c]] .= x[contents["start"][t]:(contents["start"][t] + contents["length"][t] - 1)]
    end
    return u
end
function state_of(st)
    u = zeros(N)
    for (c, lab) in enumerate(labels)
        v = st[lab]
        u[bm.blocks[c]] .= unhex(v isa AbstractVector ? v : [v])
    end
    return u
end

# R's arithmetic
rpow(t, y) = y == 2 ? t * t : (abs(t) <= 11 && y == 4) ? t * t * t * t : (abs(t) <= 11 && y == 3) ? t * t * t : libm_pow(t, y)
function r_val(z)                       # normal_to_marginal(qexp, z): Rmath's pnorm and qexp
    up = z >= 0
    Rmath.qexp(Rmath.pnorm(z, 0.0, 1.0, !up, true), 1.0, !up, true)
end
function nonlin_r(u)
    if CASE == "bru_weights_marginal"
        I = u[blk("Intercept")][1]
        f = u[blk("field")]
        return I .+ (r_val.(f[df.g]) .* df.w)
    else
        I, β, f, gr = u[blk("Intercept")][1], u[blk("beta")][1], u[blk("field")], u[blk("grp")]
        return ((I .+ libm_exp(β) .* df.x) .+ f[df.t]) .+ gr[df.g]
    end
end
function lin_r(J, offset, u)            # ibm_eval.bm_taylor: offset + J_c %*% u_c, component by component
    v = copy(offset)
    for c in order
        v = v .+ J[:, bm.blocks[c]] * u[bm.blocks[c]]
    end
    return v
end

function line_search_r(J, offset, u0, u1, weights; fact = (1 + sqrt(5)) / 2, max_step = 2.0)
    scalprod(a, b) = all(isfinite, a) && all(isfinite, b) ? r_sum((a .* b) .* weights) : Inf
    norm(a) = rpow(scalprod(a, a), 0.5)
    norm2(a) = scalprod(a, a)
    scale(s) = u0 .+ (u1 .- u0) .* s
    lin0, lin1 = lin_r(J, offset, u0), lin_r(J, offset, u1)
    nonlin = nonlin_r(u1)
    state, step = u1, 1.0
    norm01 = norm(lin1 .- lin0)
    norm1 = norm(nonlin .- lin1)
    finite_active = contract_active = expand_active = 0
    nonfin = !all(isfinite, nonlin)
    norm0, norm1 = norm(nonlin .- lin0), norm(nonlin .- lin1)
    while nonfin || norm0 > norm01 * fact || norm1 > norm01 * fact
        nonfin ? (finite_active -= 1) : (contract_active -= 1)
        step = step / fact
        state = scale(step)
        nonlin = nonlin_r(state)
        nonfin = !all(isfinite, nonlin)
        norm0, norm1 = norm(nonlin .- lin0), norm(nonlin .- lin1)
        step < 2.0^-10 && break
    end
    if finite_active == 0 && contract_active == 0
        overstep = false
        norm0, norm1 = norm(nonlin .- lin0), norm(nonlin .- lin1)
        while !overstep && norm0 < norm01
            expand_active += 1
            step = step * fact
            state = scale(step)
            nonlin = nonlin_r(state)
            prev = norm1
            norm0, norm1 = norm(nonlin .- lin0), norm(nonlin .- lin1)
            overstep = norm1 > prev || !isfinite(norm1)
            step > 2.0^10 && break
        end
        if (step > 1 && overstep) || !isfinite(norm1)
            expand_active -= 1
            step = step / fact
            state = scale(step)
            nonlin = nonlin_r(state)
            norm0, norm1 = norm(nonlin .- lin0), norm(nonlin .- lin1)
        end
    end
    linp = lin_r(J, offset, state)
    δlin = lin1 .- lin0
    δnonlin = (nonlin .- linp) ./ (step * step)
    p = (norm2(δlin), scalprod(δlin, δnonlin), norm2(δnonlin))
    quartic(x) = ((x - 1) * (x - 1) * p[1] + 2 * (x - 1) * (x * x) * p[2]) + rpow(x, 4.0) * p[3]
    sopt = brent_minimize(quartic, step * (1 / (fact * fact)), step * fact)
    nonlin_opt = nonlin_r(scale(sopt))
    norm1_opt = norm(nonlin_opt .- lin1)
    if norm1_opt > norm01
        exact(x) = (r = nonlin_r(scale(x)) .- lin1; r_sum((r .* r) .* weights))
        sopt = brent_minimize(exact, 0.0, step * fact)
        nonlin_opt = nonlin_r(scale(sopt))
        norm1_opt = norm(nonlin_opt .- lin1)
    end
    if norm1_opt < norm1
        step, state = sopt, scale(sopt)
    end
    if step > max_step
        step = max_step
        state = scale(step)
    end
    active = finite_active + contract_active + expand_active != 0 || abs(step - 1) > 0.001
    return (state = state, step = step, active = active)
end

ncalls = length(cap["calls"])
for k in 1:(ncalls - 1)
    call = cap["calls"][k]
    pa = call["pA"]
    mpred, npred = pa["nrow"], pa["ncol"]
    pA = sparse(Int.(pa["i"]), Int.(pa["j"]), unhex(pa["x"]), mpred, npred)
    I0, J0 = Int[], Int[]
    for (c, lab) in enumerate(labels)
        v = unhex(call["effects"][lab])
        for j in 1:npred
            isnan(v[j]) && continue
            push!(I0, j); push!(J0, length(bm.blocks[c]) == 1 ? first(bm.blocks[c]) : bm.blocks[c][Int(v[j])])
        end
    end
    A0 = sparse(I0, J0, ones(length(I0)), npred, N)
    J = pA * A0
    offset = unhex(call["offset"])
    u0 = state_of(cap["states"][k])
    u1 = latent_of(unhex(call["mode"]["x"]), call["contents"])
    sd = unhex(call["lp_sd"])[1:mpred]
    target = state_of(cap["states"][k + 1])
    r = line_search_r(J, offset, u0, u1, rpow.(sd, -2.0))
    p = bru_line_search(bm, Linearisation(offset, J), u0, u1, 1.0 ./ sd .^ 2, LineSearch())
    println("iteration $k: R-arithmetic step ", hx(r.step), " state differs at ", count(.!isequal.(r.state, target)),
            " of $N (max |Δ| ", maximum(abs.(r.state .- target)), "); port's line search step ", hx(p.step),
            " differs at ", count(.!isequal.(p.state, target)), " (max |Δ| ", maximum(abs.(p.state .- target)), ")")
end
