# bru_weights_marginal's linearisation (a marginal transform, then weights):
# which arithmetic gives R's stack at each of R's states.
#   julia --project=<test env> linearisation_marginal.jl <capture dir>
include(joinpath(@__DIR__, "..", "prelude.jl"))
using IntegratedNestedLaplaceApproximation: BruModel, effect_components, for_numerics, component_effects, row_predictor,
    effect_derivative, marginal_transform, marginal_derivative, libm_exp, nlatent
unhex(s::AbstractString) = s == "NA" ? NaN : parse(Float64, s)
unhex(v::AbstractVector) = Float64[unhex(s) for s in v]
dir = ARGS[1]
cap = JSON.parse(read(joinpath(dir, "bru_weights_marginal-capture.json"), String))
g = withgolden(() -> load_golden("bru_weights_marginal"), dir)
d = g.inputs.data
df = DataFrame(g = Int.(gvec(d.g)), w = gvec(d.w), y = gvec(d.y))
effects = @inlaformula(~ Intercept(1) + field(g, IID(; precision = (initial = 0.0, fixed = true)); weights = w,
                                          marginal = Exponential(1.0)))
numerics = INLACompat()
bm = BruModel(effect_components(effects), [for_numerics(observation(@inlaformula(y ~ _), df), numerics)]; numerics)
fi = findfirst(c -> c.label == "field", bm.components)
ii = findfirst(c -> c.label == "Intercept", bm.components)
# R's dnorm(x, log = TRUE) as clang compiles R's nmath (contracted): -(fma(0.5x, x, M_LN_SQRT_2PI) + log(1))
r_dnorm_log(x) = (x = abs(x); -(fma(0.5 * x, x, 0.918938533204672741780329736406) + 0.0))
for k in 1:length(cap["calls"])
    call = cap["calls"][k]
    st = cap["states"][k]
    u = zeros(nlatent(bm))
    u[bm.blocks[fi]] .= unhex(st["field"])
    u[bm.blocks[ii]] .= unhex(st["Intercept"] isa AbstractVector ? st["Intercept"] : [st["Intercept"]])
    pa = call["pA"]
    pA = sparse(Int.(pa["i"]), Int.(pa["j"]), unhex(pa["x"]), pa["nrow"], pa["ncol"])
    fe = unhex(call["effects"]["field"])
    cols = [findfirst(==(Float64(j)), fe) for j in 1:10]       # Predictor row of field[j]
    Rv = [pA[r, cols[df.g[r]]] for r in 1:50]
    effs = component_effects(bm, 1, u)
    η0 = row_predictor(bm, 1, effs)
    ∂η = effect_derivative(bm, 1, effs, :field, η0, numerics)
    z = u[bm.blocks[fi]][df.g]
    v = marginal_transform.(Ref(Exponential(1.0)), z)
    der_jl = marginal_derivative.(Ref(Exponential(1.0)), z, v)
    der_r = [libm_exp(r_dnorm_log(z[r]) - (-v[r])) for r in 1:50]
    w = df.w
    cands = ("(∂η·der)·w [port]" => (∂η .* der_jl) .* w, "∂η·(w·der)" => ∂η .* (w .* der_jl),
             "∂η·(w·der_R)" => ∂η .* (w .* der_r))
    println("state $k: ", join(["$(first(c)) differs $(count(.!isequal.(last(c), Rv)))" for c in cands], "; "),
            "; der Julia vs R-arith differs ", count(.!isequal.(der_jl, der_r)))
end

# inlabru's linearisation in R's arithmetic at every state: the effect
# v = val(u[g]) w (Rmath's pnorm and qexp), η̃ = Intercept + v, the forward
# difference in the effect, the Jacobian ∂η·(w·der) with der = exp(dnorm - dexp)
# (Apple's exp, clang's fused dnorm), and the offset η̃ - J_I u_I - J_f u_f.
using Rmath: Rmath
r_val(z) = (up = z >= 0; Rmath.qexp(Rmath.pnorm(z, 0.0, 1.0, !up, true), 1.0, !up, true))
for k in 1:length(cap["calls"])
    call = cap["calls"][k]
    st = cap["states"][k]
    uf = unhex(st["field"])
    uI = unhex(st["Intercept"] isa AbstractVector ? st["Intercept"] : [st["Intercept"]])[1]
    z = uf[df.g]
    val = r_val.(z)
    v = val .* df.w
    η0 = uI .+ v
    ε = 1.0e-6
    the_diff = ((uI .+ (v .+ ε)) .- η0) ./ ε
    der = [libm_exp(r_dnorm_log(z[r]) - (-val[r])) for r in 1:50]
    Jf = the_diff .* (df.w .* der)                       # rows: the entry of field[g_r]
    JI = ((uI + ε) .+ v .- η0) ./ ε                       # Intercept's column (its Jacobian is 1)
    off = (η0 .- JI .* uI) .- Jf .* uf[df.g]
    pa = call["pA"]
    pA = sparse(Int.(pa["i"]), Int.(pa["j"]), unhex(pa["x"]), pa["nrow"], pa["ncol"])
    fe = unhex(call["effects"]["field"])
    ie = unhex(call["effects"]["Intercept"])
    cols = [findfirst(==(Float64(j)), fe) for j in 1:10]
    icol = findfirst(!isnan, ie)
    println("state $k (R arithmetic): field column differs at ", count(r -> !isequal(Jf[r], pA[r, cols[df.g[r]]]), 1:50),
            ", Intercept column at ", count(r -> !isequal(JI[r], pA[r, icol]), 1:50), ", offset at ",
            count(.!isequal.(off, unhex(call["offset"]))), " of 50")
end
