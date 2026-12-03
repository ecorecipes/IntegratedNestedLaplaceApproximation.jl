#   julia --project=<test env> stack_linear.jl <case> <capture dir>
# An additive inlabru model (bru_copy, bru_linear, bru_replicate,
# bru_two_likelihoods, bru_group: one INLA run) fitted as the port does now (the linearised model itself) and in
# inlabru's stack representation (R's pA and effects), against the golden.
include(joinpath(@__DIR__, "..", "prelude.jl"))
include(joinpath(@__DIR__, "..", "porttrace.jl"))
using IntegratedNestedLaplaceApproximation: BruModel, linearise, nlatent, initial_theta, bru_theta_stage, bru_optimizer,
    bru_newton, model_ini, LatentGaussianModel, effect_components, for_numerics, theta_posterior, inla_result,
    CompiledModel, GridDesign
unhex(s::AbstractString) = s == "NA" ? NaN : parse(Float64, s)
unhex(v::AbstractVector) = Float64[unhex(s) for s in v]
const CASE = ARGS[1]
const DIR = ARGS[2]                # capture.R's directory
cap = JSON.parse(read(joinpath(DIR, "$CASE-capture.json"), String))
golden_column(v) = [isnan(x) ? missing : x for x in gvec(v)]
call = cap["calls"][1]
numerics = INLACompat()
g = withgolden(() -> load_golden(CASE), DIR)
o = g.output
effects, obs = if CASE == "bru_copy"
    da, db = g.inputs.data_gaussian, g.inputs.data_poisson
    dfa = DataFrame(t = Int.(gvec(da.t)), y = gvec(da.y))
    dfb = DataFrame(t = Int.(gvec(db.t)), count = gvec(db.count))
    (@inlaformula(~ Intercept(1) + field(t, RW1()) + field2(t, Copy("field"; fixed = false)) + b(1)),
     (observation(@inlaformula(y ~ Intercept + field), dfa),
      observation(@inlaformula(count ~ b + field2), dfb; family = Poisson())))
elseif CASE == "bru_linear"
    d = g.inputs.data
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = golden_column(d.y))
    (@inlaformula(~ Intercept(1) + x + field(t, RW1()) + grp(g, IID())), (observation(@inlaformula(y ~ _), df; family = Poisson()),))
elseif CASE == "bru_two_likelihoods"
    da, db = g.inputs.data_gaussian, g.inputs.data_poisson
    dfa = DataFrame(t = Int.(gvec(da.t)), y = gvec(da.y))
    dfb = DataFrame(t = Int.(gvec(db.t)), count = gvec(db.count))
    (@inlaformula(~ Intercept(1) + field(t, RW1()) + b(1)),
     (observation(@inlaformula(y ~ Intercept + field), dfa; family = Normal()),
      observation(@inlaformula(count ~ b + field), dfb; family = Poisson())))
elseif CASE == "bru_group"
    d = g.inputs.data
    df = DataFrame(t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = gvec(d.y))
    (@inlaformula(~ Intercept(1) + field(t, RW1(); group = g, control_group = GroupAR1())), (observation(@inlaformula(y ~ _), df),))
else
    d = g.inputs.data
    df = DataFrame(t = Int.(gvec(d.t)), r = Int.(gvec(d.r)), y = gvec(d.y))
    (@inlaformula(~ Intercept(1) + field(t, RW1(); replicate = r)), (observation(@inlaformula(y ~ _), df; family = Poisson()),))
end

function compare(label, res)
    println("== ", label)
    for (name, ours, golden) in vcat([("summary_fixed", res.summary_fixed, o.summary_fixed)],
                                     [("summary_random." * String(k), res.summary_random[String(k)], v) for (k, v) in pairs(o.summary_random)],
                                     [("summary_hyperpar", res.summary_hyperpar, o.summary_hyperpar)])
        sd = gvec(golden.data[:sd])
        for c in ("mean", "sd", "0.5quant", "mode")
            a, b = ours[!, c], gvec(golden.data[Symbol(c)])
            println(rpad(name, 22), rpad(c, 9), "differs at ", count(.!isequal.(a, b)), " of ", length(b),
                    " (max |Δ|/sd ", maximum(abs.(a .- b) ./ sd), ")")
        end
    end
    ml = gvec(o.mlik)
    println("mlik equal: ", isequal(res.mlik.integration, ml[1]), " ", isequal(res.mlik.gaussian, ml[2]))
end

# The port as it fits inlabru models now.
PT[] = open(joinpath(DIR, "port-direct.txt"), "w")
fit = inla(effects, obs...; numerics = numerics, cmin = 0)
close(PT[])
compare("$CASE: port (linearised model, n_apredictor = 0)", fit)

# inlabru's stack: APredictor = pA · Predictor + offset, Predictor = A0 x.
bm = BruModel(effect_components(effects), [for_numerics(x, numerics) for x in obs]; numerics = numerics)
N = nlatent(bm)
labels = [c.label for c in bm.components]
pa = call["pA"]
mpred, npred = pa["nrow"], pa["ncol"]
pA = sparse(Int.(pa["i"]), Int.(pa["j"]), unhex(pa["x"]), mpred, npred)
I0, J0, V0 = Int[], Int[], Float64[]
for (c, lab) in enumerate(labels)
    v = unhex(call["effects"][lab])
    rep = haskey(call["effects"], lab * ".repl") ? unhex(call["effects"][lab * ".repl"]) : nothing
    grp = haskey(call["effects"], lab * ".group") ? unhex(call["effects"][lab * ".group"]) : nothing
    nrep = rep === nothing ? 1 : Int(maximum(filter(!isnan, rep)))
    ngrp = grp === nothing ? 1 : Int(maximum(filter(!isnan, grp)))
    nmain = length(bm.blocks[c]) ÷ (nrep * ngrp)
    for j in 1:npred
        isnan(v[j]) && continue
        idx = Int(v[j]) + (grp === nothing ? 0 : (Int(grp[j]) - 1) * nmain) +
              (rep === nothing ? 0 : (Int(rep[j]) - 1) * nmain * ngrp)
        push!(I0, j); push!(J0, length(bm.blocks[c]) == 1 ? first(bm.blocks[c]) : bm.blocks[c][idx])
        push!(V0, length(bm.blocks[c]) == 1 ? v[j] : 1.0)
    end
end
A0 = sparse(I0, J0, V0, npred, N)
lin = linearise(bm, zeros(N), numerics)
println("port linearisation vs R's stack: A differs at ", count(.!isequal.(Matrix(lin.A), Matrix(pA * A0))),
        " of ", mpred * N, "; offset at ", count(.!isequal.(lin.offset, unhex(call["offset"]))))
model = model_ini(LatentGaussianModel(bm.terms, bm.fixed, [pA * A0; A0], bm.observation_blocks;
                                      offset = [unhex(call["offset"]); zeros(npred)], n_apredictor = mpred), numerics)
PT[] = open(joinpath(DIR, "port-stack.txt"), "w")
tp = first(bru_theta_stage(model, numerics, GridDesign(), 0.0, initial_theta(model), nothing, bru_optimizer(numerics, 1);
                           newton = bru_newton(numerics, 1)))
close(PT[])
res = inla_result(CompiledModel(model, bm.fixed.names, bm.term_values, bm.response, mpred), tp)
compare("$CASE: stack (R's pA, n_apredictor = $mpred, npred = $npred)", res)
