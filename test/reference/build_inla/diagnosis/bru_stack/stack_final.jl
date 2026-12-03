# Fits the last INLA run of an inlabru model (θ held, R-INLA's full
# integration) in inlabru's own representation (the stack: APredictor =
# pA · Predictor + offset), from the stack and controls R recorded
# (capture.R), traced as R-INLA's last run was, and compares the summaries and
# marginal likelihoods with the golden.
#   julia --project=<test env> stack_final.jl <case> <capture dir> [source]
# source = "r" (R's pA and offset, default) or "port" (the port's linearisation
# at R's last state).
include(joinpath(@__DIR__, "..", "prelude.jl"))
include(joinpath(@__DIR__, "..", "porttrace.jl"))
using IntegratedNestedLaplaceApproximation: theta_mode_at, theta_posterior, inla_result, CompiledModel, GridDesign, BruModel, linearise, nlatent, initial_theta, bru_theta_stage, bru_optimizer,
    bru_newton, model_ini, LatentGaussianModel, EmpiricalBayes, effect_components, for_numerics, latent_configuration,
    Linearisation

const CASE = ARGS[1]
const DIR = ARGS[2]
const K = length(JSON.parse(read(joinpath(ARGS[2], ARGS[1] * "-capture.json"), String))["calls"])
const SOURCE = length(ARGS) >= 3 ? ARGS[3] : "r"
unhex(s::AbstractString) = s == "NA" ? NaN : parse(Float64, s)
unhex(v::AbstractVector) = Float64[unhex(s) for s in v]
unhex(::Nothing) = nothing
vec1(x) = x isa AbstractVector ? x : [x]
cap = JSON.parse(read(joinpath(DIR, "$CASE-capture.json"), String))
call = cap["calls"][K]
numerics = INLACompat()

g = withgolden(() -> load_golden(CASE), DIR)
d = g.inputs.data
effects, obs = if CASE == "bru_weights_marginal"
    df = DataFrame(g = Int.(gvec(d.g)), w = gvec(d.w), y = gvec(d.y))
    (@inlaformula(~ Intercept(1) + field(g, IID(; precision = (initial = 0.0, fixed = true)); weights = w,
                                         marginal = Exponential(1.0))),
     observation(@inlaformula(y ~ _), df))
else
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = gvec(d.y))
    (@inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()) + grp(g, IID())),
     observation(@inlaformula(y ~ Intercept + exp(beta) * x + field + grp), df))
end
bm = BruModel(effect_components(effects), [for_numerics(obs, numerics)]; numerics = numerics)
N = nlatent(bm)
labels = [c.label for c in bm.components]

# R's state k (the linearisation point of run k), in the port's latent layout.
function r_state(k)
    u = zeros(N)
    for (c, lab) in enumerate(labels)
        isempty(bm.blocks[c]) && continue
        u[bm.blocks[c]] .= unhex(cap["states"][k][lab] isa AbstractVector ? cap["states"][k][lab] : [cap["states"][k][lab]])
    end
    return u
end

# The stack: pA (mpred × npred) on the Predictor rows, and A0 (npred × N), the
# Predictor rows' effects (inlabru's idx: one latent value each).
pa = call["pA"]
mpred, npred = pa["nrow"], pa["ncol"]
pA = sparse(Int.(pa["i"]), Int.(pa["j"]), unhex(pa["x"]), mpred, npred)
eff = call["effects"]
I0, J0, V0 = Int[], Int[], Float64[]
for (c, lab) in enumerate(labels)
    isempty(bm.blocks[c]) && continue
    v = unhex(eff[lab])
    for j in 1:npred
        isnan(v[j]) && continue
        if length(bm.blocks[c]) == 1                          # model = "linear": the covariate value
            push!(I0, j); push!(J0, first(bm.blocks[c])); push!(V0, v[j])
        else                                                  # an index into the component's values
            push!(I0, j); push!(J0, bm.blocks[c][Int(v[j])]); push!(V0, 1.0)
        end
    end
end
A0 = sparse(I0, J0, V0, npred, N)
@assert all(==(1), [length(nzrange(sparse(A0'), j)) for j in 1:npred])
offset_r = unhex(call["offset"])

# The port's linearisation at R's state k, against R's stack.
lin = linearise(bm, r_state(K), numerics)
pAA = pA * A0
same(a, b) = isequal(a, b)
nA = count(i -> !isequal(Matrix(lin.A)[i], Matrix(pAA)[i]), eachindex(Matrix(pAA)))
println("run $K: port linearisation vs R's stack: A entries differing $nA of $(length(pAA)) ",
        "(max |Δ| ", maximum(abs.(Matrix(lin.A) .- Matrix(pAA))), "), offset differing ",
        count(.!isequal.(lin.offset, offset_r)), " of $mpred (max |Δ| ", maximum(abs.(lin.offset .- offset_r)), ")")

if SOURCE == "port"
    pA = sparse(lin.A * sparse(A0'))                      # on the Predictor rows (A0's values are 1)
    offset_r = lin.offset
end
A_full = [pA * A0; A0]
model = model_ini(LatentGaussianModel(bm.terms, bm.fixed, A_full, bm.observation_blocks;
                                      offset = [offset_r; zeros(npred)], n_apredictor = mpred), numerics)

# Run K's controls, as bru() sets them (θ0, x0 and the optimiser basis from R's run K-1).
θ0 = K == 1 ? initial_theta(model) : unhex(vec1(call["control_mode"]["theta"]))
x0 = nothing
if K > 1
    xm = unhex(call["control_mode"]["x"])
    cont = call["contents"]
    x0 = zeros(N)
    for (c, lab) in enumerate(labels)
        isempty(bm.blocks[c]) && continue
        t = findfirst(==(lab), cont["tag"])
        x0[bm.blocks[c]] .= xm[cont["start"][t]:(cont["start"][t] + cont["length"][t] - 1)]
    end
end
basis = nothing
if K > 1 && call["control_inla"]["use.directions"] !== nothing
    m = length(θ0)
    basis = reshape(unhex(vec1(call["control_inla"]["use.directions"])), m, m)
end
@assert call["control_mode"]["restart"] == false
out = joinpath(DIR, "port-final-$SOURCE.txt")
PT[] = open(out, "w")
mode, lp = theta_mode_at(model, θ0, numerics; cmin = 0.0, x0 = x0, optimizer = bru_optimizer(numerics, K, basis),
                         newton = bru_newton(numerics, K))
tp = theta_posterior(lp, mode; design = GridDesign())
close(PT[])
compiled = CompiledModel(model, bm.fixed.names, bm.term_values, bm.response, mpred)
res = inla_result(compiled, tp)
o = g.output
function cmp(name, ours, golden)
    for c in ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode")
        hasproperty(golden.data, Symbol(c)) || continue
        a, b = ours[!, c], gvec(golden.data[Symbol(c)])
        println(rpad(name, 22), rpad(c, 11), "differs at ", count(.!isequal.(a, b)), " of ", length(b),
                " (max |Δ| ", maximum(abs.(a .- b)), ")")
    end
end
cmp("summary_fixed", res.summary_fixed, o.summary_fixed)
for (k, v) in pairs(o.summary_random)
    cmp("summary_random." * String(k), res.summary_random[String(k)], v)
end
cmp("summary_hyperpar", res.summary_hyperpar, o.summary_hyperpar)
ml = gvec(o.mlik)
println("mlik: port ", (res.mlik.integration, res.mlik.gaussian), " R ", Tuple(ml), " equal ",
        isequal(res.mlik.integration, ml[1]), " ", isequal(res.mlik.gaussian, ml[2]))
println("trace written to $out")
