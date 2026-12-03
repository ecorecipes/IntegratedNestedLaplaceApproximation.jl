# The port's stack for each inla() call of a capture (capture2.R) against R's,
# at R's linearisation point and state order of that call: the likelihood rows
# pA·A0 (as R-INLA's pAA), the offset, response and E, and the Predictor rows'
# latent nodes. (With several observation models R's response is a matrix,
# one column per model, so its comparison counts the other models' NAs.)
#   julia --project=<test env> stack_compare.jl <package root> <capture.json> <case> <fit | a:b> [call]
# <fit>: the capture's bru() fit, or a range of its inla() calls (states then
# from the golden). Cases: cases.jl, or vig_cases.jl with CASES_FILE.
using IntegratedNestedLaplaceApproximation, GSL, Rmath
using DataFrames, JSON, SparseArrays, LinearAlgebra, Printf
using IntegratedNestedLaplaceApproximation: BruModel, linearise, nlatent, effect_components, for_numerics,
    compiled_model, stack_predictor_nodes
const ROOT = ARGS[1]
include(joinpath(ROOT, "test", "golden.jl"))
unhex(s) = s === nothing ? NaN : s == "NA" ? NaN : parse(Float64, s)
unhex(v::AbstractVector) = Float64[unhex(s) for s in v]
cap = JSON.parse(read(ARGS[2], String))
const CASE = ARGS[3]
# <fit>: the index of the capture's bru() fit, or a call range a:b (states
# then from the golden).
const RANGE = occursin(":", ARGS[4])
fits = cap["fits"]
if RANGE
    a, b = parse.(Int, split(ARGS[4], ":"))
    first_call, calls = a, a:b
else
    FIT = parse(Int, ARGS[4])
    first_call = FIT == 1 ? 1 : fits[FIT - 1]["last_call"] + 1
    calls = first_call:fits[FIT]["last_call"]
end
const CALLS = length(ARGS) >= 5 ? [calls[parse(Int, ARGS[5])]] : collect(calls)
include(joinpath(@__DIR__, get(ENV, "CASES_FILE", "cases.jl")))
g, effects, obs = port_case(CASE)
bm = BruModel(effect_components(effects), obs; numerics = C)
N = nlatent(bm)
labels = [c.label for c in bm.components]
nd(a, b) = count(.!isequal.(a, b))
function maxrel(a, b)
    d = [abs(x - y) / max(abs(y), 1e-300) for (x, y) in zip(a, b) if !(isnan(x) && isnan(y))]
    isempty(d) ? 0.0 : maximum(d)
end
hexs(v) = v isa AbstractVector ? [@sprintf("%a", x) for x in v] : [@sprintf("%a", v)]
gstates(o) = [Dict(String(k) => hexs(gvec(v)) for (k, v) in pairs(s)) for s in o.bru.states]
states = RANGE ? gstates(haskey(g.output, :bru) ? g.output : g.output[Symbol(split(CASE, "_")[end])]) : fits[FIT]["states"]
spdes = RANGE ? Dict() : fits[FIT]["spde"]
for k in CALLS
    call = cap["calls"][k]
    j = k - first_call + 1
    st = states[min(j, length(states))]
    u = zeros(N)
    for (c, lab) in enumerate(labels)
        isempty(bm.blocks[c]) && continue
        u[bm.blocks[c]] = unhex(st[lab] isa AbstractVector ? st[lab] : [st[lab]])
    end
    # R's state order at this call: the stack's effects order
    rorder = Int[findfirst(==(lab), labels) for lab in keys(call["effects"]) if lab in labels]
    lin = linearise(bm, u, C; order = rorder)
    compiled = compiled_model(bm, lin, C)
    model = compiled.model
    pa = call["pA"]
    mpred, npred = pa["nrow"], pa["ncol"]
    pA = sparse(Int.(pa["i"]), Int.(pa["j"]), unhex(pa["x"]), mpred, npred)
    # R's Predictor rows: the latent node of each effect row.
    nodes = zeros(Int, npred)
    for (c, lab) in enumerate(labels)
        haskey(call["effects"], lab) || continue
        v = unhex(call["effects"][lab])
        for r in 1:npred
            isnan(v[r]) && continue
            nodes[r] = length(bm.blocks[c]) == 1 ? first(bm.blocks[c]) : bm.blocks[c][Int(v[r])]
        end
    end
    A0 = sparse(1:npred, nodes, ones(npred), npred, N)
    pAA = pA * A0
    ours_nodes = stack_predictor_nodes(bm, IntegratedNestedLaplaceApproximation.component_order(bm, lin))
    m = size(lin.A, 1)
    @printf("call %d (state %d): APredictor rows %d (R %d), Predictor rows %d (R %d), nodes equal: %s\n", k, j, m, mpred,
            length(ours_nodes), npred, ours_nodes == nodes)
    if m == mpred && length(ours_nodes) == npred
        Aours = model.A[1:m, :]
        @printf("  pAA: entries differ %d of %d (nnz ours %d, R %d), max rel %.3g; pattern equal %s\n",
                nd(Matrix(Aours), Matrix(pAA)), m * N, nnz(Aours), nnz(dropzeros(pAA)), maxrel(nonzeros(dropzeros(Aours)), nonzeros(dropzeros(pAA))),
                (Aours .!= 0) == (pAA .!= 0))
    end
    off = call["offset"] === nothing ? zeros(mpred) : unhex(call["offset"])
    @printf("  offset differ %d (max rel %.3g)\n", nd(model.offset[1:min(m, mpred)], off[1:min(m, mpred)]),
            maxrel(model.offset[1:min(m, mpred)], off[1:min(m, mpred)]))
    resp = unhex(call["response"])
    ours_resp = Float64[ismissing(x) ? NaN : x for x in compiled.response]
    @printf("  response differ %d\n", nd(ours_resp[1:min(end, length(resp))], resp[1:min(end, length(ours_resp))]))
    if call["E"] !== nothing
        E = unhex(call["E"])
        ourE = fill(NaN, m)
        for b in model.observations
            hasproperty(b.aux, :E) || continue
            ourE[b.rows] = b.aux.E
        end
        @printf("  E differ %d of %d (max rel %.3g)\n", nd(ourE, E[1:m]), m, maxrel(ourE, E[1:m]))
        if nd(ourE, E[1:m]) > 0
            i = findfirst(.!isequal.(ourE, E[1:m]))
            @printf("    first at row %d: ours %a R %a\n", i, ourE[i], E[i])
        end
    end
    for (lab, s) in spdes
        c = findfirst(==(lab), labels)
        println("  SPDE $lab: ", join(keys(s), ", "))
    end
end
