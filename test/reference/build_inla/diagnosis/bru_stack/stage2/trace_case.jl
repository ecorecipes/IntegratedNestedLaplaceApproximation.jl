# The port's INLA runs of a case (cases.jl) under INLACompat with porttrace.jl's
# trace, one file per INLA run: <out>-<k>.txt.
#   julia --project=<test env> trace_case.jl <package root> <case> <out prefix>
using IntegratedNestedLaplaceApproximation, GSL, Rmath
using DataFrames, JSON, SparseArrays, LinearAlgebra, Printf
const ROOT = ARGS[1]
include(joinpath(ROOT, "test", "golden.jl"))
include(joinpath(ROOT, "test", "reference", "build_inla", "diagnosis", "porttrace.jl"))
include(joinpath(@__DIR__, get(ENV, "CASES_FILE", "cases.jl")))
const CASE, OUT = ARGS[2], ARGS[3]
g, effects, obs = port_case(CASE)
const RUNK = Ref(0)
function nextrun!()
    PT[] === devnull || close(PT[])
    RUNK[] += 1
    PT[] = open("$OUT-$(RUNK[]).txt", "w")
end
# compiled_model starts each INLA run of bru().
const I = IntegratedNestedLaplaceApproximation
const ORIGINAL = which(I.compiled_model, (I.BruModel, I.Linearisation, INLACompat))
@eval I function compiled_model(bm::BruModel, lin::Linearisation, numerics::INLACompat)
    Main.nextrun!()
    nodes = stack_predictor_nodes(bm)
    m, npred = size(lin.A, 1), length(nodes)
    A0 = sparse(1:npred, nodes, ones(npred), npred, nlatent(bm))
    model = model_ini(LatentGaussianModel(bm.terms, bm.fixed, [lin.A; A0], bm.observation_blocks;
                                          offset = [lin.offset; zeros(npred)], n_apredictor = m), numerics)
    links = predictor_links(stack_links(bm), bm.observation_blocks, stack_aux_data(bm), m, npred, true)
    return CompiledModel(model, bm.fixed.names, rinla_term_ids(bm), [bm.response; fill(missing, npred)], m, links)
end
fit = bru(effect_components(effects), obs...; numerics = C, cmin = 0)
close(PT[])
println("runs: ", RUNK[], "; states ", length(fit.iterations.states), "; mlik ", fit.mlik)
