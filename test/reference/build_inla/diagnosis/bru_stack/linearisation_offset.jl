#   julia --project=<test env> linearisation_offset.jl <capture dir of bru_nonlinear_m3>
# inlabru's offset arithmetic (ibm_as_taylor.bru_obs): η̃(u0), then
# `offset - J_c %*% u0_c` for each component in turn, against the port's
# η̃(u0) - A u0, for bru_nonlinear_m3 at R's states.
include(joinpath(@__DIR__, "..", "prelude.jl"))
using IntegratedNestedLaplaceApproximation: BruModel, effect_components, for_numerics, component_effects, row_predictor,
    linearise, nlatent, libm_exp
unhex(s::AbstractString) = parse(Float64, s)
unhex(v::AbstractVector) = Float64[unhex(s) for s in v]
dir = ARGS[1]
cap = JSON.parse(read(joinpath(dir, "bru_nonlinear_m3-capture.json"), String))
g = withgolden(() -> load_golden("bru_nonlinear_m3"), dir)
d = g.inputs.data
df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = gvec(d.y))
effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()) + grp(g, IID()))
numerics = INLACompat()
bm = BruModel(effect_components(effects), [for_numerics(observation(@inlaformula(y ~ Intercept + exp(beta) * x + field + grp), df), numerics)]; numerics)
labels = [c.label for c in bm.components]
for k in 1:length(cap["calls"])
    st = cap["states"][k]
    u = zeros(nlatent(bm))
    for (c, lab) in enumerate(labels)
        v = st[lab]
        u[bm.blocks[c]] .= unhex(v isa AbstractVector ? v : [v])
    end
    lin = linearise(bm, u, numerics)
    η0 = row_predictor(bm, 1, component_effects(bm, 1, u))
    Ic, bc, fc, gc = (findfirst(==(l), labels) for l in ("Intercept", "beta", "field", "grp"))
    I, β, f, gr = u[bm.blocks[Ic]][1], u[bm.blocks[bc]][1], u[bm.blocks[fc]], u[bm.blocks[gc]]
    ηR = ((I .+ libm_exp(β) .* df.x) .+ f[df.t]) .+ gr[df.g]          # R's expression, Apple's exp
    off = copy(η0)
    for c in (Ic, bc, fc, gc)                                          # inlabru: components in state order
        off = off .- lin.A[:, bm.blocks[c]] * u[bm.blocks[c]]
    end
    offR = unhex(cap["calls"][k]["offset"])
    println("state $k: η̃ port vs R-expression differs ", count(.!isequal.(η0, ηR)),
            "; offset: port (η̃ - A u) differs ", count(.!isequal.(lin.offset, offR)),
            ", per component in order differs ", count(.!isequal.(off, offR)), " of ", length(offR),
            "; exp(β) Julia == Apple: ", exp(β) == libm_exp(β))
end
