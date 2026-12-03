#   julia --project=<test env> copy_vbnodes.jl
# bru_copy with the copy's nodes in the VB node set (the port leaves
# copies out, vb_correct in src/latent/term.jl), against the golden.
include(joinpath(@__DIR__, "..", "prelude.jl"))
@eval IntegratedNestedLaplaceApproximation vb_correct(t::LatentTerm) = true
g = load_golden("bru_copy")
da, db, o = g.inputs.data_gaussian, g.inputs.data_poisson, g.output
dfa = DataFrame(t = Int.(gvec(da.t)), y = gvec(da.y))
dfb = DataFrame(t = Int.(gvec(db.t)), count = gvec(db.count))
effects = @inlaformula(~ Intercept(1) + field(t, RW1()) + field2(t, Copy("field"; fixed = false)) + b(1))
fit = inla(effects, observation(@inlaformula(y ~ Intercept + field), dfa),
           observation(@inlaformula(count ~ b + field2), dfb; family = Poisson()); numerics = INLACompat(), cmin = 0)
for (name, ours, golden) in vcat([("summary_fixed", fit.summary_fixed, o.summary_fixed)],
                                 [("summary_random." * String(k), fit.summary_random[String(k)], v) for (k, v) in pairs(o.summary_random)],
                                 [("summary_hyperpar", fit.summary_hyperpar, o.summary_hyperpar)])
    sd = gvec(golden.data[:sd])
    for c in ("mean", "sd", "0.5quant", "mode")
        a, b = ours[!, c], gvec(golden.data[Symbol(c)])
        println(rpad(name, 22), rpad(c, 9), "differs at ", count(.!isequal.(a, b)), " of ", length(b),
                " (max |Δ|/sd ", maximum(abs.(a .- b) ./ sd), ")")
    end
end
println("mlik equal: ", isequal(fit.mlik.integration, gvec(o.mlik)[1]), " ", isequal(fit.mlik.gaussian, gvec(o.mlik)[2]))
