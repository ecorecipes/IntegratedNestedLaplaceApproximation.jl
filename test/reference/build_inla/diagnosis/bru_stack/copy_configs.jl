#   julia --project=<test env> copy_configs.jl
# bru_copy's configurations: the port's per-configuration latent mode
# and improved (VB-corrected) mean against R-INLA's (golden configs).
include(joinpath(@__DIR__, "..", "prelude.jl"))
g = load_golden("bru_copy")
da, db, o = g.inputs.data_gaussian, g.inputs.data_poisson, g.output
dfa = DataFrame(t = Int.(gvec(da.t)), y = gvec(da.y))
dfb = DataFrame(t = Int.(gvec(db.t)), count = gvec(db.count))
effects = @inlaformula(~ Intercept(1) + field(t, RW1()) + field2(t, Copy("field"; fixed = false)) + b(1))
fit = inla(effects, observation(@inlaformula(y ~ Intercept + field), dfa),
           observation(@inlaformula(count ~ b + field2), dfb; family = Poisson()); numerics = INLACompat(), cmin = 0)
cfg = o.configs.config
println("R configs ", length(cfg), ", port ", length(fit.theta.configurations), "; R mean length ", length(gvec(cfg[1].mean)))
for (k, c) in enumerate(cfg)
    θ = gvec(c.theta)
    j = findfirst(pc -> isequal(pc.θ, θ), fit.theta.configurations)
    if j === nothing
        println("config $k: no port configuration at θ = ", θ)
        continue
    end
    m, im = gvec(c.mean), gvec(c.improved_mean)
    pm = fit.theta.configurations[j].laplace.mode
    pim = fit.latent.configurations[j].mean
    println("config $k (port $j): log π̃ equal ", isequal(fit.theta.configurations[j].log_posterior, gvec(c.log_posterior)[1]),
            "; mode differs at ", count(.!isequal.(pm, m)), " of ", length(m), " (max |Δ| ", maximum(abs.(pm .- m)),
            "); improved mean differs at ", count(.!isequal.(pim, im)), " (max |Δ| ", maximum(abs.(pim .- im)),
            "); VB shift max |improved - mode| R ", maximum(abs.(im .- m)))
end
