# Port-side diagnosis of the seven goldens of failures.md.
#
#   julia --project=<test environment> test/reference/build_inla/diagnosis/diagnose.jl <case> [outdir]
#
# Cases: pom, fgn, spde (the R-style fit with control.predictor A and the
# coordinate fit of frontend/test_spde_inla.jl), bru_weights_marginal,
# bru_nonlinear_m3 (each fitted as its test fits it, traced to
# <outdir>/port-<case>.txt for cmptrace.py), and derivatives (bgev and
# zeroinflatedbetabinomial0 at R-INLA's configurations, with R-INLA's
# log-likelihood values from the instrumented build's LL lines in
# <outdir>/ll-bgev.txt and <outdir>/ll-zibb0.txt if present). With FIX=1,
# pom and fgn load rarith/pom.jl or rarith/fgn.jl first, and derivatives
# rarith/zibb0.jl. Compares with the goldens in NEWDIR (prelude.jl) and the
# committed ones.
include(joinpath(@__DIR__, "prelude.jl"))
include(joinpath(@__DIR__, "porttrace.jl"))
case = ARGS[1]
outdir = length(ARGS) > 1 ? ARGS[2] : pwd()
fix = get(ENV, "FIX", "0") == "1"
golden_column(v) = [x isa AbstractString ? missing : Float64(x) for x in v]
function worst(ours::DataFrame, golden; columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode"), n = size(ours, 1))
    sd = gvec(golden.data[:sd])[1:n]
    return maximum(maximum(abs.(Float64.(ours[1:n, c]) .- gvec(golden.data[Symbol(c)])[1:n]) ./
                           (abs.(gvec(golden.data[Symbol(c)])[1:n]) .+ sd)) for c in columns)
end
function traced(f, name)
    PT[] = open(joinpath(outdir, "port-$name.txt"), "w")
    try
        return f()
    finally
        close(PT[]); PT[] = devnull
    end
end
function report(name, r, gname; summaries = ())
    for (tag, dir) in (("new", NEWDIR), ("old", GOLDEN_DIR))
        o = withgolden(() -> load_golden(gname), dir).output
        @printf("%-10s vs %s golden: Δθ* %s  Δmlik %s", name, tag, string(r.theta.mode.θ .- gvec(o.mode.theta)),
                string(collect(values(r.mlik)) .- gvec(o.mlik)))
        for (label, ours, key) in summaries
            @printf("  %s %.3g", label, worst(ours, o[key]))
        end
        println()
    end
end

if case == "pom"
    fix && include(joinpath(@__DIR__, "rarith", "pom.jl"))
    @isdefined(m15_family_spec) || include(joinpath(TESTDIR, "likelihoods", "family_goldens_m15.jl"))
    _, formula, df, kwargs = m15_family_spec("pom")
    r = traced(() -> inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0), "pom")
    report("pom", r, "family_pom"; summaries = (("fixed", r.summary_fixed, :summary_fixed),
                                                ("hyper", r.summary_hyperpar, :summary_hyperpar)))
elseif case == "fgn"
    fix && include(joinpath(@__DIR__, "rarith", "fgn.jl"))
    d = load_golden("latent_fgn").inputs.data
    df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
    family = Likelihood(Normal; precision = (initial = 1.5, fixed = true))
    r = traced(() -> inla(@inlaformula(y ~ 1 + f(idx, FGN())), df; family, numerics = INLACompat(), cmin = 0), "fgn")
    report("fgn", r, "latent_fgn"; summaries = (("fixed", r.summary_fixed, :summary_fixed),
                                                ("hyper", r.summary_hyperpar, :summary_hyperpar)))
elseif case == "spde"
    using IntegratedNestedLaplaceApproximation: nbasis
    g = load_golden("spde_fractional_gaussian")
    i, d = g.inputs, g.inputs.data
    mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5), alpha = 1.5)
    rr = traced(() -> inla(@inlaformula(y ~ 1 + f(field, spde)), (y = golden_column(d.y), field = collect(1:nbasis(mesh)));
                           control_predictor = (A = gsparse(i.A; symmetric = false),), numerics = INLACompat(), cmin = 0),
                "spde-rstyle")
    report("R-style", rr, "spde_fractional_gaussian")
    df = DataFrame(y = golden_column(d.y), sx = gvec(d.sx), sy = gvec(d.sy))
    rc = traced(() -> inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), df; numerics = INLACompat(), cmin = 0),
                "spde-coordinates")
    report("coords", rc, "spde_fractional_gaussian")
elseif case in ("bru_weights_marginal", "bru_nonlinear_m3")
    g = load_golden(case)
    d = g.inputs.data
    fit = traced(case) do
        if case == "bru_weights_marginal"
            df = DataFrame(g = Int.(gvec(d.g)), w = gvec(d.w), y = gvec(d.y))
            effects = @inlaformula(~ Intercept(1) + field(g, IID(; precision = (initial = 0.0, fixed = true)); weights = w,
                                                         marginal = Exponential(1.0)))
            inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
        else
            df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = gvec(d.y))
            effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()) + grp(g, IID()))
            inla(effects, observation(@inlaformula(y ~ Intercept + exp(beta) * x + field + grp), df);
                 numerics = INLACompat(), cmin = 0)
        end
    end
    report(case, fit, case)
    # inlabru's states per iteration: the port against the new golden, and R's old against its new
    gn, go = withgolden(() -> load_golden(case), NEWDIR).output, load_golden(case).output
    for k in eachindex(gn.bru.states)
        dp = maximum(maximum(abs.(fit.iterations.states[k][fit.iterations.model.blocks[c]] .-
                                  gvec(getproperty(gn.bru.states[k], Symbol(comp.label)))))
                     for (c, comp) in enumerate(fit.iterations.model.components))
        dr = maximum(maximum(abs.(gvec(getproperty(go.bru.states[k], Symbol(comp.label))) .-
                                  gvec(getproperty(gn.bru.states[k], Symbol(comp.label)))))
                     for comp in fit.iterations.model.components)
        @printf("  iteration %d state: max |port - new| %.3g, max |R old - R new| %.3g\n", k, dp, dr)
    end
elseif case == "derivatives"
    fix && include(joinpath(@__DIR__, "rarith", "zibb0.jl"))
    @isdefined(m15_family_spec) || include(joinpath(TESTDIR, "likelihoods", "family_goldens_m15.jl"))
    @isdefined(m17_family_spec) || include(joinpath(TESTDIR, "likelihoods", "family_goldens_m17.jl"))
    using IntegratedNestedLaplaceApproximation: component_theta, loglik_derivatives, FiniteDifferenceDerivatives,
        INLA_DEFAULT_STEP, inla_stencil_derivatives, loglik, observation_aux, bind_theta
    config_theta(k) = haskey(k, :theta) ? gvec(k.theta) : Float64[]
    fromhex(s) = s == "-0x0p+0" ? -0.0 : parse(Float64, s)
    for (name, spec, fam) in (("bgev", m15_family_spec, "bgev"), ("zeroinflatedbetabinomial0", m17_family_spec, "zibb0"))
        for (tag, dir) in (("new", NEWDIR), ("old", GOLDEN_DIR))
            withgolden(dir) do
                g, formula, df, kwargs = spec(name)
                model = compile(formula, df; kwargs...).model
                block = only(model.observations)
                stencil = FiniteDifferenceDerivatives(INLA_DEFAULT_STEP, INLACompat())
                w = (err = -1.0,)
                bitwise = total = 0
                for (ki, k) in enumerate(g.output.configs.config)
                    info = gmatrix(k.ll_info)
                    η = model.A * gvec(k.mean) .+ model.offset
                    full = component_theta(model, config_theta(k))
                    _, _, e2 = loglik_derivatives(block.likelihood, block.y, η[block.rows], full[1], block.aux, ExactNumerics())
                    _, _, s2 = loglik_derivatives(block.likelihood, block.y, η[block.rows], full[1], block.aux, stencil)
                    for (j, r) in enumerate(block.rows)
                        H = info[r, 2]
                        err = abs(e2[j] - H) / max(1e-3, abs(H))
                        bitwise += s2[j] == H
                        total += 1
                        err > w.err && (w = (; err, config = ki, obs = r, η = η[r], H, exact = e2[j], stencil = s2[j]))
                    end
                end
                @printf("%s (%s golden): worst exact-vs-ll_info %.3g at configuration %d, observation %d (H %.6g, exact %.6g, INLACompat stencil %.6g); stencil == ll_info for %d of %d\n",
                        name, tag, w.err, w.config, w.obs, w.H, w.exact, w.stencil, bitwise, total)
                # R-INLA's own values at that stencil (instrumented build, INLA_DIAG_LL_IDX = obs - 1)
                llfile = joinpath(outdir, "ll-$fam.txt")
                tag == "new" && isfile(llfile) || return
                lines = [split(l) for l in eachline(llfile) if startswith(l, "LL $fam $(w.obs - 1) 5 ")]
                isempty(lines) && return
                c = lines[argmin([abs(fromhex(p[findfirst(==("x"), p) + 3]) + model.offset[w.obs] - w.η) for p in lines])]
                xi, li = findfirst(==("x"), c), findfirst(==("ll"), c)
                xs, R = fromhex.(c[(xi + 1):(xi + 5)]), fromhex.(c[(li + 1):(li + 5)])
                j = findfirst(==(w.obs), block.rows)
                θb, aux = bind_theta(block.likelihood, component_theta(model, config_theta(g.output.configs.config[w.config]))[1]),
                          observation_aux(block.aux, j)
                exact = [Float64(loglik(block.likelihood, big(block.y[j]), big(model.offset[w.obs]) + big(x), θb, aux, ExactNumerics())) for x in xs]
                _, _, hR = inla_stencil_derivatives(_ -> R, xs[3], INLA_DEFAULT_STEP; batch = true)
                _, _, hE = inla_stencil_derivatives(_ -> exact, xs[3], INLA_DEFAULT_STEP; batch = true)
                println("    R-INLA's values - correctly rounded (ulp): ", round.((R .- exact) ./ eps.(abs.(exact))))
                @printf("    stencil on R-INLA's values %.10g (== ll_info: %s); on correctly rounded values %.10g\n", hR,
                        hR == w.H, hE)
            end
        end
    end
end
