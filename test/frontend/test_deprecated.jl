# The deprecated macro front ends still work, warn, and give the
# same fits as the functions that replace them. Uses golden_column (test_inla.jl).
using DataFrames: DataFrame

@testset "Deprecated macros" begin
    g = load_golden("frontend")
    d = g.inputs.data
    df = DataFrame(y = golden_column(d.y), x = gvec(d.x), grp = String.(d.grp), id = Int.(gvec(d.id)),
                   E = fill(1.0, length(d.x)))
    new = inla(@inlaformula(y ~ 1 + x + grp + f(id, IID())), df; numerics = INLACompat(), cmin = 0)
    old = @test_deprecated @inla y ~ 1 + x + grp + f(id, IID()) data = df numerics = INLACompat() cmin = 0
    @test old.summary_fixed == new.summary_fixed && old.mlik == new.mlik

    cmp = @test_deprecated @bru_components y ~ b(x, 2.0) + field(id; model = IID())
    @test [c.label for c in cmp] == ["Intercept", "b", "field"] && cmp[2].weights == 2.0 && cmp[3].model isa IID
    obs = @test_deprecated @bru_obs y ~ Intercept + b + field data = df E = E
    @test obs isa BruObservation && obs.additive && obs.E(df) == df.E

    effects = @inlaformula(~ b(x) + field(id, IID()))
    fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    one = @test_deprecated @bru y ~ b(x) + field(id; model = IID()) data = df numerics = INLACompat() cmin = 0
    @test one.summary_fixed == fit.summary_fixed
    block = @test_deprecated @bru begin
        Intercept(1) + b(x) + field(id; model = IID())
        y ~ Intercept + b + field
    end data = df numerics = INLACompat() cmin = 0
    @test block.summary_fixed == inla(@inlaformula(~ Intercept(1) + b(x) + field(id, IID())),
                                      observation(@inlaformula(y ~ Intercept + b + field), df);
                                      numerics = INLACompat(), cmin = 0).summary_fixed
    @test_throws ArgumentError @macroexpand @bru begin
        Intercept(1)
    end

    p = @test_deprecated @bru_predict fit df Intercept + field 10 rng = Random.Xoshiro(1)
    @test isequal(p, predict(fit, df, @inlaformula(~ Intercept + field); n = 10, rng = Random.Xoshiro(1)))
    s = @test_deprecated @bru_generate fit df Intercept 5 rng = Random.Xoshiro(2)
    @test s == generate(fit, df, @inlaformula(~ Intercept); n = 5, rng = Random.Xoshiro(2))
end
