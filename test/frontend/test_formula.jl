# Formulas of @inlaformula: how terms are read, the two kinds of model of
# inla(formula, data), observation models, predictions, and their errors.
# Uses golden_column (test_inla.jl).
using IntegratedNestedLaplaceApproximation: effect_components, NameSpec, FixedSpec, EffectSpec, rinla_model
using DataFrames: DataFrame

@testset "Reading formulas" begin
    # `~ a + b` parses as `(~a) + b`; every term of a one-sided formula is an effect.
    effects = @inlaformula(~ beta(x) + field(t, RW1(); group = g) + f(s, IID(); name = "u") + w + log(z) - 1)
    components = effect_components(effects)
    @test [c.label for c in components] == ["beta", "field", "u", "w", "log"]
    @test components[2].model isa IntegratedNestedLaplaceApproximation.RandomWalk && components[2].group((g = [2, 1],)) == [2, 1]
    @test components[3].main((s = [4],)) == [4] && components[3].model isa IID
    @test [c.label for c in effect_components(@inlaformula(~ Intercept(1) + x + offset(log(E))))] ==
          ["Intercept", "x", "offset"]
    # In a two-sided formula a call of a function of the calling scope (also a
    # local one) is a fixed effect, any other call an effect.
    function local_formula()
        square(x) = x^2
        return @inlaformula(y ~ square(x) + log(z) + a & b + field(t, RW1()) + f(g, IID()) + x)
    end
    @test typeof.(local_formula().terms) == [FixedSpec, FixedSpec, FixedSpec, EffectSpec, EffectSpec, NameSpec]
    @test_throws ArgumentError @macroexpand @inlaformula(y ~ _ + x)
    @test_throws ArgumentError @macroexpand @inlaformula(y + x)
end

@testset "R's intercept rules and factor coding in formulas" begin
    df = DataFrame(y = collect(1.0:12), x = collect(0.5:0.5:6), grp = repeat(["a", "b", "c"], 4))
    function names(formula)
        model = rinla_model(formula, df)
        return compile(model.formula, model.data; random = model.random).fixed_names
    end
    @test names(@inlaformula(y ~ -1 + x)) == names(@inlaformula(y ~ x - 1)) == names(@inlaformula(y ~ 0 + x)) == ["x"]
    @test names(@inlaformula(y ~ 0 + grp)) == names(@inlaformula(y ~ grp - 1)) == ["grpa", "grpb", "grpc"]
    @test names(@inlaformula(y ~ grp)) == names(@inlaformula(y ~ 1 + grp)) == ["(Intercept)", "grpb", "grpc"]
    @test_throws ArgumentError names(@inlaformula(y ~ x - grp))
end

@testset "inla(formula, data): R-INLA's and inlabru's models" begin
    g = load_golden("frontend")
    d = g.inputs.data
    df = DataFrame(y = golden_column(d.y), x = gvec(d.x), grp = String.(d.grp), id = Int.(gvec(d.id)))
    fit(formula; kwargs...) = inla(formula, df; numerics = INLACompat(), cmin = 0, kwargs...)
    # R-INLA's: -1 removes the intercept; functions and offsets of the data.
    square(x) = x^2
    r = fit(@inlaformula(y ~ -1 + x + square(x) + offset(0.5 * x) + f(id, IID())))
    @test r.summary_fixed.name == ["x", "square(x)"] && r.iterations === nothing
    df.x2 = df.x .^ 2
    @test r.summary_fixed.mean == fit(@inlaformula(y ~ 0 + x + x2 + f(id, IID())); offset = 0.5 .* df.x).summary_fixed.mean
    # An expression as the response.
    df.y2 = 2 .* df.y
    @test fit(@inlaformula(2 * y ~ x + f(id, IID()))).summary_fixed == fit(@inlaformula(y2 ~ x + f(id, IID()))).summary_fixed
    # inlabru's: f() terms are effects named after their input, bare names
    # linear effects, and inlabru's Intercept(1) comes first.
    b = fit(@inlaformula(y ~ x + f(id, IID()) + slope(x2)))
    components = [Component("Intercept", 1), Component("x", :x), Component("id", :id; model = IID()),
                  Component("slope", :x2)]
    low = bru(components, observation(:y; data = df); numerics = INLACompat(), cmin = 0)
    @test b.summary_fixed == low.summary_fixed && b.summary_fixed.name == ["Intercept", "x", "slope"]
    @test b.summary_random["id"] == low.summary_random["id"] && length(b.iterations.states) == 1
    # Ambiguities and misplaced options are errors.
    @test_throws ArgumentError fit(@inlaformula(y ~ log(x + 3) + slope(x)))
    @test_throws ArgumentError fit(@inlaformula(y ~ time(id; model = IID())))        # `time` is a function
    @test_throws ArgumentError fit(@inlaformula(y ~ slope(x)); control_fixed = (prec = 1.0,))
    @test_throws ArgumentError fit(@inlaformula(y ~ x); max_iter = 3)
    @test_throws ArgumentError fit(@inlaformula(~ slope(x)))
    @test_throws ArgumentError fit(@inlaformula(y ~ x + f(id)))
    @test_throws ArgumentError observation(@inlaformula(y ~ field(id, IID())), df)
    @test_throws ArgumentError inla(@inlaformula(y ~ slope(x)), observation(@inlaformula(y ~ slope), df))
end

# A random walk bound to its own positions takes them as its locations, as
# `values` gives them, and the data's values index them (the unobserved 7.0
# too); before, the term rebound it to the data's distinct values.
@testset "A random walk at its own positions" begin
    c = [0.0, 1.0, 2.5, 4.0, 7.0]
    df = DataFrame(y = [1.2, 3.1, 2.4, 5.0, 4.2, 2.2, 0.9], x = [0.0, 1.0, 1.0, 2.5, 4.0, 2.5, 0.0])
    own = inla(@inlaformula(y ~ 1 + f(x, RW1(c))), df).summary_random["x"]
    @test own == inla(@inlaformula(y ~ 1 + f(x, RW1(); values = c)), df).summary_random["x"]
    @test size(own, 1) == 5
    trend(model; kwargs...) = bru([Component("Intercept", 1), Component("trend", :x; model, kwargs...)],
                                  observation(:y; data = df)).summary_random["trend"]
    @test trend(RW1(c)) == trend(RW1(); values = c)
end

@testset "Predictions of R-INLA's models" begin
    g = load_golden("frontend")
    d = g.inputs.data
    df = DataFrame(y = golden_column(d.y), x = gvec(d.x), grp = String.(d.grp), id = Int.(gvec(d.id)))
    r = inla(@inlaformula(y ~ 1 + x + grp + f(id, IID())), df; numerics = INLACompat(), cmin = 0)
    # The effects of the terms add up to the linear predictor, sample by sample.
    samples = posterior_sample(Random.Xoshiro(1), r, 3)
    η = generate(r, df, @inlaformula(~ Intercept + x + grp + id); n = 3, rng = Random.Xoshiro(1))
    @test η ≈ samples.predictor rtol = 1e-12
    @test vec(generate(r, nothing, @inlaformula(~ Intercept); n = 3, rng = Random.Xoshiro(1))) == vec(samples["(Intercept)"])
    τ = generate(r, nothing, @inlaformula(~ Precision_for_id); n = 3, rng = Random.Xoshiro(1))
    @test vec(τ) ≈ exp.(samples.theta[2, :])
    p = predict(r, df[1:2, :], @inlaformula(~ exp(Intercept + id)); n = 20, rng = Random.Xoshiro(2))
    @test size(p, 1) == 2 && all(p.mean .> 0)
    @test_throws ArgumentError generate(r, DataFrame(id = [99]), @inlaformula(~ id); n = 2)
    @test_throws ArgumentError predict(r, df, @inlaformula(y ~ id))
end
