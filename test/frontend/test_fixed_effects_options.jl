using CategoricalArrays: categorical
using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: StatsModels, rinla_model, r_contr_poly

# control.fixed's correlation.matrix and inla()'s contrasts
# (test/reference/R/fixed_effects_options.R): R-INLA's fits bit for bit.

function fixed_effects_options_data()
    d = load_golden("fixed_effects_options").inputs.data
    return DataFrame(x = gvec(d.x), g = String.(d.g), o = String.(d.o), t = Int.(gvec(d.t)), E = gvec(d.E),
                     y = gvec(d.y))
end

fixed_effects_options_fit(formula, df; kwargs...) =
    inla(formula, df; family = Poisson(), E = :E, numerics = INLACompat(), cmin = 0, kwargs...)

@testset "control_fixed's correlation_matrix: R-INLA's bit for bit" begin
    g = load_golden("fixed_effects_options")
    df = fixed_effects_options_data()
    formula = @inlaformula(y ~ 1 + x + g + f(t, RW1()))
    t = [1.0; fill(NaN, 11)]
    user = LinearCombinations("(Intercept)" => [1.0], "x" => [2.0], "t" => reshape(t, 1, :))
    for (name, lincombs) in ((:alone, nothing), (:with_lincomb, user))
        o = g.output.correlation[name]
        r = fixed_effects_options_fit(formula, df; control_fixed = (correlation_matrix = true,), lincombs = lincombs)
        test_bit_for_bit(r, o)
        names = String.(o.lincomb_names)
        k = lincombs === nothing ? 0 : 1
        @test r.summary_lincomb_derived.name[(k + 1):end] == names[(k + 1):end] == r.summary_fixed.name
        st = STANDALONE_STAGE
        @test same_lincomb_table(r.summary_lincomb_derived, o.summary_lincomb_derived; standalone = st.summary)
        Σr = gmatrix(o.lincomb_covariance)
        @test parity_close(r.lincomb_derived_covariance_matrix, Σr; tol = st.covariance, scale = maximum(abs, Σr),
                           what = "lincomb covariance")
        @test parity_close(r.lincomb_derived_correlation_matrix, gmatrix(o.lincomb_correlation); tol = st.covariance,
                           what = "lincomb correlation")
    end
    # the correlations of the fixed effects are those of their joint posterior
    r = inla(formula, df; family = Poisson(), E = :E, control_fixed = (correlation_matrix = true,))
    Σ = r.lincomb_derived_covariance_matrix
    # (the configurations' covariances averaged, without the spread of their means)
    @test size(Σ) == (5, 5) && Σ ≈ Σ'
    @test all(diag(Σ) .<= r.summary_fixed.sd .^ 2)
    @test sqrt.(diag(Σ)) ≈ r.summary_fixed.sd rtol = 1e-2
    @test diag(r.lincomb_derived_correlation_matrix) == ones(5)
    @test :lincomb_derived_correlation_matrix in propertynames(r)
end

@testset "contrasts: R-INLA's bit for bit" begin
    g = load_golden("fixed_effects_options")
    df = fixed_effects_options_data()
    formula = @inlaformula(y ~ 1 + x + g + f(t, RW1()))
    levels = ["low", "mid", "high"]
    cases = ((:treatment, formula, (g = "contr.treatment",)), (:SAS, formula, (g = "contr.SAS",)),
             (:sum, formula, (g = "contr.sum",)), (:helmert, formula, (g = :helmert,)),
             (:matrix, formula, Dict(:g => RContrasts(gmatrix(g.inputs.base3), ["1", "2", "4"]))),
             (:ordered_treatment, @inlaformula(y ~ 1 + x + o + f(t, RW1())), (o = RContrasts("contr.treatment"; levels),)),
             (:sum_interaction_model_matrix, @inlaformula(y ~ 1 + x * g + f(t, RW1())), (g = "contr.sum",)))
    for (name, f, contrasts) in cases
        o = g.output.contrasts[name]
        r = fixed_effects_options_fit(f, df; contrasts = contrasts)
        @test r.summary_fixed.name == String.(o.names_fixed)
        test_bit_for_bit(r, o)
    end
    # With MatrixModels installed, inla() takes the design from Matrix's
    # sparse.model.matrix, whose x:g columns are wrong under contr.sum; the
    # package's design is R's model.matrix (whose fit is the one above)
    parts = rinla_model(@inlaformula(y ~ 1 + x * g + f(t, RW1())), df)
    c = compile(parts.formula, parts.data; random = parts.random, family = Poisson(), contrasts = (g = "contr.sum",))
    X = Matrix(c.model.A[:, c.model.ranges[end]])
    @test X == gmatrix(g.output.designs.model_matrix)
    @test X[:, 1:5] == gmatrix(g.output.designs.sparse_model_matrix)[:, 1:5]
    @test X[:, 6:8] != gmatrix(g.output.designs.sparse_model_matrix)[:, 6:8]
    # (R-INLA with the fixes takes model.matrix's design in all cases, fix/093-fixed-design-depends-on-matrixmodels)
    @test g.output.contrasts.sum_interaction.mode.theta == g.output.contrasts.sum_interaction_model_matrix.mode.theta
    # StatsModels' codings: contr.sum is EffectsCoding with the last level as base
    r = fixed_effects_options_fit(formula, df; contrasts = (g = StatsModels.EffectsCoding(base = "d"),))
    o = g.output.contrasts.sum
    @test r.summary_fixed.name == ["(Intercept)", "x", "ga", "gb", "gc"]
    @test same_table(r.summary_fixed, o.summary_fixed; standalone = STANDALONE_STAGE.summary, what = "summary")
    # contr.poly: with INLACompatGPL, R's matrix (LINPACK's QR), and the fits
    # R-INLA's bit for bit; without it LAPACK's QR, whose last bits move the
    # optimiser's path: within 5e-4 posterior sds (5e-5 measured). An ordered
    # CategoricalArray takes R's default for ordered factors, contr.poly.
    @test r_contr_poly(4, INLACompat()) ≈ gmatrix(g.output.contr_poly.g) rtol = 1e-14
    @test r_contr_poly(3, INLACompat()) ≈ gmatrix(g.output.contr_poly.o) rtol = 1e-14
    ordered = copy(df)
    ordered.o = categorical(df.o; levels, ordered = true)
    for (name, f, data, contrasts) in ((:poly, formula, df, (g = "contr.poly",)),
                                       (:ordered, @inlaformula(y ~ 1 + x + o + f(t, RW1())), ordered, nothing))
        o = g.output.contrasts[name]
        r = fixed_effects_options_fit(f, data; contrasts = contrasts)
        @test r.summary_fixed.name == String.(o.names_fixed)
        if TEST_GPL
            test_bit_for_bit(r, o)
        else
            sd = gvec(o.summary_fixed.data.sd)
            for c in ("mean", "sd", "0.025quant", "0.5quant", "0.975quant")
                @test within("summary", maximum(abs.(r.summary_fixed[!, c] .- gvec(o.summary_fixed.data[Symbol(c)])) ./ sd),
                             5e-4)
            end
        end
    end
    # an ordered CategoricalArray named in `contrasts` takes those
    r = fixed_effects_options_fit(@inlaformula(y ~ 1 + x + o + f(t, RW1())), ordered; contrasts = (o = "contr.treatment",))
    @test r.summary_fixed.name == String.(g.output.contrasts.ordered_treatment.names_fixed)
    test_bit_for_bit(r, g.output.contrasts.ordered_treatment)
    # an unordered one has R's treatment contrasts, by its levels
    unordered = copy(df)
    unordered.o = categorical(df.o; levels)
    r = fixed_effects_options_fit(@inlaformula(y ~ 1 + x + o + f(t, RW1())), unordered)
    @test r.summary_fixed.name == String.(g.output.contrasts.ordered_treatment.names_fixed)
    test_bit_for_bit(r, g.output.contrasts.ordered_treatment)
    @test_throws ArgumentError RContrasts("contr.foo")
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + x + g), df; contrasts = (g = 1.5,))
end

@testset "R's contr.poly" begin
    # the orthonormal polynomials: Gram–Schmidt on the monomials in 2000-bit arithmetic
    exact(n) = setprecision(BigFloat, 2000) do
        y = BigFloat.(1:n) .- BigFloat(n + 1) / 2
        Q = [yi^(j - 1) for yi in y, j in 1:n]
        for j in 1:n, _ in 1:2
            for k in 1:(j - 1)
                Q[:, j] -= (Q[:, k]' * Q[:, j]) * Q[:, k]
            end
            Q[:, j] /= sqrt(sum(abs2, Q[:, j]))
        end
        return Float64.(Q[:, 2:n])
    end
    @test all(maximum(abs.(r_contr_poly(n) .- exact(n))) < 1e-14 for n in (10, 24, 50, 95))
    g = load_golden("contr_poly")
    for (n, c) in zip(Int.(gvec(g.inputs.n)), g.output.contr)
        P, R = r_contr_poly(n), gmatrix(c)
        @test r_contr_poly(n, ExactNumerics()) == P
        # R's (its QR of the monomials loses accuracy as n grows), until R's
        # columns of the highest degrees are wrong (R bug)
        n < 23 && @test maximum(abs.(P .- R)) < 1e-9
        n >= 23 && @test maximum(abs.(P .- R)) > 0.5
    end
end

TEST_GPL && @testset "R's contr.poly: LINPACK's QR (INLACompatGPL)" begin
    g = load_golden("contr_poly")
    for (n, c) in zip(Int.(gvec(g.inputs.n)), g.output.contr)
        @test rinla_contr_poly(n) == gmatrix(c)
        @test r_contr_poly(n, INLACompat()) == (n < 23 ? gmatrix(c) : r_contr_poly(n))
    end
end
