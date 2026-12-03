@testset "golden files round-trip doubles exactly" begin
    g = load_golden("selftest")
    dec = gvec(g.output.decimal)
    hex = [parse(Float64, h) for h in g.output.hex]
    @test length(dec) == length(hex) > 400
    @test all(reinterpret(UInt64, dec) .== reinterpret(UInt64, hex))
    special = gvec(g.output.special)
    @test isnan(special[1]) && isnan(special[2])
    @test special[3] == Inf && special[4] == -Inf && special[5] == 0
end

@testset "golden file structure (gaussian_regression)" begin
    g = load_golden("gaussian_regression")
    out = g.output
    cf = out.configs
    @test gint(cf.nconfig) == length(cf.config)
    k = cf.config[1]
    Q = gsparse(k.Q)
    Qinv = gsparse(k.Qinv)
    @test issymmetric(Q) && size(Q) == (gint(cf.n), gint(cf.n))
    # Without constraints, the stored selected inverse equals inv(Q) on its pattern.
    S = inv(Matrix(Q))
    @test maximum(abs.(Qinv.nzval .- S[findall(!iszero, Qinv)])) < 1e-12 * maximum(abs, S)
    fixed = gdf(out.summary_fixed)
    @test fixed.rownames == ["(Intercept)", "x"]
    @test haskey(fixed.columns, "0.025quant")
end
