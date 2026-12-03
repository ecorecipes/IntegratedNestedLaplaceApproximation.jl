using IntegratedNestedLaplaceApproximation: lapack_dgesv

# R-INLA's helpers of the AR(p) and FGN models (test/reference/R/model_helpers.R):
# R's numbers bit for bit under INLACompat (with the companion where R's `^`
# enters, the FGN autocorrelations), and exact ones otherwise.

@testset "AR(p) parameter maps: R-INLA's bit for bit" begin
    g = load_golden("model_helpers")
    for r in g.output.ar
        pac, phi = gvec(r.pac), gvec(r.phi)
        @test ar_pacf2phi(pac) == phi
        @test ar_phi2pacf(phi) == gvec(r.pac_back)
        @test ar_phi2pacf(phi) ≈ pac rtol = 1e-14
        @test ar_phi2acf(phi) == gvec(r.acf)
        @test ar_phi2acf(phi; lag_max = 12) == gvec(r.acf_12)
        @test ar_pacf2acf(pac; lag_max = 3) == gvec(r.pacf2acf_3)
        # the autocorrelations of the AR(p) process: ρₖ = Σⱼ φⱼ ρₖ₋ⱼ
        ρ = ar_phi2acf(phi; lag_max = 12)
        @test all(k -> isapprox(ρ[k + 1], sum(phi[j] * ρ[abs(k - j) + 1] for j in eachindex(phi)); atol = 1e-12),
                  1:12)
    end
    @test_throws ArgumentError ar_pacf2phi(Float64[])
    @test isempty(ar_phi2acf([0.5, 1.0]))                          # a singular Yule–Walker system
    # R's solve: reference LAPACK's dgesv, which ar_phi2acf uses
    A = [2.0 1 0.5 0; 1 3 1 0.2; 0.3 1 4 1; 0 0.4 1 5]
    b = [1.0, -2.0, 0.5, 3.0]
    @test lapack_dgesv(A, b) ≈ A \ b rtol = 1e-14
    @test lapack_dgesv([0.0 1.0; 1.0 0.0], [2.0, 3.0]) == [3.0, 2.0]
    @test lapack_dgesv([1.0 2.0; 2.0 4.0], [1.0, 1.0]) === nothing
end

@testset "fgn: R-INLA's FGN coefficients and autocorrelations" begin
    g = load_golden("model_helpers")
    o = g.output.fgn
    H = gvec(o.H)
    column(m, name) = gmatrix(m)[:, findfirst(==(name), String.(m.colnames))]
    for (K, golden) in ((4, o.K4), (3, o.K3))
        r = fgn(H; K = K, numerics = INLACompat())
        @test names(r) == String.(golden.colnames)
        @test all(Vector(r[!, c]) == column(golden, c) for c in names(r))
        # exactly, to rounding
        x = fgn(H; K = K)
        @test all(isapprox(Vector(x[!, c]), column(golden, c); rtol = 1e-12) for c in names(x))
    end
    for (approx, golden) in ((true, o.acf), (false, o.acf_exact))
        # R's `^` (R_pow) is the companion's
        TEST_GPL && @test all(Vector(r[!, c]) == column(golden, c)
                              for r in (fgn(H; lag_max = 20, approx = approx, numerics = INLACompat()),)
                              for c in names(r))
        @test Matrix(fgn(H; lag_max = 20, approx = approx)) ≈ gmatrix(golden) rtol = 1e-12
    end
    @test_throws ArgumentError fgn(0.7; K = 5)
    @test_throws ArgumentError fgn(1.2)
end
