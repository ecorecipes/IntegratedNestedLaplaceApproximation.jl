using SparseArrays
using IntegratedNestedLaplaceApproximation: BarrierFEM, barrier_fem, barrier_q, barrier_pcmatern, barrier_polygon, libm_exp

# R-INLA's barrier model (test/reference/R/barrier.R): its FEM matrices,
# precision and fits bit for bit under INLACompat (R-INLA's rgeneric model
# and FEM loops, without INLAspacetime).

function barrier_golden()
    g = load_golden("barrier")
    loc, tv = gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv))
    return g, TriangleMesh(loc[:, 1:2], tv), Int.(gvec(g.inputs.barrier))
end

golden_csc(m) = SparseMatrixCSC(Int(only(m.nrow)), Int(only(m.ncol)), Int.(gvec(m.p)) .+ 1, Int.(gvec(m.i)), gvec(m.x))

barrier_fit(mesh, barrier, data, fraction, numerics) =
    inla(@inlaformula(y ~ 1 + f(s, barrier_pcmatern(mesh, barrier; prior_range = (0.5, 0.5), prior_sigma = (1, 0.5),
                                                    range_fraction = fraction))),
         data; family = Normal(), numerics = numerics, cmin = 0)

@testset "barrier FEM and precision: R-INLA's bit for bit" begin
    g, mesh, barrier = barrier_golden()
    @test mesh.triangles == Int.(gmatrix(g.inputs.tv))       # the triangles' vertex order is R's
    F = g.output.fem
    fem = barrier_fem(mesh, barrier; numerics = INLACompat())
    @test platform_equal(fem.I, golden_csc(F.I)) && platform_equal(fem.D[1], golden_csc(F.D1)) &&
          platform_equal(fem.D[2], golden_csc(F.D2))
    @test platform_equal(fem.C, [gvec(F.C1), gvec(F.C2)])
    θ = gvec(g.output.Q.theta)
    Q = barrier_q(fem, libm_exp(θ[2]) .* [1.0, 0.2]; sigma = libm_exp(θ[1]), numerics = INLACompat())
    @test platform_equal(Q, golden_csc(g.output.Q.Q))
    # exactly computed, to rounding; the masses add up to the mesh's area and
    # the stiffness matrices' rows to zero
    exact = barrier_fem(mesh, barrier)
    @test exact.I ≈ fem.I rtol = 1e-14
    @test all(exact.D .≈ fem.D) && all(exact.C .≈ fem.C)
    area = sum(exact.C[1]) + sum(exact.C[2])
    @test sum(exact.I) ≈ area rtol = 1e-14
    @test maximum(abs, sum(exact.D[1] + exact.D[2]; dims = 2)) < 1e-12
    @test barrier_q(exact, exp(θ[2]) .* [1.0, 0.2]; sigma = exp(θ[1])) ≈ Q rtol = 1e-13
    @test_throws ArgumentError barrier_fem(mesh, [0])
    @test_throws DimensionMismatch barrier_q(fem, [1.0])
end

@testset "barrier model: R-INLA's fits bit for bit" begin
    g, mesh, barrier = barrier_golden()
    d = g.inputs.data
    data = (s = Int.(gvec(d.s)), y = gvec(d.y))
    for (name, fraction) in ((:fit, 0.2), (Symbol("fit_fraction_0.1"), 0.1))
        r = barrier_fit(mesh, barrier, data, fraction, INLACompat())
        test_bit_for_bit(r, g.output[name]; name = "barrier_$name")
        @test r.summary_hyperpar.name == ["Precision for the Gaussian observations", "Theta1 for s", "Theta2 for s"]
        # computed exactly, the mode is a little better (a higher log π̃): within
        # 0.15 posterior sd of R-INLA's, and the field's means within 0.1 sd
        x = barrier_fit(mesh, barrier, data, fraction, ExactNumerics())
        @test all(abs.(x.theta.best_θ .- r.theta.best_θ) .< 0.15 .* r.internal_summary_hyperpar.sd)
        @test all(abs.(x.summary_random["s"].mean .- r.summary_random["s"].mean) .< 0.1 .* r.summary_random["s"].sd)
    end
    # with σ fixed, one hyperparameter, the range's
    m = barrier_pcmatern(mesh, barrier; prior_range = (0.5, 0.5), prior_sigma = (1, missing))
    @test length(hyperparameters(m)) == 1
    @test_throws ArgumentError barrier_pcmatern(mesh, barrier; prior_range = (0.5, 0.5), range_fraction = 0)
end

@testset "barrier_polygon: R-INLA's outline" begin
    g, mesh, barrier = barrier_golden()
    P = gmatrix(g.output.polygon)
    rings = barrier_polygon(mesh, barrier)
    # R's rings (sf's union, as sp keeps it), up to their start and direction
    cyclic(R) = (R = R[1:(end - 1), :]; k = argmin([(R[i, 1], R[i, 2]) for i in axes(R, 1)]); circshift(R, 1 - k))
    same_ring(A, B) = cyclic(A) == cyclic(B) || cyclic(A) == cyclic(B[end:-1:1, :])
    column(name) = findfirst(==(name), String.(g.output.polygon.colnames))
    ring_ids = P[:, column("L1")] .+ 1000 .* P[:, column("L2")]
    R_rings = [P[ring_ids .== id, 1:2] for id in unique(ring_ids)]
    @test length(rings) == length(R_rings)
    @test all(any(same_ring(r, R) for R in R_rings) for r in rings)
    # outer rings counter-clockwise: positive area, the barrier's
    shoelace(R) = sum(R[i, 1] * R[i + 1, 2] - R[i + 1, 1] * R[i, 2] for i in 1:(size(R, 1) - 1)) / 2
    @test sum(shoelace, rings) ≈ sum(barrier_fem(mesh, barrier).C[2]) rtol = 1e-12
end
