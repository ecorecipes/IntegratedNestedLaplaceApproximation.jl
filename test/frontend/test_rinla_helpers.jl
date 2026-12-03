# R-INLA's small helpers of the coverage sweep (test/reference/R/rinla_sweep.R):
# inla.stack.LHS and inla.stack.RHS of a joined stack, and
# inla.link.invqpoisson, R's numbers bit for bit under INLACompat.

# A golden column with R's NA as missing.
sweep_entries(v) = [x isa AbstractString ? missing : Float64(x) for x in v]

@testset "stack_lhs and stack_rhs: inla.stack.LHS and inla.stack.RHS" begin
    g = load_golden("rinla_sweep")
    A1, A2 = sparse(gmatrix(g.inputs.A1)), sparse(gmatrix(g.inputs.A2))
    est = INLAStack(; data = (y = [1.0, 2.0, missing], w = [1.0, 1.0, 2.0]), A = [A1, 1],
                    effects = [(field = 1:4,), (x = [0.5, 1.0, 1.5],)], tag = "est")
    pred = INLAStack(; data = (y = missing, w = 1.0), A = [A2, 1], effects = [(field = 1:4,), (x = 2.0,)],
                     tag = "pred")
    s = vcat(est, pred)
    for (side, golden) in ((stack_lhs(s), g.output.lhs), (stack_rhs(s), g.output.rhs))
        @test keys(side) == Tuple(keys(golden))
        @test all(isequal(collect(side[k]), sweep_entries(v)) for (k, v) in pairs(golden))
    end
    @test isequal(merge(stack_lhs(s), stack_rhs(s)), stack_data(s))
end

@testset "link_invqpoisson: inla.link.invqpoisson (quantile $(gscalar(case.quantile)))" for case in
        load_golden("rinla_sweep").output.invqpoisson
    x = gvec(load_golden("rinla_sweep").inputs.x)
    q, golden = gscalar(case.quantile), gvec(case.value)
    compat = link_invqpoisson.(x; quantile = q, numerics = INLACompat())
    @test compat ≈ golden rtol = parity(0.0, 3e-14)                   # R's qgamma
    @test link_invqpoisson.(x; quantile = q) ≈ golden rtol = 1e-13
end

@testset "link_invqpoisson: arguments" begin
    @test_throws ArgumentError link_invqpoisson(0.0; quantile = 1)
    @test_throws ArgumentError link_invqpoisson(0.0; quantile = 0.0)
end
