# Groups, replicates and n.iid.group for SPDE terms (test/reference/R/spde_group.R).
# Uses summary_agrees from test_inla.jl.

using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: nbasis

function group_fit(name; numerics = INLACompat())
    g = load_golden(name)
    d = g.inputs
    mesh = TriangleMesh(gmatrix(d.loc), Int.(gmatrix(d.tv)))
    points, time = hcat(gvec(d.sx), gvec(d.sy)), Int.(gvec(d.time))
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5),
                          n_iid_group = name == "spde_iid_group" ? 3 : 1)
    n = nbasis(mesh)
    A, idx = if name == "spde_group_ar1"
        basis(mesh, points; group = time, ngroup = 3), basis(mesh, :field; ngroup = 3)
    elseif name == "spde_replicate"
        basis(mesh, points; replicate = time, nrep = 3), basis(mesh, :field; nrep = 3)
    else
        # n_iid_group = 3 copies of the field's n nodes: R-INLA's index of 3n nodes.
        basis(mesh, points; group = time, ngroup = 3), IntegratedNestedLaplaceApproximation.spde_index(:field, 3n)
    end
    stack = INLAStack(; data = (y = gvec(d.y),), A = [A], effects = [(; idx..., Intercept = 1)], tag = "est")
    r = if name == "spde_group_ar1"
        inla(@inlaformula(y ~ 0 + Intercept + f(field, spde; group = field_group, control_group = GroupAR1())), stack; numerics = numerics, cmin = 0)
    elseif name == "spde_replicate"
        inla(@inlaformula(y ~ 0 + Intercept + f(field, spde; replicate = field_repl)), stack; numerics = numerics, cmin = 0)
    else                                         # R's constr = TRUE: the copies' average integrates to zero
        inla(@inlaformula(y ~ 0 + Intercept + f(field, spde; extraconstr = integrate_to_zero(spde))), stack; numerics = numerics, cmin = 0)
    end
    return g, mesh, spde, A, stack, r
end

@testset "SPDE terms with groups and replicates, INLACompat ($name)" for name in
        ("spde_group_ar1", "spde_replicate", "spde_iid_group")
    g, mesh, spde, A, stack, r = group_fit(name)
    o = g.output
    @test A == gsparse(g.inputs.A; symmetric = false)                # inla.spde.make.A, bit for bit
    @test stack.A == gsparse(g.inputs.stack_A; symmetric = false)
    if name == "spde_iid_group"
        c = integrate_to_zero(spde)
        @test Matrix(c.C) == gmatrix(o.spde.constr_A) && c.e == gvec(o.spde.constr_e)
    end
    # The AR(1) groups, the replicates and the iid groups are R-INLA's bit for
    # bit (deterministic goldens).
    field = r.summary_random["field"]
    @test field.ID == gvec(o.summary_random[:field].data[:ID])        # 0, …, 3n - 1
    st = STANDALONE_STAGE
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = parity(0.0, st.summary))
    @test summary_agrees(field, o.summary_random[:field]; tol = parity(0.0, st.summary))
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = parity(0.0, st.hyper))
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = parity(0.0, st.summary))
    @test parity_close(collect(values(r.mlik)), gvec(o.mlik); tol = st.mlik, what = "mlik")
end

# The same grouped field indexed by coordinates: the projector's rows move to
# their groups' blocks, as inla.spde.make.A arranges them.
@testset "grouped SPDE terms indexed by coordinates" begin
    g, mesh, spde, A, stack, r = group_fit("spde_group_ar1")
    d = g.inputs
    df = DataFrame(y = gvec(d.y), sx = gvec(d.sx), sy = gvec(d.sy), time = Int.(gvec(d.time)), Intercept = 1.0)
    rc = inla(@inlaformula(y ~ 0 + Intercept + f((sx, sy), spde; name = "field", group = time, control_group = GroupAR1())), df; numerics = INLACompat(), cmin = 0)
    @test rc.compiled.model.A[:, 1:size(A, 2)] == A
    # The stack's intercept column holds the rows' sums of barycentric weights
    # (1 to rounding), this one exact ones; otherwise the models are the same.
    o = g.output
    st = STANDALONE_STAGE
    @test summary_agrees(rc.summary_fixed, o.summary_fixed; tol = parity(5e-4, st.summary))
    @test summary_agrees(rc.summary_random["field"], o.summary_random[:field]; tol = parity(5e-4, st.summary))
    @test summary_agrees(rc.summary_hyperpar, o.summary_hyperpar; tol = parity(5e-4, st.hyper))
    @test close_within(rc.mlik.integration, gvec(o.mlik)[1]; atol = parity(1e-3, st.mlik), what = "mlik")
    iid3 = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5), n_iid_group = 3)
    @test_throws ArgumentError inla(@inlaformula(y ~ 0 + Intercept + f((sx, sy), iid3)), df)
end

@testset "basis of a mesh without points (R's loc = NULL)" begin
    d = load_golden("spde_group_ar1").inputs
    mesh = TriangleMesh(gmatrix(d.loc), Int.(gmatrix(d.tv)))
    n = nbasis(mesh)
    A = basis(mesh; group = 2, ngroup = 3)
    @test size(A) == (n, 3n) && nnz(A) == n
    @test A[:, (n + 1):(2n)] == sparse(1.0I, n, n)
end
