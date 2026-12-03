using IntegratedNestedLaplaceApproximation: TaucsSymbolic, taucs_factor, taucs_solve_l, taucs_solve_lt, taucs_solve_llt,
    taucs_logdet, taucs_qinv, GMRFLibConstraint, gmrflib_problem, gmrflib_qinv, gmrflib_logdet, inla_reordering

# R-INLA's sparse Cholesky stages (smtp = "taucs", deterministic runs) for the
# poisson_iid_rw1 model, in R-INLA's ordering of its latent graph: the port
# must agree bit for bit.
@testset "TAUCS factorisation, solves and Q⁻¹ agree with R-INLA bit for bit" begin
    g = load_golden("taucs_poisson_iid_rw1")
    remap = Int.(g.output.remap)
    cf = g.output.fit.configs
    A, e = gmatrix(cf.constr.A), gvec(cf.constr.e)
    unit(n, k) = Float64.(1:n .== k)
    for s in g.output.stages
        Q = gsparse(s.Q; symmetric = false)
        S = TaucsSymbolic(Q, remap)
        F = taucs_factor(S, Q)
        n = S.n
        @test reduce(hcat, [taucs_solve_l(F, unit(n, k)) for k in 1:n]) == gmatrix(s.forward)
        @test reduce(hcat, [taucs_solve_lt(F, unit(n, k)) for k in 1:n]) == gmatrix(s.backward)
        @test reduce(hcat, [taucs_solve_llt(F, unit(n, k)) for k in 1:n]) == gmatrix(s.solve1)
        @test taucs_solve_llt(F, Matrix(1.0I, n, n)) == gmatrix(s.solve)
        @test taucs_logdet(F) == gscalar(s.logdet)
        Σ = taucs_qinv(F)
        @test [Σ[remap[i], remap[j]] for (i, j) in zip(Int.(s.qinv.i), Int.(s.qinv.j))] == gvec(s.qinv.x)
        # inla -m qinv: GMRFLib's timed choices (internal.opt) and its default
        # diagonal √ε on A Q⁻¹ Aᵀ
        p = gmrflib_problem(S, Q, zeros(n), GMRFLibConstraint(A, e; internal_opt = true); diagonal = sqrt(eps()))
        Σc = gmrflib_qinv(p)
        @test [Σc[i, j] for (i, j) in zip(Int.(s.qinv_constr.i), Int.(s.qinv_constr.j))] == gvec(s.qinv_constr.x)
        @test gmrflib_logdet(p) == gscalar(s.logdet_constr)
    end
    # The fit's Q⁻¹ at every configuration, from its Q (internal.opt = FALSE).
    constraint = GMRFLibConstraint(A, e)
    @test all(cf.config) do k
        Q = gsparse(k.Q; symmetric = false)
        Σ = gmrflib_qinv(gmrflib_problem(TaucsSymbolic(Q, remap), Q, zeros(size(Q, 1)), constraint; diagonal = 1.490116e-8))
        [Σ[i, j] for (i, j) in zip(Int.(k.Qinv.i), Int.(k.Qinv.j))] == gvec(k.Qinv.x)
    end
end

# Q of test/reference/R/taucs_kernels.R: dense blocks joined through a dense
# separator, values multiples of 1/16.
function taucs_kernels_matrix(g)
    n = gint(g.inputs.n)
    blocks = [first(b):last(b) for b in (Int.(gvec(r)) for r in g.inputs.blocks)]
    separator = UnitRange(Int.(gvec(g.inputs.separator))...)
    I, J = Int[], Int[]
    for b in blocks, j in [b; separator], i in b
        i < j && (push!(I, i); push!(J, j))
    end
    for j in separator, i in separator
        i < j && (push!(I, i); push!(J, j))
    end
    U = sparse(I, J, [-((i + 3j) % 5 + 1) / 16 for (i, j) in zip(I, J)], n, n)
    off = U + U'
    d = [1 + (i % 3) / 4 + sum(abs, off[:, i]) for i in 1:n]
    return triu(off) + spdiagm(0 => d), blocks
end

# Supernodes of 20, 40, 100 and 30 columns and up to three constraints: ArmPL's
# blocked dpotrf, recursive dtrsm, dsyrk, dpotrs and dgemv at those sizes.
@testset "TAUCS with large supernodes and several constraints agrees with R-INLA bit for bit" begin
    g = load_golden("taucs_kernels")
    o = g.output
    Q, blocks = taucs_kernels_matrix(g)
    n = size(Q, 1)
    remap = Int.(o.remap)
    test_ordering(Q + Q', inla_reordering(Q), remap)
    S = TaucsSymbolic(Q, remap)
    @test maximum(S.sn_size) >= 100
    F = taucs_factor(S, Q)
    B = [((i * k) % 7 - 3) / 4 for i in 1:n, k in 1:3]
    @test reduce(hcat, [taucs_solve_l(F, B[:, k]) for k in 1:3]) == gmatrix(o.forward)
    @test reduce(hcat, [taucs_solve_lt(F, B[:, k]) for k in 1:3]) == gmatrix(o.backward)
    @test taucs_solve_llt(F, B) == gmatrix(o.solve)
    upper(Σ) = [Σ[i, j] for j in 1:n for i in rowvals(Q)[nzrange(Q, j)]]
    Σ = taucs_qinv(F)
    @test [Σ[remap[i], remap[j]] for j in 1:n for i in rowvals(Q)[nzrange(Q, j)]] == gvec(o.qinv)
    A = [ones(n)'; ((1:n) .% 4 .- 1.5)'; Float64.(in.(1:n, Ref(blocks[3])))']
    e = [0.0, 1.0, -0.5]
    for k in 1:3
        constraint = GMRFLibConstraint(A[1:k, :], e[1:k]; scale = true, internal_opt = true)
        p = gmrflib_problem(S, Q, zeros(n), constraint; diagonal = sqrt(eps()))
        @test upper(gmrflib_qinv(p)) == gvec(o.qinv_constr[k])
        @test gmrflib_logdet(p) == gvec(o.logdet_constr)[k]
    end
end
