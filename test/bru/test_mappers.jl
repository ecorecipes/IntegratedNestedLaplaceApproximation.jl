# inlabru's mapper algebra (test/reference/R/bru_algebra.R): composite mappers
# on their own and in fits, fmesher's collections of spaces as mappers, a
# user-defined non-linear mapper as a marginal stage, and a hidden collection
# for bym2.

using IntegratedNestedLaplaceApproximation: jacobian, latent_size, mapper_values, visible_columns, is_linear_mapper,
    HiddenNodesMapper, libm_exp

# A user-defined non-linear mapper: the exponential of its state (bru_algebra.R's
# bm_exp), in R's arithmetic (Apple's exp) under INLACompat.
struct AlgebraExpStage <: IntegratedNestedLaplaceApproximation.AbstractNonlinearMapper end
IntegratedNestedLaplaceApproximation.mapper_value(::AlgebraExpStage, input, state) = exp.(state)
IntegratedNestedLaplaceApproximation.mapper_value(::AlgebraExpStage, input, state, ::INLACompat) = libm_exp.(state)
IntegratedNestedLaplaceApproximation.mapper_jacobian(::AlgebraExpStage, input, state) = Diagonal(exp.(state))
IntegratedNestedLaplaceApproximation.mapper_jacobian(::AlgebraExpStage, input, state, ::INLACompat) =
    Diagonal(libm_exp.(state))

@testset "inlabru goldens: mapper algebra on its own" begin
    g = load_golden("bru_algebra_eval")
    i, o = g.inputs, g.output
    mesh1, mesh2 = IntervalMesh(gvec(i.mesh1)), IntervalMesh(gvec(i.mesh2))
    xs = gvec(i.xs)
    B, AA = gsparse(i.B; symmetric = false), gsparse(i.AA; symmetric = false)
    m1 = MeshMapper(mesh1)
    collection = SpaceCollection(a = mesh1, b = mesh2)
    hidden = CollectMapper((u = IndexMapper(4), v = IndexMapper(4)); hidden = true)
    cases = (
        sum = (SumMapper((a = m1, b = IndexMapper(3))), (a = xs, b = [2, 1, 3, 3, 1])),
        sum_single = (SumMapper((a = m1, b = m1); single_input = true), xs),
        repeat_contiguous = (RepeatMapper(m1, 3), xs),
        repeat_interleaved = (RepeatMapper(m1, 2; interleaved = true), xs),
        repeat_mixed = (RepeatMapper(IndexMapper(3), [2, 1, 2]; interleaved = [false, true, false]), [1, 3, 2, 2]),
        reparam = (ReparamMapper(m1, B), xs),
        pipe_scale_shift = (PipeMapper((mapper = m1, scale = ScaleMapper(), shift = ShiftMapper())),
                            (mapper = xs, scale = [2, -1, missing, 0.5, 3], shift = [10.0, 20.0, 30.0, 40.0, 50.0])),
        pipe_matrix = (PipeMapper((AA = MatrixMapper(string.(1:4)), BB = m1)), (AA = AA, BB = xs)),
        multi = (MultiMapper((space = m1, time = IndexMapper(3))), (space = xs, time = [1, 2, 3, 1, 2])),
        multi_shift = (MultiMapper((space = ShiftMapper(IndexMapper(4)), time = IndexMapper(3))),
                       (space = (mapper = [2, 3, 4, 1, 1], shift = [3.0, 4.0, 5.0, 6.0, 7.0]), time = [1, 2, 3, 1, 2])),
        collect = (CollectMapper((u = m1, v = IndexMapper(3))), (u = xs, v = [1, 3])),
        collect_hidden = (hidden, [1, 2, 3]),
        fm_collect = (MeshMapper(collection), (loc = gvec(i.coll_loc), index = gvec(i.coll_index))),
        fm_collect_named = (MeshMapper(collection), (loc = gvec(i.coll_named_loc), index = String.(i.coll_named_index))),
        exp_pipe = (PipeMapper((a = m1, b = AlgebraExpStage())), (a = xs,)),
    )
    # inlabru's ibm_jacobian and ibm_eval at a state, bit for bit under
    # INLACompat: R's sparse products, row sums in order, fmesher's bases.
    for (name, (mapper, input)) in pairs(cases)
        c = o[name]
        u = gvec(c.state)
        @test Matrix(mapper_jacobian(mapper, input, u, INLACompat())) == gmatrix(c.jacobian)
        @test mapper_value(mapper, input, u, INLACompat()) == gvec(c.value)
        # (inla_f's size for the hidden collection, its model's)
        @test (name === :collect_hidden ? length(mapper_values(mapper)) : latent_size(mapper)) == gint(c.n)
        @test isapprox(mapper_value(mapper, input, u), gvec(c.value); rtol = 1e-12, atol = 1e-12)
    end
    # A hidden collection's model takes the first mapper's values (inla_f).
    @test latent_size(hidden) == gint(o.collect_hidden.n_all) && mapper_values(hidden) == gvec(o.collect_hidden.values_inla)
    @test visible_columns(hidden) == 1:4
    u = gvec(o.exp_stage.state)
    @test mapper_value(AlgebraExpStage(), nothing, u, INLACompat()) == gvec(o.exp_stage.value)
    @test Matrix(mapper_jacobian(AlgebraExpStage(), nothing, u, INLACompat())) == gmatrix(o.exp_stage.jacobian)
    # Affine composites give a component b + J u; non-linear mappers are stages.
    @test is_linear_mapper(cases.pipe_scale_shift[1]) && !is_linear_mapper(cases.exp_pipe[1])
    @test jacobian(cases.sum[1], cases.sum[2]) == mapper_jacobian(cases.sum[1], cases.sum[2], zeros(7))
    @test CollectMapper(collection).mappers.b.mesh === mesh2
    @test_throws ArgumentError Component("field", :x; model = IID(), mapper = cases.exp_pipe[1])
    @test_throws ArgumentError MultiMapper((a = IndexMapper(2), b = AlgebraExpStage()))
    @test_throws DimensionMismatch ReparamMapper(IndexMapper(3), B)
end

@testset "inlabru goldens: components with composite mappers" begin
    g = load_golden("bru_algebra_fits")
    d = g.inputs.data
    df = DataFrame((k => (k in (:w, :s, :xs, :loc, :y) ? gvec(d[k]) : Int.(gvec(d[k])))
                    for k in (:a, :b, :x, :g, :w, :s, :xs, :t, :region, :loc, :y))...)
    mesh1, mesh2 = IntervalMesh(gvec(g.inputs.mesh1)), IntervalMesh(gvec(g.inputs.mesh2))
    B = gsparse(g.inputs.B; symmetric = false)
    components = (
        sum = Component("field", (a = :a, b = :b); model = IID(),
                        mapper = SumMapper((a = IndexMapper(5), b = IndexMapper(4)))),
        repeat_contiguous = Component("field", :x; model = IID(), mapper = RepeatMapper(IndexMapper(8), 2)),
        repeat_mixed = Component("field", :g; model = IID(),
                                 mapper = RepeatMapper(IndexMapper(5), [1, 2]; interleaved = [false, true])),
        reparam = Component("field", :x; model = IID(), mapper = ReparamMapper(IndexMapper(8), B)),
        pipe_matrix = Component("field", (AA = B, BB = :x); model = IID(),
                                mapper = PipeMapper((AA = MatrixMapper(string.(1:8)), BB = IndexMapper(8)))),
        pipe_scale_shift = Component("field", (mapper = :g, scale = :w, shift = :s); model = IID(),
                                     mapper = PipeMapper((mapper = IndexMapper(5), scale = ScaleMapper(),
                                                          shift = ShiftMapper()))),
        multi = Component("field", (space = :xs, time = :t); model = IID(),
                          mapper = MultiMapper((space = MeshMapper(mesh1), time = IndexMapper(3)))),
        fm_collect = Component("field", (loc = :loc, index = :region); model = IID(),
                               mapper = MeshMapper(SpaceCollection(a = mesh1, b = mesh2))),
    )
    # Without INLACompatGPL: about ten times the gaps measured.
    tolerances = (sum = bru_tol(0.015, 0.002), repeat_contiguous = bru_tol(0.08, 0.015),
                  repeat_mixed = bru_tol(0.015, 0.002), reparam = bru_tol(0.05, 0.005), pipe_matrix = bru_tol(0.05, 0.005),
                  pipe_scale_shift = bru_tol(0.015, 0.003), multi = bru_tol(0.08, 0.02), fm_collect = bru_tol(0.08, 0.02))
    fits = Dict{Symbol, Any}()
    for (name, component) in pairs(components)
        o = g.output[name]
        fit = bru([Component("Intercept", 1), component], observation(@inlaformula(y ~ _), df);
                  numerics = INLACompat(), cmin = 0)
        fits[name] = fit
        # One INLA run: inlabru's fit bit for bit (R's integer labels of
        # bm_matrix are the port's strings).
        @test length(fit.iterations.states) == 1
        @test isempty(bru_mismatches(fit, o; skip = ("summary_random.field.ID",), tol = tolerances[name]))
    end
    # The same model through a change of basis or a matrix stage.
    @test fits[:reparam].summary_random["field"].mean == fits[:pipe_matrix].summary_random["field"].mean
end

@testset "inlabru goldens: a user mapper as a marginal stage" begin
    g = load_golden("bru_algebra_stage")
    o = g.output
    df = DataFrame(g = Int.(gvec(g.inputs.data.g)), y = gvec(g.inputs.data.y))
    stage = Component("field", :g; model = IID(), marginal = AlgebraExpStage())
    fit = bru([Component("Intercept", 1), stage], observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    @test !is_linear(fit.iterations.model)
    # inlabru's INLA runs through its linearisation points, bit for bit: the
    # stage's Jacobian chained by R's sparse product.
    @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.02, 0.001)))
    # The stage is the predictor's exp of the effect, linearised alike.
    exact = bru([Component("Intercept", 1), stage], observation(@inlaformula(y ~ _), df); cmin = 0)
    effects = [Component("Intercept", 1), Component("field", :g; model = IID())]
    direct = bru(effects, observation(@inlaformula(y ~ Intercept + exp(field)), df); cmin = 0)
    @test exact.summary_random["field"].mean ≈ direct.summary_random["field"].mean rtol = 1e-6
    @test exact.mlik.integration ≈ direct.mlik.integration rtol = 1e-8
end

@testset "inlabru goldens: a hidden collection of mappers (bym2)" begin
    # inlabru maps bym2 by a hidden bm_collect of its two parts; given
    # explicitly, it is the default mapper's fit.
    W = hidden_graph(load_golden("bru_bym2"))
    mapper = CollectMapper((u = IndexMapper(8), v = IndexMapper(8)); hidden = true)
    g, default = hidden_fit("bru_bym2", BYM2(W), :area; family = Poisson())
    d = g.inputs.data
    df = DataFrame(area = gvec(d.area), y = gvec(d.y))
    fit = bru([Component("Intercept", 1), Component("field", :area; model = BYM2(W), mapper = mapper)],
              observation(@inlaformula(y ~ _), df; family = Poisson()); numerics = INLACompat(), cmin = 0)
    bm = fit.iterations.model
    @test bm.mappers[2] isa HiddenNodesMapper && length(bm.blocks[2]) == 16 && visible_columns(bm.mappers[2]) == 1:8
    @test fit.summary_random["field"] == default.summary_random["field"]
    @test isempty(bru_mismatches(fit, g.output; correction = compat_correction(fit), tol = bru_tol(0.005, 0.003)))
    @test_throws ArgumentError bru([Component("field", :area; model = IID(), mapper = mapper)],
                                   observation(@inlaformula(y ~ _), df; family = Poisson()))
end

@testset "inlabru goldens: hierarchical mesh bases" begin
    g = load_golden("bru_hierarchical_basis")
    i = g.inputs
    meshes = (mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv))), mesh1 = IntervalMesh(gvec(i.knots)),
              two = TriangleMesh(gmatrix(i.two_loc), Int.(gmatrix(i.two_tv))))
    for (m, cases) in pairs(g.output), (name, c) in pairs(cases)
        options = (; numerics = INLACompat())
        haskey(c, :method) && (options = (; options..., method = Symbol(only(c.method))))
        haskey(c, :alpha) && (options = (; options..., alpha = only(c.alpha) == "NULL" ? nothing : gscalar(c.alpha)))
        haskey(c, :forward) && (options = (; options..., forward = only(c.forward)))
        B, R = hierarchical_mesh_basis(meshes[m]; options...), gsparse(c.B; symmetric = false)
        @test findnz(B)[1:2] == findnz(R)[1:2]
        # By graph distance, inlabru's bit for bit; the Laplace extensions
        # solve their systems as Julia's sparse solvers do, R's Matrix
        # package as CHOLMOD does: about ten times the gaps measured.
        if get(options, :method, :graphdistance) === :graphdistance
            @test B == R
        else
            @test maximum(abs, B - R) <= 3e-13
        end
    end
    @test_throws ArgumentError hierarchical_mesh_basis(meshes.mesh; alpha = 2.5)
    @test_throws ArgumentError hierarchical_mesh_basis(meshes.mesh; method = :distance)
end

@testset "inlabru goldens: a pcmatern field in a hierarchical basis (inla.spde2.pcmatern_B)" begin
    g = load_golden("bru_pcmatern_B")
    i, o = g.inputs, g.output
    mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv)))
    B = hierarchical_mesh_basis(mesh; numerics = INLACompat())
    @test B == gsparse(o.B; symmetric = false)
    space = ReparamSpace(mesh, B)
    spde = spde2_pcmatern(space; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5), numerics = INLACompat())
    # The model's matrices Bᵀ Mₖ B: R's sparse products bit for bit.
    for (k, M) in enumerate(spde.matrices)
        R = gsparse(o[Symbol("M$(k - 1)")]; symmetric = false)
        @test M == R && findnz(M)[1:2] == findnz(R)[1:2]
    end
    @test IntegratedNestedLaplaceApproximation.model_mapper(spde) isa ReparamMapper
    df = DataFrame(sx = gvec(i.data.sx), sy = gvec(i.data.sy), y = gvec(i.data.y))
    fit = inla(@inlaformula(~ Intercept(1) + field((sx, sy), spde)), observation(@inlaformula(y ~ _), df);
               numerics = INLACompat(), cmin = 0)
    @test length(fit.iterations.states) == 1
    # Without INLACompatGPL: about ten times the gaps measured.
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.04, 0.01)))
    # The model built under ExactNumerics takes R's products in an INLACompat
    # fit; its own fit is close.
    exact_model = spde2_pcmatern(space; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    effects = @inlaformula(~ Intercept(1) + field((sx, sy), exact_model))
    rebuilt = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    @test rebuilt.summary_fixed == fit.summary_fixed && rebuilt.mlik == fit.mlik
    exact = inla(effects, observation(@inlaformula(y ~ _), df); cmin = 0)
    @test abs(exact.summary_fixed.mean[1] - fit.summary_fixed.mean[1]) <= 0.05 * fit.summary_fixed.sd[1]
    @test_throws DimensionMismatch ReparamSpace(mesh, B[1:(end - 1), :])
    @test_throws DimensionMismatch spde2_pcmatern(ReparamSpace(mesh, B[:, 1:(end - 1)]); prior_range = (0.5, 0.5),
                                                  prior_sigma = (1.0, 0.5))
end
