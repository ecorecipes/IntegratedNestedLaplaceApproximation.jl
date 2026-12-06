# fmesher's tensor product function spaces (test/reference/R/fm_tensor.R):
# the basis and finite element matrices of three tensor spaces, bit for bit
# under INLACompat, and inlabru's fit of a space-time field mapped through one
# (bm_fmesher(fm_tensor(...))). Uses bru_mismatches and bru_tol
# (bru/test_bru.jl).

const TENSOR_GOLDEN = load_golden("fm_tensor")

# A golden's locations: a vector, a matrix, or a list of these by name.
golden_locations(l::AbstractVector) = gvec(l)
golden_locations(o::JSON.Object) = haskey(o, :nrow) ? gmatrix(o) : (; (k => golden_locations(v) for (k, v) in pairs(o))...)
golden_planar(g) = TriangleMesh(gmatrix(g.inputs.planar.loc), Int.(gmatrix(g.inputs.planar.tv)))
tensor_sparse(s) = gsparse(s; symmetric = false)

function golden_tensor_spaces(g)
    sphere = SphereMesh(gmatrix(g.inputs.sphere.loc), Int.(gmatrix(g.inputs.sphere.tv)))
    return (planar_time = TensorSpace(space = golden_planar(g), time = IntervalMesh([1, 2.5, 4, 7])),
            three = TensorSpace(space = sphere, time = IntervalMesh([0, 1, 3]; degree = 2),
                                z = IntervalMesh([-1, 0, 1, 2]; boundary = :free)),
            bilinear = TensorSpace(IntervalMesh([0, 0.5, 2, 3]), IntervalMesh([-1, 1, 2])))
end

@testset "tensor product spaces (fm_tensor)" begin
    for (name, t) in pairs(golden_tensor_spaces(TENSOR_GOLDEN))
        o = TENSOR_GOLDEN.output[name]
        locations = o.loc isa AbstractVector ? Tuple(golden_locations.(o.loc)) : golden_locations(o.loc)
        weights = o.weights === nothing ? nothing : gvec(o.weights)
        @test nbasis(t) == gint(o.dof) && String(t.manifold) == only(o.manifold)
        o.names === nothing || @test collect(String.(keys(t.spaces))) == String.(o.names)
        @test IntegratedNestedLaplaceApproximation.diameter(t) == gscalar(o.diameter)
        @test IntegratedNestedLaplaceApproximation.diameter(t; multi = true) == gvec(o.diameters)
        A = tensor_sparse(o.A)
        @test platform_equal(basis(t, locations; weights, numerics = INLACompat()), A)
        fem = fem_matrices(t; numerics = INLACompat())
        @test platform_equal(fem.cc, tensor_sparse(o.cc)) && platform_equal(fem.g1, tensor_sparse(o.g1)) &&
              platform_equal(fem.g2, tensor_sparse(o.g2))
        # fmesher's stored entries too, explicit zeros included.
        @test all(nnz(getproperty(fem, k)) == length(o[k].x) for k in (:cc, :g1, :g2))
        # ExactNumerics: the spaces' own bases and matrices, which differ
        # from fmesher's in their last bits only (points on edges, Julia's
        # functions on the sphere).
        @test maximum(abs, basis(t, locations; weights) - A) < 1e-15
        exact = fem_matrices(t)
        @test all(maximum(abs, getproperty(exact, k) - tensor_sparse(o[k])) < 1e-13 * maximum(abs, tensor_sparse(o[k]))
                  for k in (:cc, :g1, :g2))
    end
    t = golden_tensor_spaces(TENSOR_GOLDEN).planar_time
    points, times = [0.5 -0.5; 1.0 1.0; -2.0 0.3], [2.0, 6.5, 1.5]
    A = basis(t, (space = points, time = times))
    # By name or position; one location in a space is repeated; the rows are
    # the products of the spaces' rows, the first space's index fastest.
    @test basis(t, (time = times, space = points)) == basis(t, (points, times)) == A
    @test basis(t, (space = points, time = [2.0])) == basis(t, (space = points, time = fill(2.0, 3)))
    S, T = basis(t.spaces.space, points), basis(t.spaces.time, times)
    @test A ≈ reduce(vcat, [kron(T[i:i, :], S[i:i, :]) for i in 1:3])
    @test_throws ArgumentError basis(t, (space = points, when = times))
    e = MeshEvaluator(t; points = (space = vcat(points, [9.0 9.0]), time = vcat(times, 2.0)))
    @test e.ok == [true, true, true, false] && isnan(evaluate_field(e, ones(nbasis(t)))[4])
    @test fem_matrices(t).cc ≈ kron(sparse(fem_matrices(t.spaces.time).c0), sparse(fem_matrices(t.spaces.space).c0))
    @test sprint(show, TensorSpace(time = IntervalMesh([1.0, 2.0]))) == "TensorSpace(time = $(IntervalMesh([1.0, 2.0])))"
    @test crs(TensorSpace(space = set_crs(golden_planar(TENSOR_GOLDEN), CRS(:longlat_norm)), time = IntervalMesh([1.0, 2.0]))) ==
          CRS(:longlat_norm)
end

@testset "inlabru goldens: a space-time field through a tensor space" begin
    g = load_golden("bru_tensor")
    d, o = g.inputs.data, g.output
    tensor = TensorSpace(space = golden_planar(TENSOR_GOLDEN), time = IntervalMesh(gvec(g.inputs.time_knots)))
    fem = fem_matrices(tensor; numerics = INLACompat())
    # inlabru's Cmatrix = fem$cc + fem$g1, with R's stored zeros.
    Q = stored_sum(fem.cc, fem.g1)
    df = DataFrame(x = gvec(d.x), y = gvec(d.y), t = gvec(d.t), z = gvec(d.z))
    # inlabru's bm_fmesher(fm_tensor(...)), its input a named tuple of the
    # spaces' inputs: inlabru's fit bit for bit (without INLACompatGPL within
    # 0.0035 posterior sds and 0.0004 in the marginal likelihoods).
    effects = @inlaformula(~ Intercept(1) + field((space = (x, y), time = t), Generic0(Q); mapper = MeshMapper(tensor)))
    fit = inla(effects, observation(@inlaformula(z ~ _), df); numerics = INLACompat(), cmin = 0)
    @test fit.iterations.model.mappers[2] isa MeshMapper{<:TensorSpace}
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.04, 0.004)))
end
