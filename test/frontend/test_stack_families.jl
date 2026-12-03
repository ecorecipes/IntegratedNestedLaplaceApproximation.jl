using IntegratedNestedLaplaceApproximation: compile, StatsModels
using SparseArrays: sparse

# Stacks with several likelihoods (R-INLA's multi-family stacks): a response
# matrix with one column per family, missing elsewhere.

@testset "Matrix-valued data in stacks" begin
    a = INLAStack(; data = (y = [1.0 missing; 2.0 missing], E = [1.0, 2.0]), A = 1, effects = (i = [1, 2],), tag = "a")
    b = INLAStack(; data = (y = [missing 3.0],), A = 1, effects = (i = [3],), tag = "b")
    s = vcat(a, b)
    Y = stack_data(s).y
    @test size(Y) == (3, 2)
    @test isequal(Y, [1.0 missing; 2.0 missing; missing 3.0])
    @test isequal(stack_data(s).E, [1.0, 2.0, missing])
    @test stack_index(s, "b").data == [3]
    # Matrix columns must have the same width wherever they occur, and the rows of the block.
    c = INLAStack(; data = (y = [1.0 2.0 3.0],), A = 1, effects = (i = [4],))
    @test_throws DimensionMismatch vcat(a, c)
    @test_throws DimensionMismatch INLAStack(; data = (y = [1.0 missing],), A = ones(2, 1), effects = (i = [1],))
    @test_throws ArgumentError INLAStack(; data = (y = [1.0, 2.0],), A = 1, effects = (i = [1 2; 3 4],))
end

@testset "A response matrix gives each row's family" begin
    data = (Y = [0.3 missing; missing 2; 1.1 missing; missing missing; missing 0], x = [0.1, 0.5, -0.3, 0.2, 0.8],
            E = [missing, 1.5, missing, missing, 2.0])
    formula = StatsModels.@formula(Y ~ 1 + x)
    model = compile(formula, data; family = [Normal(), Poisson()], E = :E).model
    @test [b.rows for b in model.observations] == [[1, 3], [2, 5]]
    @test model.observations[2].aux.E == [1.5, 2.0]
    @test model.observations[2].y == [2.0, 0.0]
    # The same model with family_index.
    flat = (Y = [0.3, 2, 1.1, missing, 0], x = data.x, E = coalesce.(data.E, 1.0), k = [1, 2, 1, 1, 2])
    reference = compile(formula, flat; family = [Normal(), Poisson()], E = :E, family_index = :k).model
    @test [b.rows for b in reference.observations] == [b.rows for b in model.observations]
    @test reference.observations[2].aux.E == model.observations[2].aux.E
    @test theta_names(model) == ["Log precision for the Gaussian observations"]
    @test_throws DimensionMismatch compile(formula, data; family = [Normal(), Poisson(), Gamma()], E = :E)
    @test_throws ArgumentError compile(formula, data; family = [Normal(), Poisson()], E = :E, family_index = [1, 2, 1, 1, 2])
    @test_throws ArgumentError compile(formula, merge(data, (Y = [0.3 1; missing 2; 1.1 missing; missing missing; missing 0],));
                                       family = [Normal(), Poisson()], E = :E)
    # Auxiliary data may be missing for the rows of other families only.
    @test_throws ArgumentError compile(formula, merge(data, (E = [missing, missing, missing, missing, 2.0],));
                                       family = [Normal(), Poisson()], E = :E)
end

# R-INLA's joint model (test/reference/R/joint_stack.R): Gaussian and Poisson
# stacks sharing an AR(1) field, and Poisson-rate predictions at the nodes.
function joint_stack_fit(; kwargs...)
    g = load_golden("joint_stack")
    d = g.inputs
    nodes = gint(d.nodes)
    t1, y1, s2, E2, y2 = Int.(gvec(d.t1)), gvec(d.y1), gvec(d.s2), gvec(d.E2), gvec(d.y2)
    n1, n2 = length(y1), length(y2)
    lo = min.(floor.(Int, s2), nodes - 1)
    A1 = sparse(1:n1, t1, ones(n1), n1, nodes)
    A2 = sparse([1:n2; 1:n2], [lo; lo .+ 1], [1 .- (s2 .- lo); s2 .- lo], n2, nodes)
    gauss = INLAStack(; data = (y = [y1 fill(missing, n1)],), A = [A1, 1], effects = [(field = 1:nodes,), (b1 = ones(n1),)],
                      tag = "gauss")
    pois = INLAStack(; data = (y = [fill(missing, n2) y2], E = E2), A = [A2, 1],
                     effects = [(field = 1:nodes,), (b2 = ones(n2),)], tag = "pois")
    pred = INLAStack(; data = (y = fill(missing, nodes, 2),), A = [sparse(1.0I, nodes, nodes), 1],
                     effects = [(field = 1:nodes,), (b2 = ones(nodes),)], tag = "pred")
    stack = vcat(gauss, pois, pred)
    fit = inla(@inlaformula(y ~ 0 + b1 + b2 + f(field, AR1())), stack; family = [Normal(), Poisson()], E = :E,
               control_predictor = (link = [fill(1, n1); fill(2, n2 + nodes)],), kwargs...)
    return g, stack, fit
end

@testset "Multi-family stack golden, INLACompat" begin
    g, stack, r = joint_stack_fit(; numerics = INLACompat(), cmin = 0, dic = true, waic = true, cpo = true)
    o = g.output
    @test stack.A == gsparse(o.stack.A; symmetric = false)
    for tag in ("gauss", "pois", "pred")
        @test stack_index(stack, tag).data == Int.(gvec(o.stack.index[Symbol(tag)]))
    end
    @test r.summary_fixed.name == String.(o.names_fixed)
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    # The optimisers stop up to 9e-7 posterior sds apart in θ, and the
    # summaries agree to 1.1e-5 (1e-7 from R-INLA's mode).
    st = STANDALONE_STAGE
    tol = parity(3e-5, st.summary)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = tol)
    @test summary_agrees(r.summary_random["field"], o.summary_random[:field]; tol = tol)
    @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = parity(3e-5, st.hyper))
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = tol)
    # The prediction rows' fitted values are Poisson rates (control_predictor's link).
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = tol)
    pred = stack_index(stack, "pred").data
    @test close_within(r.summary_fitted_values.mean[pred], gvec(o.summary_fitted_values.data[:mean])[pred];
                       rtol = parity(1e-6, st.criteria), what = "fitted means")
    @test close_within(collect(values(r.mlik)), gvec(o.mlik); atol = parity(1e-5, st.mlik), what = "mlik")
    @test close_within([r.dic.dic, r.waic.waic], [gscalar(o.dic.dic), gscalar(o.waic.waic)];
                       rtol = parity(1e-6, st.criteria), what = "DIC, WAIC")
    observed = .!isnan.(gvec(o.cpo.cpo))
    @test close_within(collect(skipmissing(r.cpo.cpo)), gvec(o.cpo.cpo)[observed]; rtol = parity(1e-5, st.criteria),
                       what = "CPO")
end
