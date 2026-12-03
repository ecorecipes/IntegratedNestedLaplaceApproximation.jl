# R-INLA's mesh helpers that fmesher lacks (test/reference/R/rinla_sweep.R):
# inla.mesh.query's neighbourhoods and inla.mesh.assessment, R's numbers bit
# for bit under INLACompat; and inla.diameter of point sets.

using IntegratedNestedLaplaceApproximation: diameter

function sweep_mesh(g)
    loc, tv = gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv))
    return TriangleMesh(loc[:, 1:2], tv)
end

@testset "mesh_query: inla.mesh.query ($name)" for (name, query) in
        (:tt_5_9_1to2 => (tt_neighbours = ([5, 9], 1:2),), :tt_1_2 => (tt_neighbours = (1, 2),),
         :tt_7_0to1 => (tt_neighbours = (7, 0:1),), :vt_3_1to3 => (vt_neighbours = (3, 1:3),),
         :vt_10_11_2 => (vt_neighbours = ([10, 11], 2),), :vt_4_0to1 => (vt_neighbours = (4, 0:1),))
    g = load_golden("rinla_sweep")
    @test only(mesh_query(sweep_mesh(g); query...)) == Bool.(g.output.queries[name])
end

@testset "mesh_query: both queries and the default order" begin
    mesh = sweep_mesh(load_golden("rinla_sweep"))
    q = mesh_query(mesh; tt_neighbours = 3, vt_neighbours = [4])
    @test keys(q) == (:tt_neighbours, :vt_neighbours)
    @test q.tt_neighbours == mesh_query(mesh; tt_neighbours = (3, 1)).tt_neighbours
    @test count(q.tt_neighbours) <= 3
    @test q.vt_neighbours == mesh_query(mesh; vt_neighbours = (4, 1)).vt_neighbours
    @test mesh_query(mesh) == NamedTuple()
end

@testset "mesh_assessment: inla.mesh.assessment" begin
    g = load_golden("rinla_sweep")
    mesh = sweep_mesh(g)
    o = g.output.assessment
    golden = (x = o.x, y = o.y, sd = o.sd, sd_dev = o[Symbol("sd.dev")], edge_len = o[Symbol("edge.len")])
    compat = mesh_assessment(mesh, 0.3; dims = (15, 12), numerics = INLACompat())
    exact = mesh_assessment(mesh, 0.3; dims = (15, 12))
    @test propertynames(compat) == propertynames(exact) == collect(keys(golden))
    for (name, column) in pairs(golden)
        r = gvec(column)
        inside = .!isnan.(r)
        @test isnan.(compat[!, name]) == .!inside
        # The same without INLACompatGPL (measured: no difference).
        @test compat[inside, name] ≈ r[inside] rtol = parity(0.0, 1e-14)
        # ExactNumerics locates the lattice points on the mesh's boundary too,
        # which R-INLA's arithmetic misses; they change the means of sd_dev.
        @test all(isfinite, exact[inside, name])
        name == :sd_dev || @test exact[inside, name] ≈ r[inside] rtol = 1e-12
    end
end

@testset "diameter of a point set: inla.diameter" begin
    g = load_golden("rinla_sweep")
    for name in (:d1, :d2, :d3)
        d = g.output.diameters[name]
        @test diameter(gmatrix(d.points)) == gscalar(d.diameter)
    end
    mesh = sweep_mesh(g)
    @test diameter(mesh) == diameter(gmatrix(g.inputs.loc)) == gscalar(g.output.diameters.mesh.diameter)
    @test diameter(zeros(1, 2)) == 0.0
end
