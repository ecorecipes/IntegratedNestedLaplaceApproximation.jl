using IntegratedNestedLaplaceApproximation: inla_reordering

# The graphs of the metis_orderings goldens as symmetric patterns.
function golden_graphs(g)
    graphs = Dict{String, SparseMatrixCSC{Bool, Int}}()
    for (name, e) in pairs(g.inputs.graphs)
        n = gint(e.n)
        i = Int.(e.i)
        j = Int.(e.j)
        graphs[String(name)] = sparse(vcat(i, j, 1:n), vcat(j, i, 1:n), true, n, n)
    end
    time = gint(g.inputs.kron.time)
    path = spdiagm(-1 => trues(time - 1), 0 => trues(time), 1 => trues(time - 1))
    graphs["kron"] = kron(path, graphs[String(only(g.inputs.kron.space))])
    return graphs
end

@testset "R-INLA's METIS reordering" begin
    # The large graphs take METIS's multilevel bisection of a coarsened graph,
    # pruning of nodes of high degree, and compression.
    for golden in ("metis_orderings", "metis_orderings_large")
        g = load_golden(golden)
        graphs = golden_graphs(g)
        for (name, remap) in pairs(g.output.remap)
            p = inla_reordering(graphs[String(name)])
            test_ordering(graphs[String(name)], p, Int.(remap))
        end
    end
end

@testset "R-INLA's global nodes are ordered last" begin
    # A path 1-…-8, node 9 joined to all others and node 10 to 1-4 and 9:
    # degrees 3, 4, 4, 4, 3, 3, 3, 2, 9 and 5.
    edges = [[(i, i + 1) for i in 1:7]; [(i, 9) for i in 1:8]; [(i, 10) for i in [1:4; 9]]]
    a, b = first.(edges), last.(edges)
    G = sparse([a; b], [b; a], true, 10, 10)
    # With R-INLA's defaults (a limit of 2(n - 1) = 18) no node is global.
    @test inla_reordering(G) == inla_reordering(G; global_node_degree = 100)
    p = inla_reordering(G; global_node_degree = 5)
    @test isperm(p) && p[end - 1:end] == [10, 9]
    # Ties keep their order; the limit is ⌊(n - 1) factor⌋ = 4.
    p = inla_reordering(G; global_node_factor = 0.5)
    @test isperm(p) && p[end - 4:end] == [2, 3, 4, 10, 9]
    @test inla_reordering(sparse(1.0I, 4, 4)) == 1:4
end
