using IntegratedNestedLaplaceApproximation: adjacency_matrix, connected_components

# R-INLA's graph files (test/reference/R/graph_files.R): the files
# inla.write.graph and inla.geobugs2inla write, byte for byte, and the graphs
# inla.read.graph reads, with their connected components.

@testset "graph files: R-INLA's bytes and graphs" begin
    g = load_golden("graph_files")
    o = g.output
    i, j, n = Int.(gvec(g.inputs.i)), Int.(gvec(g.inputs.j)), Int(only(gvec(g.inputs.n)))
    G = sparse([i; j], [j; i], 1.0, n, n)
    nbs(r) = [Int.(gvec(v)) for v in r.nbs]
    components(graph) = (ids = zeros(Int, length(graph));
                         for (k, c) in enumerate(connected_components(adjacency_matrix(graph))) ids[c] .= k end; ids)
    mktempdir(pwd()) do dir
        path(name) = joinpath(dir, name)
        @test write_graph(path("ascii.graph"), G; mode = :ascii) == path("ascii.graph")
        @test read(path("ascii.graph"), String) == only(o.ascii)
        write_graph(path("binary.graph"), G)
        @test ltoh.(reinterpret(Int32, read(path("binary.graph")))) == Int32.(gvec(o.binary))
        @test geobugs2inla(Int.(gvec(g.inputs.adj)), Int.(gvec(g.inputs.num)), path("geobugs.graph")) ==
              path("geobugs.graph")
        @test read(path("geobugs.graph"), String) == only(o.geobugs)
        write(path("zero.graph"), only(g.inputs.zero))
        write(path("unordered.graph"), only(g.inputs.unordered))
        for (name, source) in (("read_matrix", G), ("read_ascii", path("ascii.graph")),
                               ("read_binary", path("binary.graph")), ("read_zero", path("zero.graph")),
                               ("read_unordered", path("unordered.graph")), ("read_geobugs", path("geobugs.graph")))
            graph = source isa AbstractString ? read_graph(source) :
                    IntegratedNestedLaplaceApproximation.graph_neighbours(source)
            @test graph == nbs(o[Symbol(name)])
            @test components(graph) == Int.(gvec(o[Symbol(name)].cc))
        end
        # neighbour lists and files write the same bytes; a file is a graph
        write_graph(path("again.graph"), read_graph(path("binary.graph")); mode = :ascii)
        @test read(path("again.graph"), String) == only(o.ascii)
        @test adjacency_matrix(path("binary.graph")) == G
        @test Besag(path("ascii.graph")).adjacency == Besag(G).adjacency
        @test read_graph(IOBuffer("3\n1 1 2\n2 1 1\n3 0")) == [[2], [1], Int[]]
        @test read_graph(IOBuffer("2 1 1 2 2 1 1e+00")) == [[2], [1]]          # R's as.integer reads "1e+00"
        # malformed files
        @test_throws ArgumentError read_graph(path("none.graph"))
        @test_throws ArgumentError read_graph(IOBuffer("3\n1 1 2\n2 1 1"))      # fewer nodes than n
        @test_throws ArgumentError read_graph(IOBuffer("2\n1 1 2\n2 1 1\n1"))   # numbers left over
        @test_throws ArgumentError read_graph(IOBuffer("2\n1 1 2\n3 0"))        # not a node
        @test_throws ArgumentError read_graph(IOBuffer("2\n1 1 x\n2 0"))
        write(path("asymmetric.graph"), "2\n1 1 2\n2 0\n")
        @test read_graph(path("asymmetric.graph")) == [[2], Int[]]
        @test_throws ArgumentError adjacency_matrix(path("asymmetric.graph"))
        @test_throws ArgumentError write_graph(path("x.graph"), G; mode = :text)
    end
end

@testset "debug_graph: R-INLA's checks" begin
    mktempdir(pwd()) do dir
        file(text) = (p = joinpath(dir, "g.graph"); write(p, text); p)
        @test debug_graph(file("# a graph\n3\n1 1 2\n2 2 1 3\n\n3 1 2  # last\n")) == [[2], [1, 3], [2]]
        @test_throws ArgumentError debug_graph(file("3\n1 2 2\n2 1 1\n3 0\n"))        # count
        @test_throws ArgumentError debug_graph(file("3\n0 1 1\n1 1 0\n2 0\n"))        # 0-based
        @test_throws ArgumentError debug_graph(file("3\n1 1 4\n2 0\n3 0\n"))          # range
        @test_throws ArgumentError debug_graph(file("3\n1 1 1\n2 0\n3 0\n"))          # itself
        @test_throws ArgumentError debug_graph(file("3\n1 2 2 2\n2 1 1\n3 0\n"))      # repeated
        @test_throws ArgumentError debug_graph(file("3\n1 1 2\n2 0\n3 0\n"))          # not symmetric
    end
end
