# R-INLA's graph files: inla.read.graph, inla.write.graph, inla.debug.graph
# and inla.geobugs2inla. Docs: docs/src/guide/inla.md.

"""
    read_graph(file)
    read_graph(io::IO)

R-INLA's `inla.read.graph`: the graph of an INLA graph file, as neighbour
lists (`graph[i]` the neighbours of node `i`), which models take wherever
they take a graph (see [`adjacency_matrix`](@ref)). The components of the
graph are [`connected_components`](@ref)`(adjacency_matrix(graph))`, R-INLA's
`cc`.

An ASCII graph file holds the number of nodes `n`, then for each node its
number, its number of neighbours and its neighbours. Spaces, tabs and line
breaks separate the numbers and `#` starts a comment. The `n` nodes may come
in any order, numbered `1, …, n`, or `0, …, n - 1` (a node numbered 0 makes
the whole file 0-based, as in R-INLA). A binary file (as
[`write_graph`](@ref) writes by default) holds the same numbers as 32-bit
integers after a first `-1`.
"""
read_graph(file::AbstractString) =
    isfile(file) ? open(read_graph, file) : throw(ArgumentError("no graph file \"$file\""))

function read_graph(io::IO)
    bytes = read(io)
    length(bytes) >= 2 && bytes[1] == 0x1f && bytes[2] == 0x8b &&
        throw(ArgumentError("a gzip-compressed graph file: decompress it first"))
    numbers = if length(bytes) >= 4 && ltoh(reinterpret(Int32, bytes[1:4])[1]) == -1
        Int.(ltoh.(reinterpret(Int32, bytes[5:(4 * (length(bytes) ÷ 4))])))
    else
        graph_tokens(String(bytes))
    end
    return graph_records(numbers)
end

# The numbers of an ASCII graph file (R's as.integer of its tokens, which
# also reads R's "1e+05").
function graph_tokens(text::AbstractString)
    numbers = Int[]
    for line in eachsplit(text, '\n'), token in split(replace(line, r"#.*$" => ""))
        value = something(tryparse(Int, token), tryparse(Float64, token), Some(nothing))
        value isa Real && isinteger(value) ||
            throw(ArgumentError("\"$token\" in the graph file is not a node number or count"))
        push!(numbers, Int(value))
    end
    return numbers
end

# The neighbour lists of n records (node, count, neighbours...), 0-based if a
# node is numbered 0 (inla.read.graph.ascii.internal).
function graph_records(s::Vector{Int}; offset::Int = 0)
    isempty(s) && throw(ArgumentError("the graph file is empty"))
    n = s[1]
    n >= 0 || throw(ArgumentError("the graph file's number of nodes, $n, is negative"))
    neighbours = [Int[] for _ in 1:n]
    k = 2
    for _ in 1:n
        k + 1 <= length(s) || throw(ArgumentError("the graph file lists fewer than its $n nodes"))
        node, count = s[k] + offset, s[k + 1]
        node == 0 && offset == 0 && return graph_records(s; offset = 1)
        1 <= node <= n || throw(ArgumentError("node $(s[k]) of the graph file is not one of its $n nodes"))
        count >= 0 && k + 1 + count <= length(s) ||
            throw(ArgumentError("node $(s[k]) of the graph file has a wrong number of neighbours, $count"))
        neighbours[node] = s[(k + 2):(k + 1 + count)] .+ offset
        k += 2 + count
    end
    k == length(s) + 1 || throw(ArgumentError("the graph file has numbers after its $n nodes"))
    return neighbours
end

"""
    write_graph(file, graph; mode = :binary)

R-INLA's `inla.write.graph` (whose arguments come the other way round):
writes `graph` (an adjacency matrix, whose rows' nonzero off-diagonal
entries are the neighbours, neighbour lists or a graph file) to the graph
file `file` in R-INLA's `:binary` or `:ascii` format, byte for byte as
R-INLA writes it, and returns `file`. See [`read_graph`](@ref).
"""
function write_graph(file::AbstractString, graph; mode::Symbol = :binary)
    mode in (:binary, :ascii) || throw(ArgumentError("`mode` is :binary or :ascii"))
    neighbours = graph_neighbours(graph)
    open(file, "w") do io
        if mode === :binary
            write(io, htol(Int32(-1)), htol(Int32(length(neighbours))))
            for (i, nb) in enumerate(neighbours)
                write(io, htol(Int32(i)), htol(Int32(length(nb))), htol.(Int32.(nb)))
            end
        else
            # R's cat(i, nnbs, nbs, "\n"): a space after each number, and one
            # more for an empty list of neighbours.
            print(io, length(neighbours), " \n")
            for (i, nb) in enumerate(neighbours)
                print(io, i, " ", length(nb), " ", isempty(nb) ? " " : join(string.(nb) .* " "), "\n")
            end
        end
    end
    return file
end

# The neighbour lists of a graph as R-INLA reads it: a matrix by its rows'
# nonzero off-diagonal entries (inla.matrix2graph.internal), lists as they
# are, a file by read_graph.
graph_neighbours(file::AbstractString) = read_graph(file)
graph_neighbours(neighbours::AbstractVector{<:AbstractVector{<:Integer}}) = [collect(Int, nb) for nb in neighbours]
function graph_neighbours(graph::AbstractMatrix)
    n = LinearAlgebra.checksquare(graph)
    S = sparse(transpose(sparse(graph)))
    return [[j for (j, v) in zip(rowvals(S)[nzrange(S, i)], nonzeros(S)[nzrange(S, i)]) if j != i && v != 0]
            for i in 1:n]
end

# A graph file names a graph wherever a graph is taken (R-INLA's
# graph = "file", and its obsolete graph.file), checked as R-INLA's program
# checks it.
adjacency_matrix(file::AbstractString) = adjacency_matrix(check_graph(read_graph(file)))

# GMRFLib_graph_validate's checks.
function check_graph(neighbours::Vector{Vector{Int}})
    n = length(neighbours)
    for (i, nb) in enumerate(neighbours), j in nb
        1 <= j <= n || throw(ArgumentError("neighbour $j of node $i is not one of the graph's $n nodes"))
        j == i && throw(ArgumentError("node $i is its own neighbour"))
        i in neighbours[j] || throw(ArgumentError("the graph is not symmetric: $j is a neighbour of $i but not $i of $j"))
    end
    return neighbours
end

"""
    debug_graph(file)

R-INLA's `inla.debug.graph`: checks an ASCII graph file line by line, as
R-INLA does, then the graph as R-INLA's program does, and returns its
neighbour lists ([`read_graph`](@ref)). Each line must hold a node, its
number of neighbours and as many neighbours, numbered `1, …, n`, none of
them the node itself or repeated, and the graph must be symmetric; an
`ArgumentError` names the first line or node that is not.
"""
function debug_graph(file::AbstractString)
    isfile(file) || throw(ArgumentError("no graph file \"$file\""))
    lines = [(k, split(replace(line, r"#.*$" => ""))) for (k, line) in enumerate(readlines(file))]
    filter!(l -> !isempty(last(l)), lines)
    isempty(lines) && throw(ArgumentError("the graph file is empty"))
    function number(k, token)
        value = tryparse(Int, token)
        value === nothing && throw(ArgumentError("line $k: \"$token\" is not a node number or count"))
        return value
    end
    n = number(lines[1][1], first(lines[1][2]))
    n > 0 || throw(ArgumentError("line $(lines[1][1]): the number of nodes must be positive"))
    for (k, tokens) in lines[2:end]
        x = [number(k, t) for t in tokens]
        length(x) >= 2 && length(x) == x[2] + 2 ||
            throw(ArgumentError("line $k: the number of neighbours does not match the neighbours listed"))
        nodes = x[[1; 3:end]]
        all(in(1:n), nodes) || throw(ArgumentError(minimum(nodes) == 0 ?
                                                   "line $k: node 0; the nodes are numbered 1, …, $n" :
                                                   "line $k: a node is not one of 1, …, $n"))
        x[1] in x[3:end] && throw(ArgumentError("line $k: node $(x[1]) is its own neighbour"))
        allunique(x[3:end]) || throw(ArgumentError("line $k: a neighbour is repeated"))
    end
    return check_graph(read_graph(file))
end

"""
    geobugs2inla(adj, num, file = "graph.dat")

R-INLA's `inla.geobugs2inla`: writes the graph of GeoBUGS's adjacency data
(`num[i]` the number of neighbours of area `i`, `adj` their numbers, area
by area) to the ASCII graph file `file`, as R-INLA writes it, and returns
`file`. [`read_graph`](@ref) reads it as neighbour lists.
"""
function geobugs2inla(adj::AbstractVector{<:Integer}, num::AbstractVector{<:Integer}, file::AbstractString = "graph.dat")
    sum(num) == length(adj) || throw(DimensionMismatch("`adj` must list sum(num) = $(sum(num)) neighbours"))
    stops = cumsum(num)
    open(file, "w") do io
        print(io, length(num), " \n")
        for (i, (k, stop)) in enumerate(zip(num, stops))
            print(io, i, " ", k, " ", join(string.(adj[(stop - k + 1):stop]) .* " "), "\n")
        end
    end
    return file
end
