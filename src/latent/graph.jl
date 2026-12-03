"""
    adjacency_matrix(graph)

The symmetric 0/1 adjacency matrix `W` of an undirected graph given as

* an `n × n` matrix whose nonzero off-diagonal entries mark neighbours (as
  R-INLA reads a graph from a matrix; the values and the diagonal are
  ignored), or
* a vector of neighbour lists, `graph[i]` holding the neighbours of node `i`,
  or
* the name of an INLA graph file ([`read_graph`](@ref)), R-INLA's
  `graph = "file"` (and its obsolete `graph.file`), whose neighbours must be
  nodes, no node its own neighbour, and which must be symmetric, as R-INLA
  requires.
"""
function adjacency_matrix(graph::AbstractMatrix)
    n = size(graph, 1)
    size(graph, 2) == n || throw(DimensionMismatch("a graph matrix must be square"))
    S = sparse(graph)
    I, J, V = findnz(S)
    keep = [i != j && v != 0 for (i, j, v) in zip(I, J, V)]
    W = sparse(I[keep], J[keep], ones(count(keep)), n, n)
    W == W' || throw(ArgumentError("the graph matrix must be symmetric"))
    return W
end

function adjacency_matrix(neighbours::AbstractVector{<:AbstractVector{<:Integer}})
    n = length(neighbours)
    I = Int[]
    J = Int[]
    for (i, nb) in enumerate(neighbours), j in nb
        1 <= j <= n || throw(ArgumentError("neighbour $j of node $i is not a node"))
        j == i && continue
        push!(I, i, j)
        push!(J, j, i)
    end
    W = sparse(I, J, ones(length(I)), n, n)
    return spones(W)
end

spones(W::SparseMatrixCSC) = SparseMatrixCSC(size(W)..., W.colptr, W.rowval, ones(nnz(W)))

"""
    connected_components(W)

The connected components of the graph with adjacency matrix `W`, as vectors
of nodes, numbered as R-INLA does: in order of their smallest node.
"""
function connected_components(W::SparseMatrixCSC)
    n = size(W, 1)
    label = zeros(Int, n)
    components = Vector{Int}[]
    for start in 1:n
        label[start] == 0 || continue
        push!(components, Int[])
        label[start] = length(components)
        stack = [start]
        while !isempty(stack)
            i = pop!(stack)
            push!(components[end], i)
            for j in rowvals(W)[nzrange(W, i)]
                label[j] == 0 || continue
                label[j] = length(components)
                push!(stack, j)
            end
        end
        sort!(components[end])
    end
    return components
end

"""
    besag_structure(W)

The structure matrix `R = D - W` of the intrinsic CAR (Besag) model, with
`D` the diagonal of neighbour counts. Isolated nodes have a stored zero on
the diagonal.
"""
besag_structure(W::SparseMatrixCSC) = spdiagm(0 => vec(sum(W; dims = 2))) - W

"""
    component_sum_to_zero(components, n; offset = 0, N = n)

One sum-to-zero row per connected component with at least two nodes, on
columns `offset .+ nodes` of an `N`-column constraint matrix (R-INLA's
`adjust.for.con.comp` constraints).
"""
function component_sum_to_zero(components, n::Integer; offset::Integer = 0, N::Integer = n)
    rows = [c for c in components if length(c) >= 2]
    C = spzeros(length(rows), N)
    for (k, c) in enumerate(rows)
        C[k, offset .+ c] .= 1
    end
    return LinearConstraints(C, zeros(length(rows)))
end
