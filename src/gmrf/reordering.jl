"""
    inla_reordering(Q; global_node_factor = 2.0, global_node_degree = typemax(Int32), ties = nothing)

R-INLA's fill-reducing ordering of the graph of the symmetric sparse matrix
`Q` (its stored off-diagonal entries), as a permutation `p`: `Q[p, p]` is
factorised, and node `p[k]` is eliminated `k`-th. GMRFLib's `remap`, which
`inla.qreordering` returns, is `invperm(p)`.

This is GMRFLib's ordering under `smtp = "taucs"`: a graph without edges keeps
its order; otherwise "global" nodes, those with at least
`min(⌊(n - 1) global_node_factor⌋, global_node_degree)` neighbours (none with
the defaults of `control.inla`'s `global.node.factor` and
`global.node.degree`), are taken out and numbered last, in increasing number
of neighbours, and METIS's nested dissection (`METIS_NodeND`) orders the rest
with R-INLA's options: seed 2704, nodes of more than 20 times the average
degree pruned (`PFACTOR` 200) and ordered last, compression of nodes with
identical neighbourhoods, four separators per bisection, and minimum degree
for small subgraphs.

METIS is that of R-INLA's binaries, 5.2.1, ported to Julia (`Metis521`)
with the C library random numbers of R-INLA's macOS build, so that the
ordering is R-INLA's. It orders equal keys by glibc's quicksort, from
INLACompatGPL, through the hooks ([`gpl_backend`](@ref)); `ties` names
another backend for them (`MITBackend()`: by value).

With global nodes, R-INLA's own code (smtp-taucs.c:713) writes the other
nodes' ordering inverted and in the numbering of the subgraph, which is not
a permutation unless the global nodes come last. Its fits then fail: a
Poisson model with a Besag effect on a star graph (node 1 joined to the 11
others, which form a path) and `control.inla = list(global.node.factor =
0.5)` stops with "The Newton-Raphson optimizer did not converge", where the
default settings fit. This function gives the intended ordering.
"""
function inla_reordering(Q::SparseMatrixCSC; global_node_factor::Real = 2.0,
                         global_node_degree::Integer = typemax(Int32), ties = nothing)
    n = size(Q, 1)
    G = offdiagonal_pattern(Q)
    degree = diff(G.colptr)
    maximum(degree; init = 0) == 0 && return collect(1:n)
    limit = min(trunc(Int, (n - 1) * global_node_factor), global_node_degree)
    maximum(degree) >= limit || return metis_nodend(G; ties)
    local_nodes = findall(<(limit), degree)
    global_nodes = findall(>=(limit), degree)
    p = isempty(local_nodes) ? Int[] : local_nodes[metis_nodend(G[local_nodes, local_nodes]; ties)]
    # GMRFLib sorts them with a stable sort, so ties keep their order.
    return append!(p, global_nodes[sortperm(degree[global_nodes]; alg = MergeSort)])
end

# The symmetric pattern of Q's stored off-diagonal entries.
function offdiagonal_pattern(Q::SparseMatrixCSC)
    I, J, _ = findnz(Q)
    off = I .!= J
    I, J = I[off], J[off]
    return sparse([I; J], [J; I], fill(true, 2length(I)), size(Q)..., |)
end

# METIS_NodeND on the off-diagonal pattern G, whose adjacency lists are
# sorted, as GMRFLib passes them, with GMRFLib's options (taucs_ccs_metis5,
# smtp-taucs.c). METIS's `perm` maps new to old indices.
metis_nodend(G::SparseMatrixCSC; ties = nothing) = first(Metis521.nodend(G.colptr, rowvals(G); ties))
