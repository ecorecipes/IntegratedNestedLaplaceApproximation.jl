# Derived from METIS 5.2.1 (libmetis/ometis.c, options.c), Copyright
# 1995-2013 Regents of the University of Minnesota, licensed under the Apache
# License, Version 2.0 (see NOTICE). Changed: ported to Julia with 1-based
# indices; only the options of R-INLA's call.

const MMD_SWITCH = 120
const LARGE_NIPARTS = 7

# METIS's run-time state for METIS_OP_OMETIS (SetupCtrl): the random numbers,
# the coarsening target and weight limit, and the balance multipliers.
mutable struct Ctrl
    rng::MacRand
    coarsen_to::Int
    maxvwgt::Int
    nseps::Int
    niter::Int
    ubfactor::Float32
    pijbm::Float32
    compress::Bool
    no2hop::Bool
end

# ubfactor = 1 + ufactor/1000 in single precision, plus 0.0000499.
function Ctrl(; seed::Integer, nseps::Integer, niter::Integer = 10, ufactor::Integer = 200, compress::Bool,
              no2hop::Bool)
    ubfactor = Float32(Float64(Float32(1.0 + 0.001 * ufactor)) + 0.0000499)
    return Ctrl(MacRand(seed), 100, 0, nseps, niter, ubfactor, 0.0f0, compress, no2hop)
end

# MlevelNestedDissection: order the separator last, then the two parts,
# recursively, by minimum degree once a part has at most 120 vertices.
function nested_dissection!(ctrl::Ctrl, g::Graph, order::Vector{Int}, lastvtx::Int)
    node_bisection_multiple!(ctrl, g)
    for i in 1:g.nbnd
        order[g.label[g.bndind[i]]] = lastvtx
        lastvtx -= 1
    end
    left, right = split_graph(g)
    for (part, last) in ((left, lastvtx - right.nvtxs), (right, lastvtx))
        if part.nvtxs > MMD_SWITCH && part.nedges > 0
            nested_dissection!(ctrl, part, order, last)
        else
            mmd_order!(part, order, last)
        end
    end
    return order
end

# MMDOrder: positions last - nvtxs + 1 to last by minimum degree.
function mmd_order!(g::Graph, order::Vector{Int}, lastvtx::Int)
    invp = genmmd!(g.nvtxs, copy(g.xadj), copy(g.adjncy))
    first = lastvtx - g.nvtxs
    for i in 1:g.nvtxs
        order[g.label[i]] = first + invp[i]
    end
    return order
end

# MlevelNodeBisectionMultiple: the smallest of `nseps` separators of large
# graphs (at least 1000 vertices after compression, 2000 otherwise).
function node_bisection_multiple!(ctrl::Ctrl, g::Graph)
    if ctrl.nseps == 1 || g.nvtxs < (ctrl.compress ? 1000 : 2000)
        return node_bisection_l2!(ctrl, g, LARGE_NIPARTS)
    end
    bestwhere = zeros(Int, g.nvtxs)
    mincut = g.tvwgt
    for i in 0:(ctrl.nseps - 1)
        node_bisection_l2!(ctrl, g, LARGE_NIPARTS)
        if i == 0 || g.mincut < mincut
            mincut = g.mincut
            i < ctrl.nseps - 1 && copyto!(bestwhere, g.where)
        end
        mincut == 0 && break
        i < ctrl.nseps - 1 && free_partition!(g)
    end
    if mincut != g.mincut
        copyto!(g.where, bestwhere)
        compute_2way_node_params!(g)
    end
    return g
end

# MlevelNodeBisectionL2: for graphs of 5000 vertices or more, coarsen four
# levels and keep the best of five multilevel bisections of that graph.
function node_bisection_l2!(ctrl::Ctrl, g::Graph, niparts::Integer)
    g.nvtxs < 5000 && return node_bisection_l1!(ctrl, g, niparts)
    ctrl.coarsen_to = max(100, g.nvtxs ÷ 30)
    cg = coarsen(ctrl, g; nlevels = 4)
    bestwhere = zeros(Int, cg.nvtxs)
    mincut = g.tvwgt
    nruns = 5
    for i in 0:(nruns - 1)
        node_bisection_l1!(ctrl, cg, trunc(Int, 0.7 * niparts))
        if i == 0 || cg.mincut < mincut
            mincut = cg.mincut
            i < nruns - 1 && copyto!(bestwhere, cg.where)
        end
        mincut == 0 && break
        i < nruns - 1 && free_partition!(cg)
    end
    mincut != cg.mincut && copyto!(cg.where, bestwhere)
    return refine_2way_node!(ctrl, g, cg)
end

# MlevelNodeBisectionL1: coarsen to 40-100 vertices, find an initial
# separator, refine it back up.
function node_bisection_l1!(ctrl::Ctrl, g::Graph, niparts::Integer)
    ctrl.coarsen_to = clamp(g.nvtxs ÷ 8, 40, 100)
    cg = coarsen(ctrl, g)
    niparts = max(1, cg.nvtxs <= ctrl.coarsen_to ? niparts ÷ 2 : niparts)
    init_separator!(ctrl, cg, niparts)
    return refine_2way_node!(ctrl, g, cg)
end

"""
    nodend(xadj, adjncy; seed = 2704, nseps = 4, compress = true, pfactor = 200, no2hop = false)

METIS 5.2.1's `METIS_NodeND` on the graph whose vertex v has neighbours
`adjncy[xadj[v]:xadj[v+1]-1]` (1-based, without v itself), with unit weights
and R-INLA's options by default (GMRFLib's `taucs_ccs_metis5`): the seed of
its random numbers, four separators per bisection, compression of vertices
with identical neighbourhoods, and vertices of more than `pfactor/10` times
the average degree pruned and ordered last. Returns `(perm, iperm)`: vertex
`perm[k]` is ordered k-th, and `iperm[v]` is vertex v's position.
"""
function nodend(xadj::AbstractVector{<:Integer}, adjncy::AbstractVector{<:Integer}; seed::Integer = 2704,
                nseps::Integer = 4, compress::Bool = true, pfactor::Integer = 200, no2hop::Bool = false,
                ties = nothing)
    ties === nothing ||
        return Base.ScopedValues.with(() -> nodend(xadj, adjncy; seed, nseps, compress, pfactor, no2hop), TIE_ORDER => ties)
    xadj, adjncy = Vector{Int}(xadj), Vector{Int}(adjncy)
    n = length(xadj) - 1
    ctrl = Ctrl(; seed = seed, nseps = nseps, compress = compress, no2hop = no2hop)
    prune_factor = Float32(0.1 * pfactor)
    g, piperm, cptr, cind = nothing, Int[], Int[], Int[]
    if prune_factor > 0
        pruned = prune_graph(xadj, adjncy, prune_factor)
        if pruned === nothing
            prune_factor = 0.0f0
        else
            g, piperm = pruned
            ctrl.compress = false
        end
    end
    if ctrl.compress
        compressed = compress_graph(xadj, adjncy)
        if compressed === nothing
            ctrl.compress = false
        else
            g, cptr, cind = compressed
            cfactor = Float32(1.0 * n / g.nvtxs)
            cfactor > 1.5 && ctrl.nseps == 1 && (ctrl.nseps = 2)
        end
    end
    prune_factor == 0 && !ctrl.compress && (g = Graph(xadj, adjncy, ones(Int, length(adjncy)), ones(Int, n)))
    iperm = zeros(Int, n)
    nested_dissection!(ctrl, g, iperm, g.nvtxs)
    if prune_factor > 0                                # the pruned vertices last
        order = iperm[1:g.nvtxs]
        for i in 1:g.nvtxs
            iperm[piperm[i]] = order[i]
        end
        for i in (g.nvtxs + 1):n
            iperm[piperm[i]] = i
        end
    elseif ctrl.compress                               # expand the compressed vertices
        perm = zeros(Int, g.nvtxs)
        for i in 1:g.nvtxs
            perm[iperm[i]] = i
        end
        l = 0
        for ii in 1:g.nvtxs, j in cptr[perm[ii]]:(cptr[perm[ii] + 1] - 1)
            l += 1
            iperm[cind[j]] = l
        end
    end
    perm = zeros(Int, n)
    for i in 1:n
        perm[iperm[i]] = i
    end
    return perm, iperm
end
