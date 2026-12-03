# Derived from METIS 5.2.1 (libmetis/graph.c, compress.c, ometis.c),
# Copyright 1995-2013 Regents of the University of Minnesota, licensed under
# the Apache License, Version 2.0 (see NOTICE). Changed: ported to Julia
# with 1-based indices.

# A graph as METIS stores it, with vertices and adjacency positions numbered
# from 1. `where` holds METIS's part labels 0, 1 and 2 (the separator);
# `bndptr[v]` is v's position in `bndind`, 0 if it is not there.
mutable struct Graph
    nvtxs::Int
    nedges::Int
    xadj::Vector{Int}
    adjncy::Vector{Int}
    adjwgt::Vector{Int}
    vwgt::Vector{Int}
    tvwgt::Int
    invtvwgt::Float32
    label::Vector{Int}
    cmap::Vector{Int}
    mincut::Int
    where::Vector{Int}
    pwgts::Vector{Int}
    nbnd::Int
    bndptr::Vector{Int}
    bndind::Vector{Int}
    id::Vector{Int}
    ed::Vector{Int}
    edegrees::Matrix{Int}
    coarser::Union{Nothing, Graph}
    finer::Union{Nothing, Graph}
end

function Graph(xadj, adjncy, adjwgt, vwgt; label = collect(1:length(vwgt)))
    n = length(vwgt)
    g = Graph(n, xadj[end] - 1, xadj, adjncy, adjwgt, vwgt, 0, 0f0, label, Int[], -1, Int[], zeros(Int, 3), 0,
              Int[], Int[], Int[], Int[], zeros(Int, 0, 0), nothing, nothing)
    set_total_weight!(g)
    return g
end

# SetupGraph_tvwgt.
function set_total_weight!(g::Graph)
    g.tvwgt = sum(g.vwgt; init = 0)
    g.invtvwgt = Float32(1.0 / (g.tvwgt > 0 ? g.tvwgt : 1))
    return g
end

neighbours(g::Graph, v) = g.xadj[v]:(g.xadj[v + 1] - 1)
degree(g::Graph, v) = g.xadj[v + 1] - g.xadj[v]

# The memory for a partition (GrowBisectionNode, Allocate2WayNodePartitionMemory).
function allocate_partition!(g::Graph; edge::Bool = false)
    n = g.nvtxs
    g.where, g.bndptr, g.bndind = zeros(Int, n), zeros(Int, n), zeros(Int, n)
    g.pwgts = zeros(Int, 3)
    g.edegrees = zeros(Int, 2, n)
    edge && (g.id = zeros(Int, n); g.ed = zeros(Int, n))
    return g
end

# FreeRData.
function free_partition!(g::Graph)
    g.where, g.bndptr, g.bndind, g.id, g.ed = Int[], Int[], Int[], Int[], Int[]
    g.edegrees = zeros(Int, 0, 0)
    return g
end

function boundary_insert!(g::Graph, v)
    g.nbnd += 1
    g.bndind[g.nbnd] = v
    g.bndptr[v] = g.nbnd
end

function boundary_delete!(g::Graph, v)
    p = g.bndptr[v]
    last = g.bndind[g.nbnd]
    g.bndind[p] = last
    g.bndptr[last] = p
    g.bndptr[v] = 0
    g.nbnd -= 1
end

"""
    prune_graph(xadj, adjncy, factor)

METIS's PruneGraph: vertices with at least `factor` times the average degree
(computed in single precision) are removed, the others kept in order.
Returns the pruned graph and `iperm`, the kept vertices followed by the removed
ones in decreasing order, or `nothing` if no vertex, or every vertex, is
removed.
"""
function prune_graph(xadj::Vector{Int}, adjncy::Vector{Int}, factor::Float32)
    n = length(xadj) - 1
    factor = factor * Float32(xadj[end] - 1) / Float32(n)
    perm, iperm = zeros(Int, n), zeros(Int, n)
    kept = large = 0
    for i in 1:n
        if Float32(xadj[i + 1] - xadj[i]) < factor
            kept += 1
            perm[i] = kept
            iperm[kept] = i
        else
            large += 1
            perm[i] = n - large + 1
            iperm[n - large + 1] = i
        end
    end
    (large > 0 && large < n) || return nothing
    pxadj, padjncy = ones(Int, kept + 1), Int[]
    l = 0
    for i in 1:n
        Float32(xadj[i + 1] - xadj[i]) < factor || continue
        for j in xadj[i]:(xadj[i + 1] - 1)
            k = perm[adjncy[j]]
            k <= kept && push!(padjncy, k)
        end
        l += 1
        pxadj[l + 1] = length(padjncy) + 1
    end
    return (Graph(pxadj, padjncy, ones(Int, length(padjncy)), ones(Int, kept)), iperm)
end

"""
    compress_graph(xadj, adjncy)

METIS's CompressGraph: vertices with identical closed neighbourhoods are
merged, found by sorting a hash of each neighbourhood (the sum of the 0-based
neighbours and the vertex itself, in 32-bit arithmetic) with GKlib's
quicksort. Returns the compressed graph and `(cptr, cind)`, the vertices of
each compressed vertex, or `nothing` unless it has fewer than 85% of the
vertices.
"""
function compress_graph(xadj::Vector{Int}, adjncy::Vector{Int})
    n = length(xadj) - 1
    mark, map = zeros(Int, n), zeros(Int, n)
    keys, vals = zeros(Int, n), zeros(Int, n)
    for i in 1:n
        k = Int32(0)
        for j in xadj[i]:(xadj[i + 1] - 1)
            k += Int32(adjncy[j] - 1)
        end
        keys[i], vals[i] = Int(k + Int32(i - 1)), i
    end
    sort_by_key!(keys, vals, n)
    cptr, cind = [1], Int[]
    cnvtxs = 0
    for i in 1:n
        ii = vals[i]
        map[ii] == 0 || continue
        mark[ii] = i
        for j in xadj[ii]:(xadj[ii + 1] - 1)
            mark[adjncy[j]] = i
        end
        cnvtxs += 1
        map[ii] = cnvtxs
        push!(cind, ii)
        for j in (i + 1):n
            iii = vals[j]
            (keys[i] != keys[j] || xadj[ii + 1] - xadj[ii] != xadj[iii + 1] - xadj[iii]) && break
            map[iii] == 0 || continue
            if all(mark[adjncy[jj]] == i for jj in xadj[iii]:(xadj[iii + 1] - 1))
                map[iii] = cnvtxs
                push!(cind, iii)
            end
        end
        push!(cptr, length(cind) + 1)
    end
    cnvtxs < 0.85 * n || return nothing
    cxadj, cadjncy, cvwgt = ones(Int, cnvtxs + 1), Int[], zeros(Int, cnvtxs)
    fill!(mark, 0)
    for i in 1:cnvtxs
        mark[i] = i
        for j in cptr[i]:(cptr[i + 1] - 1)
            ii = cind[j]
            cvwgt[i] += 1
            for jj in xadj[ii]:(xadj[ii + 1] - 1)
                k = map[adjncy[jj]]
                if mark[k] != i
                    mark[k] = i
                    push!(cadjncy, k)
                end
            end
        end
        cxadj[i + 1] = length(cadjncy) + 1
    end
    return (Graph(cxadj, cadjncy, ones(Int, length(cadjncy)), cvwgt), cptr, cind)
end

# SplitGraphOrder: the subgraphs of parts 0 and 1 of a node bisection, each
# vertex's adjacency kept in order without its separator neighbours.
function split_graph(g::Graph)
    n = g.nvtxs
    rename = zeros(Int, n)
    count = zeros(Int, 3)
    for i in 1:n
        k = g.where[i] + 1
        count[k] += 1
        rename[i] = count[k]
    end
    for ii in 1:g.nbnd, j in neighbours(g, g.bndind[ii])
        g.bndptr[g.adjncy[j]] = 1
    end
    parts = map(0:1) do part
        xadj, adjncy, vwgt, label = [1], Int[], Int[], Int[]
        for i in 1:n
            g.where[i] == part || continue
            for j in neighbours(g, i)
                k = g.adjncy[j]
                (g.bndptr[i] == 0 || g.where[k] == part) && push!(adjncy, rename[k])
            end
            push!(vwgt, g.vwgt[i])
            push!(label, g.label[i])
            push!(xadj, length(adjncy) + 1)
        end
        Graph(xadj, adjncy, ones(Int, length(adjncy)), vwgt; label = label)
    end
    return parts[1], parts[2]
end
