# Derived from METIS 5.2.1 (libmetis/coarsen.c), Copyright 1995-2013 Regents
# of the University of Minnesota, licensed under the Apache License,
# Version 2.0 (see NOTICE). Changed: ported to Julia with 1-based indices;
# only the single-constraint paths that the ordering uses.

const UNMATCHED_FOR_2HOP = 0.10

# CoarsenGraph and CoarsenGraphNlevels: contract by matchings until the
# graph is small enough, contraction stalls (less than 15% fewer vertices) or
# it has few edges, or for at most `nlevels` levels.
function coarsen(ctrl, g::Graph; nlevels::Union{Nothing, Int} = nothing)
    equal_weights = g.nedges == 0 || all(==(g.adjwgt[1]), g.adjwgt)
    ctrl.maxvwgt = trunc(Int, 1.5 * g.tvwgt / ctrl.coarsen_to)
    level = 0
    while true
        isempty(g.cmap) && (g.cmap = zeros(Int, g.nvtxs))
        if equal_weights || g.nedges == 0
            match_random!(ctrl, g)
        else
            match_heavy_edge!(ctrl, g)
        end
        g = g.coarser
        equal_weights = false
        level += 1
        if nlevels === nothing
            (g.nvtxs > ctrl.coarsen_to && g.nvtxs < 0.85 * g.finer.nvtxs && g.nedges > g.nvtxs ÷ 2) || break
        else
            (g.nvtxs < ctrl.coarsen_to || g.nvtxs > 0.85 * g.finer.nvtxs || g.nedges < g.nvtxs ÷ 2) && break
            level < nlevels || break
        end
    end
    return g
end

# The traversal order of the matchings: a random permutation sorted by
# min(⌊√(1 + degree)⌋, 4⌊average degree⌋), low degrees first.
function matching_order(ctrl, g::Graph)
    n = g.nvtxs
    tperm = rand_array_permute!(ctrl.rng, zeros(Int, n), n, n ÷ 8, true)
    avgdegree = trunc(Int, 4.0 * ((g.xadj[end] - 1) ÷ n))
    degrees = [min(trunc(Int, sqrt(1.0 + degree(g, i))), avgdegree) for i in 1:n]
    return bucket_sort_increasing!(zeros(Int, n), n, avgdegree, degrees, tperm)
end

# Match_RM (`heavy = false`) and Match_SHEM: each unmatched vertex, in
# `matching_order`, is matched with its first unmatched neighbour (RM) or the
# one along its heaviest edge (SHEM) within the weight limit; an isolated
# vertex with the next unmatched vertex in the order. Vertices left unmatched
# may then be matched two hops apart, and the graph is contracted.
match_random!(ctrl, g::Graph) = match!(ctrl, g, false)
match_heavy_edge!(ctrl, g::Graph) = match!(ctrl, g, true)

function match!(ctrl, g::Graph, heavy::Bool)
    n = g.nvtxs
    vwgt, maxvwgt, cmap = g.vwgt, ctrl.maxvwgt, g.cmap
    match = zeros(Int, n)
    perm = matching_order(ctrl, g)
    cnvtxs = last_unmatched = nunmatched = 0
    for pi in 1:n
        i = perm[pi]
        match[i] == 0 || continue
        maxidx = i
        if vwgt[i] < maxvwgt
            if degree(g, i) == 0
                last_unmatched = max(pi, last_unmatched) + 1
                while last_unmatched <= n
                    j = perm[last_unmatched]
                    if match[j] == 0
                        maxidx = j
                        break
                    end
                    last_unmatched += 1
                end
            else
                maxwgt = -1
                for j in neighbours(g, i)
                    k = g.adjncy[j]
                    match[k] == 0 && vwgt[i] + vwgt[k] <= maxvwgt || continue
                    if !heavy
                        maxidx = k
                        break
                    elseif maxwgt < g.adjwgt[j]
                        maxidx, maxwgt = k, g.adjwgt[j]
                    end
                end
                if maxidx == i && 2 * vwgt[i] < maxvwgt
                    nunmatched += 1
                    maxidx = 0
                end
            end
        end
        if maxidx != 0
            cnvtxs += 1
            cmap[i] = cmap[maxidx] = cnvtxs
            match[i], match[maxidx] = maxidx, i
        end
    end
    if !ctrl.no2hop && nunmatched > UNMATCHED_FOR_2HOP * n
        cnvtxs, nunmatched = match_2hop_any!(g, perm, match, cnvtxs, nunmatched, 2)
        cnvtxs, nunmatched = match_2hop_identical!(g, perm, match, cnvtxs, nunmatched, 64)
        nunmatched > 1.5 * UNMATCHED_FOR_2HOP * n &&
            ((cnvtxs, nunmatched) = match_2hop_any!(g, perm, match, cnvtxs, nunmatched, 3))
        nunmatched > 2.0 * UNMATCHED_FOR_2HOP * n &&
            ((cnvtxs, nunmatched) = match_2hop_any!(g, perm, match, cnvtxs, nunmatched, n))
    end
    cnvtxs = 0
    for i in 1:n
        if match[i] == 0
            match[i] = i
            cnvtxs += 1
            cmap[i] = cnvtxs
        elseif i <= match[i]
            cnvtxs += 1
            cmap[i] = cmap[match[i]] = cnvtxs
        end
    end
    contract!(g, cnvtxs, match)
    return cnvtxs
end

# Match_2HopAny: unmatched vertices of degree below `maxdegree` that share a
# neighbour, paired from the two ends of each neighbour's list.
function match_2hop_any!(g::Graph, perm, match, cnvtxs, nunmatched, maxdegree)
    n = g.nvtxs
    eligible(i) = match[i] == 0 && degree(g, i) < maxdegree
    colptr = zeros(Int, n + 1)
    for i in 1:n
        eligible(i) || continue
        for j in neighbours(g, i)
            colptr[g.adjncy[j] + 1] += 1
        end
    end
    for i in 2:(n + 1)
        colptr[i] += colptr[i - 1]
    end
    rowind = zeros(Int, colptr[n + 1])
    fill_ptr = copy(colptr)
    for pi in 1:n
        i = perm[pi]
        eligible(i) || continue
        for j in neighbours(g, i)
            k = g.adjncy[j]
            fill_ptr[k] += 1
            rowind[fill_ptr[k]] = i
        end
    end
    for pi in 1:n
        i = perm[pi]
        colptr[i + 1] - colptr[i] < 2 && continue
        jj = colptr[i + 1]
        j = colptr[i] + 1
        while j <= jj
            if match[rowind[j]] == 0
                while jj > j
                    if match[rowind[jj]] == 0
                        cnvtxs += 1
                        g.cmap[rowind[j]] = g.cmap[rowind[jj]] = cnvtxs
                        match[rowind[j]], match[rowind[jj]] = rowind[jj], rowind[j]
                        nunmatched -= 2
                        jj -= 1
                        break
                    end
                    jj -= 1
                end
            end
            j += 1
        end
    end
    return cnvtxs, nunmatched
end

# Match_2HopAll: unmatched vertices with identical adjacency lists (of 2 to
# `maxdegree` - 1 vertices), found by sorting a hash of the lists. Neighbours
# are marked with the 0-based vertex number, from an array of zeros, so the
# first vertex's marks are indistinguishable from unmarked ones, as in METIS.
function match_2hop_identical!(g::Graph, perm, match, cnvtxs, nunmatched, maxdegree)
    n = g.nvtxs
    mask = typemax(Int32) ÷ maxdegree
    keys, vals = Int[], Int[]
    for pi in 1:n
        i = perm[pi]
        d = degree(g, i)
        match[i] == 0 && d > 1 && d < maxdegree || continue
        k = 0
        for j in neighbours(g, i)
            k += (g.adjncy[j] - 1) % mask
        end
        push!(vals, i)
        push!(keys, (k % mask) * maxdegree + d)
    end
    ncand = length(keys)
    sort_by_key!(keys, vals, ncand)
    mark = zeros(Int, n)
    for pi in 1:ncand
        i = vals[pi]
        match[i] == 0 || continue
        for j in neighbours(g, i)
            mark[g.adjncy[j]] = i - 1
        end
        for pk in (pi + 1):ncand
            k = vals[pk]
            match[k] == 0 || continue
            (keys[pi] != keys[pk] || degree(g, i) != degree(g, k)) && break
            if all(mark[g.adjncy[jj]] == i - 1 for jj in neighbours(g, k))
                cnvtxs += 1
                g.cmap[i] = g.cmap[k] = cnvtxs
                match[i], match[k] = k, i
                nunmatched -= 2
                break
            end
        end
    end
    return cnvtxs, nunmatched
end

# CreateCoarseGraph: contract each matched pair (v, u), v ≤ u, in vertex
# order. A coarse vertex's neighbours are listed by first appearance in v's
# list then u's, edge weights summed; the vertex itself is removed by moving
# the last neighbour into its place, which METIS's hash-table path (lists
# shorter than 2047 in total) puts first.
function contract!(g::Graph, cnvtxs, match)
    cxadj, cadjncy, cadjwgt, cvwgt = ones(Int, cnvtxs + 1), Int[], Int[], zeros(Int, cnvtxs)
    slot = zeros(Int, cnvtxs)
    c = 0
    for v in 1:g.nvtxs
        u = match[v]
        u < v && continue
        c += 1
        cvwgt[c] = g.vwgt[v] + (v != u ? g.vwgt[u] : 0)
        start = length(cadjncy)
        hashed = degree(g, v) + degree(g, u) < 2047
        if hashed
            push!(cadjncy, c)
            push!(cadjwgt, 0)
            slot[c] = start + 1
        end
        for w in (v == u ? (v,) : (v, u)), j in neighbours(g, w)
            k = g.cmap[g.adjncy[j]]
            if slot[k] == 0
                push!(cadjncy, k)
                push!(cadjwgt, g.adjwgt[j])
                slot[k] = length(cadjncy)
            else
                cadjwgt[slot[k]] += g.adjwgt[j]
            end
        end
        for j in (start + 1):length(cadjncy)
            slot[cadjncy[j]] = 0
        end
        self = hashed ? start + 1 : findnext(==(c), cadjncy, start + 1)
        if self !== nothing && (hashed || v != u)
            cadjncy[self], cadjwgt[self] = cadjncy[end], cadjwgt[end]
            pop!(cadjncy)
            pop!(cadjwgt)
        end
        cxadj[c + 1] = length(cadjncy) + 1
    end
    cg = Graph(cxadj, cadjncy, cadjwgt, cvwgt)
    cg.finer, g.coarser = g, cg
    return cg
end
